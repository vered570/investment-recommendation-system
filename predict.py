import argparse
import json
import numpy as np
import pandas as pd
from joblib import load

MODEL_PATH = "model_realtime.joblib"
ENCODER_PATH = "bucket_encoder.joblib"
METADATA_PATH = "model_realtime_metadata.json"
USERS_CSV = "users_30k.csv"
FUNDS_CSV = "kgi_latest.csv"

FEATURE_COLS = [
    "age", "income_monthly_nis", "horizon_years", "risk_tolerance_1_5",
    "prefers_indexed", "wants_esg", "foreign_exposure_pref_0_1",
    "amount_initial_nis", "amount_monthly_nis",
]


def load_user_from_json(path):
    """Load user profile from JSON file"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_user_from_csv(user_id: str):
    """Load user profile from CSV by user_id"""
    df = pd.read_csv(USERS_CSV)
    row = df.loc[df["user_id"] == user_id]
    if row.empty:
        raise SystemExit(f"❌ user_id '{user_id}' not found in {USERS_CSV}")
    return row.iloc[0].to_dict()


def make_X(user_dict):
    """Convert user dict to feature vector"""
    row = {c: float(user_dict[c]) for c in FEATURE_COLS}
    return pd.DataFrame([row], columns=FEATURE_COLS)


def round_allocations(allocations: dict) -> dict:
    """Round allocations to whole percentages while preserving 100% sum"""
    items = list(allocations.items())
    items.sort(key=lambda x: x[1], reverse=True)

    rounded = {}
    fractional_parts = {}

    for fund_id, pct in items:
        floor_val = int(np.floor(pct))
        rounded[fund_id] = floor_val
        fractional_parts[fund_id] = pct - floor_val

    current_sum = sum(rounded.values())
    remainder = 100 - current_sum

    sorted_by_frac = sorted(fractional_parts.items(), key=lambda x: x[1], reverse=True)

    for i in range(int(remainder)):
        if i >= len(sorted_by_frac):
            break
        fund_id = sorted_by_frac[i][0]
        rounded[fund_id] += 1

    return rounded


def merge_small_buckets_to_defensive(fund_selections, min_other_pct: int = 1):
    if len(fund_selections) <= 1:
        return fund_selections

    # The main fund – the one with the highest allocation percentage
    main = max(fund_selections, key=lambda f: f["allocation_pct"])
    others = [f for f in fund_selections if f is not main]

    other_total = sum(f["allocation_pct"] for f in others)
    if other_total < min_other_pct:
        return fund_selections
    defensive = min(others, key=lambda f: f["risk_score"])
    defensive["allocation_pct"] = other_total

    merged = [main, defensive]

    # Normalize again to 100% and round to whole percentages
    total = sum(f["allocation_pct"] for f in merged)
    for f in merged:
        f["allocation_pct"] = round(f["allocation_pct"] / total * 100)

    # Small correction if due to rounding it doesn't sum to exactly 100
    diff = 100 - sum(f["allocation_pct"] for f in merged)
    if diff != 0:
        merged[0]["allocation_pct"] += diff

    merged = sorted(merged, key=lambda f: f["allocation_pct"], reverse=True)
    return merged


def select_best_funds_realtime(
    bucket_allocations: dict,
    funds_df: pd.DataFrame,
    prefer_single_company: bool = False,
    max_funds: int = 4,
) -> list:
    """
    ✨ REAL-TIME FUND SELECTION

    For each risk bucket, select the BEST fund from current data.
    Then merge small buckets into a single defensive fund (e.g., 97% equity + 3% cash).
    """
    fund_selections = []

    print("\n🔍 Real-time fund selection:")

    sorted_buckets = sorted(
        bucket_allocations.items(), key=lambda x: x[1], reverse=True
    )

    for bucket, allocation_pct in sorted_buckets:
        if allocation_pct <= 0.0:
            continue
        bucket_funds = funds_df[funds_df["risk_bucket"] == bucket].copy()

        if bucket_funds.empty:
            print(f"   ⚠️  No funds found for {bucket}, skipping...")
            continue

        bucket_funds = bucket_funds.sort_values(
            ["SHARPE_RATIO_12M", "YIELD_36M", "quality_score"],
            ascending=[False, False, False],
            na_position="last",
        )

        best_fund = bucket_funds.iloc[0]

        fund_selections.append(
            {
                "fund_id": best_fund["FUND_ID"],
                "fund_name": best_fund["FUND_NAME"],
                "company": best_fund["MANAGING_CORPORATION"],
                "risk_score": best_fund["fund_risk_score"],
                "risk_bucket": bucket,
                "allocation_pct": allocation_pct,
                "sharpe": best_fund.get("SHARPE_RATIO_12M", 0),
                "yield_36m": best_fund.get("YIELD_36M", 0),
            }
        )

        print(
            f"   {bucket}: {best_fund['FUND_NAME'][:50]} "
            f"(Sharpe: {best_fund.get('SHARPE_RATIO_12M', 0):.2f})"
        )

    # Filter by single company if requested
    if prefer_single_company and len(fund_selections) > 1:
        company_groups = {}
        for fund in fund_selections:
            company = fund["company"]
            if company not in company_groups:
                company_groups[company] = []
            company_groups[company].append(fund)

        company_totals = {
            company: sum(f["allocation_pct"] for f in funds)
            for company, funds in company_groups.items()
        }
        best_company = max(company_totals.items(), key=lambda x: x[1])[0]

        fund_selections = company_groups[best_company]
        print(
            f"\n🏢 Single company mode: Selected {len(fund_selections)} funds from {best_company}"
        )

    if len(fund_selections) > max_funds:
        fund_selections = sorted(
            fund_selections, key=lambda x: x["allocation_pct"], reverse=True
        )[:max_funds]

    # Normalize to 100%
    total_alloc = sum(f["allocation_pct"] for f in fund_selections)
    if total_alloc == 0:
        return []

    for fund in fund_selections:
        fund["allocation_pct"] = (fund["allocation_pct"] / total_alloc) * 100

    allocations_dict = {f["fund_id"]: f["allocation_pct"] for f in fund_selections}
    rounded_allocations = round_allocations(allocations_dict)

    for fund in fund_selections:
        fund["allocation_pct"] = rounded_allocations[fund["fund_id"]]

    
    fund_selections = [f for f in fund_selections if f["allocation_pct"] > 0]

  
    if len(fund_selections) >= 2:
        fund_selections = merge_small_buckets_to_defensive(fund_selections)

 
    return sorted(fund_selections, key=lambda x: x["allocation_pct"], reverse=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Real-Time Portfolio Prediction")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--json", type=str, help="Path to user JSON file")
    g.add_argument("--user-id", type=str, help="User ID from CSV")

    ap.add_argument(
        "--single-company",
        action="store_true",
        help="Prefer funds from a single company for easier management",
    )

    return ap.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("🔮 REAL-TIME PORTFOLIO PREDICTION")
    print("=" * 70)


    print("\n📥 Loading model...")
    clf = load(MODEL_PATH)
    bucket_encoder = load(ENCODER_PATH)

    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    print(f"   Model trained on {metadata['n_buckets']} risk buckets")
    print(f"   Test MAE: {metadata['mae_test']:.2f}%")
    print(f"   CV MAE: {metadata['cv_mae']:.2f}% (±{metadata['cv_std']:.2f}%)")

    # Load REAL-TIME fund data
    print(f"\n📊 Loading real-time fund data from {FUNDS_CSV}...")
    funds_latest = pd.read_csv(FUNDS_CSV)
    print(f"   Total funds available: {len(funds_latest)}")
    print(f"   Latest report date: {funds_latest['REPORT_DT'].max()}")

    # Load user
    print("\n👤 Loading user profile...")
    if args.json:
        user_dict = load_user_from_json(args.json)
        print(f"   Source: {args.json}")
    else:
        user_dict = load_user_from_csv(args.user_id)
        print(f"   User ID: {args.user_id}")

    print("\n📋 User Profile:")
    print(f"   Age: {user_dict['age']}")
    print(f"   Risk Tolerance: {user_dict['risk_tolerance_1_5']}/5")
    print(f"   Investment Horizon: {user_dict['horizon_years']} years")
    print(f"   Monthly Income: ₪{user_dict['income_monthly_nis']:,}")
    print(f"   Initial Investment: ₪{user_dict.get('amount_initial_nis', 0):,}")
    print(f"   Monthly Contribution: ₪{user_dict.get('amount_monthly_nis', 0):,}")

    # Prepare features
    X = make_X(user_dict)

    # STEP 1: Predict RISK BUCKETS
    print("\n🤖 Generating risk bucket predictions...")
    predictions = clf.predict(X)

    bucket_cols = [bucket_encoder[i] for i in range(len(bucket_encoder))]
    predictions_df = pd.DataFrame(predictions, columns=bucket_cols)

    bucket_allocations = predictions_df.iloc[0].to_dict()
    bucket_allocations = {k: v for k, v in bucket_allocations.items() if v > 0.1}

    print(f"   Predicted {len(bucket_allocations)} risk buckets:")
    for bucket, alloc in sorted(
        bucket_allocations.items(), key=lambda x: x[1], reverse=True
    )[:10]:
        print(f"      {bucket}: {alloc:.1f}%")

    # STEP 2: SELECT BEST FUNDS IN REAL-TIME
    prefer_single = args.single_company

    if prefer_single:
        print("\n🏢 Single company mode enabled - easier portfolio management!")
    else:
        print("\n🌐 Multi-company mode - maximum diversification")

    fund_selections = select_best_funds_realtime(
        bucket_allocations,
        funds_latest,
        prefer_single_company=prefer_single,
        max_funds=4,
    )

    fund_selections = sorted(
        fund_selections, key=lambda x: x["allocation_pct"], reverse=True
    )

    # Display results
    print("\n" + "=" * 70)
    print("💼 RECOMMENDED PORTFOLIO (REAL-TIME)")
    print("=" * 70)

    total_initial = user_dict.get("amount_initial_nis", 0)
    total_monthly = user_dict.get("amount_monthly_nis", 0)

    for fund in fund_selections:
        allocation_pct = fund["allocation_pct"]

        print(f"\n📊 {allocation_pct}% - {fund['fund_name']}")
        print(f"   Company: {fund['company']}")
        print(f"   Risk Score: {fund['risk_score']:.1f}/5 (Bucket: {fund['risk_bucket']})")
        print(f"   Sharpe Ratio: {fund['sharpe']:.2f}")
        print(f"   3Y Yield: {fund['yield_36m']:.2f}%")

        if total_initial > 0 or total_monthly > 0:
            initial_amount = int(total_initial * allocation_pct / 100)
            monthly_amount = int(total_monthly * allocation_pct / 100)
            print(
                f"   💰 Invest: ₪{initial_amount:,} initial + ₪{monthly_amount:,}/month"
            )

    print("\n" + "=" * 70)
    print("📈 PORTFOLIO SUMMARY")
    print("=" * 70)
    print(f"   Total Funds: {len(fund_selections)}")
    print(
        f"   Total Allocation: {sum(f['allocation_pct'] for f in fund_selections)}%"
    )

    companies = set(f["company"] for f in fund_selections)
    print(f"   Companies: {len(companies)}")
    for company in companies:
        company_alloc = sum(
            f["allocation_pct"]
            for f in fund_selections
            if f["company"] == company
        )
        print(f"      {company}: {company_alloc}%")

    if total_initial > 0 or total_monthly > 0:
        print(f"\n   Total Initial: ₪{total_initial:,}")
        print(f"   Total Monthly: ₪{total_monthly:,}")
        annual_contribution = total_initial + 12 * total_monthly
        print(f"   First Year Total: ₪{annual_contribution:,}")

    print("\n" + "=" * 70)
    print("✅ REAL-TIME PREDICTION COMPLETE!")
    print("=" * 70)
    print("💡 This portfolio is generated in REAL-TIME from latest fund data.")
    print("   If you run this again tomorrow, it may recommend different funds")
    print("   based on updated SHARPE ratios, yields, and fund performance!")
    print("=" * 70)


if __name__ == "__main__":
    main()
