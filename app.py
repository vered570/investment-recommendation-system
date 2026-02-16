import json
import math
import numpy as np
import pandas as pd
from joblib import load
from flask import Flask, request, jsonify, render_template

# Function to clean NaN values
def clean_nan(obj):
    """Convert NaN to None (null in JSON) recursively"""
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_nan(item) for item in obj]
    elif isinstance(obj, float) and math.isnan(obj):
        return None  
    else:
        return obj

# Load models and metadata
print("🔄 Loading models and data...")
MODEL_PATH = "model_realtime.joblib"
ENCODER_PATH = "bucket_encoder.joblib"
METADATA_PATH = "model_realtime_metadata.json"
FUNDS_CSV = "kgi_latest.csv"

try:
    CLF = load(MODEL_PATH)
    BUCKET_ENCODER = load(ENCODER_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        METADATA = json.load(f)
    FUNDS_LATEST = pd.read_csv(FUNDS_CSV)
    FUNDS_LATEST["FUND_ID"] = FUNDS_LATEST["FUND_ID"].astype(str)

    FEATURE_COLS = METADATA["feature_cols"]

    print("✅ Models and data loaded successfully.")
    print(f"   📊 Feature columns: {FEATURE_COLS}")

except Exception as e:
    print(f" CRITICAL ERROR: Could not load models. {e}")
    CLF, BUCKET_ENCODER, METADATA, FUNDS_LATEST, FEATURE_COLS = (None,) * 5



def make_X(user_dict: dict) -> pd.DataFrame:
    """Convert user dict to feature vector"""
    row = {c: float(user_dict.get(c, 0)) for c in FEATURE_COLS}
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
    """Merge small buckets into a single defensive fund"""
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

    # If due to rounding it doesn't sum to exactly 100, adjust the main fund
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
    """Real-time fund selection"""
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
            print(f" No funds found for {bucket}, skipping...")
            continue

        bucket_funds = bucket_funds.sort_values(
            ["SHARPE_RATIO_12M", "YIELD_36M", "quality_score"],
            ascending=[False, False, False],
            na_position="last",
        )

        best_fund = bucket_funds.iloc[0]

        fund_selections.append(
            {
                "fund_id": str(best_fund["FUND_ID"]),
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
            f"\n🏢 Single company mode: Selected {len(fund_selections)} "
            f"funds from {best_company}"
        )

    if len(fund_selections) > max_funds:
        fund_selections = sorted(
            fund_selections, key=lambda x: x["allocation_pct"], reverse=True
        )[:max_funds]

    # Normalize to percentages out of 100
    total_alloc = sum(f["allocation_pct"] for f in fund_selections)
    if total_alloc == 0:
        return []

    for fund in fund_selections:
        fund["allocation_pct"] = (fund["allocation_pct"] / total_alloc) * 100

    allocations_dict = {f["fund_id"]: f["allocation_pct"] for f in fund_selections}
    rounded_allocations = round_allocations(allocations_dict)

    for fund in fund_selections:
        fund["allocation_pct"] = rounded_allocations[fund["fund_id"]]

    # Filter out 0 after rounding
    fund_selections = [f for f in fund_selections if f["allocation_pct"] > 0]

    if len(fund_selections) >= 2:
        fund_selections = merge_small_buckets_to_defensive(fund_selections)

    # Sort by allocation percentage
    return sorted(fund_selections, key=lambda x: x["allocation_pct"], reverse=True)


app = Flask(__name__, template_folder=".", static_folder=".")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/script.js")
def serve_js():
    return app.send_static_file("script.js")


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """This is the API endpoint that the frontend will call"""
    if not CLF:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        user_dict = request.get_json()

        print("\n" + "=" * 60)
        print(" NEW PREDICTION REQUEST")
        print(f"   Age: {user_dict.get('age')}")
        print(f"   Risk: {user_dict.get('risk_tolerance_1_5')}")
        print(f"   Horizon: {user_dict.get('horizon_years')}")
        print(f"   Income: {user_dict.get('income_monthly_nis')}")
        print(f"   Prefer single company: {user_dict.get('prefer_single_company')}")
        print(f"    Full user data: {user_dict}")
        print("=" * 60)

        X = make_X(user_dict)

        print("\n🔧 Feature vector (X):")
        print(X.to_dict("records")[0])

        predictions = CLF.predict(X)

        bucket_cols = [BUCKET_ENCODER[i] for i in range(len(BUCKET_ENCODER))]
        predictions_df = pd.DataFrame(predictions, columns=bucket_cols)
        bucket_allocations = predictions_df.iloc[0].to_dict()

        print("\n Model predicted strategy:")
        for bucket, pct in sorted(
            bucket_allocations.items(), key=lambda x: x[1], reverse=True
        ):
            if pct > 1:
                print(f"   {bucket}: {pct:.1f}%")

        prefer_single = bool(user_dict.get("prefer_single_company", False))
        if prefer_single:
            print("\n Single company mode ENABLED from frontend")
        else:
            print("\n Multi-company mode (default)")

        final_portfolio = select_best_funds_realtime(
            bucket_allocations,
            FUNDS_LATEST,
            prefer_single_company=prefer_single,
            max_funds=4,
        )

        print("\n Selected funds:")
        for fund in final_portfolio:
            print(f"   {fund['allocation_pct']}% - {fund['fund_name'][:40]}")
        print("=" * 60 + "\n")

        clean_portfolio = clean_nan(final_portfolio)
        return jsonify(clean_portfolio)

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback

        traceback.print_exc()
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    print("🚀 Starting Flask server... Access at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
