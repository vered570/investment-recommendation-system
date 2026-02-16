import json
import math
import random
import re
import uuid
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import requests
import hashlib


BASE = "https://data.gov.il/api/3/action/datastore_search"
PAGE = 5000 

RESOURCE_IDS = [
    "a30dcbea-a1d2-482c-ae29-8f781f5025fb",  # 2024-current
    "2016d770-f094-4a2e-983e-797c26479720",  # 2023 historical
    "91c849ed-ddc4-472b-bd09-0f5486cea35c"   # 1999-2022 historical
]

OUT_FUNDS = "kgi_latest.csv"
OUT_USERS = "users_30k.csv"
OUT_PORTFOLIOS = "portfolios_training_realtime.csv"
RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

# ===== STEP 1: FETCH & CLEAN FUNDS =====
def fetch_all_kgi(resource_ids: list) -> pd.DataFrame:
    """Fetch from multiple resources (1999-2025) and remove duplicates"""
    all_rows = []
    filters = json.dumps({"FUND_CLASSIFICATION": "קופת גמל להשקעה"})
    
    for resource_id in resource_ids:
        print(f"📥 Fetching from resource: {resource_id}...")
        rows, offset = [], 0
        while True:
            try:
                r = requests.get(
                    BASE,
                    params={"resource_id": resource_id, "limit": PAGE, "offset": offset, "filters": filters},
                    timeout=60,
                )
                r.raise_for_status()
                result = r.json()["result"]
                chunk = result["records"]
                if not chunk:
                    break
                rows.extend(chunk)
                offset += PAGE
            except Exception as e:
                print(f"⚠️  Error fetching {resource_id} at offset {offset}: {e}")
                break
        print(f"   Found {len(rows)} rows")
        all_rows.extend(rows)
    
    df = pd.DataFrame(all_rows)
    if not df.empty and 'FUND_ID' in df.columns and 'REPORT_PERIOD' in df.columns:
        df.drop_duplicates(subset=['FUND_ID', 'REPORT_PERIOD'], inplace=True)
    
    return df

def to_num(s):
    try:
        return float(str(s).replace('%','').replace(',','').strip())
    except:
        return np.nan

def zscore(x):
    m = np.nanmean(x)
    s = np.nanstd(x) if np.nanstd(x) > 1e-9 else 1.0
    return (x - m)/s

print(" Downloading Gemelnet (Full History)...")
funds_raw = fetch_all_kgi(RESOURCE_IDS)
print(f" Total unique rows: {len(funds_raw):,}")

# Normalize
for c in ["_id","FUND_ID","FUND_NAME","MANAGING_CORPORATION",
          "FUND_CLASSIFICATION","SPECIALIZATION","SUB_SPECIALIZATION","REPORT_PERIOD"]:
    if c in funds_raw.columns:
        funds_raw[c] = funds_raw[c].astype(str).str.strip()

funds_raw["REPORT_DT"] = pd.to_datetime(funds_raw["REPORT_PERIOD"], format="%Y%m", errors="coerce")

# Clean numerical
for c in ["TOTAL_ASSETS","YIELD_12M","YIELD_36M","MANAGEMENT_FEE","AVG_ANNUAL_MANAGEMENT_FEE",
          "MONTHLY_YIELD","YEAR_TO_DATE_YIELD","DEPOSITS","WITHDRAWALS"]:
    if c in funds_raw.columns:
        funds_raw[c] = funds_raw[c].apply(to_num)

print(" Calculating historical features (12M volatility, Sharpe, 36M yield)...")
funds_raw.sort_values(["FUND_ID", "REPORT_DT"], inplace=True)

def calculate_historical_features(grp):
    """Calculate advanced metrics from historical data"""
    last_12m_yields = grp['MONTHLY_YIELD'].tail(12).fillna(0)
    last_36m_yields = grp['MONTHLY_YIELD'].tail(36)
    
    volatility_12m = last_12m_yields.std(ddof=0)
    mean_yield_12m = last_12m_yields.mean()
    sharpe_12m = mean_yield_12m / (volatility_12m + 1e-6)
    
    yield_36m_cumulative = np.nan
    if len(last_36m_yields.dropna()) >= 30:
        yield_36m_cumulative = (1 + last_36m_yields.fillna(0) / 100).prod() - 1
        yield_36m_cumulative *= 100
    
    return pd.Series({
        'VOLATILITY_12M': volatility_12m,
        'SHARPE_RATIO_12M': sharpe_12m,
        'YIELD_36M_CALCULATED': yield_36m_cumulative
    })

if not funds_raw.empty:
    historical_features = funds_raw.groupby("FUND_ID", group_keys=False).apply(calculate_historical_features).reset_index()
else:
    historical_features = pd.DataFrame(columns=['FUND_ID', 'VOLATILITY_12M', 'SHARPE_RATIO_12M', 'YIELD_36M_CALCULATED'])

if not funds_raw.empty:
    kgi_latest = funds_raw.groupby("FUND_ID", as_index=False).tail(1).copy()
else:
    kgi_latest = pd.DataFrame(columns=funds_raw.columns)

kgi_latest = kgi_latest.merge(historical_features, on="FUND_ID", how="left")

#using calculated 36M yield if available
if 'YIELD_36M_CALCULATED' in kgi_latest.columns and 'YIELD_36M' in kgi_latest.columns:
    kgi_latest['YIELD_36M'] = kgi_latest['YIELD_36M_CALCULATED'].fillna(kgi_latest['YIELD_36M'])
elif 'YIELD_36M_CALCULATED' in kgi_latest.columns:
    kgi_latest['YIELD_36M'] = kgi_latest['YIELD_36M_CALCULATED']

mask_halachic = kgi_latest["SPECIALIZATION"].str.contains("הלכתי", na=False)
print(f"🗑️  Removing {mask_halachic.sum()} Halachic funds")
kgi_latest = kgi_latest[~mask_halachic].copy()

#remove inactive funds (no recent report in last 6 months)
if not kgi_latest.empty and 'REPORT_DT' in kgi_latest.columns:
    latest_date_in_data = kgi_latest['REPORT_DT'].max()
    cutoff_date = latest_date_in_data - pd.DateOffset(months=6)
    mask_active = kgi_latest['REPORT_DT'] >= cutoff_date
    print(f"🗑️  Removing {(~mask_active).sum()} inactive/closed funds")
    kgi_latest = kgi_latest[mask_active].copy()

print(f"✅ Total funds after cleaning: {len(kgi_latest)}")

# ===== STEP 2: RISK SCORE & BUCKETS =====
def normalize_text(x: str) -> str:
    return (x or "").strip().lower()

def estimate_fund_risk_score(row) -> float:
    """Estimate risk 1-5 based on fund characteristics"""
    spec = normalize_text(row.get("SPECIALIZATION", ""))
    sub = normalize_text(row.get("SUB_SPECIALIZATION", ""))
    
    if "מניות" in sub or "מניות" in spec:
        base_risk = 5.0
    elif "s&p" in sub:
        base_risk = 4.5
    elif "עוקב מדדי" in sub or "עוקב מדדים" in spec:
        base_risk = 4.0
    elif "כללי" in spec:
        base_risk = 3.5
    elif "אשראי" in spec or "אג\"ח" in spec:
        base_risk = 2.5
    elif "אג\"ח ממש" in sub or "אג\"ח ממשלות" in spec:
        base_risk = 2.0
    elif "כספי" in spec or "שיקלי" in spec:
        base_risk = 1.5
    else:
        base_risk = 3.0
    
    vol = row.get("VOLATILITY_12M", 0)
    if pd.notna(vol):
        if vol > 2.0:
            base_risk += 0.5
        elif vol < 0.5:
            base_risk -= 0.5
    
    return np.clip(base_risk, 1.0, 5.0)

kgi_latest["fund_risk_score"] = kgi_latest.apply(estimate_fund_risk_score, axis=1)

def get_risk_bucket(risk_score):
    """Convert continuous risk to bucket: risk_1.0_1.5, risk_1.5_2.0, etc."""
    lower = int(risk_score * 2) / 2
    upper = lower + 0.5
    return f"risk_{lower:.1f}_{upper:.1f}"

kgi_latest["risk_bucket"] = kgi_latest["fund_risk_score"].apply(get_risk_bucket)

# Quality score
if "MANAGEMENT_FEE" in kgi_latest.columns:
    kgi_latest["__fee"] = kgi_latest["MANAGEMENT_FEE"]
elif "AVG_ANNUAL_MANAGEMENT_FEE" in kgi_latest.columns:
    kgi_latest["__fee"] = kgi_latest["AVG_ANNUAL_MANAGEMENT_FEE"]
else:
    kgi_latest["__fee"] = 0.0

kgi_latest["__z_assets"] = zscore(np.log1p(kgi_latest.get("TOTAL_ASSETS", 0.0)))
kgi_latest["__z_y36"] = zscore(kgi_latest.get("YIELD_36M", 0.0))
kgi_latest["__z_fee"] = zscore(kgi_latest["__fee"])
kgi_latest["__z_sharpe"] = zscore(kgi_latest.get("SHARPE_RATIO_12M", 0.0))

# Final quality score (0.0-1.0)
kgi_latest["quality_score"] = (
    0.30 * kgi_latest["__z_y36"].fillna(-1.0) +
    0.30 * kgi_latest["__z_sharpe"].fillna(-1.0) +
    0.25 * kgi_latest["__z_assets"] -
    0.15 * kgi_latest["__z_fee"]
).fillna(0.0)

kgi_latest.to_csv(OUT_FUNDS, index=False, encoding="utf-8-sig")
print(f"💾 Saved {len(kgi_latest)} funds → {OUT_FUNDS}")
print(f"\n📊 Risk bucket distribution:")
print(kgi_latest["risk_bucket"].value_counts().sort_index())

# ===== STEP 3: GENERATE USERS (REVISED LOGIC) =====
N_USERS = 30_000
CAP_KGI_ANNUAL = 81_711
SAVER_RATIO = 0.15 #fraction of users who are "savers" (income=0)

def sample_israeli_income(n: int) -> np.ndarray:

    # Using log-normal distribution to simulate income
    mu = math.log(13935) - 0.5 * 0.45**2 
    sigma = 0.45
    incomes = np.random.lognormal(mean=mu, sigma=sigma, size=n)
    
    return np.maximum(incomes, 1000)

def sample_amounts_with_cap(income: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(income)
    initial_desired = np.random.gamma(shape=1.6, scale=0.4, size=n) * income
    pct = np.clip(np.random.normal(loc=0.07, scale=0.03, size=n), 0.02, 0.12)
    monthly_desired = pct * income
    initial_share = np.clip(np.random.normal(loc=0.45, scale=0.15, size=n), 0.10, 0.90)
    cap_for_initial = initial_share * CAP_KGI_ANNUAL
    initial_capped = np.minimum(initial_desired, cap_for_initial)
    remaining = np.maximum(CAP_KGI_ANNUAL - initial_capped, 0.0)
    monthly_cap = remaining / 12.0
    monthly_capped = np.minimum(monthly_desired, monthly_cap)
    return initial_capped.round(0).astype(int), monthly_capped.round(0).astype(int)

def synth_users(n: int) -> pd.DataFrame:
    
    print(f"   Generating {n} users ({int(SAVER_RATIO*100)}% savers)...")
    
 
    ages = np.clip(np.random.normal(loc=37, scale=11, size=n).round().astype(int), 18, 70)
    income = sample_israeli_income(n)
    initial, monthly = sample_amounts_with_cap(income)
    horizon = np.clip(np.random.normal(loc=25 - (ages - 30) / 5, scale=5, size=n), 3, 40).round().astype(int)
    
    base = np.clip(((income / income.mean()) * 1.2 + (horizon / 20)) * 1.2, 0.8, 3.0)
    risk = np.clip(np.random.normal(loc=base, scale=0.6), 1.0, 5.0).round().astype(int)
    
    prefers_indexed = (np.random.rand(n) < (0.35 + 0.1 * (risk >= 4))).astype(int)
    wants_esg = (np.random.rand(n) < 0.12).astype(int)
    foreign_exposure = np.clip(np.random.beta(a=2 + 0.6 * (risk - 1), b=3), 0, 1)

    is_saver = np.random.rand(n) < SAVER_RATIO
    n_savers = is_saver.sum()
    print(f"   Created {n_savers:,} 'Saver' profiles (investing from savings)")

   
    income[is_saver] = 0
    monthly[is_saver] = 0

    mu_s = math.log(40000) - 0.5 * 0.9**2 
    sigma_s = 0.9
    initial_savers = np.random.lognormal(mean=mu_s, sigma=sigma_s, size=n_savers)
    initial_savers = np.clip(initial_savers, 1000, 500000).round(0).astype(int)
    
    initial[is_saver] = initial_savers
    
    df = pd.DataFrame({
        "user_id": [str(uuid.uuid4())[:8] for _ in range(n)],
        "age": ages,
        "income_monthly_nis": income.round(0).astype(int),
        "horizon_years": horizon,
        "risk_tolerance_1_5": risk,
        "prefers_indexed": prefers_indexed,
        "wants_esg": wants_esg,
        "foreign_exposure_pref_0_1": foreign_exposure.round(3),
        "amount_initial_nis": initial,
        "amount_monthly_nis": monthly,
    })
    
    return df.sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)

print(f"\n👥 Generating {N_USERS:,} synthetic users (Revised Logic)...")
users = synth_users(N_USERS)
users.to_csv(OUT_USERS, index=False, encoding="utf-8-sig")
print(f"💾 Saved → {OUT_USERS}")
print("\n   Sample of 'Saver' profiles (income=0):")
print(users[users['income_monthly_nis'] == 0].head())
print("\n   Sample of 'Earner' profiles (income>0):")
print(users[users['income_monthly_nis'] > 0].head())


# ===== STEP 4: PORTFOLIO ALLOCATION WITH RISK BUCKETS =====

def calculate_match_score(user: pd.Series, fund: pd.Series) -> float:
    """Calculate how well a fund matches user profile using effective risk"""
    u_risk = user["risk_tolerance_1_5"]
    f_risk = fund["fund_risk_score"] 
    hz = user["horizon_years"] 
    age = user["age"] 

    effective_u_risk = u_risk + (hz / 30.0)
    
   
    if user["income_monthly_nis"] == 0:
        if user["amount_initial_nis"] > 100000: 
             effective_u_risk += 0.2 
        elif user["amount_initial_nis"] < 10000: 
             effective_u_risk -= 0.2 
    
    risk_diff = abs(effective_u_risk - f_risk)
    risk_match = np.clip(1.0 - (risk_diff / 5.0), 0, 1) 
    
    idx_boost = 0.03 if (user["prefers_indexed"] and f_risk >= 4.0) else 0.0
    fx_pref = user["foreign_exposure_pref_0_1"]
    fx_boost = 0.03 * fx_pref if f_risk >= 4.5 else 0.0
    cash_boost = 0.05 if (f_risk <= 2.0 and (u_risk<=2 or hz<=5 or age > 60)) else 0.0
    
    
    final_score = (1.0 * (risk_match + idx_boost + fx_boost + cash_boost))

    return final_score

def create_portfolio_allocation(user: pd.Series, funds_df: pd.DataFrame, 
                                n_funds: int = 3) -> List[Dict]:
    """Create diversified portfolio allocation"""
    u_risk = user["risk_tolerance_1_5"]
    hz = user["horizon_years"]
    
    effective_u_risk = u_risk + (hz / 30.0)
    
    
    if user["income_monthly_nis"] == 0 and user["amount_initial_nis"] > 100000:
        effective_u_risk += 0.2 
    elif user["income_monthly_nis"] == 0 and user["amount_initial_nis"] < 10000:
        effective_u_risk -= 0.2 
        
    risk_range = [effective_u_risk - 1.5, effective_u_risk + 1.5]
    
    candidates = funds_df[
        (funds_df["fund_risk_score"] >= risk_range[0]) & 
        (funds_df["fund_risk_score"] <= risk_range[1])
    ].copy()
    
    if len(candidates) < n_funds:
        candidates = funds_df.copy()
    
    candidates["match_score"] = candidates.apply(
        lambda f: calculate_match_score(user, f), axis=1
    )
    
    rs = int(user["user_id"], 16) % (2**32)
    np.random.seed(rs)
    candidates["match_score"] += np.random.uniform(-0.01, 0.01, len(candidates))
    
    top_funds = candidates.nlargest(n_funds, "match_score")
    scores = top_funds["match_score"].values
    scores = np.maximum(scores, 0)
    
    if scores.sum() > 0:
        weights = scores / scores.sum() 
    else:
        weights = np.ones(len(scores)) / len(scores) 
    
    allocations = (weights * 100).round(1)
  
    diff = 100.0 - allocations.sum()
    if allocations.size > 0: 
        allocations[0] += diff
    
    portfolio = []
    for (_, fund), alloc in zip(top_funds.iterrows(), allocations):
        portfolio.append({
            "fund_id": fund["FUND_ID"],
            "fund_name": fund["FUND_NAME"],
            "fund_risk_score": fund["fund_risk_score"],
            "risk_bucket": fund["risk_bucket"],
            "allocation_pct": float(alloc),
            "match_score": float(fund["match_score"])
        })
    
    return portfolio

print("\n📊 Creating portfolio allocations (Logic: Effective Risk + Quality Score)...")
all_portfolios = []

eligible_funds = kgi_latest.copy()
print(f"   (Using {len(eligible_funds)} eligible funds for allocation)")


for idx, user in users.iterrows():
    if idx % 5000 == 0:
        print(f"  Progress: {idx:,}/{len(users):,}")
    
    n_funds = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
    portfolio = create_portfolio_allocation(user, eligible_funds, n_funds=n_funds)
    
    for item in portfolio:
        all_portfolios.append({
            "user_id": user["user_id"],
            "risk_bucket": item["risk_bucket"], 
            "allocation_pct": item["allocation_pct"],
            "fund_risk_score": item["fund_risk_score"],
            "match_score": item["match_score"]
        })

portfolios_df = pd.DataFrame(all_portfolios)

# Aggregate by user_id and risk_bucket
print("\n🔄 Aggregating allocations by risk buckets...")
portfolios_agg = portfolios_df.groupby(['user_id', 'risk_bucket'], as_index=False).agg({
    'allocation_pct': 'sum',
    'fund_risk_score': 'mean'
})

portfolios_agg.to_csv(OUT_PORTFOLIOS, index=False, encoding="utf-8-sig")

print(f"\n✅ Created portfolio allocations → {OUT_PORTFOLIOS}")
print(f"📊 Statistics:")
print(f"   Total portfolio entries: {len(portfolios_agg):,}")
print(f"   Unique users: {portfolios_agg['user_id'].nunique():,}")
print(f"   Unique risk buckets used: {portfolios_agg['risk_bucket'].nunique()}")
print(f"   Avg buckets per user: {len(portfolios_agg) / portfolios_agg['user_id'].nunique():.2f}")

print(f"\n🏆 Top 10 risk buckets:")
print(portfolios_agg["risk_bucket"].value_counts().head(10))

print("\n✅ DONE! Real-time hybrid files created:")
print(f"   - {OUT_FUNDS} ({len(kgi_latest)} funds)")
print(f"   - {OUT_USERS} ({len(users):,} users)")
print(f"   - {OUT_PORTFOLIOS} ({len(portfolios_agg):,} risk bucket allocations)")