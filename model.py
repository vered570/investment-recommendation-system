import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor
import joblib
import json

RNG_SEED = 42
USERS_CSV = "users_30k.csv"
PORTFOLIOS_CSV = "portfolios_training_realtime.csv"
TEST_SIZE = 0.20

FEATURE_COLS = [
    "age", "income_monthly_nis", "horizon_years", "risk_tolerance_1_5",
    "prefers_indexed", "wants_esg", "foreign_exposure_pref_0_1",
    "amount_initial_nis", "amount_monthly_nis",
]

def main():
    print("=" * 60)
    print("🚀 REAL-TIME HYBRID MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    print("\n📥 Loading data...")
    users = pd.read_csv(USERS_CSV)
    portfolios = pd.read_csv(PORTFOLIOS_CSV)
    
    print(f"   Users: {len(users):,}")
    print(f"   Portfolio entries: {len(portfolios):,}")
    
    # Create pivot on RISK BUCKETS
    print("\n🔄 Creating training matrix (risk buckets)...")
    pivot = portfolios.pivot_table(
        index='user_id',
        columns='risk_bucket',
        values='allocation_pct',
        fill_value=0.0
    )
    
    risk_buckets = list(pivot.columns)
    n_buckets = len(risk_buckets)
    
    print(f"   Training matrix shape: {pivot.shape}")
    print(f"   (users x risk_buckets): {pivot.shape[0]:,} x {pivot.shape[1]}")
    print(f"\n   Risk buckets: {risk_buckets}")
    
    # Merge with user features
    df = users.merge(pivot, left_on='user_id', right_index=True, how='inner')
    print(f"   Merged data shape: {df.shape}")
    
    # Prepare X and Y
    X = df[FEATURE_COLS].astype(float)
    Y = df[risk_buckets].astype(float)
    
    print(f"\n📊 Final training data:")
    print(f"   X (features): {X.shape}")
    print(f"   Y (targets): {Y.shape}")
    print(f"   Target risk buckets: {len(risk_buckets)}")
    
    # Split
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=TEST_SIZE, random_state=RNG_SEED
    )
    
    print(f"\n🔀 Train/Test split:")
    print(f"   Train: {Xtr.shape[0]:,} users")
    print(f"   Test:  {Xte.shape[0]:,} users")
    
    # Train model
    print("\n🤖 Training CatBoost Multi-Output Regressor...")
    print("   (This may take 5-10 minutes...)\n")
    
    clf = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.08,
        loss_function='MultiRMSE',
        random_seed=RNG_SEED,
        verbose=100,
        allow_writing_files=False
    )
    
    clf.fit(Xtr, Ytr)
    
    print("\n📈 Evaluating model...")
    Yhat_train = clf.predict(Xtr)
    Yhat_test = clf.predict(Xte)
    
    Yhat_train_df = pd.DataFrame(Yhat_train, columns=risk_buckets, index=Ytr.index)
    Yhat_test_df = pd.DataFrame(Yhat_test, columns=risk_buckets, index=Yte.index)
    
    mae_train = mean_absolute_error(Ytr, Yhat_train_df)
    mae_test = mean_absolute_error(Yte, Yhat_test_df)
    rmse_train = np.sqrt(mean_squared_error(Ytr, Yhat_train_df))
    rmse_test = np.sqrt(mean_squared_error(Yte, Yhat_test_df))
    
    print("\n" + "=" * 60)
    print("📊 MODEL PERFORMANCE")
    print("=" * 60)
    print(f"   MAE  (train): {mae_train:.2f}%")
    print(f"   MAE  (test):  {mae_test:.2f}%")
    print(f"   RMSE (train): {rmse_train:.2f}%")
    print(f"   RMSE (test):  {rmse_test:.2f}%")
    
    # Overall accuracy (top bucket)
    y_true_top = Yte.values.argmax(axis=1)
    y_pred_top = Yhat_test_df.values.argmax(axis=1)
    overall_accuracy = (y_true_top == y_pred_top).mean() * 100.0

    print(f"   Overall Accuracy (top bucket): {overall_accuracy:.2f}%")
    
    # Cross-validation
    print("\n🔄 Running 5-fold cross-validation...")
    cv_scores = cross_val_score(
        clf, X, Y,
        cv=5,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )
    cv_mae = -cv_scores.mean()
    cv_std = cv_scores.std()
    
    print(f"   CV MAE: {cv_mae:.2f}% (±{cv_std:.2f}%)")
    print(f"   Consistency: {(1 - cv_std/cv_mae)*100:.1f}%")
    
    # Feature importance
    print("\n🎯 Top 10 Feature Importances:")
    importances = clf.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': FEATURE_COLS,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    for idx, row in feature_importance.head(10).iterrows():
        print(f"   {row['feature']:30s} {row['importance']:6.2f}%")
    
    # Save model
    print("\n💾 Saving model and metadata...")
    joblib.dump(clf, "model_realtime.joblib")
    
    bucket_encoder = {i: bucket for i, bucket in enumerate(risk_buckets)}
    joblib.dump(bucket_encoder, "bucket_encoder.joblib")
    
    metadata = {
        "n_buckets": n_buckets,
        "risk_buckets": risk_buckets,
        "feature_cols": FEATURE_COLS,
        "mae_test": float(mae_test),
        "rmse_test": float(rmse_test),
        "cv_mae": float(cv_mae),
        "cv_std": float(cv_std),
        "n_train_users": int(len(Xtr)),
        "n_test_users": int(len(Xte)),
        "overall_accuracy": float(overall_accuracy)
    }
    
    with open("model_realtime_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print("\n✅ Saved:")
    print("   - model_realtime.joblib")
    print("   - bucket_encoder.joblib")
    print("   - model_realtime_metadata.json")
    
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print(f" Model trained on {n_buckets} risk buckets")
    print(f" MAE: {mae_test:.2f}% (avg error per bucket)")
    print(f" RMSE: {rmse_test:.2f}%")
    print(f" Cross-validation: {cv_mae:.2f}% (±{cv_std:.2f}%)")
    print(f" Overall Accuracy: {overall_accuracy:.2f}%")
    print(" Ready for REAL-TIME predictions!")
    print("=" * 60)

if __name__ == "__main__":
    main()
