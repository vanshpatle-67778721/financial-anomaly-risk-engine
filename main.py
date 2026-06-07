"""
Orchestration Wrapper: main.py
Description: Primary execution module driving the complete Risk Engine pipeline lifecycle.
"""

from src.data_gen import generate_relational_data, build_sqlite_db
from src.features import extract_features
from src.train import run_ml_pipeline
from src.optimize import FinancialCostOptimizer

def main():
    print("="*60)
    print("STARTING: FINANCIAL ANOMALY & RISK ENGINE PIPELINE")
    print("="*60)
    
    # Step 1: Synthesis
    df_u, df_c, df_t = generate_relational_data()
    conn = build_sqlite_db(df_u, df_c, df_t)
    
    # Step 2: Extract Metrics
    processed_df = extract_features(conn)
    conn.close()
    
    # Target actual indexed validation amount rows explicitly for the final cost optimization script
    # We slice out the validation subset rows in alignment with the fixed Stratified Split seed
    from sklearn.model_selection import StratifiedShuffleSplit
    drop_cols = ["txn_id", "card_id", "timestamp", "is_fraud"]
    feature_cols = [c for c in processed_df.columns if c not in drop_cols]
    
    X = processed_df[feature_cols].values
    y = processed_df["is_fraud"].values
    
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    for _, val_idx in sss.split(X, y):
        val_amounts = processed_df.iloc[val_idx]["amount"].values
        
    # Step 3: Run Model Benchmarks
    X_val, y_val, y_prob_lr, y_prob_xgb, best_xgb = run_ml_pipeline(processed_df)
    
    # Step 4: Run Optimization Analytics
    optimizer = FinancialCostOptimizer(fixed_friction=15.0, interchange_rate=0.02)
    optimizer.evaluate_performance(y_val, y_prob_lr, y_prob_xgb)
    
    # Sweep XGBoost predictions as it yields superior structural performance curves
    _ = optimizer.run_financial_threshold_sweep(y_val, y_prob_xgb, val_amounts)
    
    print("[+] Pipeline executed successfully to completion.")

if __name__ == "__main__":
    main()