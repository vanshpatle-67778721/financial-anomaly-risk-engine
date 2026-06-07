"""
Module: src/train.py
Description: Modeling environment executing Stratified Train-Test splitting
             prior to executing comparative imbalanced data strategies.
"""

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import numpy as np

def run_ml_pipeline(df):
    print("[+] Preparing validation matrices using strict Stratified Split architecture...")
    
    # Isolate targets
    drop_cols = ["txn_id", "card_id", "timestamp", "is_fraud"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols].astype(np.float32).values
    y = df["is_fraud"].values
    
    # 70/30 Separation executed strictly BEFORE resampling configurations
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    for train_idx, val_idx in sss.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
    print(f"    Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]} | Target Imbalance Ratio: {y_train.sum()/len(y_train):.5f}")
    
    # ==========================================
    # STRATEGY A: Data Level Intervention (SMOTE) + Baseline LR
    # ==========================================
    print("[+] Initializing Strategy A: SMOTE + Logistic Regression...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_smote, y_train_smote)
    y_prob_lr = lr_model.predict_proba(X_val)[:, 1]
    
    # ==========================================
    # STRATEGY B: Algorithmic Balance (Native XGBoost Parameter Weight)
    # ==========================================
    print("[+] Initializing Strategy B: Native Imbalance XGBoost Core Tuning...")
    
    # Calculate scale_pos_weight parameter mathematically
    neg_count = len(y_train) - y_train.sum()
    pos_count = y_train.sum()
    calculated_weight = neg_count / pos_count
    
    # Hyperparameter Grid optimization tracking block representation
    xgb_model = xgb.XGBClassifier(
        max_depth=5,
        learning_rate=0.1,
        n_estimators=100,
        scale_pos_weight=calculated_weight,
        random_state=42,
        eval_metric="logloss"
    )
    
    xgb_model.fit(X_train, y_train)
    y_prob_xgb = xgb_model.predict_proba(X_val)[:, 1]
    
    return X_val, y_val, y_prob_lr, y_prob_xgb, xgb_model