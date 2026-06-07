"""
Module: src/optimize.py
Description: Evaluates model vectors via PR-AUC and runs a continuous 
             optimization loop using a corporate Risk-Cost Benefit model.
"""

from sklearn.metrics import precision_recall_curve, auc
import matplotlib.pyplot as plt
import numpy as np

class FinancialCostOptimizer:
    def __init__(self, fixed_friction=15.0, interchange_rate=0.02):
        self.fp_fixed_cost = fixed_friction
        self.interchange_pct = interchange_rate
        
    def evaluate_performance(self, y_val, y_prob_lr, y_prob_xgb):
        p_lr, r_lr, _ = precision_recall_curve(y_val, y_prob_lr)
        p_xgb, r_xgb, _ = precision_recall_curve(y_val, y_prob_xgb)
        
        auc_lr = auc(r_lr, p_lr)
        auc_xgb = auc(r_xgb, p_xgb)
        
        print("\n" + "="*50)
        print(f"| STRATEGY PERFORMANCE EVALUATION (PR-AUC) ")
        print("="*50)
        print(f"| Strategy A (SMOTE + LR):   PR-AUC = {auc_lr:.4f}")
        print(f"| Strategy B (Cost Weighted XGB): PR-AUC = {auc_xgb:.4f}")
        print("="*50 + "\n")
        
        # Plot Engine
        plt.figure(figsize=(8, 5))
        plt.plot(r_lr, p_lr, label=f'Strategy A: SMOTE + LR (AUC = {auc_lr:.2f})')
        plt.plot(r_xgb, p_xgb, label=f'Strategy B: Weighted XGB (AUC = {auc_xgb:.2f})', linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve (Extreme 0.1% Imbalance Evaluation)')
        plt.legend()
        plt.grid(True)
        plt.savefig('pr_auc_comparison.png')
        print("[+] PR-AUC performance metrics generated and saved to disk.")
        
    def run_financial_threshold_sweep(self, y_val, y_prob, txn_amounts):
        print("[+] Commencing business cost optimization sweep across output distributions...")
        
        thresholds = np.linspace(0.01, 0.99, 99)
        min_loss = float('inf')
        optimal_threshold = 0.50
        baseline_loss = 0.0
        
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            
            # Identify vectors
            fn_mask = (y_val == 1) & (y_pred == 0) # Missed Fraud
            fp_mask = (y_val == 0) & (y_pred == 1) # Insult / False Alarm
            
            # Financial penalty compilation logic
            total_fn_cost = txn_amounts[fn_mask].sum()
            total_fp_cost = (self.fp_fixed_cost + (txn_amounts[fp_mask] * self.interchange_pct)).sum()
            
            net_financial_loss = total_fn_cost + total_fp_cost
            
            # Store standard default state benchmark
            if np.isclose(t, 0.50):
                baseline_loss = net_financial_loss
                
            if net_financial_loss < min_loss:
                min_loss = net_financial_loss
                optimal_threshold = t
                
        savings_pct = ((baseline_loss - min_loss) / baseline_loss) * 100
        
        print("\n" + "="*50)
        print(f"| AMEX FINANCIAL BUSINESS OPTIMIZATION MATRIX ")
        print("="*50)
        print(f"| Baseline Loss (Default 0.50 Threshold):  ${baseline_loss:,.2f}")
        print(f"| Optimized Loss (Tuned {optimal_threshold:.2f} Cutoff): ${min_loss:,.2f}")
        print(f"| Net Portfolio Capital Saved:             ${(baseline_loss - min_loss):,.2f}")
        print(f"| Total Risk Mitigation Improvement:       {savings_pct:.2f}% Savings")
        print("="*50 + "\n")
        
        return optimal_threshold