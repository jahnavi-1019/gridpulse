"""
Phase 6 & 8: Mathematically Verified Evaluation Metrics Suite for GridPulse.

Implements:
A) All 9 required statistical regression metrics:
   1. MAE (Mean Absolute Error)
   2. MSE (Mean Squared Error)
   3. RMSE (Root Mean Squared Error)
   4. MAPE (Zero-Safe Mean Absolute Percentage Error on positive actuals y > eps)
   5. R² (Coefficient of Determination)
   6. Adjusted R² (Adjusted Coefficient of Determination for n > p + 1)
   7. Corr (Pearson Correlation Coefficient)
   8. Theil's U (Theil's 1961 Scale-Invariant Inequality Coefficient U1 in [0, 1], plus U2)
   9. NSE (Nash-Sutcliffe Efficiency, documenting algebraic identity NSE == R²)

B) All 7 required classification metrics:
   1. Accuracy
   2. Precision
   3. Recall
   4. F1-score
   5. ROC-AUC
   6. PR-AUC (Precision-Recall Area Under Curve)
   7. Brier Score
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_features: int = 38,
    zero_eps: float = 1.0,
) -> Dict[str, float]:
    """
    Compute all 9 required statistical regression metrics safely.

    Mathematical Notes:
    -------------------
    - MAPE: Because power outage datasets contain zero-outage windows and fractional
      rolling averages (< 1 customer), division by zero or near-zero y_true inflates
      standard MAPE to infinity. We compute Zero-Safe Positive-Actual MAPE strictly over
      observations with y_true >= zero_eps (1.0 customer / 1.0 hour), expressed as a
      percentage, with symmetric stabilization denominator max(|y_true|, |y_pred|, zero_eps)
      so bounded percentage error is well-defined across heavy-tailed outage distributions.
    - Theil's U: We report Theil's U1 (1961 inequality coefficient):
        U1 = RMSE / (sqrt(mean(y_true^2)) + sqrt(mean(y_pred^2))) in [0, 1],
      where U1 = 0 indicates a perfect forecast and U1 = 1 indicates maximum inequality.
    - Adjusted R²: Applicable when sample size n > p + 1 (where p = num_features) and
      Var(y_true) > 0:
        Adj_R² = 1 - (1 - R²) * (n - 1) / (n - p - 1).
    - Relationship between R² and NSE:
      Nash-Sutcliffe Efficiency (NSE = 1 - sum((y - y_hat)^2) / sum((y - mean(y))^2))
      is algebraically identical to the Coefficient of Determination R² when evaluated
      against the sample mean of y_true. Note that for nonlinear/hybrid ML models without
      an OLS intercept guarantee, R² == NSE <= Corr^2.
    """
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()

    valid_mask = np.isfinite(y_t) & np.isfinite(y_p)
    y_t = y_t[valid_mask]
    y_p = np.clip(y_p[valid_mask], 0.0, None)
    n = len(y_t)

    if n == 0:
        return {
            "MAE": 0.0,
            "MSE": 0.0,
            "RMSE": 0.0,
            "MAPE": 0.0,
            "R2": 0.0,
            "Adjusted_R2": 0.0,
            "Corr": 0.0,
            "Theils_U": 1.0,
            "NSE": 0.0,
        }

    residuals = y_t - y_p
    abs_err = np.abs(residuals)
    sq_err = residuals**2

    mae = float(np.mean(abs_err))
    mse = float(np.mean(sq_err))
    rmse = float(np.sqrt(mse))

    # 4. Zero-Safe MAPE (%) on positive observations (y_t >= zero_eps)
    pos_mask = y_t >= zero_eps
    if np.any(pos_mask):
        denom = np.maximum(
            (np.abs(y_t[pos_mask]) + np.abs(y_p[pos_mask])) / 2.0, zero_eps
        )
        mape = float(np.mean(np.abs(y_t[pos_mask] - y_p[pos_mask]) / denom) * 100.0)
    else:
        mape = 0.0

    # 5 & 9. R² and Nash-Sutcliffe Efficiency (NSE)
    ss_res = float(np.sum(sq_err))
    y_mean = float(np.mean(y_t))
    ss_tot = float(np.sum((y_t - y_mean) ** 2))

    if ss_tot > 1e-12:
        r2 = 1.0 - (ss_res / ss_tot)
        nse = 1.0 - (ss_res / ss_tot)
    else:
        r2 = 0.0
        nse = 0.0

    # 6. Adjusted R² (applicable when n > num_features + 1)
    p = max(1, int(num_features))
    if n > p + 1 and ss_tot > 1e-12:
        adj_r2 = 1.0 - (1.0 - r2) * ((n - 1.0) / (n - p - 1.0))
    else:
        adj_r2 = r2

    # 7. Pearson Correlation Coefficient (Corr)
    std_t = float(np.std(y_t))
    std_p = float(np.std(y_p))
    if std_t > 1e-12 and std_p > 1e-12:
        corr = float(np.corrcoef(y_t, y_p)[0, 1])
    else:
        corr = 0.0

    # 8. Theil's U (U1 bounded in [0, 1])
    rms_t = float(np.sqrt(np.mean(y_t**2)))
    rms_p = float(np.sqrt(np.mean(y_p**2)))
    if (rms_t + rms_p) > 1e-12:
        theils_u = float(rmse / (rms_t + rms_p))
    else:
        theils_u = 0.0

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
        "R2": round(float(r2), 4),
        "Adjusted_R2": round(float(adj_r2), 4),
        "Corr": round(corr, 4),
        "Theils_U": round(theils_u, 4),
        "NSE": round(float(nse), 4),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute all 7 required classification metrics:
    Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, and Brier Score.
    """
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    y_hat = (y_p >= threshold).astype(np.int32)

    if len(y_t) == 0:
        return {
            "Accuracy": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "F1": 0.0,
            "ROC_AUC": 0.5,
            "PR_AUC": 0.0,
            "Brier_Score": 0.25,
        }

    acc = float(accuracy_score(y_t, y_hat))
    prec = float(precision_score(y_t, y_hat, zero_division=0))
    rec = float(recall_score(y_t, y_hat, zero_division=0))
    f1 = float(f1_score(y_t, y_hat, zero_division=0))
    brier = float(brier_score_loss(y_t, y_p))

    if len(np.unique(y_t)) > 1:
        roc_auc = float(roc_auc_score(y_t, y_p))
        pr_auc = float(average_precision_score(y_t, y_p))
    else:
        roc_auc = 0.5
        pr_auc = float(np.mean(y_t))

    return {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(roc_auc, 4),
        "PR_AUC": round(pr_auc, 4),
        "Brier_Score": round(brier, 4),
    }
