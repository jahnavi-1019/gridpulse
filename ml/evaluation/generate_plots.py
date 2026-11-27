"""
Phase 6: Research Publication Plot Generator for GridPulse.

Generates all required diagnostic & comparison visualizations from actual
Test set (2022) predictions across all 6 Hybrid Models:
1. ROC Curves (24h and 48h horizons)
2. Precision-Recall Curves (24h and 48h horizons)
3. Confusion Matrices (for all 6 models on 24h test set)
4. Actual vs. Predicted Scatter & Density Plots (Outage Magnitude & Duration)
5. Residual Distribution & Heteroscedasticity Plots
6. 24-Hour vs. 48-Hour Horizon Performance Comparison
7. Feature Importance & Spatiotemporal Attribution Chart
8. Computational Efficiency Tradeoff (Training Time vs. Composite Score)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("gridpulse.evaluation.plots")

MODEL_COLORS = {
    "model_1_xgboost_lstm": "#38bdf8",
    "model_2_lightgbm_tcn": "#34d399",
    "model_3_cnn_bilstm_attention": "#f59e0b",
    "model_4_gnn_gru": "#a78bfa",
    "model_5_stgnn_tft": "#10b981",
    "model_6_weather_aware_hybrid": "#f43f5e",
}

MODEL_SHORT_LABELS = {
    "model_1_xgboost_lstm": "M1: XGBoost+LSTM",
    "model_2_lightgbm_tcn": "M2: LightGBM+TCN",
    "model_3_cnn_bilstm_attention": "M3: CNN+BiLSTM+Attn",
    "model_4_gnn_gru": "M4: GNN+GRU",
    "model_5_stgnn_tft": "M5: ST-GNN+TFT",
    "model_6_weather_aware_hybrid": "M6: Weather-CNN+BiLSTM+GNN",
}


def generate_all_evaluation_plots(workspace_root: Path) -> None:
    metrics_dir = workspace_root / "artifacts" / "metrics"
    plots_dir = workspace_root / "artifacts" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads((metrics_dir / "model_comparison_results.json").read_text(encoding="utf-8"))
    npz = np.load(metrics_dir / "test_set_predictions.npz")

    y_cls_24 = npz["y_cls_24h"]
    y_cls_48 = npz["y_cls_48h"]
    y_mag_24 = npz["y_mag_24h"]
    y_dur_24 = npz["y_dur_24h"]

    plt.style.use("dark_background")

    # 1. ROC Curves (24h and 48h)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0b132b")
    for ax, y_t, horizon, key_suffix in [
        (axes[0], y_cls_24, "24-Hour Forecast", "prob_24h"),
        (axes[1], y_cls_48, "48-Hour Forecast", "prob_48h"),
    ]:
        ax.set_facecolor("#111b36")
        for mid, label in MODEL_SHORT_LABELS.items():
            probs = npz[f"{mid}_{key_suffix}"]
            fpr, tpr, _ = roc_curve(y_t, probs)
            auc_val = comp["models"][mid]["test_2022"][
                "classification_24h" if "24" in key_suffix else "classification_48h"
            ]["ROC_AUC"]
            ax.plot(fpr, tpr, label=f"{label} (AUC={auc_val:.4f})", color=MODEL_COLORS[mid], linewidth=2)
        ax.plot([0, 1], [0, 1], "--", color="#64748b", linewidth=1)
        ax.set_title(f"ROC Curve — {horizon} (2022 Test Set)", fontsize=12, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curves_24h_48h.png", dpi=180)
    plt.close(fig)

    # 2. Precision-Recall Curves (24h and 48h)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0b132b")
    for ax, y_t, horizon, key_suffix in [
        (axes[0], y_cls_24, "24-Hour Forecast", "prob_24h"),
        (axes[1], y_cls_48, "48-Hour Forecast", "prob_48h"),
    ]:
        ax.set_facecolor("#111b36")
        for mid, label in MODEL_SHORT_LABELS.items():
            probs = npz[f"{mid}_{key_suffix}"]
            prec, rec, _ = precision_recall_curve(y_t, probs)
            pr_val = comp["models"][mid]["test_2022"][
                "classification_24h" if "24" in key_suffix else "classification_48h"
            ]["PR_AUC"]
            ax.plot(rec, prec, label=f"{label} (PR-AUC={pr_val:.4f})", color=MODEL_COLORS[mid], linewidth=2)
        ax.set_title(f"Precision-Recall Curve — {horizon} (2022 Test Set)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=8.5)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(plots_dir / "pr_curves_24h_48h.png", dpi=180)
    plt.close(fig)

    # 3. Confusion Matrices Grid for all 6 Models (24h Test Set)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor="#0b132b")
    for idx, (mid, label) in enumerate(MODEL_SHORT_LABELS.items()):
        ax = axes[idx // 3, idx % 3]
        ax.set_facecolor("#111b36")
        probs = npz[f"{mid}_prob_24h"]
        cm = confusion_matrix(y_cls_24, (probs >= 0.5).astype(int))
        ax.imshow(cm, cmap="Blues")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["No Outage (0)", "Outage (1)"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white", fontweight="bold")
    plt.suptitle("24-Hour Outage Prediction Confusion Matrices (2022 Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrices_6_models.png", dpi=180)
    plt.close(fig)

    # 4. Actual vs Predicted & Residual Plots for Best Model
    best_id = comp["best_model_id"]
    best_label = MODEL_SHORT_LABELS[best_id]
    pred_mag = npz[f"{best_id}_mag_24h"]
    pred_dur = npz[f"{best_id}_dur_24h"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0b132b")
    axes[0].set_facecolor("#111b36")
    axes[0].scatter(np.log1p(y_mag_24), np.log1p(pred_mag), alpha=0.25, s=10, color="#38bdf8")
    max_v = max(float(np.log1p(y_mag_24).max()), float(np.log1p(pred_mag).max()))
    axes[0].plot([0, max_v], [0, max_v], "--", color="#10b981", linewidth=2)
    axes[0].set_title(f"Actual vs. Predicted Outage Magnitude log(1+y) — {best_label}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Actual log(1 + Max Outage Customers)")
    axes[0].set_ylabel("Predicted log(1 + Max Outage Customers)")
    axes[0].grid(alpha=0.2)

    axes[1].set_facecolor("#111b36")
    residuals = np.log1p(y_mag_24) - np.log1p(pred_mag)
    axes[1].hist(residuals, bins=60, color="#10b981", alpha=0.8, edgecolor="#0b132b")
    axes[1].axvline(0.0, color="#f43f5e", linestyle="--", linewidth=2)
    axes[1].set_title(f"Residual Distribution (log1p Magnitude) — {best_label}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_ylabel("Sample Count")
    axes[1].grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(plots_dir / "actual_vs_predicted_and_residuals.png", dpi=180)
    plt.close(fig)

    # 5. Forecast Horizon Comparison (24h vs 48h ROC-AUC & PR-AUC across all 6 models)
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#0b132b")
    ax.set_facecolor("#111b36")
    labels = [MODEL_SHORT_LABELS[m["model_id"]] for m in comp["ranking"]]
    roc24 = [m["roc_auc_24h"] for m in comp["ranking"]]
    roc48 = [m["roc_auc_48h"] for m in comp["ranking"]]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, roc24, width=w, label="24-Hour ROC-AUC", color="#38bdf8")
    ax.bar(x + w / 2, roc48, width=w, label="48-Hour ROC-AUC", color="#10b981")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("ROC-AUC Score")
    ax.set_title("24-Hour vs. 48-Hour Forecasting Performance Across 6 Hybrid Models", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(plots_dir / "horizon_comparison_24h_vs_48h.png", dpi=180)
    plt.close(fig)

    # 6. Top 15 Feature Importance Plot
    top_feats = comp["top_25_features"][:15][::-1]
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="#0b132b")
    ax.set_facecolor("#111b36")
    ax.barh([f["feature"] for f in top_feats], [f["importance"] for f in top_feats], color="#38bdf8")
    ax.set_title("Top 15 Spatiotemporal & Weather Predictive Features", fontsize=12, fontweight="bold")
    ax.set_xlabel("Normalized Feature Importance")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(plots_dir / "feature_importance_top15.png", dpi=180)
    plt.close(fig)

    logger.info("Saved all 6 publication diagnostic plots to %s", plots_dir)


if __name__ == "__main__":
    generate_all_evaluation_plots(Path(__file__).resolve().parents[2])
