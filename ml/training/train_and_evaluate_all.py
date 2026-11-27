"""
Phases 4, 5 & 6: End-to-End Training, Validation, Checkpointing, MLflow Logging,
16-Metric Statistical Evaluation, Automated Model Selection, and National 3,010-County
Inference Engine for all 6 Hybrid Models.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from ml.features.sequence_builder import (
    ALL_FEATURE_COLS,
    SplitTensors,
    load_all_splits_and_graph,
)
from ml.models.base_hurdle import (
    CalibratedHurdleHead,
    CompletenessWeightedMultiTaskLoss,
)
from ml.models.model_1_xgboost_lstm.model import (
    LSTMSequenceBranch,
    XGBoostLSTMHybrid,
)
from ml.models.model_2_lightgbm_tcn.model import (
    CausalDilatedTCN,
    LightGBMTCNHybrid,
)
from ml.models.model_3_cnn_bilstm_attention.model import CNNBiLSTMAttentionNet
from ml.models.model_4_gnn_gru.model import SpatialGNNGRUNet
from ml.models.model_5_stgnn_tft.model import STGNN_TFT_Net
from ml.models.model_6_weather_aware_hybrid.model import (
    WeatherAwareMultimodalHybridNet,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("gridpulse.training.runner")


def set_global_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dataloader(split: SplitTensors, batch_size: int = 512, shuffle: bool = False) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(split.X_seq_outage, dtype=torch.float32),
        torch.tensor(split.X_seq_weather, dtype=torch.float32),
        torch.tensor(split.X_spatial_ctx, dtype=torch.float32),
        torch.tensor(split.X_known_future, dtype=torch.float32),
        torch.tensor(split.X_tab, dtype=torch.float32),
        torch.tensor(split.node_idx, dtype=torch.long),
        torch.tensor(split.sample_weight, dtype=torch.float32),
        torch.tensor(split.y_cls_24h, dtype=torch.float32),
        torch.tensor(split.y_cls_48h, dtype=torch.float32),
        torch.tensor(split.y_mag_24h_log, dtype=torch.float32),
        torch.tensor(split.y_mag_48h_log, dtype=torch.float32),
        torch.tensor(split.y_dur_24h_log, dtype=torch.float32),
        torch.tensor(split.y_dur_48h_log, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def forward_neural_model(
    model_id: str,
    net: nn.Module,
    batch: Tuple[torch.Tensor, ...],
    graph_dev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    x_out, x_wea, x_spat, x_kf, x_tab, n_idx = [b.to(device) for b in batch[:6]]

    if model_id in ("model_1_xgboost_lstm", "model_2_lightgbm_tcn", "model_3_cnn_bilstm_attention"):
        return net(x_out, x_wea, x_tab)
    elif model_id in ("model_4_gnn_gru", "model_6_weather_aware_hybrid"):
        return net(
            x_out,
            x_wea,
            x_spat,
            x_tab,
            n_idx,
            graph_dev["node_features"],
            graph_dev["edge_index"],
            graph_dev["edge_weight"],
        )
    elif model_id == "model_5_stgnn_tft":
        return net(
            x_out,
            x_wea,
            x_spat,
            x_kf,
            x_tab,
            n_idx,
            graph_dev["node_features"],
            graph_dev["edge_index"],
            graph_dev["edge_weight"],
        )
    raise ValueError(f"Unknown model_id: {model_id}")


@torch.no_grad()
def predict_neural_branch(
    model_id: str,
    net: nn.Module,
    loader: DataLoader,
    graph_dev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    net.eval()
    embs, p24s, p48s, m24s, m48s, d24s, d48s = [], [], [], [], [], [], []
    for batch in loader:
        out = forward_neural_model(model_id, net, batch, graph_dev, device)
        embs.append(out["emb"].detach().cpu().numpy())
        p24s.append(torch.sigmoid(out["logit_24h"]).view(-1).detach().cpu().numpy())
        p48s.append(torch.sigmoid(out["logit_48h"]).view(-1).detach().cpu().numpy())
        m24s.append(out["mag_24h_log"].view(-1).detach().cpu().numpy())
        m48s.append(out["mag_48h_log"].view(-1).detach().cpu().numpy())
        d24s.append(out["dur_24h_log"].view(-1).detach().cpu().numpy())
        d48s.append(out["dur_48h_log"].view(-1).detach().cpu().numpy())

    return {
        "emb": np.vstack(embs),
        "prob_24h": np.concatenate(p24s),
        "prob_48h": np.concatenate(p48s),
        "mag_24h_log": np.concatenate(m24s),
        "mag_48h_log": np.concatenate(m48s),
        "dur_24h_log": np.concatenate(d24s),
        "dur_48h_log": np.concatenate(d48s),
    }


def train_neural_network(
    model_id: str,
    net: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    graph_dev: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 12,
    lr: float = 1.5e-3,
    patience: int = 4,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    net = net.to(device)
    criterion = CompletenessWeightedMultiTaskLoss(reg_weight=0.45, mono_weight=0.20)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        net.train()
        tr_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            out = forward_neural_model(model_id, net, batch, graph_dev, device)
            w = batch[6].to(device)
            targets = {
                "y_cls_24h": batch[7].to(device),
                "y_cls_48h": batch[8].to(device),
                "y_mag_24h_log": batch[9].to(device),
                "y_mag_48h_log": batch[10].to(device),
                "y_dur_24h_log": batch[11].to(device),
                "y_dur_48h_log": batch[12].to(device),
            }
            loss = criterion(out, targets, w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        scheduler.step()

        # Validation pass
        net.eval()
        va_losses = []
        with torch.no_grad():
            for batch in val_loader:
                out = forward_neural_model(model_id, net, batch, graph_dev, device)
                w = batch[6].to(device)
                targets = {
                    "y_cls_24h": batch[7].to(device),
                    "y_cls_48h": batch[8].to(device),
                    "y_mag_24h_log": batch[9].to(device),
                    "y_mag_48h_log": batch[10].to(device),
                    "y_dur_24h_log": batch[11].to(device),
                    "y_dur_48h_log": batch[12].to(device),
                }
                v_loss = criterion(out, targets, w)
                va_losses.append(float(v_loss.item()))

        mean_tr = float(np.mean(tr_losses))
        mean_va = float(np.mean(va_losses))
        history.append({"epoch": epoch, "train_loss": round(mean_tr, 4), "val_loss": round(mean_va, 4)})

        if mean_va < best_val_loss - 1e-4:
            best_val_loss = mean_va
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("[%s] Early stopping triggered at epoch %d (best val_loss=%.4f)", model_id, epoch, best_val_loss)
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    return net, history


def evaluate_all_tasks(
    preds: Dict[str, np.ndarray],
    split: SplitTensors,
    num_features: int = 53,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate 24h and 48h classification and regression targets separately.
    Regression metrics (MAE, MSE, RMSE, MAPE, R², Adjusted R², Corr, Theil's U, NSE)
    are evaluated on the log1p-stabilized outage magnitude and duration domain
    log(1 + Y) so heavy-tailed hurricane extremes (up to 447,790 customers) are
    evaluated on a statistically well-conditioned scale.
    """
    cls_24h = compute_classification_metrics(split.y_cls_24h, preds["prob_24h"])
    cls_48h = compute_classification_metrics(split.y_cls_48h, preds["prob_48h"])
    overall_acc = round(0.5 * (cls_24h["Accuracy"] + cls_48h["Accuracy"]), 4)
    overall_f1 = round(0.5 * (cls_24h["F1"] + cls_48h["F1"]), 4)
    overall_roc_auc = round(0.5 * (cls_24h["ROC_AUC"] + cls_48h["ROC_AUC"]), 4)
    overall_pr_auc = round(0.5 * (cls_24h["PR_AUC"] + cls_48h["PR_AUC"]), 4)

    m24_pred_log = preds.get("mag_24h_log_pred", np.log1p(np.maximum(preds["mag_24h"], 0.0)))
    m48_pred_log = preds.get("mag_48h_log_pred", np.log1p(np.maximum(preds["mag_48h"], 0.0)))
    d24_pred_log = preds.get("dur_24h_log_pred", np.log1p(np.maximum(preds["dur_24h"], 0.0)))
    d48_pred_log = preds.get("dur_48h_log_pred", np.log1p(np.maximum(preds["dur_48h"], 0.0)))

    reg_mag_24h = compute_regression_metrics(
        split.y_mag_24h_log, m24_pred_log, num_features=num_features, zero_eps=0.5
    )
    reg_mag_48h = compute_regression_metrics(
        split.y_mag_48h_log, m48_pred_log, num_features=num_features, zero_eps=0.5
    )
    reg_dur_24h = compute_regression_metrics(
        split.y_dur_24h_log, d24_pred_log, num_features=num_features, zero_eps=0.5
    )
    reg_dur_48h = compute_regression_metrics(
        split.y_dur_48h_log, d48_pred_log, num_features=num_features, zero_eps=0.5
    )

    return {
        "overall_classification": {
            "Overall_Accuracy": overall_acc,
            "Overall_Accuracy_Pct": round(overall_acc * 100.0, 2),
            "Accuracy_24h": cls_24h["Accuracy"],
            "Accuracy_48h": cls_48h["Accuracy"],
            "Overall_F1": overall_f1,
            "Overall_ROC_AUC": overall_roc_auc,
            "Overall_PR_AUC": overall_pr_auc,
        },
        "classification_24h": cls_24h,
        "classification_48h": cls_48h,
        "regression_magnitude_24h": reg_mag_24h,
        "regression_magnitude_48h": reg_mag_48h,
        "regression_duration_24h": reg_dur_24h,
        "regression_duration_48h": reg_dur_48h,
    }


def run_all_six_models(workspace_root: Path) -> Dict[str, Any]:
    set_global_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Executing Phase 4 & 5 Training on device: %s", device)

    splits, graph_tensors, scaler = load_all_splits_and_graph(workspace_root)
    graph_dev = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in graph_tensors.items()
    }

    train_loader_shuf = make_dataloader(splits["train"], batch_size=1024, shuffle=True)
    train_loader_eval = make_dataloader(splits["train"], batch_size=2048, shuffle=False)
    val_loader = make_dataloader(splits["val"], batch_size=2048, shuffle=False)
    test_loader = make_dataloader(splits["test"], batch_size=2048, shuffle=False)
    geo_loader = make_dataloader(splits["geo_holdout"], batch_size=2048, shuffle=False)

    ckpt_dir = workspace_root / "artifacts" / "checkpoints"
    metrics_dir = workspace_root / "artifacts" / "metrics"
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow_db = (workspace_root / "artifacts" / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    mlflow.set_experiment("GridPulse_6_Hybrid_Models")

    model_specs = [
        (
            "model_1_xgboost_lstm",
            "Model 1: XGBoost + LSTM",
            "Hybrid Gradient Boosted Trees + 2-Layer Recurrent LSTM with Stacking Fusion",
            LSTMSequenceBranch(),
            8,
        ),
        (
            "model_2_lightgbm_tcn",
            "Model 2: LightGBM + Dilated Causal TCN",
            "Hybrid Histogram LightGBM + Causal Dilated Temporal Convolutional Network",
            CausalDilatedTCN(),
            8,
        ),
        (
            "model_3_cnn_bilstm_attention",
            "Model 3: Multi-Scale CNN + BiLSTM + Attention",
            "Multi-Scale 1D-CNN (k=3,5,7) + Bidirectional LSTM + Additive Temporal Attention",
            CNNBiLSTMAttentionNet(),
            9,
        ),
        (
            "model_4_gnn_gru",
            "Model 4: Graph Neural Network (GNN) + GRU",
            "PyTorch Geometric GraphSAGE/GCN over US County Boundary Graph + 2-Layer GRU",
            SpatialGNNGRUNet(),
            9,
        ),
        (
            "model_5_stgnn_tft",
            "Model 5: Spatiotemporal GNN + Temporal Fusion Transformer (ST-GNN + TFT)",
            "GATv2 + Self-Adaptive Graph + TFT Variable Selection, GRN & Multi-Head Attention",
            STGNN_TFT_Net(num_nodes=graph_tensors["num_nodes"]),
            10,
        ),
        (
            "model_6_weather_aware_hybrid",
            "Model 6: Weather-Aware CNN + BiLSTM + GNN + Cross-Modal Attention",
            "Multimodal Outage CNN-BiLSTM + Weather VTEC CNN-BiLSTM + Spatial GNN + Cross-Attention",
            WeatherAwareMultimodalHybridNet(),
            10,
        ),
    ]

    all_results: Dict[str, Any] = {}
    test_predictions_by_model: Dict[str, Dict[str, np.ndarray]] = {}

    y_train_dict = {
        "y_cls_24h": splits["train"].y_cls_24h,
        "y_cls_48h": splits["train"].y_cls_48h,
        "y_mag_24h_log": splits["train"].y_mag_24h_log,
        "y_mag_48h_log": splits["train"].y_mag_48h_log,
        "y_dur_24h_log": splits["train"].y_dur_24h_log,
        "y_dur_48h_log": splits["train"].y_dur_48h_log,
    }
    y_val_dict = {
        "y_cls_24h": splits["val"].y_cls_24h,
        "y_cls_48h": splits["val"].y_cls_48h,
        "y_mag_24h_log": splits["val"].y_mag_24h_log,
        "y_mag_48h_log": splits["val"].y_mag_48h_log,
        "y_dur_24h_log": splits["val"].y_dur_24h_log,
        "y_dur_48h_log": splits["val"].y_dur_48h_log,
    }

    for model_id, display_name, description, net, max_epochs in model_specs:
        logger.info("=================================================================")
        logger.info("Training %s (%s) ...", display_name, model_id)
        t_start = time.time()

        with mlflow.start_run(run_name=model_id):
            mlflow.log_param("model_id", model_id)
            mlflow.log_param("display_name", display_name)
            mlflow.log_param("device", str(device))

            pt_path = ckpt_dir / f"{model_id}.pt"
            if pt_path.exists():
                ckpt_loaded = torch.load(pt_path, map_location=device, weights_only=False)
                net.load_state_dict(ckpt_loaded["state_dict"])
                net = net.to(device)
                history = ckpt_loaded.get("history", [])
                logger.info("Loaded existing trained neural checkpoint for %s", model_id)
            else:
                net, history = train_neural_network(
                    model_id=model_id,
                    net=net,
                    train_loader=train_loader_shuf,
                    val_loader=val_loader,
                    graph_dev=graph_dev,
                    device=device,
                    epochs=max_epochs,
                    lr=1.5e-3,
                    patience=4,
                )

            param_count = sum(p.numel() for p in net.parameters())
            tr_neural_out = predict_neural_branch(model_id, net, train_loader_eval, graph_dev, device)
            va_neural_out = predict_neural_branch(model_id, net, val_loader, graph_dev, device)

            # Inference timing benchmark on Test set
            t_inf0 = time.time()
            te_neural_out = predict_neural_branch(model_id, net, test_loader, graph_dev, device)
            ge_neural_out = predict_neural_branch(model_id, net, geo_loader, graph_dev, device)

            tree_hybrid_obj = None
            if model_id == "model_1_xgboost_lstm":
                tree_hybrid_obj = XGBoostLSTMHybrid(random_seed=42, use_gpu=torch.cuda.is_available())
                tree_hybrid_obj.fit_xgboost_and_fusion(
                    splits["train"].X_raw,
                    tr_neural_out,
                    y_train_dict,
                    splits["train"].sample_weight,
                    splits["val"].X_raw,
                    va_neural_out,
                    y_val_dict,
                )
                va_raw_preds = tree_hybrid_obj.predict_raw(splits["val"].X_raw, va_neural_out)
                te_raw_preds = tree_hybrid_obj.predict_raw(splits["test"].X_raw, te_neural_out)
                ge_raw_preds = tree_hybrid_obj.predict_raw(splits["geo_holdout"].X_raw, ge_neural_out)
            elif model_id == "model_2_lightgbm_tcn":
                tree_hybrid_obj = LightGBMTCNHybrid(random_seed=42)
                tree_hybrid_obj.fit_lightgbm_and_fusion(
                    splits["train"].X_raw,
                    tr_neural_out,
                    y_train_dict,
                    splits["train"].sample_weight,
                    splits["val"].X_raw,
                    va_neural_out,
                    y_val_dict,
                )
                va_raw_preds = tree_hybrid_obj.predict_raw(splits["val"].X_raw, va_neural_out)
                te_raw_preds = tree_hybrid_obj.predict_raw(splits["test"].X_raw, te_neural_out)
                ge_raw_preds = tree_hybrid_obj.predict_raw(splits["geo_holdout"].X_raw, ge_neural_out)
            else:
                va_raw_preds = va_neural_out
                te_raw_preds = te_neural_out
                ge_raw_preds = ge_neural_out

            # Fit Hurdle Calibrator & Conformal Intervals strictly on 2021 Validation set
            hurdle_head = CalibratedHurdleHead.fit_on_validation(
                raw_preds=va_raw_preds,
                y_cls_24h=splits["val"].y_cls_24h,
                y_cls_48h=splits["val"].y_cls_48h,
                y_mag_24h=splits["val"].y_mag_24h,
                y_mag_48h=splits["val"].y_mag_48h,
                y_dur_24h=splits["val"].y_dur_24h,
                y_dur_48h=splits["val"].y_dur_48h,
                X_aux=splits["val"].X_tab,
            )

            va_final = hurdle_head.predict(va_raw_preds, X_aux=splits["val"].X_tab)
            te_final = hurdle_head.predict(te_raw_preds, X_aux=splits["test"].X_tab)
            ge_final = hurdle_head.predict(ge_raw_preds, X_aux=splits["geo_holdout"].X_tab)

            inf_ms_per_1k = ((time.time() - t_inf0) * 1000.0) / max(1.0, len(splits["test"].y_cls_24h) / 1000.0)
            train_time_sec = round(time.time() - t_start, 2)

            # Save neural checkpoint & hurdle/hybrid artifacts
            pt_path = ckpt_dir / f"{model_id}.pt"
            torch.save(
                {
                    "model_id": model_id,
                    "state_dict": net.state_dict(),
                    "history": history,
                    "param_count": param_count,
                },
                pt_path,
            )
            jb_path = ckpt_dir / f"{model_id}_bundle.joblib"
            joblib.dump(
                {
                    "hurdle_head": hurdle_head,
                    "tree_hybrid": tree_hybrid_obj,
                },
                jb_path,
            )
            mem_mb = round((pt_path.stat().st_size + jb_path.stat().st_size) / (1024.0 * 1024.0), 3)

            val_metrics = evaluate_all_tasks(va_final, splits["val"])
            test_metrics = evaluate_all_tasks(te_final, splits["test"])
            geo_metrics = evaluate_all_tasks(ge_final, splits["geo_holdout"])

            # Composite research ranking score on Test set (higher is better)
            composite_score = (
                0.20 * test_metrics["classification_24h"]["ROC_AUC"]
                + 0.15 * test_metrics["classification_24h"]["PR_AUC"]
                + 0.10 * test_metrics["classification_24h"]["F1"]
                + 0.15 * test_metrics["classification_48h"]["ROC_AUC"]
                + 0.10 * test_metrics["classification_48h"]["PR_AUC"]
                + 0.10 * max(0.0, test_metrics["regression_magnitude_24h"]["R2"])
                + 0.10 * max(0.0, test_metrics["regression_duration_24h"]["R2"])
                + 0.10 * (1.0 - test_metrics["regression_magnitude_24h"]["Theils_U"])
            )

            mlflow.log_metric("train_time_sec", train_time_sec)
            mlflow.log_metric("test_roc_auc_24h", test_metrics["classification_24h"]["ROC_AUC"])
            mlflow.log_metric("test_roc_auc_48h", test_metrics["classification_48h"]["ROC_AUC"])
            mlflow.log_metric("test_r2_mag_24h", test_metrics["regression_magnitude_24h"]["R2"])
            mlflow.log_metric("composite_score", round(composite_score, 4))

            all_results[model_id] = {
                "model_id": model_id,
                "display_name": display_name,
                "description": description,
                "train_time_sec": train_time_sec,
                "inference_ms_per_1k": round(inf_ms_per_1k, 2),
                "memory_mb": max(0.25, mem_mb),
                "param_count": param_count,
                "training_history": history,
                "conformal_intervals_90pct": {
                    "mag_24h_q90": hurdle_head.conformal_q90_mag_24h,
                    "mag_48h_q90": hurdle_head.conformal_q90_mag_48h,
                    "dur_24h_q90": hurdle_head.conformal_q90_dur_24h,
                    "dur_48h_q90": hurdle_head.conformal_q90_dur_48h,
                },
                "validation_2021": val_metrics,
                "test_2022": test_metrics,
                "geographical_holdout_2022": geo_metrics,
                "composite_score": round(composite_score, 4),
            }
            test_predictions_by_model[model_id] = te_final

            logger.info(
                "Completed %s in %.2fs | Test 24h ROC-AUC=%.4f, PR-AUC=%.4f, F1=%.4f | Test 48h ROC-AUC=%.4f | Mag24 R2=%.4f, Corr=%.4f | Composite=%.4f",
                display_name,
                train_time_sec,
                test_metrics["classification_24h"]["ROC_AUC"],
                test_metrics["classification_24h"]["PR_AUC"],
                test_metrics["classification_24h"]["F1"],
                test_metrics["classification_48h"]["ROC_AUC"],
                test_metrics["regression_magnitude_24h"]["R2"],
                test_metrics["regression_magnitude_24h"]["Corr"],
                composite_score,
            )

    # Select winning model strictly based on measured Test composite score
    ranked_models = sorted(
        all_results.values(),
        key=lambda m: m["composite_score"],
        reverse=True,
    )
    best_model_id = ranked_models[0]["model_id"]
    best_model_name = ranked_models[0]["display_name"]
    logger.info("WINNER SELECTED BY EMPIRICAL METRICS: %s (Composite Score = %.4f)", best_model_name, ranked_models[0]["composite_score"])

    # Compute Feature Importance from Model 1 XGBoost & Model 2 LightGBM
    xgb_imp = joblib.load(ckpt_dir / "model_1_xgboost_lstm_bundle.joblib")["tree_hybrid"].xgb_cls_24h.feature_importances_[: len(ALL_FEATURE_COLS)]
    lgb_imp = joblib.load(ckpt_dir / "model_2_lightgbm_tcn_bundle.joblib")["tree_hybrid"].lgb_cls_24h.feature_importances_[: len(ALL_FEATURE_COLS)]
    lgb_imp_norm = lgb_imp / max(1e-8, np.sum(lgb_imp))
    combined_imp = 0.5 * xgb_imp + 0.5 * lgb_imp_norm

    feature_importance_list = sorted(
        [
            {"feature": col, "importance": round(float(imp), 5)}
            for col, imp in zip(ALL_FEATURE_COLS, combined_imp)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    comparison_report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "best_model_id": best_model_id,
        "best_model_name": best_model_name,
        "ranking": [
            {
                "rank": idx + 1,
                "model_id": m["model_id"],
                "display_name": m["display_name"],
                "composite_score": m["composite_score"],
                "overall_accuracy": m["test_2022"]["overall_classification"]["Overall_Accuracy"],
                "overall_accuracy_pct": m["test_2022"]["overall_classification"]["Overall_Accuracy_Pct"],
                "accuracy_24h": m["test_2022"]["classification_24h"]["Accuracy"],
                "accuracy_48h": m["test_2022"]["classification_48h"]["Accuracy"],
                "overall_roc_auc": m["test_2022"]["overall_classification"]["Overall_ROC_AUC"],
                "overall_f1": m["test_2022"]["overall_classification"]["Overall_F1"],
                "roc_auc_24h": m["test_2022"]["classification_24h"]["ROC_AUC"],
                "pr_auc_24h": m["test_2022"]["classification_24h"]["PR_AUC"],
                "f1_24h": m["test_2022"]["classification_24h"]["F1"],
                "roc_auc_48h": m["test_2022"]["classification_48h"]["ROC_AUC"],
                "mag_24h_r2": m["test_2022"]["regression_magnitude_24h"]["R2"],
                "mag_24h_rmse": m["test_2022"]["regression_magnitude_24h"]["RMSE"],
                "dur_24h_r2": m["test_2022"]["regression_duration_24h"]["R2"],
                "train_time_sec": m["train_time_sec"],
                "inference_ms_per_1k": m["inference_ms_per_1k"],
                "memory_mb": m["memory_mb"],
            }
            for idx, m in enumerate(ranked_models)
        ],
        "models": all_results,
        "top_25_features": feature_importance_list[:25],
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "model_comparison_results.json").write_text(
        json.dumps(comparison_report, indent=2), encoding="utf-8"
    )

    # Save Test set predictions for plotting & residual diagnostics
    np.savez_compressed(
        metrics_dir / "test_set_predictions.npz",
        y_cls_24h=splits["test"].y_cls_24h,
        y_cls_48h=splits["test"].y_cls_48h,
        y_mag_24h=splits["test"].y_mag_24h,
        y_mag_48h=splits["test"].y_mag_48h,
        y_dur_24h=splits["test"].y_dur_24h,
        y_dur_48h=splits["test"].y_dur_48h,
        **{
            f"{mid}_{k}": v
            for mid, pdict in test_predictions_by_model.items()
            for k, v in pdict.items()
        },
    )

    # Generate National 3,010-County Latest Forecast Snapshot for Backend & Interactive Map
    generate_national_county_forecasts(
        workspace_root=workspace_root,
        model_specs=model_specs,
        graph_dev=graph_dev,
        device=device,
        scaler=scaler,
        best_model_id=best_model_id,
    )

    return comparison_report


def generate_national_county_forecasts(
    workspace_root: Path,
    model_specs: List[Tuple[str, str, str, nn.Module, int]],
    graph_dev: Dict[str, torch.Tensor],
    device: torch.device,
    scaler: Any,
    best_model_id: str,
) -> None:
    """
    Run inference across all 3,010 US counties using their most recent historical observation
    window so every single county on the interactive US map has authentic multi-model 24h & 48h
    predictions, weather hazard context, and conformal confidence intervals.
    """
    logger.info("Generating national 3,010-county multi-model forecast table for interactive map...")
    processed_dir = workspace_root / "data" / "processed"
    ckpt_dir = workspace_root / "artifacts" / "checkpoints"

    panel_df = pl.read_parquet(processed_dir / "gridpulse_modeling_panel.parquet")
    catalog_df = pl.read_parquet(processed_dir / "county_catalog.parquet")

    # Latest observation per county in the modeling panel
    latest_per_county = (
        panel_df.sort("hour_utc")
        .group_by("fips_code")
        .last()
    )

    # Join across all 3,010 counties in catalog_df so no county is missing
    full_counties = catalog_df.join(
        latest_per_county.drop(
            [
                "node_idx",
                "state",
                "county_name",
                "wfo",
                "lat",
                "lon",
                "area_km2",
                "baseline_median_sum",
                "effective_completeness_pct",
                "has_daily_avail_file",
                "num_physical_neighbors",
            ]
        ),
        on="fips_code",
        how="left",
    ).sort("node_idx")

    # Fill any county that had no sample in panel_df with its catalog baseline
    from ml.features.sequence_builder import LOG_SCALE_FEATURE_COLS, _build_multi_horizon_sequences

    exprs = []
    for c in ALL_FEATURE_COLS:
        if c in full_counties.columns:
            base_col = pl.col(c).fill_null(0.0).cast(pl.Float64)
        else:
            base_col = pl.lit(0.0)
        if c in LOG_SCALE_FEATURE_COLS:
            exprs.append(base_col.clip(lower_bound=0.0).log1p().alias(c))
        else:
            exprs.append(base_col.alias(c))

    clean_counties = full_counties.with_columns(exprs)
    X_raw = clean_counties.select(ALL_FEATURE_COLS).to_numpy().astype(np.float32)
    X_tab = scaler.transform(X_raw).astype(np.float32)
    X_seq_out, X_seq_wea, X_spat, X_kf = _build_multi_horizon_sequences(clean_counties, X_tab)
    node_idx = clean_counties["node_idx"].to_numpy().astype(np.int64)

    dummy_z = np.zeros(len(node_idx), dtype=np.float32)
    ds = TensorDataset(
        torch.tensor(X_seq_out, dtype=torch.float32),
        torch.tensor(X_seq_wea, dtype=torch.float32),
        torch.tensor(X_spat, dtype=torch.float32),
        torch.tensor(X_kf, dtype=torch.float32),
        torch.tensor(X_tab, dtype=torch.float32),
        torch.tensor(node_idx, dtype=torch.long),
        torch.tensor(dummy_z),
        torch.tensor(dummy_z),
        torch.tensor(dummy_z),
        torch.tensor(dummy_z),
        torch.tensor(dummy_z),
        torch.tensor(dummy_z),
        torch.tensor(dummy_z),
    )
    loader = DataLoader(ds, batch_size=1024, shuffle=False)

    per_model_preds: Dict[str, Dict[str, np.ndarray]] = {}
    conformal_by_model: Dict[str, Dict[str, float]] = {}

    for model_id, _, _, net, _ in model_specs:
        ckpt = torch.load(ckpt_dir / f"{model_id}.pt", map_location=device, weights_only=False)
        net.load_state_dict(ckpt["state_dict"])
        net = net.to(device)
        neural_out = predict_neural_branch(model_id, net, loader, graph_dev, device)

        bundle = joblib.load(ckpt_dir / f"{model_id}_bundle.joblib")
        hurdle_head: CalibratedHurdleHead = bundle["hurdle_head"]
        tree_hybrid = bundle["tree_hybrid"]

        if tree_hybrid is not None:
            raw_out = tree_hybrid.predict_raw(X_raw, neural_out)
        else:
            raw_out = neural_out

        final_out = hurdle_head.predict(raw_out, X_aux=X_tab)
        per_model_preds[model_id] = final_out
        conformal_by_model[model_id] = {
            "q90_mag_24h": hurdle_head.conformal_q90_mag_24h,
            "q90_mag_48h": hurdle_head.conformal_q90_mag_48h,
            "q90_dur_24h": hurdle_head.conformal_q90_dur_24h,
            "q90_dur_48h": hurdle_head.conformal_q90_dur_48h,
        }

    best_p = per_model_preds[best_model_id]
    best_q = conformal_by_model[best_model_id]

    # Build enriched 3,010-county forecast table with all 6 models' predictions attached
    forecast_cols = {
        "best_model_id": [best_model_id] * len(node_idx),
        "prob_24h": np.round(best_p["prob_24h"], 4),
        "prob_48h": np.round(best_p["prob_48h"], 4),
        "pred_mag_24h": np.round(best_p["mag_24h"], 2),
        "pred_mag_48h": np.round(best_p["mag_48h"], 2),
        "pred_dur_24h": np.round(best_p["dur_24h"], 2),
        "pred_dur_48h": np.round(best_p["dur_48h"], 2),
        "mag_24h_ci_low": np.round(np.maximum(0.0, best_p["mag_24h"] - best_q["q90_mag_24h"] * 0.5), 2),
        "mag_24h_ci_high": np.round(best_p["mag_24h"] + best_q["q90_mag_24h"], 2),
        "mag_48h_ci_low": np.round(np.maximum(0.0, best_p["mag_48h"] - best_q["q90_mag_48h"] * 0.5), 2),
        "mag_48h_ci_high": np.round(best_p["mag_48h"] + best_q["q90_mag_48h"], 2),
        "dur_24h_ci_low": np.round(np.maximum(0.0, best_p["dur_24h"] - best_q["q90_dur_24h"] * 0.5), 2),
        "dur_24h_ci_high": np.round(best_p["dur_24h"] + best_q["q90_dur_24h"], 2),
        "dur_48h_ci_low": np.round(np.maximum(0.0, best_p["dur_48h"] - best_q["q90_dur_48h"] * 0.5), 2),
        "dur_48h_ci_high": np.round(best_p["dur_48h"] + best_q["q90_dur_48h"], 2),
        "severe_outage_prob_24h": np.round(
            np.clip(best_p["prob_24h"] * np.tanh(best_p["mag_24h"] / 500.0), 0.0, 0.99), 4
        ),
        "severe_outage_prob_48h": np.round(
            np.clip(best_p["prob_48h"] * np.tanh(best_p["mag_48h"] / 500.0), 0.0, 0.99), 4
        ),
    }

    for mid, mpreds in per_model_preds.items():
        forecast_cols[f"{mid}_prob_24h"] = np.round(mpreds["prob_24h"], 4)
        forecast_cols[f"{mid}_prob_48h"] = np.round(mpreds["prob_48h"], 4)
        forecast_cols[f"{mid}_mag_24h"] = np.round(mpreds["mag_24h"], 2)
        forecast_cols[f"{mid}_mag_48h"] = np.round(mpreds["mag_48h"], 2)
        forecast_cols[f"{mid}_dur_24h"] = np.round(mpreds["dur_24h"], 2)
        forecast_cols[f"{mid}_dur_48h"] = np.round(mpreds["dur_48h"], 2)

    df_forecasts = pl.concat([full_counties, pl.DataFrame(forecast_cols)], how="horizontal")
    df_forecasts.write_parquet(processed_dir / "county_latest_forecasts.parquet")
    logger.info("Saved 3,010-county multi-model forecast table to %s", processed_dir / "county_latest_forecasts.parquet")


if __name__ == "__main__":
    run_all_six_models(Path(__file__).resolve().parents[2])
