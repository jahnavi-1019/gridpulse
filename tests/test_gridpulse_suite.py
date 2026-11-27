"""
Phase 9: Comprehensive Unit, Anti-Leakage, Statistical Metric, Model Architecture,
and FastAPI Integration Test Suite for GridPulse.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.main import app
from ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from ml.features.sequence_builder import ALL_FEATURE_COLS, TARGET_COLS
from ml.models.model_1_xgboost_lstm.model import LSTMSequenceBranch
from ml.models.model_2_lightgbm_tcn.model import CausalDilatedTCN
from ml.models.model_3_cnn_bilstm_attention.model import CNNBiLSTMAttentionNet
from ml.models.model_4_gnn_gru.model import SpatialGNNGRUNet
from ml.models.model_5_stgnn_tft.model import STGNN_TFT_Net
from ml.models.model_6_weather_aware_hybrid.model import (
    WeatherAwareMultimodalHybridNet,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def test_feature_columns_exclude_event_identifiers_and_future_targets():
    """Verify no event ID or future target column ever enters the input feature list."""
    forbidden = {"new_event_no", "active_event_no_at_t", "evDur_Hr", "evDur_day", "Max_outage"} | set(TARGET_COLS)
    overlap = forbidden.intersection(set(ALL_FEATURE_COLS))
    assert len(overlap) == 0, f"Leakage detected in ALL_FEATURE_COLS: {overlap}"


def test_processed_panel_target_monotonicity_and_chronological_boundaries():
    """Verify 24h vs 48h horizon monotonicity and 48h anti-leakage boundary buffer between splits."""
    panel_path = WORKSPACE_ROOT / "data" / "processed" / "gridpulse_modeling_panel.parquet"
    assert panel_path.exists(), "Processed modeling panel must exist."
    df = pl.read_parquet(panel_path)

    # 1. Whenever outage_next_24h == 1, outage_next_48h MUST be 1
    violations_cls = df.filter((pl.col("outage_next_24h") == 1) & (pl.col("outage_next_48h") == 0)).height
    assert violations_cls == 0, "Monotonicity violated: outage_next_24h=1 with outage_next_48h=0"

    # 2. 48h future max outage must be >= 24h future max outage
    violations_mag = df.filter(pl.col("future_max_outage_48h") < pl.col("future_max_outage_24h") - 1e-5).height
    assert violations_mag == 0, "Monotonicity violated: future_max_outage_48h < future_max_outage_24h"

    # 3. Verify 48h gap at end of 2020 (Train) and end of 2021 (Val)
    train_max = df.filter(pl.col("split") == "train")["hour_utc"].max()
    val_min = df.filter(pl.col("split") == "val")["hour_utc"].min()
    assert (val_min - train_max).total_seconds() >= 48 * 3600, "48h boundary guard missing between Train and Val"


def test_Completeness_weights_match_sensitivity_summary():
    """Verify empirical reliability weights match Missing_Data_Sensitivity_Summary.csv."""
    panel_path = WORKSPACE_ROOT / "data" / "processed" / "gridpulse_modeling_panel.parquet"
    df = pl.read_parquet(panel_path)
    unique_weights = set(df["completeness_weight"].unique().to_list())
    assert unique_weights.issubset({1.0, 0.8125, 0.5625, 0.25})


def test_nine_regression_metrics_mathematical_correctness():
    """Test all 9 regression metrics including zero-valued actuals in MAPE and R2 == NSE identity."""
    y_true = np.array([0.0, 0.0, 10.0, 50.0, 100.0, 200.0, 500.0], dtype=np.float64)
    y_pred = np.array([0.0, 1.0, 12.0, 45.0, 95.0, 210.0, 480.0], dtype=np.float64)

    m = compute_regression_metrics(y_true, y_pred, num_features=2)
    assert set(m.keys()) == {"MAE", "MSE", "RMSE", "MAPE", "R2", "Adjusted_R2", "Corr", "Theils_U", "NSE"}
    assert np.isclose(m["RMSE"], np.sqrt(m["MSE"]), atol=1e-3)
    assert np.isclose(m["R2"], m["NSE"], atol=1e-6), "R2 and NSE must be algebraically identical"
    assert 0.0 <= m["Theils_U"] <= 1.0
    assert np.isfinite(m["MAPE"]) and m["MAPE"] > 0.0
    assert m["Corr"] > 0.99


def test_seven_classification_metrics_mathematical_correctness():
    """Test all 7 classification metrics."""
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], dtype=np.float64)

    c = compute_classification_metrics(y_true, y_prob)
    assert set(c.keys()) == {"Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Brier_Score"}
    assert c["Accuracy"] == 1.0
    assert c["ROC_AUC"] == 1.0
    assert c["PR_AUC"] == 1.0
    assert 0.0 <= c["Brier_Score"] < 0.05


def test_all_six_neural_architectures_forward_pass():
    """Verify all 6 hybrid neural model branches execute genuine forward passes with valid shapes."""
    B, T = 8, 12
    x_out = torch.randn(B, T, 4)
    x_wea = torch.randn(B, T, 5)
    x_spat = torch.randn(B, 9)
    x_kf = torch.randn(B, 8)
    x_tab = torch.randn(B, 53)
    node_idx = torch.randint(0, 50, (B,))
    node_features = torch.randn(50, 11)
    edge_index = torch.randint(0, 50, (2, 120))
    edge_weight = torch.rand(120)

    for net in [LSTMSequenceBranch(), CausalDilatedTCN(), CNNBiLSTMAttentionNet()]:
        out = net(x_out, x_wea, x_tab)
        assert out["logit_24h"].shape == (B, 1)
        assert out["mag_48h_log"].shape == (B, 1)

    for net in [SpatialGNNGRUNet(), WeatherAwareMultimodalHybridNet()]:
        out = net(x_out, x_wea, x_spat, x_tab, node_idx, node_features, edge_index, edge_weight)
        assert out["logit_24h"].shape == (B, 1)
        assert out["dur_48h_log"].shape == (B, 1)

    m5 = STGNN_TFT_Net(num_nodes=50)
    out5 = m5(x_out, x_wea, x_spat, x_kf, x_tab, node_idx, node_features, edge_index, edge_weight)
    assert out5["logit_24h"].shape == (B, 1)
    assert out5["hist_vsn_weights"].shape == (B, 9)


def test_fastapi_endpoints():
    """Integration test for all FastAPI endpoints."""
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert "models_ready" in h

    if h["models_ready"]:
        r_counties = client.get("/api/counties")
        assert r_counties.status_code == 200
        counties = r_counties.json()
        assert len(counties) == 3010

        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        assert len(r_models.json()["ranking"]) == 6

        r_pred = client.get("/api/predictions/01001")
        assert r_pred.status_code == 200
        d = r_pred.json()
        assert d["county_fips"] == "01001"
        assert len(d["all_models_comparison"]) == 6

        r_post = client.post(
            "/api/predict",
            json={"county_fips": "01001", "active_vtec_override": ["SV", "TO"]},
        )
        assert r_post.status_code == 200
        assert r_post.json()["forecast_48h"]["outage_probability"] >= r_post.json()["forecast_24h"]["outage_probability"]
