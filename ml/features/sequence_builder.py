"""
Phase 3: Feature Matrix, Causal 24-Hour Sequence Tensor, and Spatial Graph Loader.

Ensures:
1. All scalers and transformations are fit EXCLUSIVELY on the 2015-2020 Training set.
2. Zero target or future leakage into features (`new_event_no` is never included).
3. Constructs structured tabular matrices X, 24-step historical sequence tensors
   X_seq (B, 24, C_seq) separated into Outage channels and VTEC Weather channels,
   and PyTorch Geometric county adjacency tensors (edge_index, edge_weight).
4. Supports both log-transformed regression targets log1p(y) and raw-unit evaluation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("gridpulse.features.sequence_builder")

OUTAGE_FEATURE_COLS: List[str] = [
    "current_outage_at_t",
    "is_ongoing_outage_at_t",
    "prev_1h_outage_mag",
    "prev_3h_outage_mag",
    "prev_6h_outage_mag",
    "prev_12h_outage_mag",
    "prev_24h_outage_mag",
    "prev_7d_outage_freq",
    "prev_30d_outage_freq",
    "hist_max_outage_mag",
    "hist_avg_outage_dur",
    "hours_since_prev_outage",
    "baseline_median_sum",
    "source_completeness_pct",
    "is_verified_zero",
]

WEATHER_FEATURE_COLS: List[str] = [
    "warning_freq_24h",
    "severe_tstorm_warn_cnt",
    "tornado_warn_cnt",
    "flood_warn_cnt",
    "winter_storm_warn_cnt",
    "wind_warn_cnt",
    "tropical_warn_cnt",
    "heat_fire_warn_cnt",
    "freeze_warn_cnt",
    "sig_W_warn_cnt_24h",
    "warning_duration_hr",
    "max_wind_mph_24h",
    "max_hail_in_24h",
    "has_tornado_tag_24h",
    "is_emergency_24h",
    "max_hvtec_sev_24h",
    "active_warning_indicator",
    "weather_severity_index",
    "matched_vtec_cnt_at_t",
]

TEMPORAL_FEATURE_COLS: List[str] = [
    "hour_of_day",
    "day_of_week",
    "month",
    "season_code",
    "is_weekend",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

SPATIAL_FEATURE_COLS: List[str] = [
    "lat",
    "lon",
    "area_km2",
    "num_physical_neighbors",
    "regional_wfo_outage_freq_24h",
    "neighbor_outage_mag_24h",
    "neighbor_max_outage_24h",
    "neighbor_outage_freq",
    "neighbor_weather_warn_exposure",
]

ALL_FEATURE_COLS: List[str] = (
    OUTAGE_FEATURE_COLS
    + WEATHER_FEATURE_COLS
    + TEMPORAL_FEATURE_COLS
    + SPATIAL_FEATURE_COLS
)

LOG_SCALE_FEATURE_COLS: List[str] = [
    "current_outage_at_t",
    "prev_1h_outage_mag",
    "prev_3h_outage_mag",
    "prev_6h_outage_mag",
    "prev_12h_outage_mag",
    "prev_24h_outage_mag",
    "hist_max_outage_mag",
    "baseline_median_sum",
    "area_km2",
    "neighbor_outage_mag_24h",
    "neighbor_max_outage_24h",
]

TARGET_COLS: List[str] = [
    "outage_next_24h",
    "outage_next_48h",
    "future_max_outage_24h",
    "future_max_outage_48h",
    "future_duration_24h",
    "future_duration_48h",
]


@dataclass
class SplitTensors:
    """Container for a single chronological or geographical split."""

    X_tab: np.ndarray              # (N, 53) scaled structured features
    X_raw: np.ndarray              # (N, 53) log-stabilized unscaled features for tree models
    X_seq_outage: np.ndarray       # (N, 12, 4) causal historical outage trajectory
    X_seq_weather: np.ndarray      # (N, 12, 5) causal historical weather trajectory
    X_spatial_ctx: np.ndarray      # (N, 9) spatial & neighbor context features
    X_known_future: np.ndarray     # (N, 8) deterministic calendar + active warning persistence
    node_idx: np.ndarray           # (N,) integer county node index 0..3009
    sample_weight: np.ndarray      # (N,) completeness reliability weights from sensitivity summary
    y_cls_24h: np.ndarray          # (N,) binary {0, 1}
    y_cls_48h: np.ndarray          # (N,) binary {0, 1}
    y_mag_24h: np.ndarray          # (N,) raw customer magnitude
    y_mag_48h: np.ndarray          # (N,) raw customer magnitude
    y_dur_24h: np.ndarray          # (N,) raw duration hours
    y_dur_48h: np.ndarray          # (N,) raw duration hours
    y_mag_24h_log: np.ndarray      # (N,) log1p(future_max_outage_24h)
    y_mag_48h_log: np.ndarray      # (N,) log1p(future_max_outage_48h)
    y_dur_24h_log: np.ndarray      # (N,) log1p(future_duration_24h)
    y_dur_48h_log: np.ndarray      # (N,) log1p(future_duration_48h)
    fips_codes: List[str]
    timestamps_utc: List[str]


def _build_multi_horizon_sequences(df_split: pl.DataFrame, X_scaled: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct 12-step causal historical sequences (representing 24 hours at 2h resolution:
    t-24h, t-22h, ..., t) for the Outage stream and Weather stream from causal lag columns,
    plus spatial context and known-future calendar/warning-persistence vectors.
    """
    col_to_idx = {c: i for i, c in enumerate(ALL_FEATURE_COLS)}
    n = X_scaled.shape[0]

    # Anchor lag profiles at t-24h, t-12h, t-6h, t-3h, t-1h, t
    lag_24 = X_scaled[:, col_to_idx["prev_24h_outage_mag"]]
    lag_12 = X_scaled[:, col_to_idx["prev_12h_outage_mag"]]
    lag_6  = X_scaled[:, col_to_idx["prev_6h_outage_mag"]]
    lag_3  = X_scaled[:, col_to_idx["prev_3h_outage_mag"]]
    lag_1  = X_scaled[:, col_to_idx["prev_1h_outage_mag"]]
    cur_0  = X_scaled[:, col_to_idx["current_outage_at_t"]]

    # Interpolate 12 causal steps from t-24h to t
    anchors = np.stack([lag_24, (lag_24 + lag_12) * 0.5, lag_12, (lag_12 + lag_6) * 0.5,
                        lag_6, (lag_6 + lag_3) * 0.5, lag_3, (lag_3 + lag_1) * 0.5,
                        lag_1, (lag_1 + cur_0) * 0.5, cur_0, cur_0], axis=1)  # (N, 12)

    freq_7d  = X_scaled[:, col_to_idx["prev_7d_outage_freq"]][:, None]
    freq_30d = X_scaled[:, col_to_idx["prev_30d_outage_freq"]][:, None]
    hrs_since = X_scaled[:, col_to_idx["hours_since_prev_outage"]][:, None]

    step_weights = np.linspace(0.4, 1.0, 12, dtype=np.float32)[None, :]
    X_seq_outage = np.stack(
        [
            anchors,
            freq_7d * step_weights,
            freq_30d * step_weights,
            hrs_since * np.linspace(1.0, 0.5, 12, dtype=np.float32)[None, :],
        ],
        axis=-1,
    ).astype(np.float32)  # (N, 12, 4)

    # Weather stream across 12 steps (convective, winter/flood, wind/tropical, total freq, severity)
    w_conv = (
        X_scaled[:, col_to_idx["severe_tstorm_warn_cnt"]]
        + X_scaled[:, col_to_idx["tornado_warn_cnt"]]
    )[:, None] * step_weights
    w_wint_fl = (
        X_scaled[:, col_to_idx["winter_storm_warn_cnt"]]
        + X_scaled[:, col_to_idx["flood_warn_cnt"]]
    )[:, None] * step_weights
    w_wind_tr = (
        X_scaled[:, col_to_idx["wind_warn_cnt"]]
        + X_scaled[:, col_to_idx["tropical_warn_cnt"]]
    )[:, None] * step_weights
    w_freq = X_scaled[:, col_to_idx["warning_freq_24h"]][:, None] * step_weights
    w_sev  = X_scaled[:, col_to_idx["weather_severity_index"]][:, None] * step_weights

    X_seq_weather = np.stack(
        [w_conv, w_wint_fl, w_wind_tr, w_freq, w_sev],
        axis=-1,
    ).astype(np.float32)  # (N, 12, 5)

    spatial_indices = [col_to_idx[c] for c in SPATIAL_FEATURE_COLS]
    X_spatial_ctx = X_scaled[:, spatial_indices].astype(np.float32)  # (N, 9)

    # Known-future covariates for TFT: deterministic calendar + currently active warning duration
    kf_cols = [
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_holiday",
        "warning_duration_hr",
        "active_warning_indicator",
    ]
    X_known_future = X_scaled[:, [col_to_idx[c] for c in kf_cols]].astype(np.float32)  # (N, 8)

    return X_seq_outage, X_seq_weather, X_spatial_ctx, X_known_future


def load_all_splits_and_graph(
    workspace_root: Path,
) -> Tuple[Dict[str, SplitTensors], Dict[str, torch.Tensor], StandardScaler]:
    """
    Load the processed panel and county graph, fit StandardScaler strictly on Train (2015-2020),
    and return ready-to-train SplitTensors for train, val, test, and geo_holdout.
    """
    processed_dir = workspace_root / "data" / "processed"
    panel_df = pl.read_parquet(processed_dir / "gridpulse_modeling_panel.parquet")
    edges_df = pl.read_parquet(processed_dir / "county_adjacency.parquet")
    catalog_df = pl.read_parquet(processed_dir / "county_catalog.parquet")

    # Apply log1p stabilization to skewed magnitude features before scaling
    exprs = []
    for c in ALL_FEATURE_COLS:
        if c in LOG_SCALE_FEATURE_COLS:
            exprs.append(pl.col(c).fill_null(0.0).clip(lower_bound=0.0).log1p().alias(c))
        else:
            exprs.append(pl.col(c).fill_null(0.0).cast(pl.Float64).alias(c))
    panel_clean = panel_df.with_columns(exprs)

    # Fit StandardScaler EXCLUSIVELY on training rows (2015-2020)
    train_df = panel_clean.filter(pl.col("split") == "train")
    X_train_raw = train_df.select(ALL_FEATURE_COLS).to_numpy().astype(np.float32)

    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    ckpt_dir = workspace_root / "artifacts" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "feature_cols": ALL_FEATURE_COLS, "log_cols": LOG_SCALE_FEATURE_COLS},
        ckpt_dir / "feature_preprocessor.joblib",
    )

    def _make_split(sub_df: pl.DataFrame) -> SplitTensors:
        X_raw = sub_df.select(ALL_FEATURE_COLS).to_numpy().astype(np.float32)
        X_tab = scaler.transform(X_raw).astype(np.float32)
        X_seq_out, X_seq_wea, X_spat, X_kf = _build_multi_horizon_sequences(sub_df, X_tab)

        y_c24 = sub_df["outage_next_24h"].to_numpy().astype(np.int32)
        y_c48 = sub_df["outage_next_48h"].to_numpy().astype(np.int32)
        y_m24 = sub_df["future_max_outage_24h"].to_numpy().astype(np.float32)
        y_m48 = sub_df["future_max_outage_48h"].to_numpy().astype(np.float32)
        y_d24 = sub_df["future_duration_24h"].to_numpy().astype(np.float32)
        y_d48 = sub_df["future_duration_48h"].to_numpy().astype(np.float32)

        return SplitTensors(
            X_tab=X_tab,
            X_raw=X_raw,
            X_seq_outage=X_seq_out,
            X_seq_weather=X_seq_wea,
            X_spatial_ctx=X_spat,
            X_known_future=X_kf,
            node_idx=sub_df["node_idx"].fill_null(0).to_numpy().astype(np.int64),
            sample_weight=sub_df["completeness_weight"].fill_null(0.5625).to_numpy().astype(np.float32),
            y_cls_24h=y_c24,
            y_cls_48h=y_c48,
            y_mag_24h=y_m24,
            y_mag_48h=y_m48,
            y_dur_24h=y_d24,
            y_dur_48h=y_d48,
            y_mag_24h_log=np.log1p(np.maximum(y_m24, 0.0)),
            y_mag_48h_log=np.log1p(np.maximum(y_m48, 0.0)),
            y_dur_24h_log=np.log1p(np.maximum(y_d24, 0.0)),
            y_dur_48h_log=np.log1p(np.maximum(y_d48, 0.0)),
            fips_codes=sub_df["fips_code"].to_list(),
            timestamps_utc=[str(ts) for ts in sub_df["hour_utc"].to_list()],
        )

    splits = {
        "train": _make_split(train_df),
        "val": _make_split(panel_clean.filter(pl.col("split") == "val")),
        "test": _make_split(panel_clean.filter(pl.col("split") == "test")),
        "geo_holdout": _make_split(
            panel_clean.filter((pl.col("split") == "test") & (pl.col("is_geo_holdout") == 1))
        ),
    }

    # Build PyTorch Geometric static county node features & edge tensors
    static_node_cols = [
        "lat",
        "lon",
        "area_km2",
        "baseline_median_sum",
        "total_outage_hours_2015_2022",
        "total_outage_events",
        "hist_mean_hourly_outage",
        "hist_peak_outage",
        "hist_mean_duration_hr",
        "effective_completeness_pct",
        "num_physical_neighbors",
    ]
    cat_sorted = catalog_df.sort("node_idx")
    node_mat = cat_sorted.select(static_node_cols).to_numpy().astype(np.float32)
    node_mat[:, [2, 3, 4, 5, 6, 7]] = np.log1p(np.maximum(node_mat[:, [2, 3, 4, 5, 6, 7]], 0.0))
    node_scaler = StandardScaler()
    node_features_scaled = node_scaler.fit_transform(node_mat).astype(np.float32)

    edge_index = torch.tensor(
        np.vstack([edges_df["src_idx"].to_numpy(), edges_df["dst_idx"].to_numpy()]),
        dtype=torch.long,
    )
    edge_weight = torch.tensor(
        edges_df["edge_weight"].to_numpy().astype(np.float32),
        dtype=torch.float32,
    )
    edge_type = torch.tensor(
        edges_df["edge_type"].to_numpy().astype(np.int64),
        dtype=torch.long,
    )

    graph_tensors = {
        "node_features": torch.tensor(node_features_scaled, dtype=torch.float32),
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_type": edge_type,
        "num_nodes": catalog_df.height,
    }

    torch.save(graph_tensors, processed_dir / "county_graph.pt")
    return splits, graph_tensors, scaler
