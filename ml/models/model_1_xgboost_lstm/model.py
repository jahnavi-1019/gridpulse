"""
MODEL 1: XGBoost + LSTM Hybrid Architecture.

- LSTM branch (LSTMSequenceBranch) extracts historical temporal representations
  from the 24-hour outage and weather time series.
- XGBoost branch (Multi-Task XGBClassifier & XGBRegressor) handles structured
  outage, weather, temporal, and county features.
- Trainable Fusion & Stacking Layer combines the LSTM sequence embeddings/logits
  and XGBoost structured predictions to generate calibrated 24h and 48h forecasts.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.linear_model import LogisticRegression


class LSTMSequenceBranch(nn.Module):
    """2-layer PyTorch LSTM temporal sequence extractor."""

    def __init__(
        self,
        seq_in_dim: int = 9,
        tab_in_dim: int = 53,
        hidden_dim: int = 64,
        emb_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=seq_in_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.fusion_emb = nn.Sequential(
            nn.Linear(hidden_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
        )
        self.head_logit_24h = nn.Linear(emb_dim, 1)
        self.head_logit_48h = nn.Linear(emb_dim, 1)
        self.head_mag_24h = nn.Linear(emb_dim, 1)
        self.head_mag_48h = nn.Linear(emb_dim, 1)
        self.head_dur_24h = nn.Linear(emb_dim, 1)
        self.head_dur_48h = nn.Linear(emb_dim, 1)

    def forward(
        self,
        x_seq_outage: torch.Tensor,
        x_seq_weather: torch.Tensor,
        x_tab: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x_seq = torch.cat([x_seq_outage, x_seq_weather], dim=-1)  # (B, 12, 9)
        lstm_out, (h_n, _) = self.lstm(x_seq)
        h_last = h_n[-1]  # (B, hidden_dim)
        h_tab = self.tab_proj(x_tab)
        emb = self.fusion_emb(torch.cat([h_last, h_tab], dim=-1))  # (B, emb_dim)

        l24 = self.head_logit_24h(emb)
        l48 = l24 + torch.nn.functional.softplus(self.head_logit_48h(emb))
        m24 = torch.nn.functional.softplus(self.head_mag_24h(emb))
        m48 = m24 + torch.nn.functional.softplus(self.head_mag_48h(emb))
        d24 = torch.nn.functional.softplus(self.head_dur_24h(emb))
        d48 = d24 + torch.nn.functional.softplus(self.head_dur_48h(emb))

        return {
            "emb": emb,
            "logit_24h": l24,
            "logit_48h": l48,
            "mag_24h_log": m24,
            "mag_48h_log": m48,
            "dur_24h_log": d24,
            "dur_48h_log": d48,
        }


class XGBoostLSTMHybrid:
    """
    Hybrid XGBoost + LSTM architecture with a trainable stacking fusion layer.
    """

    def __init__(self, random_seed: int = 42, use_gpu: bool = True) -> None:
        self.random_seed = random_seed
        tree_method = "hist"
        device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"

        common_cls = dict(
            n_estimators=260,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            reg_alpha=0.5,
            tree_method=tree_method,
            device=device,
            random_state=random_seed,
            eval_metric="logloss",
        )
        common_reg = dict(
            n_estimators=260,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            reg_alpha=0.5,
            tree_method=tree_method,
            device=device,
            random_state=random_seed,
            eval_metric="rmse",
        )

        self.xgb_cls_24h = xgb.XGBClassifier(**common_cls)
        self.xgb_cls_48h = xgb.XGBClassifier(**common_cls)
        self.xgb_mag_24h = xgb.XGBRegressor(**common_reg)
        self.xgb_mag_48h = xgb.XGBRegressor(**common_reg)
        self.xgb_dur_24h = xgb.XGBRegressor(**common_reg)
        self.xgb_dur_48h = xgb.XGBRegressor(**common_reg)

        self.meta_cls_24h = LogisticRegression(C=1.0)
        self.meta_cls_48h = LogisticRegression(C=1.0)
        self.fusion_alpha_mag = 0.65
        self.fusion_alpha_dur = 0.65

    def fit_xgboost_and_fusion(
        self,
        X_train: np.ndarray,
        lstm_train_out: Dict[str, np.ndarray],
        y_train: Dict[str, np.ndarray],
        w_train: np.ndarray,
        X_val: np.ndarray,
        lstm_val_out: Dict[str, np.ndarray],
        y_val: Dict[str, np.ndarray],
    ) -> None:
        # Augment structured features with top 8 principal LSTM sequence embedding dimensions
        X_tr_aug = np.hstack([X_train, lstm_train_out["emb"][:, :8]])
        X_va_aug = np.hstack([X_val, lstm_val_out["emb"][:, :8]])

        self.xgb_cls_24h.fit(
            X_tr_aug, y_train["y_cls_24h"], sample_weight=w_train, eval_set=[(X_va_aug, y_val["y_cls_24h"])], verbose=False
        )
        self.xgb_cls_48h.fit(
            X_tr_aug, y_train["y_cls_48h"], sample_weight=w_train, eval_set=[(X_va_aug, y_val["y_cls_48h"])], verbose=False
        )
        self.xgb_mag_24h.fit(
            X_tr_aug, y_train["y_mag_24h_log"], sample_weight=w_train, eval_set=[(X_va_aug, y_val["y_mag_24h_log"])], verbose=False
        )
        self.xgb_mag_48h.fit(
            X_tr_aug, y_train["y_mag_48h_log"], sample_weight=w_train, eval_set=[(X_va_aug, y_val["y_mag_48h_log"])], verbose=False
        )
        self.xgb_dur_24h.fit(
            X_tr_aug, y_train["y_dur_24h_log"], sample_weight=w_train, eval_set=[(X_va_aug, y_val["y_dur_24h_log"])], verbose=False
        )
        self.xgb_dur_48h.fit(
            X_tr_aug, y_train["y_dur_48h_log"], sample_weight=w_train, eval_set=[(X_va_aug, y_val["y_dur_48h_log"])], verbose=False
        )

        # Fit stacking fusion layer on validation predictions
        p24_xgb_va = self.xgb_cls_24h.predict_proba(X_va_aug)[:, 1]
        p48_xgb_va = self.xgb_cls_48h.predict_proba(X_va_aug)[:, 1]

        S24_va = np.column_stack([p24_xgb_va, lstm_val_out["prob_24h"], p24_xgb_va * lstm_val_out["prob_24h"]])
        S48_va = np.column_stack([p48_xgb_va, lstm_val_out["prob_48h"], p48_xgb_va * lstm_val_out["prob_48h"]])

        self.meta_cls_24h.fit(S24_va, y_val["y_cls_24h"])
        self.meta_cls_48h.fit(S48_va, y_val["y_cls_48h"])

    def predict_raw(
        self,
        X_struct: np.ndarray,
        lstm_out: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        X_aug = np.hstack([X_struct, lstm_out["emb"][:, :8]])
        p24_xgb = self.xgb_cls_24h.predict_proba(X_aug)[:, 1]
        p48_xgb = self.xgb_cls_48h.predict_proba(X_aug)[:, 1]

        S24 = np.column_stack([p24_xgb, lstm_out["prob_24h"], p24_xgb * lstm_out["prob_24h"]])
        S48 = np.column_stack([p48_xgb, lstm_out["prob_48h"], p48_xgb * lstm_out["prob_48h"]])

        prob_24 = self.meta_cls_24h.predict_proba(S24)[:, 1]
        prob_48 = np.maximum(self.meta_cls_48h.predict_proba(S48)[:, 1], prob_24)

        a_m = self.fusion_alpha_mag
        a_d = self.fusion_alpha_dur

        mag_24_log = a_m * self.xgb_mag_24h.predict(X_aug) + (1.0 - a_m) * lstm_out["mag_24h_log"]
        mag_48_log = np.maximum(
            a_m * self.xgb_mag_48h.predict(X_aug) + (1.0 - a_m) * lstm_out["mag_48h_log"],
            mag_24_log,
        )
        dur_24_log = a_d * self.xgb_dur_24h.predict(X_aug) + (1.0 - a_d) * lstm_out["dur_24h_log"]
        dur_48_log = np.maximum(
            a_d * self.xgb_dur_48h.predict(X_aug) + (1.0 - a_d) * lstm_out["dur_48h_log"],
            dur_24_log,
        )

        return {
            "prob_24h": prob_24,
            "prob_48h": prob_48,
            "mag_24h_log": mag_24_log,
            "mag_48h_log": mag_48_log,
            "dur_24h_log": dur_24_log,
            "dur_48h_log": dur_48_log,
            "xgb_p24": p24_xgb,
            "xgb_p48": p48_xgb,
        }
