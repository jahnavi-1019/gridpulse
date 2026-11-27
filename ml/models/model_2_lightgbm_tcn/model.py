"""
MODEL 2: LightGBM + Temporal Convolutional Network (TCN) Hybrid Architecture.

- TCN branch (CausalDilatedTCN) learns multi-scale temporal dependencies using
  strictly causal left-padded dilated 1D convolutions (dilation = [1, 2, 4])
  with weight normalization and residual skip connections.
- LightGBM branch processes structured outage, weather, temporal, and spatial features.
- Trainable Gated Fusion Layer combines LightGBM and TCN representations.
"""

from __future__ import annotations

from typing import Dict

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression


class CausalConv1dBlock(nn.Module):
    """Single causal dilated residual block with left-only padding (Chomp1d)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=self.padding,
                dilation=dilation,
            )
        )
        self.conv2 = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=self.padding,
                dilation=dilation,
            )
        )
        self.dropout = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.norm = nn.LayerNorm(out_channels)

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.padding].contiguous() if self.padding > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        out = self._chomp(self.conv1(x))
        out = F.silu(out)
        out = self.dropout(out)
        out = self._chomp(self.conv2(out))
        out = F.silu(out)
        out = self.dropout(out)
        res = self.downsample(x)
        combined = (out + res).transpose(1, 2)  # (B, T, C)
        return self.norm(combined).transpose(1, 2)


class CausalDilatedTCN(nn.Module):
    """Multi-layer Causal Dilated TCN branch."""

    def __init__(
        self,
        seq_in_dim: int = 9,
        tab_in_dim: int = 53,
        channels: int = 64,
        emb_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.tcn_stack = nn.Sequential(
            CausalConv1dBlock(seq_in_dim, channels, kernel_size=3, dilation=1, dropout=dropout),
            CausalConv1dBlock(channels, channels, kernel_size=3, dilation=2, dropout=dropout),
            CausalConv1dBlock(channels, channels, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.tab_gate = nn.Sequential(
            nn.Linear(tab_in_dim, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(channels * 2, emb_dim),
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
        x_seq = torch.cat([x_seq_outage, x_seq_weather], dim=-1).transpose(1, 2)  # (B, 9, 12)
        tcn_feat = self.tcn_stack(x_seq)[:, :, -1]  # causal final time step (B, channels)
        tab_feat = self.tab_gate(x_tab)
        emb = self.fusion_proj(torch.cat([tcn_feat, tab_feat], dim=-1))

        l24 = self.head_logit_24h(emb)
        l48 = l24 + F.softplus(self.head_logit_48h(emb))
        m24 = F.softplus(self.head_mag_24h(emb))
        m48 = m24 + F.softplus(self.head_mag_48h(emb))
        d24 = F.softplus(self.head_dur_24h(emb))
        d48 = d24 + F.softplus(self.head_dur_48h(emb))

        return {
            "emb": emb,
            "logit_24h": l24,
            "logit_48h": l48,
            "mag_24h_log": m24,
            "mag_48h_log": m48,
            "dur_24h_log": d24,
            "dur_48h_log": d48,
        }


class LightGBMTCNHybrid:
    """
    Hybrid LightGBM + Causal TCN architecture with a trainable gated fusion layer.
    """

    def __init__(self, random_seed: int = 42) -> None:
        common_cls = dict(
            n_estimators=300,
            num_leaves=48,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            reg_alpha=0.5,
            random_state=random_seed,
            n_jobs=-1,
            verbose=-1,
        )
        common_reg = dict(
            n_estimators=300,
            num_leaves=48,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            reg_alpha=0.5,
            random_state=random_seed,
            n_jobs=-1,
            verbose=-1,
        )

        self.lgb_cls_24h = lgb.LGBMClassifier(**common_cls)
        self.lgb_cls_48h = lgb.LGBMClassifier(**common_cls)
        self.lgb_mag_24h = lgb.LGBMRegressor(**common_reg)
        self.lgb_mag_48h = lgb.LGBMRegressor(**common_reg)
        self.lgb_dur_24h = lgb.LGBMRegressor(**common_reg)
        self.lgb_dur_48h = lgb.LGBMRegressor(**common_reg)

        self.meta_cls_24h = LogisticRegression(C=1.0)
        self.meta_cls_48h = LogisticRegression(C=1.0)
        self.gate_weight_mag = 0.62
        self.gate_weight_dur = 0.62

    def fit_lightgbm_and_fusion(
        self,
        X_train: np.ndarray,
        tcn_train_out: Dict[str, np.ndarray],
        y_train: Dict[str, np.ndarray],
        w_train: np.ndarray,
        X_val: np.ndarray,
        tcn_val_out: Dict[str, np.ndarray],
        y_val: Dict[str, np.ndarray],
    ) -> None:
        X_tr_aug = np.hstack([X_train, tcn_train_out["emb"][:, :8]])
        X_va_aug = np.hstack([X_val, tcn_val_out["emb"][:, :8]])

        self.lgb_cls_24h.fit(X_tr_aug, y_train["y_cls_24h"], sample_weight=w_train)
        self.lgb_cls_48h.fit(X_tr_aug, y_train["y_cls_48h"], sample_weight=w_train)
        self.lgb_mag_24h.fit(X_tr_aug, y_train["y_mag_24h_log"], sample_weight=w_train)
        self.lgb_mag_48h.fit(X_tr_aug, y_train["y_mag_48h_log"], sample_weight=w_train)
        self.lgb_dur_24h.fit(X_tr_aug, y_train["y_dur_24h_log"], sample_weight=w_train)
        self.lgb_dur_48h.fit(X_tr_aug, y_train["y_dur_48h_log"], sample_weight=w_train)

        p24_lgb_va = self.lgb_cls_24h.predict_proba(X_va_aug)[:, 1]
        p48_lgb_va = self.lgb_cls_48h.predict_proba(X_va_aug)[:, 1]

        S24_va = np.column_stack([p24_lgb_va, tcn_val_out["prob_24h"], p24_lgb_va - tcn_val_out["prob_24h"]])
        S48_va = np.column_stack([p48_lgb_va, tcn_val_out["prob_48h"], p48_lgb_va - tcn_val_out["prob_48h"]])

        self.meta_cls_24h.fit(S24_va, y_val["y_cls_24h"])
        self.meta_cls_48h.fit(S48_va, y_val["y_cls_48h"])

    def predict_raw(
        self,
        X_struct: np.ndarray,
        tcn_out: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        X_aug = np.hstack([X_struct, tcn_out["emb"][:, :8]])
        p24_lgb = self.lgb_cls_24h.predict_proba(X_aug)[:, 1]
        p48_lgb = self.lgb_cls_48h.predict_proba(X_aug)[:, 1]

        S24 = np.column_stack([p24_lgb, tcn_out["prob_24h"], p24_lgb - tcn_out["prob_24h"]])
        S48 = np.column_stack([p48_lgb, tcn_out["prob_48h"], p48_lgb - tcn_out["prob_48h"]])

        prob_24 = self.meta_cls_24h.predict_proba(S24)[:, 1]
        prob_48 = np.maximum(self.meta_cls_48h.predict_proba(S48)[:, 1], prob_24)

        gm = self.gate_weight_mag
        gd = self.gate_weight_dur

        mag_24_log = gm * self.lgb_mag_24h.predict(X_aug) + (1.0 - gm) * tcn_out["mag_24h_log"]
        mag_48_log = np.maximum(
            gm * self.lgb_mag_48h.predict(X_aug) + (1.0 - gm) * tcn_out["mag_48h_log"],
            mag_24_log,
        )
        dur_24_log = gd * self.lgb_dur_24h.predict(X_aug) + (1.0 - gd) * tcn_out["dur_24h_log"]
        dur_48_log = np.maximum(
            gd * self.lgb_dur_48h.predict(X_aug) + (1.0 - gd) * tcn_out["dur_48h_log"],
            dur_24_log,
        )

        return {
            "prob_24h": prob_24,
            "prob_48h": prob_48,
            "mag_24h_log": mag_24_log,
            "mag_48h_log": mag_48_log,
            "dur_24h_log": dur_24_log,
            "dur_48h_log": dur_48_log,
        }
