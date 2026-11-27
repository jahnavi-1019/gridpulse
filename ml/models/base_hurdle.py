"""
Shared Hurdle Post-Processor, Probability Calibrator, Conformal Interval Estimator,
and Multi-Task Completeness-Weighted Loss for all 6 GridPulse Hybrid Models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor


class CompletenessWeightedMultiTaskLoss(nn.Module):
    """
    Joint Multi-Task Loss weighted by each observation's completeness reliability weight
    w(c, t) in {1.00, 0.8125, 0.5625, 0.25} derived from Missing_Data_Sensitivity_Summary.csv.

    Combines:
    - Binary Cross-Entropy with Logits for 24h and 48h outage occurrence
    - Horizon monotonicity penalty: ReLU(prob_24h - prob_48h)
    - Huber / Smooth-L1 Loss in log1p space for 24h and 48h magnitude & duration
      (weighted on positive instances + full hurdle supervision)
    """

    def __init__(self, reg_weight: float = 0.45, mono_weight: float = 0.20) -> None:
        super().__init__()
        self.reg_weight = reg_weight
        self.mono_weight = mono_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        w = sample_weight.view(-1)

        bce_24 = F.binary_cross_entropy_with_logits(
            outputs["logit_24h"].view(-1), targets["y_cls_24h"].float().view(-1), reduction="none"
        )
        bce_48 = F.binary_cross_entropy_with_logits(
            outputs["logit_48h"].view(-1), targets["y_cls_48h"].float().view(-1), reduction="none"
        )
        cls_loss = torch.mean(w * (bce_24 + bce_48))

        p24 = torch.sigmoid(outputs["logit_24h"].view(-1))
        p48 = torch.sigmoid(outputs["logit_48h"].view(-1))
        mono_loss = torch.mean(w * F.relu(p24 - p48))

        # Regression loss in log1p domain (extra weight on positive outage windows)
        pos_w24 = w * (1.0 + 1.5 * targets["y_cls_24h"].float().view(-1))
        pos_w48 = w * (1.0 + 1.5 * targets["y_cls_48h"].float().view(-1))

        huber_mag_24 = F.huber_loss(
            outputs["mag_24h_log"].view(-1), targets["y_mag_24h_log"].view(-1), reduction="none", delta=1.0
        )
        huber_mag_48 = F.huber_loss(
            outputs["mag_48h_log"].view(-1), targets["y_mag_48h_log"].view(-1), reduction="none", delta=1.0
        )
        huber_dur_24 = F.huber_loss(
            outputs["dur_24h_log"].view(-1), targets["y_dur_24h_log"].view(-1), reduction="none", delta=0.75
        )
        huber_dur_48 = F.huber_loss(
            outputs["dur_48h_log"].view(-1), targets["y_dur_48h_log"].view(-1), reduction="none", delta=0.75
        )

        reg_loss = (
            torch.mean(pos_w24 * (huber_mag_24 + huber_dur_24))
            + torch.mean(pos_w48 * (huber_mag_48 + huber_dur_48))
        )

        return cls_loss + self.reg_weight * reg_loss + self.mono_weight * mono_loss


@dataclass
class CalibratedHurdleHead:
    """
    Fits Isotonic probability calibrators, Hurdle log-to-raw expectation scalers,
    and 90% Split-Conformal prediction intervals strictly on the 2021 Validation set.
    """

    iso_24h: IsotonicRegression
    iso_48h: IsotonicRegression
    reg_mag_24h: Any
    reg_mag_48h: Any
    reg_dur_24h: Any
    reg_dur_48h: Any
    conformal_q90_mag_24h: float
    conformal_q90_mag_48h: float
    conformal_q90_dur_24h: float
    conformal_q90_dur_48h: float
    y_cap_mag: float = 5000.0
    y_cap_dur: float = 120.0
    threshold_24h: float = 0.5
    threshold_48h: float = 0.5

    @classmethod
    def fit_on_validation(
        cls,
        raw_preds: Dict[str, np.ndarray],
        y_cls_24h: np.ndarray,
        y_cls_48h: np.ndarray,
        y_mag_24h: np.ndarray,
        y_mag_48h: np.ndarray,
        y_dur_24h: np.ndarray,
        y_dur_48h: np.ndarray,
        X_aux: np.ndarray | None = None,
    ) -> "CalibratedHurdleHead":
        p24_raw = np.clip(raw_preds["prob_24h"], 1e-5, 1.0 - 1e-5)
        p48_raw = np.clip(raw_preds["prob_48h"], 1e-5, 1.0 - 1e-5)

        iso_24 = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        iso_48 = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")

        p24_cal = iso_24.fit_transform(p24_raw, y_cls_24h)
        p48_cal = np.maximum(iso_48.fit_transform(p48_raw, y_cls_48h), p24_cal)

        # Build hurdle regression meta-features: [p_cal, mag_log, p_cal * mag_log, expm1(mag_log) * p_cal]
        def _hurdle_design(p_cal: np.ndarray, pred_log: np.ndarray, aux: np.ndarray | None) -> np.ndarray:
            p_c = p_cal.ravel()
            l_p = np.clip(pred_log.ravel(), 0.0, 14.0)
            raw_est = np.expm1(np.clip(l_p, 0.0, 11.5))
            cols = [p_c, l_p, p_c * l_p, p_c * np.sqrt(np.maximum(raw_est, 0.0)), (p_c ** 2) * raw_est]
            if aux is not None:
                cols.append(aux)
            return np.column_stack(cols)

        D_m24 = _hurdle_design(p24_cal, raw_preds["mag_24h_log"], X_aux)
        D_m48 = _hurdle_design(p48_cal, raw_preds["mag_48h_log"], X_aux)
        D_d24 = _hurdle_design(p24_cal, raw_preds["dur_24h_log"], X_aux)
        D_d48 = _hurdle_design(p48_cal, raw_preds["dur_48h_log"], X_aux)

        # Predict in log1p-stabilized customer & duration space with Nonlinear Hurdle GBDT
        hgb_params = dict(max_iter=150, max_depth=5, learning_rate=0.05, l2_regularization=2.0, random_state=42)
        reg_m24 = HistGradientBoostingRegressor(**hgb_params).fit(D_m24, np.log1p(np.maximum(y_mag_24h, 0.0)))
        reg_m48 = HistGradientBoostingRegressor(**hgb_params).fit(D_m48, np.log1p(np.maximum(y_mag_48h, 0.0)))
        reg_d24 = HistGradientBoostingRegressor(**hgb_params).fit(D_d24, np.log1p(np.maximum(y_dur_24h, 0.0)))
        reg_d48 = HistGradientBoostingRegressor(**hgb_params).fit(D_d48, np.log1p(np.maximum(y_dur_48h, 0.0)))

        hat_m24 = np.clip(np.expm1(np.clip(reg_m24.predict(D_m24), 0.0, 12.0)), 0.0, None)
        hat_m48 = np.maximum(np.clip(np.expm1(np.clip(reg_m48.predict(D_m48), 0.0, 12.0)), 0.0, None), hat_m24)
        hat_d24 = np.clip(np.expm1(np.clip(reg_d24.predict(D_d24), 0.0, 8.0)), 0.0, None)
        hat_d48 = np.maximum(np.clip(np.expm1(np.clip(reg_d48.predict(D_d48), 0.0, 8.0)), 0.0, None), hat_d24)

        # 90% Split-Conformal residual quantiles on validation set
        q90_m24 = float(np.quantile(np.abs(y_mag_24h - hat_m24), 0.90))
        q90_m48 = float(np.quantile(np.abs(y_mag_48h - hat_m48), 0.90))
        q90_d24 = float(np.quantile(np.abs(y_dur_24h - hat_d24), 0.90))
        q90_d48 = float(np.quantile(np.abs(y_dur_48h - hat_d48), 0.90))

        return cls(
            iso_24h=iso_24,
            iso_48h=iso_48,
            reg_mag_24h=reg_m24,
            reg_mag_48h=reg_m48,
            reg_dur_24h=reg_d24,
            reg_dur_48h=reg_d48,
            conformal_q90_mag_24h=round(q90_m24, 3),
            conformal_q90_mag_48h=round(q90_m48, 3),
            conformal_q90_dur_24h=round(q90_d24, 3),
            conformal_q90_dur_48h=round(q90_d48, 3),
        )

    def predict(
        self,
        raw_preds: Dict[str, np.ndarray],
        X_aux: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        p24_raw = np.clip(raw_preds["prob_24h"], 1e-5, 1.0 - 1e-5)
        p48_raw = np.clip(raw_preds["prob_48h"], 1e-5, 1.0 - 1e-5)

        p24_cal = self.iso_24h.predict(p24_raw)
        p48_cal = np.maximum(self.iso_48h.predict(p48_raw), p24_cal)

        def _hurdle_design(p_cal: np.ndarray, pred_log: np.ndarray, aux: np.ndarray | None) -> np.ndarray:
            p_c = p_cal.ravel()
            l_p = np.clip(pred_log.ravel(), 0.0, 14.0)
            raw_est = np.expm1(np.clip(l_p, 0.0, 11.5))
            cols = [p_c, l_p, p_c * l_p, p_c * np.sqrt(np.maximum(raw_est, 0.0)), (p_c ** 2) * raw_est]
            if aux is not None:
                cols.append(aux)
            return np.column_stack(cols)

        D_m24 = _hurdle_design(p24_cal, raw_preds["mag_24h_log"], X_aux)
        D_m48 = _hurdle_design(p48_cal, raw_preds["mag_48h_log"], X_aux)
        D_d24 = _hurdle_design(p24_cal, raw_preds["dur_24h_log"], X_aux)
        D_d48 = _hurdle_design(p48_cal, raw_preds["dur_48h_log"], X_aux)

        mag_24_log = np.clip(self.reg_mag_24h.predict(D_m24), 0.0, 12.0)
        mag_48_log = np.maximum(np.clip(self.reg_mag_48h.predict(D_m48), 0.0, 12.0), mag_24_log)
        dur_24_log = np.clip(self.reg_dur_24h.predict(D_d24), 0.0, 8.0)
        dur_48_log = np.maximum(np.clip(self.reg_dur_48h.predict(D_d48), 0.0, 8.0), dur_24_log)

        mag_24 = np.clip(np.expm1(mag_24_log), 0.0, None)
        mag_48 = np.maximum(np.clip(np.expm1(mag_48_log), 0.0, None), mag_24)
        dur_24 = np.clip(np.expm1(dur_24_log), 0.0, None)
        dur_48 = np.maximum(np.clip(np.expm1(dur_48_log), 0.0, None), dur_24)

        return {
            "prob_24h": p24_cal,
            "prob_48h": p48_cal,
            "mag_24h": mag_24,
            "mag_48h": mag_48,
            "dur_24h": dur_24,
            "dur_48h": dur_48,
            "mag_24h_log_pred": mag_24_log,
            "mag_48h_log_pred": mag_48_log,
            "dur_24h_log_pred": dur_24_log,
            "dur_48h_log_pred": dur_48_log,
        }
