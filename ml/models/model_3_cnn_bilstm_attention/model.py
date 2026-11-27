"""
MODEL 3: Multi-Scale CNN + BiLSTM + Temporal Attention Hybrid Architecture.

- Multi-Scale 1D-CNN bank (kernel sizes 3, 5, 7) extracts local temporal patterns.
- Bidirectional LSTM (BiLSTM) learns historical sequence representations.
- Multi-Head Additive Temporal Attention identifies critical historical periods.
- Multi-task prediction heads produce 24h and 48h occurrence, magnitude, and duration.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAdditiveAttention(nn.Module):
    """Learns attention weights over historical time steps T."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim // 2)
        self.v = nn.Linear(hidden_dim // 2, 1, bias=False)

    def forward(self, seq_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq_h: (B, T, H)
        scores = self.v(torch.tanh(self.W(seq_h)))  # (B, T, 1)
        attn_weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        context = torch.sum(attn_weights * seq_h, dim=1)  # (B, H)
        return context, attn_weights.squeeze(-1)


class CNNBiLSTMAttentionNet(nn.Module):
    """
    Model 3: Multi-Scale 1D-CNN + BiLSTM + Temporal Attention Network.
    """

    def __init__(
        self,
        seq_in_dim: int = 9,
        tab_in_dim: int = 53,
        cnn_channels: int = 32,
        lstm_hidden: int = 48,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # Multi-scale 1D convolutional filter bank
        self.conv_k3 = nn.Conv1d(seq_in_dim, cnn_channels, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(seq_in_dim, cnn_channels, kernel_size=5, padding=2)
        self.conv_k7 = nn.Conv1d(seq_in_dim, cnn_channels, kernel_size=7, padding=3)
        self.conv_norm = nn.LayerNorm(cnn_channels * 3)
        self.dropout = nn.Dropout(dropout)

        # Bidirectional LSTM over multi-scale CNN features
        self.bilstm = nn.LSTM(
            input_size=cnn_channels * 3,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attention = TemporalAdditiveAttention(lstm_hidden * 2)

        # Structured feature residual encoder
        self.tab_encoder = nn.Sequential(
            nn.Linear(tab_in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )

        self.joint_trunk = nn.Sequential(
            nn.Linear(lstm_hidden * 2 + 64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.head_logit_24h = nn.Linear(64, 1)
        self.head_logit_48h = nn.Linear(64, 1)
        self.head_mag_24h = nn.Linear(64, 1)
        self.head_mag_48h = nn.Linear(64, 1)
        self.head_dur_24h = nn.Linear(64, 1)
        self.head_dur_48h = nn.Linear(64, 1)

    def forward(
        self,
        x_seq_outage: torch.Tensor,
        x_seq_weather: torch.Tensor,
        x_tab: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x_seq = torch.cat([x_seq_outage, x_seq_weather], dim=-1)  # (B, T, 9)
        x_c = x_seq.transpose(1, 2)  # (B, 9, T)

        c3 = F.silu(self.conv_k3(x_c))
        c5 = F.silu(self.conv_k5(x_c))
        c7 = F.silu(self.conv_k7(x_c))
        cnn_multi = torch.cat([c3, c5, c7], dim=1).transpose(1, 2)  # (B, T, 96)
        cnn_multi = self.dropout(self.conv_norm(cnn_multi))

        bilstm_out, _ = self.bilstm(cnn_multi)  # (B, T, 96)
        attended_ctx, attn_weights = self.attention(bilstm_out)  # (B, 96)

        tab_ctx = self.tab_encoder(x_tab)  # (B, 64)
        joint = self.joint_trunk(torch.cat([attended_ctx, tab_ctx], dim=-1))

        l24 = self.head_logit_24h(joint)
        l48 = l24 + F.softplus(self.head_logit_48h(joint))
        m24 = F.softplus(self.head_mag_24h(joint))
        m48 = m24 + F.softplus(self.head_mag_48h(joint))
        d24 = F.softplus(self.head_dur_24h(joint))
        d48 = d24 + F.softplus(self.head_dur_48h(joint))

        return {
            "emb": joint,
            "attn_weights": attn_weights,
            "logit_24h": l24,
            "logit_48h": l48,
            "mag_24h_log": m24,
            "mag_48h_log": m48,
            "dur_24h_log": d24,
            "dur_48h_log": d48,
        }
