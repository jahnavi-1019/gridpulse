"""
MODEL 6: Weather-Aware Multimodal CNN + BiLSTM + GNN + Cross-Modal Attention.

Multimodal architecture with three specialized processing streams:
1. Outage Processing Branch: Dedicated 1D-CNN + BiLSTM encoding the 4-channel
   historical outage trajectory (X_seq_outage).
2. Weather Processing Branch: Dedicated 1D-CNN + BiLSTM encoding the 5-channel
   NWS VTEC weather warning stream (X_seq_weather).
3. Spatial Processing Branch: PyTorch Geometric GraphSAGE + GCN over the 3,010-node
   US county graph fused with dynamic neighbouring-county spillover features.
4. Cross-Modal Multi-Head Attention Fusion: Weather and Spatial representations query
   the Outage sequence representation, feeding multi-task prediction heads for 24h & 48h
   occurrence, magnitude, and duration.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv


class ModalityCNNBiLSTMBranch(nn.Module):
    """Dedicated 1D-CNN + BiLSTM encoder for a single temporal modality stream."""

    def __init__(
        self,
        in_channels: int,
        cnn_dim: int = 32,
        lstm_hidden: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, cnn_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cnn_dim, cnn_dim, kernel_size=5, padding=2)
        self.norm = nn.LayerNorm(cnn_dim)
        self.dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            input_size=cnn_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, C)
        h = F.silu(self.conv1(x_seq.transpose(1, 2)))
        h = F.silu(self.conv2(h)).transpose(1, 2)  # (B, T, cnn_dim)
        h = self.dropout(self.norm(h))
        seq_out, _ = self.bilstm(h)  # (B, T, lstm_hidden * 2)
        return seq_out


class WeatherAwareMultimodalHybridNet(nn.Module):
    """
    Model 6: Weather-Aware Multimodal CNN + BiLSTM + GNN + Cross-Modal Attention Network.
    """

    def __init__(
        self,
        node_feat_dim: int = 11,
        outage_seq_dim: int = 4,
        weather_seq_dim: int = 5,
        spatial_ctx_dim: int = 9,
        tab_in_dim: int = 53,
        d_model: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # Branch 1: Outage Processing Branch (CNN + BiLSTM -> d_model=64)
        self.outage_branch = ModalityCNNBiLSTMBranch(
            in_channels=outage_seq_dim,
            cnn_dim=32,
            lstm_hidden=d_model // 2,
            dropout=dropout,
        )

        # Branch 2: Weather Processing Branch (CNN + BiLSTM -> d_model=64)
        self.weather_branch = ModalityCNNBiLSTMBranch(
            in_channels=weather_seq_dim,
            cnn_dim=32,
            lstm_hidden=d_model // 2,
            dropout=dropout,
        )

        # Branch 3: Spatial Graph Processing Branch (PyG SAGEConv + GCNConv)
        self.gnn_sage = SAGEConv(node_feat_dim, d_model)
        self.gnn_gcn = GCNConv(d_model, d_model)
        self.spatial_branch_proj = nn.Sequential(
            nn.Linear(d_model + spatial_ctx_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Cross-Modal Attention: Weather stream queries Outage stream
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d_model)

        # Tabular context encoder
        self.tab_branch = nn.Sequential(
            nn.Linear(tab_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # Attention-based Modality Gating & Fusion Layer
        self.modality_gate = nn.Sequential(
            nn.Linear(d_model * 4, 4),
            nn.Softmax(dim=-1),
        )
        self.fusion_trunk = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Multi-Task Prediction Heads
        self.head_logit_24h = nn.Linear(d_model, 1)
        self.head_logit_48h = nn.Linear(d_model, 1)
        self.head_mag_24h = nn.Linear(d_model, 1)
        self.head_mag_48h = nn.Linear(d_model, 1)
        self.head_dur_24h = nn.Linear(d_model, 1)
        self.head_dur_48h = nn.Linear(d_model, 1)

    def encode_spatial_graph(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        h = F.silu(self.gnn_sage(node_features, edge_index))
        return F.silu(self.gnn_gcn(h, edge_index, edge_weight=edge_weight))

    def forward(
        self,
        x_seq_outage: torch.Tensor,
        x_seq_weather: torch.Tensor,
        x_spatial_ctx: torch.Tensor,
        x_tab: torch.Tensor,
        node_idx: torch.Tensor,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # 1. Outage branch sequence encoding
        h_outage_seq = self.outage_branch(x_seq_outage)  # (B, T, 64)

        # 2. Weather branch sequence encoding
        h_weather_seq = self.weather_branch(x_seq_weather)  # (B, T, 64)

        # 3. Cross-Modal Attention (Weather queries Outage)
        cross_out, cross_weights = self.cross_attn(
            query=h_weather_seq,
            key=h_outage_seq,
            value=h_outage_seq,
        )
        h_cross = self.cross_norm(h_outage_seq + cross_out)[:, -1, :]  # (B, 64)
        h_weather_pool = h_weather_seq.mean(dim=1)  # (B, 64)

        # 4. Spatial GNN branch encoding
        graph_embs = self.encode_spatial_graph(node_features, edge_index, edge_weight)
        h_spatial = self.spatial_branch_proj(
            torch.cat([graph_embs[node_idx], x_spatial_ctx], dim=-1)
        )  # (B, 64)

        # 5. Structured context
        h_tab = self.tab_branch(x_tab)  # (B, 64)

        # 6. Attention-based Modality Fusion
        concat_all = torch.cat([h_cross, h_weather_pool, h_spatial, h_tab], dim=-1)
        gates = self.modality_gate(concat_all)  # (B, 4)
        gated_concat = torch.cat(
            [
                gates[:, 0:1] * h_cross,
                gates[:, 1:2] * h_weather_pool,
                gates[:, 2:3] * h_spatial,
                gates[:, 3:4] * h_tab,
            ],
            dim=-1,
        )
        joint = self.fusion_trunk(concat_all + gated_concat)

        l24 = self.head_logit_24h(joint)
        l48 = l24 + F.softplus(self.head_logit_48h(joint))
        m24 = F.softplus(self.head_mag_24h(joint))
        m48 = m24 + F.softplus(self.head_mag_48h(joint))
        d24 = F.softplus(self.head_dur_24h(joint))
        d48 = d24 + F.softplus(self.head_dur_48h(joint))

        return {
            "emb": joint,
            "modality_gates": gates,
            "cross_attn_weights": cross_weights,
            "logit_24h": l24,
            "logit_48h": l48,
            "mag_24h_log": m24,
            "mag_48h_log": m48,
            "dur_24h_log": d24,
            "dur_48h_log": d48,
        }
