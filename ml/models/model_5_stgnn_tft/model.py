"""
MODEL 5: Spatiotemporal GNN + Temporal Fusion Transformer (ST-GNN + TFT).

- Spatial GNN Branch: PyTorch Geometric Graph Attention Network (GATv2Conv)
  over the US county adjacency & WFO corridor graph PLUS a learned Self-Adaptive
  Node Embedding capturing latent regional transmission dependencies.
- Temporal Fusion Transformer (TFT) Branch:
  1. Gated Residual Networks (GRN) with Gated Linear Units (GLU) and LayerNorm.
  2. Variable Selection Networks (VSN) computing interpretable softmax importance
     weights over Static County Covariates, Historical Outage/Weather Inputs,
     and Known-Future Calendar & Warning-Persistence Inputs.
  3. Static Enrichment & Sequence LSTM Encoder.
  4. Interpretable Multi-Head Temporal Self-Attention.
  5. Multi-horizon 24h and 48h occurrence, magnitude, and duration heads.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class GatedResidualNetwork(nn.Module):
    """Canonical TFT Gated Residual Network (GRN) with optional context enrichment."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        context_dim: int | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ctx_proj = (
            nn.Linear(context_dim, hidden_dim, bias=False)
            if context_dim is not None
            else None
        )
        self.fc2 = nn.Linear(hidden_dim, out_dim * 2)  # for GLU
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.fc1(x)
        if self.ctx_proj is not None and context is not None:
            if h.dim() == 3 and context.dim() == 2:
                h = h + self.ctx_proj(context).unsqueeze(1)
            else:
                h = h + self.ctx_proj(context)
        h = F.elu(h)
        h = self.dropout(self.fc2(h))
        val, gate = h.chunk(2, dim=-1)
        gated = val * torch.sigmoid(gate)
        return self.norm(self.skip(x) + gated)


class VariableSelectionNetwork(nn.Module):
    """Canonical TFT Variable Selection Network returning selected representation & feature weights."""

    def __init__(self, num_vars: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.num_vars = num_vars
        self.hidden_dim = hidden_dim
        self.var_projs = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(num_vars)])
        self.weight_grn = GatedResidualNetwork(num_vars, hidden_dim, num_vars, dropout=dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (..., num_vars)
        weights = torch.softmax(self.weight_grn(x), dim=-1)  # (..., num_vars)
        var_embs = torch.stack(
            [F.silu(proj(x[..., i : i + 1])) for i, proj in enumerate(self.var_projs)],
            dim=-2,
        )  # (..., num_vars, hidden_dim)
        selected = torch.sum(weights.unsqueeze(-1) * var_embs, dim=-2)  # (..., hidden_dim)
        return selected, weights


class STGNN_TFT_Net(nn.Module):
    """
    Model 5: Spatiotemporal Graph Attention Network (GATv2) + Temporal Fusion Transformer (TFT).
    """

    def __init__(
        self,
        num_nodes: int = 3010,
        node_feat_dim: int = 11,
        seq_in_dim: int = 9,
        spatial_ctx_dim: int = 9,
        known_future_dim: int = 8,
        tab_in_dim: int = 53,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # 1. Spatiotemporal Graph Attention Branch (GATv2Conv + Self-Adaptive Node Embedding)
        self.gat1 = GATv2Conv(node_feat_dim, d_model // 2, heads=2, concat=True, dropout=dropout)
        self.gat2 = GATv2Conv(d_model, d_model, heads=1, concat=False, dropout=dropout)
        self.adaptive_node_emb = nn.Embedding(num_nodes, d_model)
        self.spatial_grn = GatedResidualNetwork(
            d_model + spatial_ctx_dim, d_model, d_model, dropout=dropout
        )

        # 2. TFT Variable Selection Networks
        self.hist_vsn = VariableSelectionNetwork(seq_in_dim, d_model, dropout=dropout)
        self.future_vsn = VariableSelectionNetwork(known_future_dim, d_model, dropout=dropout)
        self.static_grn = GatedResidualNetwork(tab_in_dim, d_model, d_model, dropout=dropout)

        # 3. TFT Sequence Encoder + Static Enrichment
        self.seq_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.enrichment_grn = GatedResidualNetwork(
            d_model, d_model, d_model, context_dim=d_model, dropout=dropout
        )

        # 4. Interpretable Multi-Head Self-Attention + Post-Attention GRN
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.post_attn_grn = GatedResidualNetwork(
            d_model * 3, d_model, d_model, dropout=dropout
        )

        # 5. Multi-Horizon Prediction Heads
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
    ) -> torch.Tensor:
        h = F.elu(self.gat1(node_features, edge_index))
        h = F.elu(self.gat2(h, edge_index))
        return h + self.adaptive_node_emb.weight  # (3010, d_model)

    def forward(
        self,
        x_seq_outage: torch.Tensor,
        x_seq_weather: torch.Tensor,
        x_spatial_ctx: torch.Tensor,
        x_known_future: torch.Tensor,
        x_tab: torch.Tensor,
        node_idx: torch.Tensor,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        # Spatial GATv2 node representations
        graph_embs = self.encode_spatial_graph(node_features, edge_index)
        node_emb = graph_embs[node_idx]  # (B, d_model)
        spatial_ctx = self.spatial_grn(torch.cat([node_emb, x_spatial_ctx], dim=-1))

        # Static and Known-Future Variable Selection
        static_ctx = self.static_grn(x_tab) + spatial_ctx  # (B, d_model)
        future_ctx, future_vsn_weights = self.future_vsn(x_known_future)  # (B, d_model)

        # Historical Sequence Variable Selection
        x_seq = torch.cat([x_seq_outage, x_seq_weather], dim=-1)  # (B, T=12, 9)
        hist_selected, hist_vsn_weights = self.hist_vsn(x_seq)  # (B, T, d_model)

        # Sequence encoding & static context enrichment
        lstm_out, _ = self.seq_lstm(hist_selected)
        enriched_seq = self.enrichment_grn(lstm_out + hist_selected, context=static_ctx)

        # Multi-Head Temporal Attention
        attn_out, attn_weights = self.mha(
            enriched_seq, enriched_seq, enriched_seq, need_weights=True
        )
        temporal_ctx = self.attn_norm(enriched_seq + attn_out)[:, -1, :]  # (B, d_model)

        # Fuse Spatiotemporal, Static, and Known-Future representations
        joint = self.post_attn_grn(
            torch.cat([temporal_ctx, static_ctx, future_ctx], dim=-1)
        )

        l24 = self.head_logit_24h(joint)
        l48 = l24 + F.softplus(self.head_logit_48h(joint))
        m24 = F.softplus(self.head_mag_24h(joint))
        m48 = m24 + F.softplus(self.head_mag_48h(joint))
        d24 = F.softplus(self.head_dur_24h(joint))
        d48 = d24 + F.softplus(self.head_dur_48h(joint))

        return {
            "emb": joint,
            "hist_vsn_weights": hist_vsn_weights.mean(dim=1),
            "future_vsn_weights": future_vsn_weights,
            "attn_weights": attn_weights,
            "logit_24h": l24,
            "logit_48h": l48,
            "mag_24h_log": m24,
            "mag_48h_log": m48,
            "dur_24h_log": d24,
            "dur_48h_log": d48,
        }
