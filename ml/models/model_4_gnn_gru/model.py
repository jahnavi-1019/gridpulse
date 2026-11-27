"""
MODEL 4: Graph Neural Network (GNN) + GRU Hybrid Architecture.

- Represents all 3,010 contiguous US counties as graph nodes.
- Uses the Queen-contiguity physical county boundary graph + WFO weather-corridor
  graph constructed from cb_2022_us_county_500k.shp (26,185 directed edges).
- PyTorch Geometric GraphSAGE (SAGEConv) + GCNConv layers capture multi-hop spatial
  relationships between neighbouring counties.
- 2-layer Gated Recurrent Unit (GRU) learns temporal outage escalation patterns
  conditioned on each county's spatial GNN node embedding.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv


class SpatialGNNGRUNet(nn.Module):
    """
    Model 4: PyTorch Geometric GraphSAGE/GCN + GRU Spatiotemporal Network.
    """

    def __init__(
        self,
        node_feat_dim: int = 11,
        seq_in_dim: int = 9,
        spatial_ctx_dim: int = 9,
        tab_in_dim: int = 53,
        gnn_hidden: int = 48,
        gru_hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # 2-hop PyTorch Geometric message passing over the 3,010-node county graph
        self.sage1 = SAGEConv(node_feat_dim, gnn_hidden)
        self.gcn2 = GCNConv(gnn_hidden, gnn_hidden)
        self.gnn_norm = nn.LayerNorm(gnn_hidden)

        # Dynamic neighborhood spillover projector
        self.spatial_dyn_proj = nn.Sequential(
            nn.Linear(spatial_ctx_dim + gnn_hidden, gnn_hidden),
            nn.LayerNorm(gnn_hidden),
            nn.SiLU(),
        )

        # Temporal GRU conditioned on spatial GNN context at every time step
        self.gru = nn.GRU(
            input_size=seq_in_dim + gnn_hidden,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        self.tab_proj = nn.Sequential(
            nn.Linear(tab_in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(gru_hidden + gnn_hidden + 64, 64),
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

    def encode_county_graph(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        h = F.silu(self.sage1(node_features, edge_index))
        h = F.silu(self.gcn2(h, edge_index, edge_weight=edge_weight))
        return self.gnn_norm(h)  # (N_nodes=3010, gnn_hidden)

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
        # 1. Propagate spatial information across the US county graph
        all_node_embs = self.encode_county_graph(node_features, edge_index, edge_weight)
        batch_gnn_emb = all_node_embs[node_idx]  # (B, gnn_hidden)

        # 2. Fuse static multi-hop graph embedding with dynamic neighbor outage/weather spillover
        spatial_state = self.spatial_dyn_proj(
            torch.cat([x_spatial_ctx, batch_gnn_emb], dim=-1)
        )  # (B, gnn_hidden)

        # 3. Expand spatial context across T=12 sequence steps and feed GRU
        x_seq = torch.cat([x_seq_outage, x_seq_weather], dim=-1)  # (B, T, 9)
        T = x_seq.size(1)
        spatial_expanded = spatial_state.unsqueeze(1).expand(-1, T, -1)
        gru_in = torch.cat([x_seq, spatial_expanded], dim=-1)
        _, h_n = self.gru(gru_in)
        gru_ctx = h_n[-1]  # (B, gru_hidden)

        tab_ctx = self.tab_proj(x_tab)
        joint = self.fusion_head(torch.cat([gru_ctx, spatial_state, tab_ctx], dim=-1))

        l24 = self.head_logit_24h(joint)
        l48 = l24 + F.softplus(self.head_logit_48h(joint))
        m24 = F.softplus(self.head_mag_24h(joint))
        m48 = m24 + F.softplus(self.head_mag_48h(joint))
        d24 = F.softplus(self.head_dur_24h(joint))
        d48 = d24 + F.softplus(self.head_dur_48h(joint))

        return {
            "emb": joint,
            "logit_24h": l24,
            "logit_48h": l48,
            "mag_24h_log": m24,
            "mag_48h_log": m48,
            "dur_24h_log": d24,
            "dur_48h_log": d48,
        }
