"""Late Fusion GNN Baseline.

Baseline that applies independent GNN layers per modality/feature-group,
then fuses them via concatenation for the ranking head.

No cross-modal expert gating (no EDG) and no concept codebook (no DSRS).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from typing import Dict, List, Optional, Tuple


class LateFusionGNN(nn.Module):
    """Late Fusion GNN: independent GNN per feature group, late concatenation.

    Args:
        node_feature_dims: Dict mapping node_type -> list of per-modality dims.
        embed_dim: Embedding dimension.
        n_layers: Number of GNN layers.
        hidden_dim: Hidden dimension for MLP head.
    """

    def __init__(
        self,
        node_feature_dims: Dict[str, List[int]],
        embed_dim: int = 256,
        n_layers: int = 3,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.node_types = list(node_feature_dims.keys())
        self.n_modalities = max(len(dims) for dims in node_feature_dims.values())

        # Per-node-type, per-modality input projections
        self.input_projs = nn.ModuleDict()
        for ntype, dims in node_feature_dims.items():
            proj_list = nn.ModuleList()
            for dim in dims:
                proj_list.append(nn.Linear(dim, embed_dim))
            while len(proj_list) < self.n_modalities:
                proj_list.append(nn.Linear(dims[0], embed_dim))
            self.input_projs[ntype] = proj_list

        # Per-modality independent GNN layers (GraphSAGE)
        self.gnn_layers = nn.ModuleList()
        for _ in range(self.n_modalities):
            layers = nn.ModuleList()
            for _ in range(n_layers):
                layers.append(SAGEConv(embed_dim, embed_dim))
            self.gnn_layers.append(layers)

        # Late fusion: concat all modalities -> projection
        self.fusion_proj = nn.Linear(self.n_modalities * embed_dim, embed_dim)

        # Ranking head
        self.ranking_head = nn.Sequential(
            nn.Linear(3 * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        node_features: Dict[str, List[torch.Tensor]],
        edge_indices: Dict[str, torch.Tensor],
        creative_ids: torch.Tensor,
        audience_ids: torch.Tensor,
        placement_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            node_features: Dict node_type -> list of modality tensors.
            edge_indices: Dict node_type -> within-type edge index (2, E).
            creative_ids: (B,) batch creative indices.
            audience_ids: (B,) batch audience indices.
            placement_ids: (B,) batch placement indices.

        Returns:
            predictions: (B,) logit scores.
            None: Placeholder for DSRS outputs.
        """
        all_embeddings = {}

        for ntype in self.node_types:
            feats = node_features[ntype]
            ei = edge_indices.get(ntype)
            modality_embeds = []

            for m in range(self.n_modalities):
                if m < len(feats):
                    h = self.input_projs[ntype][m](feats[m])
                else:
                    h = self.input_projs[ntype][m](feats[0])

                # Apply independent GNN layers (only if within-type edges exist)
                if ei is not None and ei.size(1) > 0:
                    for gnn_layer in self.gnn_layers[m]:
                        h = F.relu(gnn_layer(h, ei))

                modality_embeds.append(h)

            # Late fusion: concatenate and project
            fused = torch.cat(modality_embeds, dim=-1)
            fused = self.fusion_proj(fused)
            all_embeddings[ntype] = fused

        # Ranking prediction
        e_c = all_embeddings["creative"][creative_ids]
        e_a = all_embeddings["audience"][audience_ids]
        e_p = all_embeddings["placement"][placement_ids]

        concat = torch.cat([e_c, e_a, e_p], dim=-1)
        preds = self.ranking_head(concat).squeeze(-1)
        return preds, None
