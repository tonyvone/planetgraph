"""Multimodal Graph Foundation Model (MGFM).

PLANET-inspired architecture combining:
  - Modality-specific encoders f_m
  - EDG layers for topology-aware cross-modal interaction
  - DSRS for discretized shared concept alignment
  - Downstream ranking head for (creative, audience, placement) triples

Architecture flow:
  1. h_v^{m,0} = f_m(x_v^m)  — modality encoders
  2. h_v^{m,L} = EDG(h_v^{m,0}, G)  — L layers of EDG
  3. q_v^m, h̃_v^m = DSRS(h_v^{m,L})  — concept assignment
  4. e_v = Fuse({h̃_v^m})  — modal fusion
  5. ŷ = σ(MLP([e_c || e_a || e_p]))  — ranking prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .edg import EDGModule
from .dsrs import DSRSModule


class ModalityEncoder(nn.Module):
    """Maps raw modality features to a shared embedding dimension.

    h_v^{m,0} = f_m(x_v^m) = ReLU(W_m x_v^m + b_m)
    """

    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FusionModule(nn.Module):
    """Fuse multi-modal reconstructed embeddings into a single vector.

    e_v = Fuse({h̃_v^m}) via attention-weighted sum.
    """

    def __init__(self, embed_dim: int, n_modalities: int):
        super().__init__()
        self.attention = nn.Linear(embed_dim, 1)
        self.n_modalities = n_modalities

    def forward(self, reconstructions: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            reconstructions: List of M tensors, each (N, d).
        Returns:
            Fused embedding (N, d).
        """
        stacked = torch.stack(reconstructions, dim=1)  # (N, M, d)
        attn_logits = self.attention(stacked).squeeze(-1)  # (N, M)
        attn_weights = F.softmax(attn_logits, dim=-1).unsqueeze(-1)  # (N, M, 1)
        fused = (attn_weights * stacked).sum(dim=1)  # (N, d)
        return fused


class RankingHead(nn.Module):
    """Downstream ranking head for (creative, audience, placement) triples.

    ŷ = σ(MLP([e_c || e_a || e_p]))
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3 * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        e_creative: torch.Tensor,
        e_audience: torch.Tensor,
        e_placement: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            e_creative: (B, d) creative embeddings.
            e_audience: (B, d) audience embeddings.
            e_placement: (B, d) placement embeddings.
        Returns:
            Prediction logits (B,).
        """
        concat = torch.cat([e_creative, e_audience, e_placement], dim=-1)
        return self.mlp(concat).squeeze(-1)


class MGFM(nn.Module):
    """Full Multimodal Graph Foundation Model.

    Args:
        node_feature_dims: Dict mapping node_type -> list of per-modality input dims.
            e.g., {"creative": [13, 26], "audience": [8], "placement": [4]}
        embed_dim: Shared embedding dimension d.
        n_layers: Number of EDG layers L.
        n_experts: Number of MoE experts K.
        n_concepts: Number of DSRS concept codes C.
        temperature: DSRS temperature τ.
        expert_hidden_dim: Hidden dim of expert MLPs.
        use_edg: Whether to use EDG (for ablation).
        use_dsrs: Whether to use DSRS (for ablation).
    """

    def __init__(
        self,
        node_feature_dims: Dict[str, List[int]],
        embed_dim: int = 256,
        n_layers: int = 3,
        n_experts: int = 4,
        n_concepts: int = 1024,
        temperature: float = 0.07,
        expert_hidden_dim: int = 512,
        use_edg: bool = True,
        use_dsrs: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_edg = use_edg
        self.use_dsrs = use_dsrs
        self.node_types = list(node_feature_dims.keys())

        # Determine number of modalities per node type
        # We treat each distinct feature group as a modality
        self.n_modalities = max(len(dims) for dims in node_feature_dims.values())

        # Per-node-type, per-modality encoders
        self.encoders = nn.ModuleDict()
        for ntype, dims in node_feature_dims.items():
            enc_list = nn.ModuleList()
            for dim in dims:
                enc_list.append(ModalityEncoder(dim, embed_dim))
            # If fewer modalities than max, add zero-init projection
            while len(enc_list) < self.n_modalities:
                enc_list.append(ModalityEncoder(dims[0], embed_dim))
            self.encoders[ntype] = enc_list

        # EDG module (optional for ablation)
        if use_edg:
            self.edg = EDGModule(
                embed_dim=embed_dim,
                n_modalities=self.n_modalities,
                n_layers=n_layers,
                n_experts=n_experts,
                expert_hidden_dim=expert_hidden_dim,
            )

        # DSRS module (optional for ablation)
        if use_dsrs:
            self.dsrs = DSRSModule(
                embed_dim=embed_dim,
                n_concepts=n_concepts,
                n_modalities=self.n_modalities,
                temperature=temperature,
            )

        # Fusion and ranking
        self.fusion = FusionModule(embed_dim, self.n_modalities)
        self.ranking_head = RankingHead(embed_dim)

    def encode_nodes(
        self,
        node_features: Dict[str, List[torch.Tensor]],
        edge_indices: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Tuple]]:
        """Encode all node types through modality encoders, EDG, DSRS, and fusion.

        Args:
            node_features: Dict mapping node_type -> list of modality tensors.
            edge_indices: Dict mapping node_type -> within-type edge index (2, E).

        Returns:
            node_embeddings: Dict mapping node_type -> (N_type, d) fused embeddings.
            dsrs_outputs: Tuple of (assignments, reconstructions) if DSRS enabled.
        """
        all_embeddings = {}
        # Store per-node-type DSRS outputs so alignment is within-type
        per_type_assignments = []  # list of per-type assignment lists
        per_type_reconstructions = []

        for ntype in self.node_types:
            feats = node_features[ntype]
            ei = edge_indices.get(ntype)

            # Step 1: Modality encoding
            h_modalities = []
            for m in range(self.n_modalities):
                if m < len(feats):
                    h_m = self.encoders[ntype][m](feats[m])
                else:
                    h_m = self.encoders[ntype][m](feats[0])
                h_modalities.append(h_m)

            # Step 2: EDG (topology-aware cross-modal interaction)
            if self.use_edg and ei is not None and ei.size(1) > 0:
                h_modalities = self.edg(h_modalities, ei)

            # Step 3: DSRS (concept alignment)
            if self.use_dsrs:
                assignments, reconstructions, _ = self.dsrs(h_modalities)
                per_type_assignments.append(assignments)
                per_type_reconstructions.append(reconstructions)
                fused = self.fusion(reconstructions)
            else:
                fused = self.fusion(h_modalities)

            all_embeddings[ntype] = fused

        dsrs_out = (per_type_assignments, per_type_reconstructions) if self.use_dsrs else None
        return all_embeddings, dsrs_out

    def forward(
        self,
        node_features: Dict[str, List[torch.Tensor]],
        edge_indices: Dict[str, torch.Tensor],
        creative_ids: torch.Tensor,
        audience_ids: torch.Tensor,
        placement_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """Full forward pass: encode nodes and predict ranking scores.

        Args:
            node_features: Dict node_type -> list of modality feature tensors.
            edge_indices: Dict node_type -> within-type edge index (2, E).
            creative_ids: (B,) indices of creatives in the batch.
            audience_ids: (B,) indices of audiences in the batch.
            placement_ids: (B,) indices of placements in the batch.

        Returns:
            predictions: (B,) logit scores.
            dsrs_outputs: Optional DSRS outputs for loss computation.
        """
        embeddings, dsrs_out = self.encode_nodes(node_features, edge_indices)

        e_c = embeddings["creative"][creative_ids]
        e_a = embeddings["audience"][audience_ids]
        e_p = embeddings["placement"][placement_ids]

        preds = self.ranking_head(e_c, e_a, e_p)
        return preds, dsrs_out

    def get_embeddings(
        self,
        node_features: Dict[str, List[torch.Tensor]],
        edge_indices: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Get fused node embeddings without ranking (for retrieval)."""
        embeddings, _ = self.encode_nodes(node_features, edge_indices)
        return embeddings
