"""Two-Tower Ranker Baseline.

Simple baseline that independently encodes creatives and
(audience, placement) pairs, then computes dot-product similarity.

No graph structure or cross-modal interaction is used.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


class TwoTowerRanker(nn.Module):
    """Two-Tower architecture for creative-audience-placement ranking.

    Tower 1 (item tower): encodes creative features.
    Tower 2 (context tower): encodes concatenated audience + placement features.

    Score = σ(item_embed · context_embed)

    Args:
        creative_dim: Total dimension of creative features.
        audience_dim: Total dimension of audience features.
        placement_dim: Total dimension of placement features.
        embed_dim: Shared embedding dimension.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(
        self,
        creative_dim: int,
        audience_dim: int,
        placement_dim: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Item tower: creative features -> embed_dim
        self.item_tower = nn.Sequential(
            nn.Linear(creative_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Context tower: audience + placement features -> embed_dim
        self.context_tower = nn.Sequential(
            nn.Linear(audience_dim + placement_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Final prediction layer
        self.predictor = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, 1),
        )

    def encode_items(self, creative_features: torch.Tensor) -> torch.Tensor:
        """Encode creative features into item embeddings."""
        return self.item_tower(creative_features)

    def encode_context(
        self, audience_features: torch.Tensor, placement_features: torch.Tensor
    ) -> torch.Tensor:
        """Encode audience + placement into context embeddings."""
        context = torch.cat([audience_features, placement_features], dim=-1)
        return self.context_tower(context)

    def forward(
        self,
        creative_features: torch.Tensor,
        audience_features: torch.Tensor,
        placement_features: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            creative_features: (B, creative_dim)
            audience_features: (B, audience_dim)
            placement_features: (B, placement_dim)

        Returns:
            predictions: (B,) logit scores.
            None: Placeholder for compatibility with MGFM interface.
        """
        item_emb = self.encode_items(creative_features)
        ctx_emb = self.encode_context(audience_features, placement_features)
        concat = torch.cat([item_emb, ctx_emb], dim=-1)
        preds = self.predictor(concat).squeeze(-1)
        return preds, None
