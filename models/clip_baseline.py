"""CLIP-style Retrieval Baseline.

Contrastive learning baseline that aligns creative embeddings with
audience-placement context embeddings using an InfoNCE objective,
similar to CLIP's image-text alignment.

No graph structure is used — pure contrastive metric learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class CLIPStyleRetrieval(nn.Module):
    """CLIP-style contrastive retrieval model.

    Encodes creatives and contexts (audience+placement) into a shared
    embedding space. Training uses symmetric InfoNCE loss.

    Args:
        creative_dim: Input dimension for creative features.
        audience_dim: Input dimension for audience features.
        placement_dim: Input dimension for placement features.
        embed_dim: Shared embedding dimension.
        temperature: Contrastive temperature τ.
    """

    def __init__(
        self,
        creative_dim: int,
        audience_dim: int,
        placement_dim: int,
        embed_dim: int = 256,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.temperature = temperature

        self.creative_encoder = nn.Sequential(
            nn.Linear(creative_dim, embed_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.context_encoder = nn.Sequential(
            nn.Linear(audience_dim + placement_dim, embed_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Learnable temperature
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(temperature)))

    def encode_creative(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.creative_encoder(features), dim=-1)

    def encode_context(
        self, audience_features: torch.Tensor, placement_features: torch.Tensor
    ) -> torch.Tensor:
        ctx = torch.cat([audience_features, placement_features], dim=-1)
        return F.normalize(self.context_encoder(ctx), dim=-1)

    def forward(
        self,
        creative_features: torch.Tensor,
        audience_features: torch.Tensor,
        placement_features: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            creative_features: (B, creative_dim)
            audience_features: (B, audience_dim)
            placement_features: (B, placement_dim)

        Returns:
            predictions: (B,) dot-product similarity scores.
            contrastive_loss: Symmetric InfoNCE loss for training.
        """
        creative_emb = self.encode_creative(creative_features)
        context_emb = self.encode_context(audience_features, placement_features)

        # Dot-product similarity for ranking
        predictions = (creative_emb * context_emb).sum(dim=-1)

        # Symmetric InfoNCE loss
        temp = self.log_temperature.exp()
        logits = (creative_emb @ context_emb.t()) / temp
        B = logits.size(0)
        labels = torch.arange(B, device=logits.device)
        loss_c2ctx = F.cross_entropy(logits, labels)
        loss_ctx2c = F.cross_entropy(logits.t(), labels)
        contrastive_loss = (loss_c2ctx + loss_ctx2c) / 2

        return predictions, contrastive_loss

    def retrieve(
        self,
        query_creative: torch.Tensor,
        candidate_contexts: torch.Tensor,
        top_k: int = 20,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve top-k contexts for a creative query.

        Args:
            query_creative: (d,) or (1, d) creative embedding.
            candidate_contexts: (N, d) context embeddings.
            top_k: Number of results to return.

        Returns:
            scores: (top_k,) similarity scores.
            indices: (top_k,) indices of retrieved contexts.
        """
        if query_creative.dim() == 1:
            query_creative = query_creative.unsqueeze(0)
        sims = (query_creative @ candidate_contexts.t()).squeeze(0)
        scores, indices = sims.topk(top_k)
        return scores, indices
