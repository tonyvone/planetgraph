"""Discretized Shared Representation Space (DSRS) Module.

Aligns multi-modal node representations through a shared concept codebook,
enabling cross-modal retrieval and interpretable concept-level explanations.

Mathematical formulation:

  Concept Codebook:
    P = { p_1, ..., p_C },  p_c ∈ ℝ^d

  Assignment (soft quantization):
    s_{v,c}^{m} = (W_q h_v^{m,L} · p_c) / τ
    q_v^{m} = softmax(s_v^{m})

  Reconstruction:
    h̃_v^{m} = Σ_c q_{v,c}^{m} p_c

  Alignment Loss (cross-modal distribution matching):
    L_align = Σ_v Σ_{m≠m'} KL(q_v^{m} || q_v^{m'})

  Graph Contrastive Loss:
    L_graph = -log exp(sim(h̃_u, h̃_v)/τ) / Σ_neg exp(sim(h̃_u, h̃_neg)/τ)

  Codebook Regularization (prevent codebook collapse):
    L_codebook = KL(mean(q_v), uniform)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ConceptCodebook(nn.Module):
    """Learnable concept codebook P = {p_1, ..., p_C}.

    Args:
        n_concepts: Number of concept vectors C.
        embed_dim: Dimension d of each concept vector.
    """

    def __init__(self, n_concepts: int = 1024, embed_dim: int = 256):
        super().__init__()
        self.n_concepts = n_concepts
        self.embed_dim = embed_dim
        # Initialize codebook with unit-norm random vectors
        self.codebook = nn.Parameter(torch.randn(n_concepts, embed_dim))
        nn.init.xavier_uniform_(self.codebook)

    def forward(self) -> torch.Tensor:
        """Return codebook matrix P: (C, d)."""
        return self.codebook


class DSRSModule(nn.Module):
    """Discretized Shared Representation Space module.

    Args:
        embed_dim: Embedding dimension d.
        n_concepts: Number of concept codes C.
        n_modalities: Number of modalities M.
        temperature: Softmax temperature τ for assignment.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        n_concepts: int = 1024,
        n_modalities: int = 2,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_concepts = n_concepts
        self.n_modalities = n_modalities
        self.temperature = temperature

        # Shared concept codebook
        self.codebook = ConceptCodebook(n_concepts, embed_dim)

        # Per-modality query projections W_q^m
        self.query_projs = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(n_modalities)
        ])

    def assign(
        self, h: torch.Tensor, modality_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute soft concept assignment for a single modality.

        Args:
            h: Node embeddings (N, d) from modality m at final layer L.
            modality_idx: Index of the modality.

        Returns:
            q: Assignment probabilities (N, C).
            h_reconstructed: Reconstructed embeddings (N, d).
        """
        P = self.codebook()  # (C, d)

        # s_{v,c}^m = (W_q h_v^{m,L} · p_c) / τ
        h_proj = self.query_projs[modality_idx](h)  # (N, d)
        logits = (h_proj @ P.t()) / self.temperature  # (N, C)

        # q_v^m = softmax(s_v^m)
        q = F.softmax(logits, dim=-1)  # (N, C)

        # h̃_v^m = Σ_c q_{v,c}^m p_c
        h_recon = q @ P  # (N, d)

        return q, h_recon

    def forward(
        self, h_modalities: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Process all modalities through DSRS.

        Args:
            h_modalities: List of M tensors, each (N, d).

        Returns:
            assignments: List of M assignment distributions, each (N, C).
            reconstructions: List of M reconstructed embeddings, each (N, d).
            h_modalities: Pass-through of input (for convenience).
        """
        assignments = []
        reconstructions = []
        for m, h_m in enumerate(h_modalities):
            q_m, h_recon_m = self.assign(h_m, m)
            assignments.append(q_m)
            reconstructions.append(h_recon_m)
        return assignments, reconstructions, h_modalities

    def alignment_loss(self, assignments: List[torch.Tensor]) -> torch.Tensor:
        """Cross-modal alignment loss.

        L_align = Σ_v Σ_{m≠m'} KL(q_v^m || q_v^{m'})

        Encourages all modalities for the same node to map to
        similar concept distributions.
        """
        M = len(assignments)
        if M < 2:
            return torch.tensor(0.0, device=assignments[0].device)

        loss = torch.tensor(0.0, device=assignments[0].device)
        count = 0
        for m in range(M):
            for mp in range(M):
                if m != mp:
                    # KL(q^m || q^{m'})
                    q_m = assignments[m].clamp(min=1e-8)
                    q_mp = assignments[mp].clamp(min=1e-8)
                    kl = F.kl_div(q_m.log(), q_mp, reduction="batchmean")
                    loss = loss + kl
                    count += 1
        return loss / max(count, 1)

    def codebook_regularization(self, assignments: List[torch.Tensor]) -> torch.Tensor:
        """Codebook usage regularization to prevent collapse.

        L_codebook = KL(mean(q_v), uniform)

        Encourages all concept codes to be used roughly equally.
        """
        # Average assignment across all nodes and modalities (handles different sizes)
        avg_q = torch.cat([a.mean(dim=0, keepdim=True) for a in assignments], dim=0).mean(dim=0)  # (C,)
        # Normalize to ensure it sums to 1
        avg_q = avg_q / (avg_q.sum() + 1e-8)
        uniform = torch.ones_like(avg_q) / self.n_concepts
        # KL(avg_q || uniform) = Σ avg_q * log(avg_q / uniform)
        log_ratio = (avg_q.clamp(min=1e-8) / uniform).log()
        return (avg_q * log_ratio).sum()

    def graph_contrastive_loss(
        self,
        reconstructions: List[torch.Tensor],
        edge_index: torch.Tensor,
        n_negatives: int = 64,
    ) -> torch.Tensor:
        """Graph-structure-aware contrastive loss.

        L_graph = -log exp(sim(h̃_u, h̃_v)/τ) / Σ_neg exp(sim(h̃_u, h̃_neg)/τ)

        Positive pairs are connected nodes; negatives are random nodes.
        """
        # Fuse reconstructions across modalities by averaging
        h_fused = torch.stack(reconstructions, dim=0).mean(dim=0)  # (N, d)
        h_norm = F.normalize(h_fused, dim=-1)

        N = h_fused.size(0)
        src, dst = edge_index[0], edge_index[1]

        if src.size(0) == 0:
            return torch.tensor(0.0, device=h_fused.device)

        # Sample a subset of edges for efficiency
        max_edges = min(src.size(0), 4096)
        perm = torch.randperm(src.size(0), device=src.device)[:max_edges]
        src_sub = src[perm]
        dst_sub = dst[perm]

        # Positive similarities
        pos_sim = (h_norm[src_sub] * h_norm[dst_sub]).sum(dim=-1) / self.temperature

        # Negative similarities
        neg_idx = torch.randint(0, N, (max_edges, n_negatives), device=src.device)
        neg_embeds = h_norm[neg_idx]  # (E, n_neg, d)
        anchor_embeds = h_norm[src_sub].unsqueeze(1)  # (E, 1, d)
        neg_sim = (anchor_embeds * neg_embeds).sum(dim=-1) / self.temperature  # (E, n_neg)

        # InfoNCE loss
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (E, 1+n_neg)
        labels = torch.zeros(max_edges, dtype=torch.long, device=src.device)
        loss = F.cross_entropy(logits, labels)
        return loss

    def get_concept_assignments(
        self, h_modalities: List[torch.Tensor]
    ) -> torch.Tensor:
        """Get hard concept assignments for interpretability.

        Returns:
            Hard assignment indices (N, M) — one concept per node per modality.
        """
        hard = []
        for m, h_m in enumerate(h_modalities):
            q_m, _ = self.assign(h_m, m)
            hard.append(q_m.argmax(dim=-1))
        return torch.stack(hard, dim=1)
