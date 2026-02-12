"""Embedding-wise Domain Gating (EDG) Module.

Implements topology-aware cross-modal interaction via:
1. Per-modality neighborhood aggregation
2. Cross-modal Mixture-of-Experts (MoE) processing
3. Softmax gating conditioned on fused node state
4. Residual update with projection

Mathematical formulation (per layer ℓ, node v, modality m):

  Aggregation:
    m̄_v^{m,ℓ} = AGG({ W_m h_u^{m,ℓ} | u ∈ N(v) })

  Cross-Modal Experts (K experts):
    Δh_{v,k}^{m,ℓ} = g_k([ h_v^{m,ℓ} || m̄_v^{1,ℓ} || ... || m̄_v^{M,ℓ} ])

  Gating:
    z_v^ℓ = LayerNorm(Σ_m h_v^{m,ℓ})
    α_v^{m,ℓ} = softmax(W_g z_v^ℓ)

  Update:
    Δh_v^{m,ℓ} = Σ_k α_{v,k}^{m,ℓ} Δh_{v,k}^{m,ℓ}
    h_v^{m,ℓ+1} = h_v^{m,ℓ} + σ(W_o [ m̄_v^{m,ℓ} || Δh_v^{m,ℓ} ])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from typing import Dict, List, Optional


class ModalityAggregator(MessagePassing):
    """Per-modality neighborhood aggregation using mean aggregation.

    m̄_v^{m,ℓ} = AGG({ W_m h_u^{m,ℓ} | u ∈ N(v) })
    """

    def __init__(self, in_dim: int, out_dim: int, aggr: str = "mean"):
        super().__init__(aggr=aggr)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Transform neighbor features
        x_proj = self.linear(x)
        # Add self-loops for stability
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        return self.propagate(edge_index, x=x_proj)

    def message(self, x_j: torch.Tensor) -> torch.Tensor:
        return x_j


class Expert(nn.Module):
    """Single expert network: MLP with ReLU.

    g_k(input) = W2 · ReLU(W1 · input + b1) + b2
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EDGLayer(nn.Module):
    """Single EDG layer implementing cross-modal gated expert update.

    Args:
        embed_dim: Dimension d of node embeddings.
        n_modalities: Number of modalities M.
        n_experts: Number of expert networks K.
        expert_hidden_dim: Hidden dimension of each expert MLP.
    """

    def __init__(
        self,
        embed_dim: int,
        n_modalities: int,
        n_experts: int = 4,
        expert_hidden_dim: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_modalities = n_modalities
        self.n_experts = n_experts

        # Per-modality neighborhood aggregators
        self.aggregators = nn.ModuleList([
            ModalityAggregator(embed_dim, embed_dim) for _ in range(n_modalities)
        ])

        # Cross-modal experts: input is [h_v^m || m̄_v^1 || ... || m̄_v^M]
        expert_in_dim = embed_dim * (1 + n_modalities)
        self.experts = nn.ModuleList([
            Expert(expert_in_dim, expert_hidden_dim, embed_dim)
            for _ in range(n_experts)
        ])

        # Gating network: maps fused state z_v to K expert weights per modality
        self.gate_norm = nn.LayerNorm(embed_dim)
        self.gate_linear = nn.Linear(embed_dim, n_experts)

        # Output projection: maps [m̄_v^m || Δh_v^m] to embed_dim
        self.output_proj = nn.Linear(2 * embed_dim, embed_dim)

    def forward(
        self,
        h_modalities: List[torch.Tensor],
        edge_index: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Forward pass of one EDG layer.

        Args:
            h_modalities: List of M tensors, each (N, d).
            edge_index: Graph connectivity (2, E).

        Returns:
            Updated list of M tensors, each (N, d).
        """
        M = self.n_modalities
        N = h_modalities[0].size(0)

        # Step 1: Per-modality neighborhood aggregation
        agg_list = []
        for m in range(M):
            agg_m = self.aggregators[m](h_modalities[m], edge_index)
            agg_list.append(agg_m)

        # Step 2: Compute fused state for gating
        # z_v^ℓ = LayerNorm(Σ_m h_v^{m,ℓ})
        z = torch.stack(h_modalities, dim=0).sum(dim=0)  # (N, d)
        z = self.gate_norm(z)

        # α_v^{m,ℓ} = softmax(W_g z_v^ℓ)  -> (N, K)
        gate_logits = self.gate_linear(z)  # (N, K)
        gate_weights = F.softmax(gate_logits, dim=-1)  # (N, K)

        # Step 3 & 4: Per-modality expert computation and gated update
        updated = []
        for m in range(M):
            # Expert input: [h_v^m || m̄_v^1 || ... || m̄_v^M]
            expert_input = torch.cat([h_modalities[m]] + agg_list, dim=-1)  # (N, d*(1+M))

            # Compute each expert's output
            expert_outputs = torch.stack(
                [expert(expert_input) for expert in self.experts], dim=1
            )  # (N, K, d)

            # Gated combination: Δh_v^m = Σ_k α_{v,k} Δh_{v,k}^m
            delta_h = (gate_weights.unsqueeze(-1) * expert_outputs).sum(dim=1)  # (N, d)

            # Residual update: h_v^{m,ℓ+1} = h_v^m + σ(W_o [m̄_v^m || Δh_v^m])
            concat = torch.cat([agg_list[m], delta_h], dim=-1)  # (N, 2d)
            h_new = h_modalities[m] + torch.sigmoid(self.output_proj(concat))

            updated.append(h_new)

        return updated

    def gate_entropy(
        self, h_modalities: List[torch.Tensor]
    ) -> torch.Tensor:
        """Compute entropy of gating distribution for regularization.

        L_gate_entropy = -Σ α log(α)

        Low entropy means the gate is too peaked; regularizing encourages
        balanced expert usage.
        """
        z = torch.stack(h_modalities, dim=0).sum(dim=0)
        z = self.gate_norm(z)
        gate_logits = self.gate_linear(z)
        gate_weights = F.softmax(gate_logits, dim=-1)
        entropy = -(gate_weights * (gate_weights + 1e-8).log()).sum(dim=-1)
        return entropy.mean()


class EDGModule(nn.Module):
    """Multi-layer EDG stack.

    Args:
        embed_dim: Embedding dimension d.
        n_modalities: Number of modalities M.
        n_layers: Number of EDG layers L.
        n_experts: Number of experts K per layer.
        expert_hidden_dim: Hidden dim of expert MLPs.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        n_modalities: int = 2,
        n_layers: int = 3,
        n_experts: int = 4,
        expert_hidden_dim: int = 512,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            EDGLayer(embed_dim, n_modalities, n_experts, expert_hidden_dim)
            for _ in range(n_layers)
        ])

    def forward(
        self,
        h_modalities: List[torch.Tensor],
        edge_index: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Forward through all EDG layers.

        Args:
            h_modalities: List of M tensors, each (N, d).
            edge_index: Graph connectivity (2, E).

        Returns:
            Final hidden states: list of M tensors, each (N, d).
        """
        h = h_modalities
        for layer in self.layers:
            h = layer(h, edge_index)
        return h

    def gate_entropy(self, h_modalities: List[torch.Tensor]) -> torch.Tensor:
        """Average gate entropy across all layers."""
        entropies = [layer.gate_entropy(h_modalities) for layer in self.layers]
        return torch.stack(entropies).mean()
