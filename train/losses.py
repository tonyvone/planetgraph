"""Loss functions for MGFM training.

Total loss:
  L_total = L_rank + λ1·L_align + λ2·L_graph + λ3·L_codebook + λ4·L_gate_entropy

Components:
  - L_rank: Binary cross-entropy for click/conversion prediction
  - L_align: KL divergence for cross-modal concept alignment (DSRS)
  - L_graph: Graph-contrastive InfoNCE loss (DSRS)
  - L_codebook: KL regularization to prevent codebook collapse (DSRS)
  - L_gate_entropy: Entropy regularization for balanced expert usage (EDG)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class TotalLoss(nn.Module):
    """Combined loss function for MGFM training.

    Args:
        lambda_align: Weight λ1 for alignment loss.
        lambda_graph: Weight λ2 for graph contrastive loss.
        lambda_codebook: Weight λ3 for codebook regularization.
        lambda_gate: Weight λ4 for gate entropy regularization.
    """

    def __init__(
        self,
        lambda_align: float = 0.5,
        lambda_graph: float = 0.5,
        lambda_codebook: float = 0.1,
        lambda_gate: float = 0.01,
    ):
        super().__init__()
        self.lambda_align = lambda_align
        self.lambda_graph = lambda_graph
        self.lambda_codebook = lambda_codebook
        self.lambda_gate = lambda_gate
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        dsrs_module: Optional[object] = None,
        dsrs_outputs: Optional[tuple] = None,
        edg_module: Optional[object] = None,
        h_modalities: Optional[list] = None,
        edge_index: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss and individual components.

        Args:
            predictions: (B,) model logits.
            labels: (B,) binary labels.
            dsrs_module: DSRSModule instance (for computing losses).
            dsrs_outputs: (assignments, reconstructions) from DSRS forward.
            edg_module: EDGModule instance (for gate entropy).
            h_modalities: Input modality embeddings (for gate entropy).
            edge_index: Graph edges (for contrastive loss).

        Returns:
            Dict with 'total' and individual loss components.
        """
        losses = {}

        # L_rank: Binary cross-entropy
        l_rank = self.bce(predictions, labels)
        losses["rank"] = l_rank
        total = l_rank

        # DSRS losses
        # dsrs_outputs is (per_type_assignments, per_type_reconstructions)
        # where each is a list of per-node-type lists of per-modality tensors
        if dsrs_module is not None and dsrs_outputs is not None:
            per_type_assignments, per_type_reconstructions = dsrs_outputs

            # L_align: Cross-modal alignment (averaged across node types)
            align_losses = []
            for type_assignments in per_type_assignments:
                align_losses.append(dsrs_module.alignment_loss(type_assignments))
            l_align = torch.stack(align_losses).mean()
            losses["align"] = l_align
            total = total + self.lambda_align * l_align

            # L_codebook: Codebook regularization (across all assignments)
            all_assignments = []
            for type_assignments in per_type_assignments:
                all_assignments.extend(type_assignments)
            l_codebook = dsrs_module.codebook_regularization(all_assignments)
            losses["codebook"] = l_codebook
            total = total + self.lambda_codebook * l_codebook

            # L_graph: Graph contrastive loss (on first node type's reconstructions)
            if edge_index is not None and len(per_type_reconstructions) > 0:
                l_graph = dsrs_module.graph_contrastive_loss(
                    per_type_reconstructions[0], edge_index
                )
                losses["graph"] = l_graph
                total = total + self.lambda_graph * l_graph

        # EDG gate entropy regularization
        if edg_module is not None and h_modalities is not None:
            gate_entropy = edg_module.gate_entropy(h_modalities)
            # We want to maximize entropy (encourage balanced usage),
            # so we minimize negative entropy
            l_gate = -gate_entropy
            losses["gate_entropy"] = l_gate
            total = total + self.lambda_gate * l_gate

        losses["total"] = total
        return losses


class BaselineLoss(nn.Module):
    """Simple BCE loss for baseline models."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self, predictions: torch.Tensor, labels: torch.Tensor, **kwargs
    ) -> Dict[str, torch.Tensor]:
        loss = self.bce(predictions, labels)
        return {"total": loss, "rank": loss}
