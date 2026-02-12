"""PyTorch Dataset wrappers for adtech graph data."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData

logger = logging.getLogger(__name__)


class AdGraphDataset(Dataset):
    """Dataset for (creative, audience, placement) triple ranking.

    Each sample is a triple index into the graph, with a binary label.
    """

    def __init__(self, hetero_data: HeteroData):
        self.data = hetero_data
        self.triple_indices = hetero_data.triple_indices  # (N, 3)
        self.labels = hetero_data.labels

    def __len__(self) -> int:
        return self.labels.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        triple = self.triple_indices[idx]  # (3,)
        return {
            "creative_id": triple[0],
            "audience_id": triple[1],
            "placement_id": triple[2],
            "label": self.labels[idx],
        }

    @property
    def graph(self) -> HeteroData:
        """Access the underlying heterogeneous graph."""
        return self.data


class TripleCollator:
    """Collate triple samples into batched tensors."""

    def __call__(self, batch):
        creative_ids = torch.stack([b["creative_id"] for b in batch])
        audience_ids = torch.stack([b["audience_id"] for b in batch])
        placement_ids = torch.stack([b["placement_id"] for b in batch])
        labels = torch.stack([b["label"] for b in batch])
        return {
            "creative_ids": creative_ids,
            "audience_ids": audience_ids,
            "placement_ids": placement_ids,
            "labels": labels,
        }
