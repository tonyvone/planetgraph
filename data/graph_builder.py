"""Graph construction from tabular adtech data.

Builds a heterogeneous graph G = (V, E) with node types
{CreativeNode, AudienceNode, PlacementNode, ConceptNode}
and edge types {served_on, targeted_to, clicked, converted, similar_to}.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

logger = logging.getLogger(__name__)

NODE_TYPES = ["creative", "audience", "placement"]
EDGE_TYPES = [
    ("creative", "served_on", "placement"),
    ("creative", "targeted_to", "audience"),
    ("audience", "clicked", "creative"),
    ("audience", "converted", "creative"),
    ("creative", "similar_to", "creative"),
]


class GraphBuilder:
    """Builds a PyG HeteroData object from adtech interaction data."""

    def __init__(self, similarity_top_k: int = 10, similarity_threshold: float = 0.5):
        self.similarity_top_k = similarity_top_k
        self.similarity_threshold = similarity_threshold

    def build_from_dataframes(
        self,
        creatives_df: pd.DataFrame,
        audiences_df: pd.DataFrame,
        placements_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
    ) -> HeteroData:
        """Build heterogeneous graph from dataframes.

        Args:
            creatives_df: Creative features (index = creative_id).
            audiences_df: Audience features (index = audience_id).
            placements_df: Placement features (index = placement_id).
            interactions_df: Columns [creative_id, audience_id, placement_id,
                             click, conversion, timestamp].

        Returns:
            PyG HeteroData with node features and edge indices.
        """
        data = HeteroData()

        # --- Node features ---
        data["creative"].x = torch.tensor(
            creatives_df.select_dtypes(include=[np.number]).values, dtype=torch.float32
        )
        data["creative"].num_nodes = len(creatives_df)

        data["audience"].x = torch.tensor(
            audiences_df.select_dtypes(include=[np.number]).values, dtype=torch.float32
        )
        data["audience"].num_nodes = len(audiences_df)

        data["placement"].x = torch.tensor(
            placements_df.select_dtypes(include=[np.number]).values, dtype=torch.float32
        )
        data["placement"].num_nodes = len(placements_df)

        # --- Edge indices ---
        idf = interactions_df

        # served_on: creative -> placement (all interactions)
        data["creative", "served_on", "placement"].edge_index = torch.stack([
            torch.tensor(idf["creative_id"].values, dtype=torch.long),
            torch.tensor(idf["placement_id"].values, dtype=torch.long),
        ])

        # targeted_to: creative -> audience (all interactions)
        data["creative", "targeted_to", "audience"].edge_index = torch.stack([
            torch.tensor(idf["creative_id"].values, dtype=torch.long),
            torch.tensor(idf["audience_id"].values, dtype=torch.long),
        ])

        # clicked: audience -> creative (click==1)
        clicks = idf[idf["click"] == 1]
        if len(clicks) > 0:
            data["audience", "clicked", "creative"].edge_index = torch.stack([
                torch.tensor(clicks["audience_id"].values, dtype=torch.long),
                torch.tensor(clicks["creative_id"].values, dtype=torch.long),
            ])
        else:
            data["audience", "clicked", "creative"].edge_index = torch.zeros(
                (2, 0), dtype=torch.long
            )

        # converted: audience -> creative (conversion==1)
        convs = idf[idf["conversion"] == 1]
        if len(convs) > 0:
            data["audience", "converted", "creative"].edge_index = torch.stack([
                torch.tensor(convs["audience_id"].values, dtype=torch.long),
                torch.tensor(convs["creative_id"].values, dtype=torch.long),
            ])
        else:
            data["audience", "converted", "creative"].edge_index = torch.zeros(
                (2, 0), dtype=torch.long
            )

        # similar_to: creative <-> creative (cosine similarity)
        sim_edges = self._compute_similarity_edges(data["creative"].x)
        data["creative", "similar_to", "creative"].edge_index = sim_edges

        # --- Labels for ranking ---
        data.labels = torch.tensor(idf["click"].values, dtype=torch.float32)
        data.conversion_labels = torch.tensor(
            idf["conversion"].values, dtype=torch.float32
        )
        data.triple_indices = torch.stack([
            torch.tensor(idf["creative_id"].values, dtype=torch.long),
            torch.tensor(idf["audience_id"].values, dtype=torch.long),
            torch.tensor(idf["placement_id"].values, dtype=torch.long),
        ], dim=1)  # (N, 3)

        if "timestamp" in idf.columns:
            data.timestamps = torch.tensor(idf["timestamp"].values, dtype=torch.long)

        return data

    def _compute_similarity_edges(self, features: torch.Tensor) -> torch.Tensor:
        """Compute top-k cosine similarity edges among creative nodes."""
        norms = features.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed = features / norms
        # For large graphs, compute in chunks to avoid OOM
        n = features.size(0)
        k = min(self.similarity_top_k, n - 1)
        if k <= 0:
            return torch.zeros((2, 0), dtype=torch.long)

        if n <= 10000:
            sim = normed @ normed.t()
            sim.fill_diagonal_(-1.0)
            _, topk_idx = sim.topk(k, dim=1)
            src = torch.arange(n).unsqueeze(1).expand_as(topk_idx).reshape(-1)
            dst = topk_idx.reshape(-1)
        else:
            # Chunked computation for large graphs
            chunk_size = 2000
            srcs, dsts = [], []
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                chunk_sim = normed[start:end] @ normed.t()
                for i in range(end - start):
                    chunk_sim[i, start + i] = -1.0
                _, topk_idx = chunk_sim.topk(k, dim=1)
                src = torch.arange(start, end).unsqueeze(1).expand_as(topk_idx).reshape(-1)
                srcs.append(src)
                dsts.append(topk_idx.reshape(-1))
            src = torch.cat(srcs)
            dst = torch.cat(dsts)

        return torch.stack([src, dst])

    def build_from_csv(self, data_dir: Path) -> HeteroData:
        """Build graph from CSV files in the synthetic data format."""
        data_dir = Path(data_dir)
        creatives = pd.read_csv(data_dir / "creatives.csv", index_col="creative_id")
        audiences = pd.read_csv(data_dir / "audiences.csv", index_col="audience_id")
        placements = pd.read_csv(data_dir / "placements.csv", index_col="placement_id")
        interactions = pd.read_csv(data_dir / "interactions.csv")
        return self.build_from_dataframes(creatives, audiences, placements, interactions)

    def temporal_split(
        self, data: HeteroData, train_ratio: float = 0.7, val_ratio: float = 0.15
    ) -> Tuple[HeteroData, HeteroData, HeteroData]:
        """Split data temporally using timestamps.

        Returns:
            (train_data, val_data, test_data)
        """
        n = data.labels.size(0)
        if hasattr(data, "timestamps"):
            sorted_idx = data.timestamps.argsort()
        else:
            sorted_idx = torch.arange(n)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_idx = sorted_idx[:n_train]
        val_idx = sorted_idx[n_train:n_train + n_val]
        test_idx = sorted_idx[n_train + n_val:]

        def _subset(idx: torch.Tensor) -> HeteroData:
            sub = HeteroData()
            # Copy node features
            for ntype in NODE_TYPES:
                sub[ntype].x = data[ntype].x
                sub[ntype].num_nodes = data[ntype].num_nodes
            # Copy all edge indices (structural edges remain)
            for edge_type in EDGE_TYPES:
                key = edge_type
                if key in data.edge_types:
                    sub[key].edge_index = data[key].edge_index
            # Subset interaction-level data
            sub.labels = data.labels[idx]
            sub.conversion_labels = data.conversion_labels[idx]
            sub.triple_indices = data.triple_indices[idx]
            sub.split_indices = idx
            return sub

        return _subset(train_idx), _subset(val_idx), _subset(test_idx)

    def few_shot_subset(
        self, data: HeteroData, n_labels: int, seed: int = 42
    ) -> HeteroData:
        """Create a few-shot subset by limiting labeled interactions.

        Args:
            data: Full dataset.
            n_labels: Number of labeled examples to keep.
            seed: Random seed for reproducibility.

        Returns:
            Subset HeteroData with only n_labels interactions.
        """
        rng = torch.Generator().manual_seed(seed)
        n = data.labels.size(0)
        perm = torch.randperm(n, generator=rng)[:n_labels]

        sub = HeteroData()
        for ntype in NODE_TYPES:
            sub[ntype].x = data[ntype].x
            sub[ntype].num_nodes = data[ntype].num_nodes
        for edge_type in EDGE_TYPES:
            key = edge_type
            if key in data.edge_types:
                sub[key].edge_index = data[key].edge_index
        sub.labels = data.labels[perm]
        sub.conversion_labels = data.conversion_labels[perm]
        sub.triple_indices = data.triple_indices[perm]
        sub.split_indices = perm
        return sub
