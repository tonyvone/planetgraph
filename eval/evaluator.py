"""Evaluation pipeline for MGFM and baseline models.

Supports:
  - Standard ranking evaluation (PR-AUC, ROC-AUC, F1)
  - Retrieval evaluation (Recall@K, NDCG@K)
  - Few-shot degradation curves
  - Concept cluster analysis (DSRS interpretability)
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import HeteroData

from data.dataset import AdGraphDataset, TripleCollator
from eval.metrics import compute_metrics, compute_retrieval_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Unified evaluation for all model types.

    Args:
        model: Trained model.
        model_type: One of "mgfm", "two_tower", "gnn_baseline", "clip_baseline".
        graph_data: Full HeteroData graph.
        device: Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        graph_data: HeteroData,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.model_type = model_type
        self.graph_data = graph_data
        self.device = device
        self._prepare_graph_data()

    def _prepare_graph_data(self):
        """Move graph data to device and split features."""
        self.node_features = {}
        for ntype in ["creative", "audience", "placement"]:
            if ntype in self.graph_data.node_types:
                x = self.graph_data[ntype].x.to(self.device)
                if ntype == "creative":
                    n_num = min(13, x.size(1))
                    self.node_features[ntype] = [
                        x[:, :n_num],
                        x[:, n_num:] if x.size(1) > n_num else x[:, :n_num],
                    ]
                else:
                    self.node_features[ntype] = [x]

        # Build per-node-type edge indices
        self.edge_indices = {}
        for ntype in ["creative", "audience", "placement"]:
            if ntype not in self.graph_data.node_types:
                continue
            n_nodes = self.graph_data[ntype].num_nodes
            within_edges = []
            for edge_type in self.graph_data.edge_types:
                src_type, _, dst_type = edge_type
                if src_type == ntype and dst_type == ntype:
                    ei = self.graph_data[edge_type].edge_index
                    if ei.size(1) > 0:
                        within_edges.append(ei)
            if within_edges:
                self.edge_indices[ntype] = torch.cat(
                    within_edges, dim=1
                ).to(self.device)
            else:
                idx = torch.arange(n_nodes, dtype=torch.long)
                self.edge_indices[ntype] = torch.stack([idx, idx]).to(self.device)

    @torch.no_grad()
    def evaluate_ranking(
        self, test_data: HeteroData, batch_size: int = 512
    ) -> Dict[str, float]:
        """Evaluate ranking performance on test data.

        Returns:
            Dict of metric name -> value (pr_auc, roc_auc, f1, log_loss).
        """
        self.model.eval()
        loader = DataLoader(
            AdGraphDataset(test_data),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=TripleCollator(),
        )

        all_preds = []
        all_labels = []

        for batch in loader:
            labels = batch["labels"]
            c_ids = batch["creative_ids"].to(self.device)
            a_ids = batch["audience_ids"].to(self.device)
            p_ids = batch["placement_ids"].to(self.device)

            if self.model_type in ("mgfm",):
                preds, _ = self.model(
                    self.node_features, self.edge_indices, c_ids, a_ids, p_ids
                )
            elif self.model_type == "gnn_baseline":
                preds, _ = self.model(
                    self.node_features, self.edge_indices, c_ids, a_ids, p_ids
                )
            else:
                c_feats = self.graph_data["creative"].x[c_ids].to(self.device)
                a_feats = self.graph_data["audience"].x[a_ids].to(self.device)
                p_feats = self.graph_data["placement"].x[p_ids].to(self.device)
                preds, _ = self.model(c_feats, a_feats, p_feats)

            all_preds.append(torch.sigmoid(preds).cpu().numpy())
            all_labels.append(labels.numpy())

        y_score = np.concatenate(all_preds)
        y_true = np.concatenate(all_labels)

        metrics = compute_metrics(y_true, y_score)
        metrics.update(compute_retrieval_metrics(y_true, y_score))

        return metrics

    def evaluate_few_shot(
        self,
        test_data: HeteroData,
        n_labels_list: List[int] = None,
        batch_size: int = 512,
    ) -> Dict[int, Dict[str, float]]:
        """Evaluate few-shot performance at multiple label budgets.

        Args:
            test_data: Full test data.
            n_labels_list: List of label counts to test. Default [5, 10, 25].
            batch_size: Batch size.

        Returns:
            Dict mapping n_labels -> metrics dict.
        """
        if n_labels_list is None:
            n_labels_list = [5, 10, 25]

        from data.graph_builder import GraphBuilder
        builder = GraphBuilder()

        results = {}
        for n in n_labels_list:
            sub = builder.few_shot_subset(test_data, n)
            if sub.labels.size(0) > 0:
                metrics = self.evaluate_ranking(sub, batch_size)
                results[n] = metrics
                logger.info("Few-shot n=%d: PR-AUC=%.4f", n, metrics.get("pr_auc", 0))
            else:
                results[n] = {"pr_auc": 0.0, "roc_auc": 0.0}

        return results

    @torch.no_grad()
    def evaluate_retrieval(
        self, test_data: HeteroData, batch_size: int = 512
    ) -> Dict[str, float]:
        """Evaluate creative retrieval quality.

        Query: find creatives similar to a target that converted for an audience.
        Measures Recall@K and NDCG@K.
        """
        self.model.eval()
        loader = DataLoader(
            AdGraphDataset(test_data),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=TripleCollator(),
        )

        all_preds = []
        all_labels = []

        for batch in loader:
            labels = batch["labels"]
            c_ids = batch["creative_ids"].to(self.device)
            a_ids = batch["audience_ids"].to(self.device)
            p_ids = batch["placement_ids"].to(self.device)

            if self.model_type in ("mgfm", "gnn_baseline"):
                preds, _ = self.model(
                    self.node_features, self.edge_indices, c_ids, a_ids, p_ids
                )
            else:
                c_feats = self.graph_data["creative"].x[c_ids].to(self.device)
                a_feats = self.graph_data["audience"].x[a_ids].to(self.device)
                p_feats = self.graph_data["placement"].x[p_ids].to(self.device)
                preds, _ = self.model(c_feats, a_feats, p_feats)

            all_preds.append(torch.sigmoid(preds).cpu().numpy())
            all_labels.append(labels.numpy())

        y_score = np.concatenate(all_preds)
        y_true = np.concatenate(all_labels)

        return compute_retrieval_metrics(y_true, y_score, ks=[5, 10, 20, 50])

    @torch.no_grad()
    def analyze_concepts(self) -> Optional[Dict[str, Any]]:
        """Analyze DSRS concept codebook for interpretability.

        Only available for MGFM models with DSRS enabled.

        Returns:
            Dict with concept statistics, or None if DSRS not available.
        """
        if self.model_type != "mgfm" or not self.model.use_dsrs:
            return None

        self.model.eval()

        # Get concept assignments for all creative nodes
        creative_feats = self.node_features["creative"]
        h_modalities = [
            self.model.encoders["creative"][m](
                creative_feats[min(m, len(creative_feats) - 1)]
            )
            for m in range(self.model.n_modalities)
        ]

        if self.model.use_edg:
            creative_ei = self.edge_indices.get("creative")
            if creative_ei is not None and creative_ei.size(1) > 0:
                h_modalities = self.model.edg(h_modalities, creative_ei)

        assignments = self.model.dsrs.get_concept_assignments(h_modalities)  # (N, M)
        codebook = self.model.dsrs.codebook().detach().cpu().numpy()

        # Concept usage statistics
        all_concepts = assignments.cpu().numpy()
        unique_concepts = np.unique(all_concepts)
        usage_counts = np.bincount(all_concepts.flatten(),
                                   minlength=self.model.dsrs.n_concepts)

        # Compute usage entropy
        if usage_counts.sum() > 0:
            probs = usage_counts / usage_counts.sum()
            usage_ent = float(-(probs * np.log(probs + 1e-8)).sum())
        else:
            usage_ent = 0.0

        analysis = {
            "n_active_concepts": int(len(unique_concepts)),
            "n_total_concepts": self.model.dsrs.n_concepts,
            "usage_entropy": usage_ent,
            "top_10_concepts": usage_counts.argsort()[::-1][:10].tolist(),
            "top_10_counts": sorted(usage_counts, reverse=True)[:10],
            "codebook_norm_mean": float(np.linalg.norm(codebook, axis=1).mean()),
            "codebook_norm_std": float(np.linalg.norm(codebook, axis=1).std()),
        }

        return analysis

    def full_evaluation(
        self,
        test_data: HeteroData,
        output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run full evaluation suite.

        Args:
            test_data: Test split HeteroData.
            output_path: Optional path to save results JSON.

        Returns:
            Complete evaluation results dict.
        """
        results = {
            "model_type": self.model_type,
            "ranking": self.evaluate_ranking(test_data),
            "retrieval": self.evaluate_retrieval(test_data),
            "few_shot": self.evaluate_few_shot(test_data),
        }

        concept_analysis = self.analyze_concepts()
        if concept_analysis is not None:
            results["concepts"] = concept_analysis

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
            logger.info("Evaluation results saved to %s", output_path)

        return results
