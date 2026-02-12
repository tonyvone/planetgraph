"""Training pipeline for MGFM and baseline models.

Supports:
  - MGFM (full, EDG-only, DSRS-only, no EDG/DSRS ablations)
  - Two-Tower baseline
  - Late Fusion GNN baseline
  - CLIP-style baseline

All models are trained with the same data pipeline and evaluation hooks.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch_geometric.data import HeteroData

from data.dataset import AdGraphDataset, TripleCollator
from train.losses import TotalLoss, BaselineLoss

logger = logging.getLogger(__name__)


class Trainer:
    """Unified trainer for all model types.

    Args:
        model: The model to train.
        model_type: One of "mgfm", "two_tower", "gnn_baseline", "clip_baseline".
        graph_data: HeteroData containing the full graph.
        train_data: HeteroData for train split.
        val_data: HeteroData for validation split.
        config: Training configuration dict.
        device: Torch device.
        output_dir: Directory for checkpoints and logs.
    """

    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        graph_data: HeteroData,
        train_data: HeteroData,
        val_data: HeteroData,
        config: Dict[str, Any],
        device: torch.device,
        output_dir: Path,
    ):
        self.model = model.to(device)
        self.model_type = model_type
        self.graph_data = graph_data
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Config
        self.lr = config.get("lr", 1e-3)
        self.weight_decay = config.get("weight_decay", 1e-4)
        self.epochs = config.get("epochs", 50)
        self.batch_size = config.get("batch_size", 512)
        self.patience = config.get("patience", 10)
        self.grad_clip = config.get("grad_clip", 1.0)

        # Data loaders
        self.train_loader = DataLoader(
            AdGraphDataset(train_data),
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=TripleCollator(),
            num_workers=0,
        )
        self.val_loader = DataLoader(
            AdGraphDataset(val_data),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=TripleCollator(),
            num_workers=0,
        )

        # Optimizer and scheduler
        self.optimizer = AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)

        # Loss
        if model_type == "mgfm":
            self.loss_fn = TotalLoss(
                lambda_align=config.get("lambda_align", 0.5),
                lambda_graph=config.get("lambda_graph", 0.5),
                lambda_codebook=config.get("lambda_codebook", 0.1),
                lambda_gate=config.get("lambda_gate", 0.01),
            )
        else:
            self.loss_fn = BaselineLoss()

        # Move graph data to device
        self._prepare_graph_data()

        # Training state
        self.history: List[Dict[str, float]] = []
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def _prepare_graph_data(self):
        """Move node features and edges to device."""
        self.node_features = {}
        for ntype in ["creative", "audience", "placement"]:
            if ntype in self.graph_data.node_types:
                x = self.graph_data[ntype].x.to(self.device)
                # Split features into modalities based on type
                # Creatives: first 13 cols = numerical, remaining = categorical
                if ntype == "creative":
                    n_num = min(13, x.size(1))
                    self.node_features[ntype] = [
                        x[:, :n_num],
                        x[:, n_num:] if x.size(1) > n_num else x[:, :n_num],
                    ]
                else:
                    self.node_features[ntype] = [x]

        # Build per-node-type edge indices for within-type message passing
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

        # Also keep a flat creative edge index for contrastive loss
        self.creative_edge_index = self.edge_indices.get(
            "creative",
            torch.zeros((2, 0), dtype=torch.long, device=self.device),
        )

    def _forward_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """Run forward pass for a batch depending on model type."""
        c_ids = batch["creative_ids"].to(self.device)
        a_ids = batch["audience_ids"].to(self.device)
        p_ids = batch["placement_ids"].to(self.device)

        if self.model_type in ("mgfm",):
            preds, dsrs_out = self.model(
                self.node_features, self.edge_indices, c_ids, a_ids, p_ids
            )
            return preds, dsrs_out

        elif self.model_type == "gnn_baseline":
            preds, _ = self.model(
                self.node_features, self.edge_indices, c_ids, a_ids, p_ids
            )
            return preds, None

        elif self.model_type in ("two_tower", "clip_baseline"):
            # Gather actual features for batch
            c_feats = self.graph_data["creative"].x[c_ids].to(self.device)
            a_feats = self.graph_data["audience"].x[a_ids].to(self.device)
            p_feats = self.graph_data["placement"].x[p_ids].to(self.device)
            preds, aux = self.model(c_feats, a_feats, p_feats)
            return preds, aux

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _compute_loss(
        self,
        preds: torch.Tensor,
        labels: torch.Tensor,
        aux: Optional[Tuple],
    ) -> Dict[str, torch.Tensor]:
        """Compute loss based on model type."""
        if self.model_type == "mgfm":
            dsrs_mod = self.model.dsrs if self.model.use_dsrs else None
            edg_mod = self.model.edg if self.model.use_edg else None
            # Get input modalities for gate entropy (use creative as proxy)
            h_mod = None
            if edg_mod is not None:
                h_mod = [
                    self.model.encoders["creative"][m](
                        self.node_features["creative"][min(m, len(self.node_features["creative"]) - 1)]
                    )
                    for m in range(self.model.n_modalities)
                ]
            return self.loss_fn(
                preds, labels,
                dsrs_module=dsrs_mod,
                dsrs_outputs=aux,
                edg_module=edg_mod,
                h_modalities=h_mod,
                edge_index=self.creative_edge_index,
            )
        elif self.model_type == "clip_baseline" and aux is not None:
            # CLIP returns its own contrastive loss as aux
            bce_loss = self.loss_fn(preds, labels)
            bce_loss["total"] = bce_loss["total"] + 0.5 * aux
            bce_loss["contrastive"] = aux
            return bce_loss
        else:
            return self.loss_fn(preds, labels)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_losses = {}
        n_batches = 0

        for batch in self.train_loader:
            self.optimizer.zero_grad()
            labels = batch["labels"].to(self.device)
            preds, aux = self._forward_batch(batch)
            losses = self._compute_loss(preds, labels, aux)

            losses["total"].backward()
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0.0) + v.item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in total_losses.items()}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on the validation set."""
        self.model.eval()
        total_losses = {}
        n_batches = 0

        for batch in self.val_loader:
            labels = batch["labels"].to(self.device)
            preds, aux = self._forward_batch(batch)
            losses = self._compute_loss(preds, labels, aux)

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0.0) + v.item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in total_losses.items()}

    def train(self) -> List[Dict[str, float]]:
        """Full training loop with early stopping.

        Returns:
            Training history (list of per-epoch metrics).
        """
        logger.info(
            "Starting training: model=%s, epochs=%d, lr=%.2e",
            self.model_type, self.epochs, self.lr,
        )

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            train_losses = self.train_epoch()
            val_losses = self.validate()
            self.scheduler.step()

            elapsed = time.time() - t0
            record = {
                "epoch": epoch,
                "elapsed": elapsed,
                **{f"train_{k}": v for k, v in train_losses.items()},
                **{f"val_{k}": v for k, v in val_losses.items()},
            }
            self.history.append(record)

            logger.info(
                "Epoch %d/%d (%.1fs): train_total=%.4f val_total=%.4f",
                epoch, self.epochs, elapsed,
                train_losses.get("total", 0),
                val_losses.get("total", 0),
            )

            # Early stopping
            val_total = val_losses.get("total", float("inf"))
            if val_total < self.best_val_loss:
                self.best_val_loss = val_total
                self.patience_counter = 0
                self._save_checkpoint("best.pt")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        # Save final checkpoint
        self._save_checkpoint("final.pt")

        # Save history
        history_path = self.output_dir / "history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history

    def _save_checkpoint(self, name: str):
        path = self.output_dir / name
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
        }, path)
        logger.info("Saved checkpoint: %s", path)

    def load_best(self):
        """Load the best checkpoint."""
        path = self.output_dir / "best.pt"
        if path.exists():
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            logger.info("Loaded best checkpoint from %s", path)
