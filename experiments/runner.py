"""Experiment runner for reproducible evaluation.

Orchestrates:
  1. Data loading (synthetic or real)
  2. Graph construction
  3. Model instantiation
  4. Training
  5. Evaluation
  6. Results output
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from data.download import generate_synthetic, generate_criteo_format
from data.graph_builder import GraphBuilder
from eval.evaluator import Evaluator
from train.trainer import Trainer

logger = logging.getLogger(__name__)


def _build_model(config: Dict[str, Any], node_feature_dims: Dict):
    """Instantiate model from config."""
    model_type = config["model"]["type"]

    if model_type == "mgfm":
        from models.mgfm import MGFM
        return MGFM(
            node_feature_dims=node_feature_dims,
            embed_dim=config["model"].get("embed_dim", 256),
            n_layers=config["model"].get("n_layers", 3),
            n_experts=config["model"].get("n_experts", 4),
            n_concepts=config["model"].get("n_concepts", 1024),
            temperature=config["model"].get("temperature", 0.07),
            expert_hidden_dim=config["model"].get("expert_hidden_dim", 512),
            use_edg=config["model"].get("use_edg", True),
            use_dsrs=config["model"].get("use_dsrs", True),
        ), model_type

    elif model_type == "two_tower":
        from models.two_tower import TwoTowerRanker
        # Sum all modality dims for each node type
        c_dim = sum(node_feature_dims["creative"])
        a_dim = sum(node_feature_dims["audience"])
        p_dim = sum(node_feature_dims["placement"])
        return TwoTowerRanker(
            creative_dim=c_dim,
            audience_dim=a_dim,
            placement_dim=p_dim,
            embed_dim=config["model"].get("embed_dim", 256),
        ), model_type

    elif model_type == "gnn_baseline":
        from models.gnn_baseline import LateFusionGNN
        return LateFusionGNN(
            node_feature_dims=node_feature_dims,
            embed_dim=config["model"].get("embed_dim", 256),
            n_layers=config["model"].get("n_layers", 3),
        ), model_type

    elif model_type == "clip_baseline":
        from models.clip_baseline import CLIPStyleRetrieval
        c_dim = sum(node_feature_dims["creative"])
        a_dim = sum(node_feature_dims["audience"])
        p_dim = sum(node_feature_dims["placement"])
        return CLIPStyleRetrieval(
            creative_dim=c_dim,
            audience_dim=a_dim,
            placement_dim=p_dim,
            embed_dim=config["model"].get("embed_dim", 256),
            temperature=config["model"].get("temperature", 0.07),
        ), model_type

    else:
        raise ValueError(f"Unknown model type: {model_type}")


class ExperimentRunner:
    """Run a single experiment from a YAML config.

    Args:
        config_path: Path to YAML configuration file.
        output_dir: Base output directory.
    """

    def __init__(self, config_path: str, output_dir: str = "outputs"):
        self.config_path = Path(config_path)
        self.output_dir = Path(output_dir)
        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)
        self.experiment_name = self.config.get("name", self.config_path.stem)
        self.exp_dir = self.output_dir / self.experiment_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> Dict[str, Any]:
        """Execute the full experiment pipeline.

        Returns:
            Results dict with training history and evaluation metrics.
        """
        t_start = time.time()
        device_str = self.config.get("device", "auto")
        if device_str == "auto":
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_str)
        logger.info("Running experiment '%s' on %s", self.experiment_name, device)

        # --- Step 1: Data ---
        data_cfg = self.config.get("data", {})
        dataset = data_cfg.get("dataset", "synthetic")

        if dataset == "synthetic":
            data_root = generate_synthetic(
                n_creatives=data_cfg.get("n_creatives", 1000),
                n_audiences=data_cfg.get("n_audiences", 5000),
                n_placements=data_cfg.get("n_placements", 200),
                n_interactions=data_cfg.get("n_interactions", 50000),
                seed=self.config.get("seed", 42),
            )
        elif dataset == "criteo":
            data_root = generate_criteo_format(
                n_rows=data_cfg.get("n_rows", 100000),
                seed=self.config.get("seed", 42),
            )
        else:
            data_root = Path(data_cfg.get("data_root", f"data_store/{dataset}"))

        # --- Step 2: Graph construction ---
        builder = GraphBuilder(
            similarity_top_k=data_cfg.get("similarity_top_k", 10),
        )
        graph_data = builder.build_from_csv(data_root)

        train_ratio = data_cfg.get("train_ratio", 0.7)
        val_ratio = data_cfg.get("val_ratio", 0.15)
        train_data, val_data, test_data = builder.temporal_split(
            graph_data, train_ratio, val_ratio
        )

        logger.info(
            "Data: %d train, %d val, %d test interactions",
            train_data.labels.size(0),
            val_data.labels.size(0),
            test_data.labels.size(0),
        )

        # --- Step 3: Determine feature dims ---
        node_feature_dims = {}
        for ntype in ["creative", "audience", "placement"]:
            x = graph_data[ntype].x
            if ntype == "creative":
                n_num = min(13, x.size(1))
                dims = [n_num]
                if x.size(1) > n_num:
                    dims.append(x.size(1) - n_num)
                else:
                    dims.append(n_num)
                node_feature_dims[ntype] = dims
            else:
                node_feature_dims[ntype] = [x.size(1)]

        # --- Step 4: Model ---
        model, model_type = _build_model(self.config, node_feature_dims)
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("Model: %s (%d parameters)", model_type, n_params)

        # --- Step 5: Training ---
        train_cfg = self.config.get("training", {})
        trainer = Trainer(
            model=model,
            model_type=model_type,
            graph_data=graph_data,
            train_data=train_data,
            val_data=val_data,
            config=train_cfg,
            device=device,
            output_dir=self.exp_dir / "checkpoints",
        )
        history = trainer.train()

        # --- Step 6: Evaluation ---
        trainer.load_best()
        evaluator = Evaluator(
            model=trainer.model,
            model_type=model_type,
            graph_data=graph_data,
            device=device,
        )
        eval_results = evaluator.full_evaluation(
            test_data, output_path=self.exp_dir / "eval_results.json"
        )

        # --- Step 7: Compile results ---
        elapsed = time.time() - t_start
        results = {
            "experiment": self.experiment_name,
            "model_type": model_type,
            "n_params": n_params,
            "elapsed_seconds": elapsed,
            "config": self.config,
            "evaluation": eval_results,
            "best_val_loss": trainer.best_val_loss,
        }

        results_path = self.exp_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(
            "Experiment '%s' complete. PR-AUC=%.4f, elapsed=%.1fs",
            self.experiment_name,
            eval_results.get("ranking", {}).get("pr_auc", 0),
            elapsed,
        )
        return results
