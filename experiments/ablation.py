"""Ablation study runner.

Runs the ablation matrix:
  1. Full model (EDG + DSRS)
  2. EDG only (no DSRS)
  3. DSRS only (no EDG)
  4. No EDG, no DSRS (plain GNN + MLP)
  5. Baselines (Two-Tower, Late Fusion GNN, CLIP-style)

Produces a comparison table and dashboard JSON.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import yaml

from experiments.runner import ExperimentRunner

logger = logging.getLogger(__name__)


# Default ablation configurations
ABLATION_CONFIGS = {
    "full_model": {
        "model": {"type": "mgfm", "use_edg": True, "use_dsrs": True},
    },
    "edg_only": {
        "model": {"type": "mgfm", "use_edg": True, "use_dsrs": False},
    },
    "dsrs_only": {
        "model": {"type": "mgfm", "use_edg": False, "use_dsrs": True},
    },
    "no_edg_no_dsrs": {
        "model": {"type": "mgfm", "use_edg": False, "use_dsrs": False},
    },
    "two_tower": {
        "model": {"type": "two_tower"},
    },
    "gnn_baseline": {
        "model": {"type": "gnn_baseline"},
    },
    "clip_baseline": {
        "model": {"type": "clip_baseline"},
    },
}


class AblationRunner:
    """Run full ablation study.

    Args:
        base_config_path: Path to base YAML config (shared data/training settings).
        output_dir: Base output directory.
        ablations: Optional list of ablation names to run (defaults to all).
    """

    def __init__(
        self,
        base_config_path: str,
        output_dir: str = "outputs/ablation",
        ablations: List[str] = None,
    ):
        self.base_config_path = Path(base_config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with open(self.base_config_path) as f:
            self.base_config = yaml.safe_load(f)

        if ablations is None:
            self.ablation_names = list(ABLATION_CONFIGS.keys())
        else:
            self.ablation_names = ablations

    def _create_ablation_config(
        self, ablation_name: str
    ) -> Path:
        """Create a YAML config for a specific ablation."""
        config = dict(self.base_config)
        config["name"] = ablation_name

        # Override model settings
        abl_overrides = ABLATION_CONFIGS[ablation_name]
        config["model"] = {**config.get("model", {}), **abl_overrides["model"]}

        # Write config
        config_path = self.output_dir / f"{ablation_name}.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        return config_path

    def run(self) -> Dict[str, Any]:
        """Run all ablation experiments and compile comparison.

        Returns:
            Dashboard dict with per-model metrics and comparison table.
        """
        all_results = {}

        for name in self.ablation_names:
            logger.info("=" * 60)
            logger.info("Running ablation: %s", name)
            logger.info("=" * 60)

            config_path = self._create_ablation_config(name)
            runner = ExperimentRunner(
                config_path=str(config_path),
                output_dir=str(self.output_dir),
            )

            try:
                results = runner.run()
                all_results[name] = results
            except Exception as e:
                logger.error("Ablation '%s' failed: %s", name, e, exc_info=True)
                all_results[name] = {"error": str(e)}

        # Compile comparison dashboard
        dashboard = self._compile_dashboard(all_results)

        # Save dashboard
        dashboard_path = self.output_dir / "dashboard.json"
        with open(dashboard_path, "w") as f:
            json.dump(dashboard, f, indent=2, default=str)

        logger.info("Ablation study complete. Dashboard saved to %s", dashboard_path)
        return dashboard

    def _compile_dashboard(
        self, all_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compile results into a comparison dashboard.

        Returns:
            Dashboard dict with:
              - comparison_table: per-model key metrics
              - detailed_results: full per-model results
              - analysis: delta computations vs two-tower baseline
        """
        comparison = []

        # Extract key metrics for each model
        for name, results in all_results.items():
            if "error" in results:
                comparison.append({"model": name, "error": results["error"]})
                continue

            eval_data = results.get("evaluation", {})
            ranking = eval_data.get("ranking", {})
            retrieval = eval_data.get("retrieval", {})
            few_shot = eval_data.get("few_shot", {})

            entry = {
                "model": name,
                "n_params": results.get("n_params", 0),
                "pr_auc": ranking.get("pr_auc", 0),
                "roc_auc": ranking.get("roc_auc", 0),
                "f1": ranking.get("f1", 0),
                "recall@20": retrieval.get("recall@20", 0),
                "ndcg@10": retrieval.get("ndcg@10", 0),
                "few_shot_5": few_shot.get(5, {}).get("pr_auc", 0)
                    if isinstance(few_shot.get(5), dict) else 0,
                "few_shot_10": few_shot.get(10, {}).get("pr_auc", 0)
                    if isinstance(few_shot.get(10), dict) else 0,
                "few_shot_25": few_shot.get(25, {}).get("pr_auc", 0)
                    if isinstance(few_shot.get(25), dict) else 0,
                "elapsed_seconds": results.get("elapsed_seconds", 0),
            }
            comparison.append(entry)

        # Compute deltas vs two-tower baseline
        baseline_prauc = 0
        for entry in comparison:
            if entry.get("model") == "two_tower" and "pr_auc" in entry:
                baseline_prauc = entry["pr_auc"]
                break

        analysis = {}
        if baseline_prauc > 0:
            for entry in comparison:
                if "pr_auc" in entry and entry.get("model") != "two_tower":
                    name = entry["model"]
                    delta = entry["pr_auc"] - baseline_prauc
                    relative = (delta / baseline_prauc) * 100 if baseline_prauc else 0
                    analysis[name] = {
                        "pr_auc_delta": round(delta, 4),
                        "pr_auc_relative_pct": round(relative, 2),
                        "meets_3pct_threshold": relative >= 3.0,
                    }

        return {
            "comparison_table": comparison,
            "analysis_vs_two_tower": analysis,
            "detailed_results": all_results,
        }
