#!/usr/bin/env python3
"""Main entry point for Project AURORA-G experiments.

Usage:
    # Run single experiment with default config
    python run_experiment.py --config experiments/configs/default.yaml

    # Run full ablation study
    python run_experiment.py --ablation --config experiments/configs/default.yaml

    # Run specific ablations
    python run_experiment.py --ablation --config experiments/configs/default.yaml \
        --models full_model edg_only dsrs_only two_tower

    # Generate synthetic data only
    python run_experiment.py --generate-data

    # Download real datasets
    python run_experiment.py --download criteo
    python run_experiment.py --download mind
    python run_experiment.py --download amazon
"""

import argparse
import logging
import sys
from pathlib import Path

import torch


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Project AURORA-G: Multimodal Graph Foundation Model Evaluation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/configs/default.yaml",
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run full ablation study",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific ablation models to run",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for results",
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate synthetic dataset and exit",
    )
    parser.add_argument(
        "--download",
        type=str,
        choices=["criteo", "mind", "amazon"],
        help="Download a real dataset and exit",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("aurora-g")

    # Set seeds
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Handle data-only modes
    if args.generate_data:
        from data.download import generate_synthetic
        path = generate_synthetic(seed=args.seed)
        logger.info("Synthetic data generated at: %s", path)
        return

    if args.download:
        if args.download == "criteo":
            from data.download import download_criteo
            path = download_criteo()
        elif args.download == "mind":
            from data.download import download_mind
            path = download_mind()
        elif args.download == "amazon":
            from data.download import download_amazon
            path = download_amazon()
        logger.info("Dataset downloaded to: %s", path)
        return

    # Run experiments
    if args.ablation:
        from experiments.ablation import AblationRunner
        runner = AblationRunner(
            base_config_path=args.config,
            output_dir=str(Path(args.output_dir) / "ablation"),
            ablations=args.models,
        )
        dashboard = runner.run()

        # Print comparison table
        logger.info("\n" + "=" * 80)
        logger.info("ABLATION RESULTS")
        logger.info("=" * 80)
        for entry in dashboard.get("comparison_table", []):
            if "error" in entry:
                logger.info("  %-20s ERROR: %s", entry["model"], entry["error"])
            else:
                logger.info(
                    "  %-20s PR-AUC=%.4f  ROC-AUC=%.4f  Recall@20=%.4f  NDCG@10=%.4f",
                    entry.get("model", "?"),
                    entry.get("pr_auc", 0),
                    entry.get("roc_auc", 0),
                    entry.get("recall@20", 0),
                    entry.get("ndcg@10", 0),
                )

        analysis = dashboard.get("analysis_vs_two_tower", {})
        if analysis:
            logger.info("\nDelta vs Two-Tower baseline:")
            for model, stats in analysis.items():
                logger.info(
                    "  %-20s Δ PR-AUC=%+.4f (%+.2f%%) %s",
                    model,
                    stats["pr_auc_delta"],
                    stats["pr_auc_relative_pct"],
                    "PASS" if stats["meets_3pct_threshold"] else "FAIL",
                )
    else:
        from experiments.runner import ExperimentRunner
        runner = ExperimentRunner(
            config_path=args.config,
            output_dir=args.output_dir,
        )
        results = runner.run()

        eval_data = results.get("evaluation", {})
        ranking = eval_data.get("ranking", {})
        logger.info("\nResults for %s:", results.get("model_type", "unknown"))
        logger.info("  PR-AUC:    %.4f", ranking.get("pr_auc", 0))
        logger.info("  ROC-AUC:   %.4f", ranking.get("roc_auc", 0))
        logger.info("  F1:        %.4f", ranking.get("f1", 0))
        logger.info("  Recall@20: %.4f",
                     eval_data.get("retrieval", {}).get("recall@20", 0))
        logger.info("  NDCG@10:   %.4f",
                     eval_data.get("retrieval", {}).get("ndcg@10", 0))


if __name__ == "__main__":
    main()
