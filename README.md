# planetgraph

**Project AURORA-G** — Veylan Multimodal Graph Foundation Evaluation

PLANET-inspired Multimodal Graph Foundation Model (MGFM) for adtech graph environments, evaluating topology-aware cross-modal interaction (EDG) and discretized shared representation space alignment (DSRS).

## Architecture

- **EDG** (Embedding-wise Domain Gating): Per-modality neighborhood aggregation with cross-modal Mixture-of-Experts and softmax gating
- **DSRS** (Discretized Shared Representation Space): Concept codebook alignment with contrastive and KL-based losses
- **MGFM**: Full model combining modality encoders, EDG layers, DSRS, attention fusion, and ranking head

## Structure

```
data/           Data download, graph construction, dataset wrappers
models/         EDG, DSRS, MGFM, and baseline model implementations
train/          Training pipeline and loss functions
eval/           Metrics and evaluation pipeline
experiments/    Experiment runner, ablation runner, YAML configs
```

## Usage

```bash
# Single experiment
python run_experiment.py --config experiments/configs/default.yaml

# Full ablation study
python run_experiment.py --ablation --config experiments/configs/default.yaml

# Generate synthetic data
python run_experiment.py --generate-data
```

## Baselines

1. Two-Tower Ranker
2. Late Fusion GNN
3. CLIP-style Retrieval

## Requirements

See `requirements.txt`. Core: PyTorch, PyTorch Geometric, Transformers, FAISS, scikit-learn, pandas.
