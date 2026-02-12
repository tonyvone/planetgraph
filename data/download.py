"""Dataset download and preparation scripts.

Supports:
  - Criteo Display Advertising Challenge (primary adtech dataset)
  - MIND: Microsoft News Dataset (multimodal secondary)
  - Amazon Product Advertising Dataset (optional multimodal)
"""

import os
import logging
import hashlib
import subprocess
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

DATA_ROOT = Path(__file__).resolve().parent.parent / "data_store"


def _download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download a file with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info("File already exists: %s", dest)
        return
    logger.info("Downloading %s -> %s", url, dest)
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            pbar.update(len(chunk))


def _extract(archive: Path, dest_dir: Path) -> None:
    """Extract tar.gz or zip archives."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = archive.name
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        subprocess.run(["tar", "xzf", str(archive), "-C", str(dest_dir)], check=True)
    elif name.endswith(".zip"):
        subprocess.run(["unzip", "-o", str(archive), "-d", str(dest_dir)], check=True)
    else:
        logger.warning("Unknown archive format: %s", name)


# ---------------------------------------------------------------------------
# Criteo Display Advertising Challenge
# ---------------------------------------------------------------------------

CRITEO_URL = "https://labs.criteo.com/wp-content/uploads/2015/04/dac_sample.tar.gz"


def download_criteo(root: Optional[Path] = None) -> Path:
    """Download and extract Criteo DAC sample dataset.

    The sample dataset (~2.4 GB uncompressed) contains click logs with
    13 numerical features and 26 categorical features plus a binary label.

    Returns:
        Path to the extracted dataset directory.
    """
    root = Path(root) if root else DATA_ROOT / "criteo"
    archive = root / "dac_sample.tar.gz"
    _download_file(CRITEO_URL, archive)
    extracted = root / "dac_sample"
    if not extracted.exists():
        _extract(archive, root)
    return root


# ---------------------------------------------------------------------------
# MIND: Microsoft News Dataset
# ---------------------------------------------------------------------------

MIND_URLS = {
    "train": "https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip",
    "dev": "https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip",
}


def download_mind(root: Optional[Path] = None) -> Path:
    """Download and extract MIND-small dataset.

    Contains news articles with titles, abstracts, categories, entities,
    and user click histories.

    Returns:
        Path to the extracted dataset directory.
    """
    root = Path(root) if root else DATA_ROOT / "mind"
    for split, url in MIND_URLS.items():
        archive = root / f"MINDsmall_{split}.zip"
        _download_file(url, archive)
        dest = root / split
        if not dest.exists():
            _extract(archive, root)
    return root


# ---------------------------------------------------------------------------
# Amazon Product Reviews
# ---------------------------------------------------------------------------

AMAZON_META_URL = (
    "https://datarepo.eng.ucsd.edu/mcauley_group/data/"
    "amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz"
)
AMAZON_REVIEW_URL = (
    "https://datarepo.eng.ucsd.edu/mcauley_group/data/"
    "amazon_2023/raw/review_categories/Electronics.jsonl.gz"
)


def download_amazon(root: Optional[Path] = None) -> Path:
    """Download Amazon Electronics reviews and metadata.

    Returns:
        Path to the dataset directory.
    """
    root = Path(root) if root else DATA_ROOT / "amazon"
    _download_file(AMAZON_META_URL, root / "meta_Electronics.jsonl.gz")
    _download_file(AMAZON_REVIEW_URL, root / "Electronics.jsonl.gz")
    return root


# ---------------------------------------------------------------------------
# Synthetic fallback (for testing without large downloads)
# ---------------------------------------------------------------------------


def generate_synthetic(root: Optional[Path] = None, n_creatives: int = 1000,
                       n_audiences: int = 5000, n_placements: int = 200,
                       n_interactions: int = 50000, seed: int = 42) -> Path:
    """Generate a synthetic adtech graph dataset for rapid prototyping.

    Returns:
        Path to the generated dataset directory.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.RandomState(seed)
    root = Path(root) if root else DATA_ROOT / "synthetic"
    root.mkdir(parents=True, exist_ok=True)

    # Creative features: 13 numerical + 26 categorical (mimicking Criteo schema)
    num_feats = rng.randn(n_creatives, 13).astype(np.float32)
    cat_feats = rng.randint(0, 100, size=(n_creatives, 26)).astype(np.int32)
    creative_df = pd.DataFrame(
        {**{f"num_{i}": num_feats[:, i] for i in range(13)},
         **{f"cat_{i}": cat_feats[:, i] for i in range(26)}}
    )
    creative_df.index.name = "creative_id"
    creative_df.to_csv(root / "creatives.csv")

    # Audience features
    aud_feats = rng.randn(n_audiences, 8).astype(np.float32)
    aud_df = pd.DataFrame({f"aud_{i}": aud_feats[:, i] for i in range(8)})
    aud_df.index.name = "audience_id"
    aud_df.to_csv(root / "audiences.csv")

    # Placement features
    plc_feats = rng.randn(n_placements, 4).astype(np.float32)
    plc_df = pd.DataFrame({f"plc_{i}": plc_feats[:, i] for i in range(4)})
    plc_df.index.name = "placement_id"
    plc_df.to_csv(root / "placements.csv")

    # Interactions
    creative_ids = rng.randint(0, n_creatives, n_interactions)
    audience_ids = rng.randint(0, n_audiences, n_interactions)
    placement_ids = rng.randint(0, n_placements, n_interactions)
    clicks = rng.binomial(1, 0.05, n_interactions)
    conversions = clicks * rng.binomial(1, 0.1, n_interactions)
    timestamps = np.sort(rng.randint(0, 1_000_000, n_interactions))

    interactions_df = pd.DataFrame({
        "creative_id": creative_ids,
        "audience_id": audience_ids,
        "placement_id": placement_ids,
        "click": clicks,
        "conversion": conversions,
        "timestamp": timestamps,
    })
    interactions_df.to_csv(root / "interactions.csv", index=False)

    logger.info("Synthetic dataset generated at %s", root)
    return root


# ---------------------------------------------------------------------------
# Criteo-format dataset generator (realistic simulation)
# ---------------------------------------------------------------------------


def generate_criteo_format(
    root: Optional[Path] = None,
    n_rows: int = 100_000,
    seed: int = 42,
) -> Path:
    """Generate a Criteo DAC-format dataset with realistic distributions.

    Produces a TSV file mimicking the real Criteo Display Advertising Challenge
    format: label \\t I1..I13 \\t C1..C26

    The generated data has:
      - ~3.4% positive click rate (matching real Criteo)
      - Log-normal distributed numerical features
      - Hashed categorical features with power-law popularity
      - Feature-label correlations so models can learn meaningful patterns

    Args:
        root: Output directory.
        n_rows: Number of interaction rows to generate.
        seed: Random seed.

    Returns:
        Path to directory containing the generated data.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.RandomState(seed)
    root = Path(root) if root else DATA_ROOT / "criteo"
    root.mkdir(parents=True, exist_ok=True)

    logger.info("Generating Criteo-format dataset: %d rows", n_rows)

    # --- Latent factors that drive click probability ---
    # Simulate user interest (latent), ad quality (latent), placement quality
    n_ads = max(1000, n_rows // 100)
    n_users = max(5000, n_rows // 20)
    n_placements = max(200, n_rows // 500)

    ad_quality = rng.beta(2, 5, n_ads)        # most ads are low quality
    user_propensity = rng.beta(1.5, 8, n_users)  # most users rarely click
    placement_boost = rng.beta(3, 3, n_placements)

    # Assign each row an ad, user, placement
    ad_ids = rng.choice(n_ads, n_rows, p=_power_law_probs(n_ads, rng))
    user_ids = rng.choice(n_users, n_rows, p=_power_law_probs(n_users, rng))
    placement_ids = rng.choice(n_placements, n_rows)

    # Click probability from latent factors
    click_prob = (
        0.5 * ad_quality[ad_ids]
        + 0.3 * user_propensity[user_ids]
        + 0.2 * placement_boost[placement_ids]
    )
    # Scale to realistic CTR (~3.4%)
    click_prob = click_prob * 0.1
    click_prob = np.clip(click_prob, 0.001, 0.5)
    labels = rng.binomial(1, click_prob)

    logger.info("Generated CTR: %.2f%%", labels.mean() * 100)

    # --- 13 Numerical features (I1-I13) ---
    # Real Criteo numericals are counts/frequencies with heavy right skew
    num_features = np.zeros((n_rows, 13), dtype=np.float32)
    for i in range(13):
        base = rng.lognormal(mean=1.0 + i * 0.3, sigma=1.5, size=n_rows)
        # Add correlation with click: clicked items tend to have higher I1, I2
        if i < 5:
            base += labels * rng.exponential(2.0, n_rows)
        # Add some missing values (NaN), like real Criteo
        mask = rng.random(n_rows) < 0.05
        base[mask] = 0.0
        num_features[:, i] = base

    # --- 26 Categorical features (C1-C26) ---
    # Real Criteo categoricals are hex-hashed with varying cardinality
    cat_features = np.zeros((n_rows, 26), dtype=np.int32)
    cardinalities = [
        1000, 500, 200, 50000, 10000, 15, 12000, 600, 3, 50000,
        5000, 200000, 3000, 25, 15000, 100000, 10, 5000, 2000, 4,
        50000, 20, 15, 100000, 5000, 50,
    ]
    for i in range(26):
        card = cardinalities[i]
        # Power-law distributed categories (few popular, many rare)
        probs = _power_law_probs(card, rng)
        cat_features[:, i] = rng.choice(card, n_rows, p=probs)

    # --- Write TSV in Criteo format ---
    tsv_path = root / "dac_sample.txt"
    logger.info("Writing Criteo TSV to %s", tsv_path)

    with open(tsv_path, "w") as f:
        for row_idx in range(n_rows):
            parts = [str(labels[row_idx])]
            for i in range(13):
                val = num_features[row_idx, i]
                parts.append(str(int(val)) if val != 0 else "")
            for i in range(26):
                parts.append(format(cat_features[row_idx, i], "08x"))
            f.write("\t".join(parts) + "\n")

    # --- Also write as structured CSVs for our graph builder ---
    # Creative = ad (unique ads with their average features)
    ad_num_means = np.zeros((n_ads, 13), dtype=np.float32)
    ad_cat_modes = np.zeros((n_ads, 26), dtype=np.int32)
    for aid in range(n_ads):
        mask = ad_ids == aid
        if mask.sum() > 0:
            ad_num_means[aid] = num_features[mask].mean(axis=0)
            for ci in range(26):
                vals = cat_features[mask, ci]
                ad_cat_modes[aid, ci] = np.bincount(vals).argmax() if len(vals) > 0 else 0

    creative_df = pd.DataFrame(
        {**{f"num_{i}": ad_num_means[:, i] for i in range(13)},
         **{f"cat_{i}": ad_cat_modes[:, i] for i in range(26)}}
    )
    creative_df.index.name = "creative_id"
    creative_df.to_csv(root / "creatives.csv")

    # Audience = user (with average behavioral features)
    user_feats = np.zeros((n_users, 8), dtype=np.float32)
    for uid in range(n_users):
        mask = user_ids == uid
        if mask.sum() > 0:
            user_feats[uid, 0] = mask.sum()  # impression count
            user_feats[uid, 1] = labels[mask].mean()  # historical CTR
            user_feats[uid, 2] = num_features[mask, 0].mean()  # avg I1
            user_feats[uid, 3] = num_features[mask, 1].mean()  # avg I2
            user_feats[uid, 4] = num_features[mask, 2].mean()  # avg I3
            user_feats[uid, 5] = user_propensity[uid]  # latent propensity
            user_feats[uid, 6] = rng.randn()  # noise
            user_feats[uid, 7] = rng.randn()  # noise

    aud_df = pd.DataFrame({f"aud_{i}": user_feats[:, i] for i in range(8)})
    aud_df.index.name = "audience_id"
    aud_df.to_csv(root / "audiences.csv")

    # Placement features
    plc_feats = np.zeros((n_placements, 4), dtype=np.float32)
    for pid in range(n_placements):
        mask = placement_ids == pid
        if mask.sum() > 0:
            plc_feats[pid, 0] = mask.sum()  # impression volume
            plc_feats[pid, 1] = labels[mask].mean()  # placement CTR
            plc_feats[pid, 2] = placement_boost[pid]  # quality
            plc_feats[pid, 3] = rng.randn()

    plc_df = pd.DataFrame({f"plc_{i}": plc_feats[:, i] for i in range(4)})
    plc_df.index.name = "placement_id"
    plc_df.to_csv(root / "placements.csv")

    # Interactions
    timestamps = np.sort(rng.randint(0, 1_000_000, n_rows))
    conversions = labels * rng.binomial(1, 0.1, n_rows)

    interactions_df = pd.DataFrame({
        "creative_id": ad_ids,
        "audience_id": user_ids,
        "placement_id": placement_ids,
        "click": labels,
        "conversion": conversions,
        "timestamp": timestamps,
    })
    interactions_df.to_csv(root / "interactions.csv", index=False)

    logger.info(
        "Criteo-format dataset generated: %d rows, %d ads, %d users, %d placements, CTR=%.2f%%",
        n_rows, n_ads, n_users, n_placements, labels.mean() * 100,
    )
    return root


def _power_law_probs(n: int, rng):
    """Generate power-law probability distribution."""
    import numpy as np
    ranks = np.arange(1, n + 1, dtype=np.float64)
    probs = 1.0 / (ranks ** 1.2)
    # Shuffle so popular items aren't just the first ones
    rng.shuffle(probs)
    return probs / probs.sum()
