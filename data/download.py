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
