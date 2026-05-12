"""Download CoAT (RuATD) dataset from HuggingFace Hub into ``data/raw/``.

Usage::

    python scripts/download_data.py            # both tasks
    python scripts/download_data.py --task binary
    python scripts/download_data.py --task multiclass

The script prints split sizes and a peek at one example so you can sanity-check
the schema before wiring up training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a script without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import LoadConfig, load_coat  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=["binary", "multiclass", "both"],
        default="both",
        help="Which task variant to download.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw"),
        help="Where to cache the raw dataset.",
    )
    args = parser.parse_args()

    tasks = ["binary", "multiclass"] if args.task == "both" else [args.task]

    for task in tasks:
        print(f"\n=== Downloading CoAT [{task}] ===")
        cfg = LoadConfig(task=task, cache_dir=args.cache_dir)
        dsd = load_coat(cfg)
        for split, ds in dsd.items():
            print(f"  {split:>10}: {len(ds):>8,} rows | features={list(ds.features)}")
        sample = dsd["train"][0]
        # Truncate long texts for readability
        if "text" in sample and isinstance(sample["text"], str):
            sample = {**sample, "text": sample["text"][:200] + " …"}
        print(f"  example: {sample}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
