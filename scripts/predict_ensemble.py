"""Predict with a trained LightGBM stacker over a feature matrix.

Reads ``feat_*.npz`` (output of ``compute_features.py``) and a LightGBM model
saved by ``train_ensemble.py``, predicts the class for each row and writes
a Kaggle-format submission CSV (``Id, Class``).

Usage::

    python scripts/predict_ensemble.py \\
        --features data/processed/features/feat_ruatd_test.npz \\
        --model    checkpoints/ensemble_v1/model.txt \\
        --csv      data/external/ruatd-2022/binary/test.csv \\
        --output   submissions/ensemble_v1.csv \\
        --task     binary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_ensemble import (  # noqa: E402
    DEFAULT_INCLUDE_PREFIXES,
    _resolve_include,
    _stack_blocks,
)
from src.data.loader import ID2LABEL  # noqa: E402

BINARY_LABEL_MAP = {0: "H", 1: "M"}


def _decode(idx: int, task: str) -> str:
    if task == "binary":
        return BINARY_LABEL_MAP[int(idx)]
    return ID2LABEL[int(idx)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True,
                        help="Path to feat_*.npz produced by compute_features.py")
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to LightGBM model.txt from train_ensemble.py")
    parser.add_argument("--csv", type=Path, required=True,
                        help="Original RuATD-2022 test.csv (for Id ordering)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--include", nargs="+", default=[],
                        help="Block names to stack — must match what the "
                             "model was trained on. Empty = auto-pick prefixes.")
    args = parser.parse_args()

    npz = np.load(args.features)
    include = _resolve_include(args.include, list(npz.files))
    print(f"include blocks: {include}")
    X, _ = _stack_blocks(npz, include)
    ids_feat = npz["ids"].astype(np.int64)
    print(f"  feature matrix: {X.shape}")

    booster = lgb.Booster(model_file=str(args.model))
    proba = booster.predict(X)
    if args.task == "binary":
        preds = (proba > 0.5).astype(np.int64)
    else:
        preds = proba.argmax(axis=1)
    classes = np.array([_decode(p, args.task) for p in preds])

    # Kaggle expects the same Id ordering as the original test.csv.
    test_df = pd.read_csv(args.csv)
    if not {"Id"}.issubset(test_df.columns):
        raise SystemExit(f"missing Id column in {args.csv}")
    feat_lookup = dict(zip(ids_feat.tolist(), classes.tolist()))
    sub = pd.DataFrame({"Id": test_df["Id"]})
    sub["Class"] = sub["Id"].map(feat_lookup)
    if sub["Class"].isna().any():
        n_missing = sub["Class"].isna().sum()
        raise SystemExit(
            f"{n_missing} rows in test.csv have no feature row. "
            "Did compute_features.py run on the same CSV?"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False)
    counts = sub["Class"].value_counts().to_dict()
    print(f"\nWrote {args.output}  rows={len(sub)}  H/M={counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
