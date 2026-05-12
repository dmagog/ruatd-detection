"""Apply a trained LightGBM stacker to RuATD-2022 binary test features and
write a Kaggle-format submission.

Inputs:
  --model     path to model.txt produced by train_ensemble.py
  --features  npz produced by compute_features.py --csv-path ... (must have
              the same block names as the training features)

Output: ``--output`` CSV with columns ``Id, Class`` (H/M).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_INCLUDE_PREFIXES = ("encoder", "perplexity", "stylometric")
BIN_MAP = {0: "H", 1: "M"}


def _resolve_include(npz_files: list[str], explicit: list[str]) -> list[str]:
    if explicit:
        return explicit
    return [b for b in npz_files
            if any(b == p or b.startswith(p) for p in DEFAULT_INCLUDE_PREFIXES)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include", nargs="+", default=[],
                        help="Override block selection (defaults to all "
                             "encoder*/perplexity/stylometric in npz).")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    npz = np.load(args.features)
    include = _resolve_include(list(npz.files), args.include)
    print(f"include blocks: {include}")
    parts = [np.asarray(npz[b], dtype=np.float32) for b in include]
    X = np.concatenate(parts, axis=1)
    ids = np.asarray(npz["ids"])
    print(f"X shape={X.shape}  ids={len(ids):,}")

    booster = lgb.Booster(model_file=str(args.model))
    proba = booster.predict(X)
    if proba.ndim == 1:        # binary
        pred = (proba > args.threshold).astype(int)
    else:                       # multiclass
        pred = proba.argmax(axis=1)
    classes = [BIN_MAP.get(int(p), str(int(p))) for p in pred]

    sub = pd.DataFrame({"Id": ids, "Class": classes})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False)
    counts = sub["Class"].value_counts().to_dict()
    print(f"saved {args.output}  rows={len(sub)}  H/M={counts}")

    # Save a side-by-side proba file for downstream blending if useful
    npy = args.output.with_suffix(".proba.npy")
    np.save(npy, proba)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
