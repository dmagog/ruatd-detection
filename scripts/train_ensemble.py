"""Train a LightGBM stacker on top of pre-computed feature blocks.

Reads ``.npz`` files produced by ``compute_features.py`` for inner_train,
inner_val and (held-out) test. Concatenates the requested feature blocks,
fits a LightGBM classifier on inner_train with early stopping on inner_val,
and reports accuracy / macro-F1 on test.

Usage::

    python scripts/train_ensemble.py \\
        --train data/processed/feat_train.npz \\
        --val   data/processed/feat_inner_val.npz \\
        --test  data/processed/feat_test.npz \\
        --include encoder perplexity stylometric \\
        --output checkpoints/ensemble_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

DEFAULT_INCLUDE_PREFIXES = ("encoder", "perplexity", "stylometric")


def _stack_blocks(npz, include: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Stack the requested blocks from an npz into a single (N, F) matrix.

    The block names match keys in the npz (e.g. ``encoder``, ``encoder_rubert``,
    ``encoder_mdeberta``, ``perplexity``, ``stylometric``).
    """
    parts: list[np.ndarray] = []
    for b in include:
        if b not in npz.files:
            raise SystemExit(
                f"missing block {b!r} in npz; available: {list(npz.files)}"
            )
        parts.append(np.asarray(npz[b], dtype=np.float32))
    names: list[str] = []
    if "feature_names" in npz.files:
        names = list(np.asarray(npz["feature_names"]))
    return np.concatenate(parts, axis=1), names


def _resolve_include(args_include: Sequence[str], npz_files: Sequence[str]) -> list[str]:
    """If user passed --include with an explicit list, take it verbatim.

    Otherwise pick everything in the npz that starts with one of the default
    prefixes — i.e. ``encoder*``, ``perplexity``, ``stylometric``.
    """
    if args_include:
        return list(args_include)
    return [
        b for b in npz_files
        if any(b == p or b.startswith(p) for p in DEFAULT_INCLUDE_PREFIXES)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--include", nargs="+", default=[],
                        help="Block names to stack. If empty, auto-pick all "
                             "blocks starting with any of "
                             f"{list(DEFAULT_INCLUDE_PREFIXES)}.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory to write model + metrics into.")
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-rounds", type=int, default=2000)
    parser.add_argument("--early-stop", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_npz = np.load(args.train)
    val_npz = np.load(args.val)
    test_npz = np.load(args.test)

    include = _resolve_include(args.include, list(train_npz.files))
    print(f"include blocks: {include}")

    X_train, _ = _stack_blocks(train_npz, include)
    y_train = train_npz["labels"].astype(np.int64)
    X_val, _ = _stack_blocks(val_npz, include)
    y_val = val_npz["labels"].astype(np.int64)
    X_test, _ = _stack_blocks(test_npz, include)
    y_test = test_npz["labels"].astype(np.int64)

    # If test labels are -1 (hidden), we still write predictions but skip eval.
    test_has_labels = (y_test >= 0).all()

    print(f"shapes: train={X_train.shape}  val={X_val.shape}  test={X_test.shape}")
    print(f"test has labels: {test_has_labels}")

    n_classes = max(int(y_train.max()) + 1, int(y_val.max()) + 1)
    objective = "binary" if n_classes == 2 else "multiclass"
    metric = "binary_logloss" if n_classes == 2 else "multi_logloss"

    params = {
        "objective": objective,
        "metric": metric,
        "num_leaves": args.num_leaves,
        "learning_rate": args.learning_rate,
        "feature_pre_filter": False,
        "verbose": -1,
        "seed": args.seed,
    }
    if objective == "multiclass":
        params["num_class"] = n_classes

    train_ds = lgb.Dataset(X_train, label=y_train)
    val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds)
    booster = lgb.train(
        params,
        train_ds,
        num_boost_round=args.num_rounds,
        valid_sets=[val_ds],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=args.early_stop),
            lgb.log_evaluation(period=50),
        ],
    )

    # Evaluate
    def predict(X: np.ndarray) -> np.ndarray:
        proba = booster.predict(X)
        if objective == "binary":
            return (proba > 0.5).astype(np.int64)
        return proba.argmax(axis=1)

    val_pred = predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    val_f1m = f1_score(y_val, val_pred, average="macro", zero_division=0.0)
    print(f"\nVAL  acc={val_acc:.4f}  f1_macro={val_f1m:.4f}")

    test_pred = predict(X_test)
    if test_has_labels:
        test_acc = accuracy_score(y_test, test_pred)
        test_f1m = f1_score(y_test, test_pred, average="macro", zero_division=0.0)
        print(f"TEST acc={test_acc:.4f}  f1_macro={test_f1m:.4f}")
    else:
        test_acc = test_f1m = float("nan")
        print("TEST: skipped (labels hidden)")

    args.output.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(args.output / "model.txt"))
    metrics = {
        "include": list(include),
        "n_features": int(X_train.shape[1]),
        "val": {"accuracy": val_acc, "f1_macro": val_f1m},
        "test": {"accuracy": test_acc, "f1_macro": test_f1m,
                 "labelled": bool(test_has_labels)},
        "params": params,
        "best_iteration": int(booster.best_iteration or args.num_rounds),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )
    np.save(args.output / "test_predictions.npy", test_pred)
    print(f"\nSaved to {args.output}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
