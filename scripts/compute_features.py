"""Compute feature matrices for downstream stacking.

For each split (inner_train, inner_val, our held-out test = CoAT validation,
RuATD-2022 test), this script writes one ``.npz`` file with:

  * ``ids``        — example IDs (CoAT) or RuATD ``Id`` column
  * ``labels``     — int labels (or -1 for unlabeled splits)
  * ``encoder``    — (N, K) encoder logits, if --checkpoint passed
  * ``perplexity`` — (N, 6) features from ``src.features.perplexity``
  * ``stylometric``— (N, 14) features from ``src.features.stylometric``
  * ``feature_names`` — concatenated names for each block

Each block can be skipped independently. The downstream ensemble script
treats missing blocks as 0-width.

Usage::

    python scripts/compute_features.py \\
        --task binary \\
        --checkpoint checkpoints/baseline_rubert_binary_kaggle/best \\
        --output data/processed/features.npz \\
        --include encoder perplexity stylometric
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import LABEL2ID, LoadConfig, load_coat, split_for_training  # noqa: E402

BLOCKS = ("encoder", "perplexity", "stylometric")


def _coerce_labels(raw, task: str) -> np.ndarray:
    """Map per-row labels to int (binary) or LABEL2ID index (multiclass).

    Hidden-test placeholders (-1 in binary, "0" in multiclass) become -1.
    """
    out = np.full(len(raw), -1, dtype=np.int64)
    for i, v in enumerate(raw):
        if isinstance(v, str):
            if task == "binary":
                lower = v.strip().lower()
                if lower in {"h", "human", "0"}:
                    out[i] = 0
                elif lower in {"m", "machine", "1"}:
                    out[i] = 1
            else:
                if v in LABEL2ID:
                    out[i] = LABEL2ID[v]
        else:
            iv = int(v)
            if iv >= 0:
                out[i] = iv
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["binary", "multiclass"], required=True)
    parser.add_argument(
        "--split",
        choices=["inner_train", "inner_val", "test"],
        default=None,
        help="Which CoAT split to compute features on. ``test`` here means our "
             "held-out test = the original CoAT 'validation' split. "
             "Mutually exclusive with --csv-path.",
    )
    parser.add_argument(
        "--csv-path", type=Path,
        help="Compute features over an arbitrary CSV (columns Id, Text — "
             "RuATD-2022 schema). Labels will be set to -1. Use to extract "
             "features for the leaderboard test set.",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include", nargs="+", default=list(BLOCKS),
        help="Block names to compute. Built-in: 'encoder', 'perplexity', "
             "'stylometric'. With multi-encoder mode, pass per-encoder names "
             "like 'encoder_rubert' 'encoder_mdeberta' 'encoder_ruroberta'.",
    )
    parser.add_argument("--checkpoint", type=Path,
                        help="Single fine-tuned encoder checkpoint (legacy "
                             "single-encoder mode). Stored as block 'encoder'.")
    parser.add_argument("--encoder", action="append", default=[],
                        metavar="NAME=PATH",
                        help="Multi-encoder mode: repeat per encoder, e.g. "
                             "--encoder rubert=ckpts/rubert "
                             "--encoder mdeberta=ckpts/mdeberta. Logits stored "
                             "as separate blocks 'encoder_<name>'. Combine with "
                             "--include encoder_rubert encoder_mdeberta ... to "
                             "select which to write.")
    parser.add_argument("--encoder-batch-size", type=int, default=64)
    parser.add_argument("--encoder-max-length", type=int, default=256)
    parser.add_argument("--ppl-model",
                        default="ai-forever/rugpt3small_based_on_gpt2")
    parser.add_argument("--ppl-batch-size", type=int, default=8)
    parser.add_argument("--ppl-max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if (args.split is None) == (args.csv_path is None):
        raise SystemExit("pass exactly one of --split or --csv-path")

    if args.csv_path is not None:
        import pandas as pd
        print(f"=== Loading CSV {args.csv_path} ===")
        df = pd.read_csv(args.csv_path)
        if not {"Id", "Text"}.issubset(df.columns):
            raise SystemExit(
                f"expected columns Id, Text in {args.csv_path}, "
                f"got {list(df.columns)}"
            )
        texts = df["Text"].astype(str).tolist()
        ids = np.asarray(df["Id"])
        labels = np.full(len(df), -1, dtype=np.int64)
        print(f"  {len(texts):,} examples (no labels)")
    else:
        print(f"=== Loading CoAT [{args.task}] from {args.cache_dir} ===")
        dsd = load_coat(LoadConfig(task=args.task, cache_dir=args.cache_dir))
        dsd = split_for_training(dsd, inner_val_size=0.1, seed=args.seed,
                                 task=args.task)
        split_map = {
            "inner_train": "train",
            "inner_val": "validation",
            "test": "test",
        }
        ds = dsd[split_map[args.split]]
        print(f"  {args.split} → {len(ds):,} examples")
        texts = list(ds["text"])
        ids = np.asarray(ds["id"]) if "id" in ds.column_names else np.arange(len(ds))
        labels = _coerce_labels(ds["label"], args.task)

    out: dict[str, np.ndarray | list[str]] = {
        "ids": ids,
        "labels": labels,
    }
    feature_names: list[str] = []

    if "stylometric" in args.include:
        from src.features.stylometric import (
            FEATURE_NAMES as STY_NAMES,
            compute_features as sty_compute,
        )
        print("=== stylometric ===")
        X = sty_compute(texts)
        out["stylometric"] = X
        feature_names.extend(f"sty_{n}" for n in STY_NAMES)
        print(f"  shape={X.shape}")

    if "perplexity" in args.include:
        from src.features.perplexity import (
            FEATURE_NAMES as PPL_NAMES,
            PPLConfig,
            compute_features as ppl_compute,
        )
        print("=== perplexity ===")
        X = ppl_compute(
            texts,
            cfg=PPLConfig(
                model_name=args.ppl_model,
                max_length=args.ppl_max_length,
                batch_size=args.ppl_batch_size,
            ),
        )
        out["perplexity"] = X
        feature_names.extend(f"ppl_{n}" for n in PPL_NAMES)
        print(f"  shape={X.shape}")

    encoders: list[tuple[str, Path]] = []
    for spec in args.encoder:
        if "=" not in spec:
            raise SystemExit(f"--encoder expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        encoders.append((name, Path(path)))
    if "encoder" in args.include and args.checkpoint is not None:
        encoders.append(("", args.checkpoint))   # legacy single-encoder slot

    # Filter encoders by --include — caller can ask for a subset like
    # ``--include encoder_rubert encoder_mdeberta``.
    wanted_encoder_blocks = {b for b in args.include if b.startswith("encoder")}
    for name, path in encoders:
        block = "encoder" if name == "" else f"encoder_{name}"
        if "encoder" not in args.include and block not in args.include:
            continue
        from src.features.encoder_logits import EncoderConfig, compute_logits
        print(f"=== {block} ({path}) ===")
        X = compute_logits(
            texts,
            cfg=EncoderConfig(
                checkpoint=path,
                max_length=args.encoder_max_length,
                batch_size=args.encoder_batch_size,
            ),
        )
        out[block] = X
        feature_names.extend(f"{block}_logit_{i}" for i in range(X.shape[1]))
        print(f"  shape={X.shape}")

    out["feature_names"] = np.asarray(feature_names)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"\nWrote {args.output}  ({args.output.stat().st_size / 1024:.0f} KB)")
    return 0


def _peek(arr: Iterable, k: int = 3) -> list:
    return [a for _, a in zip(range(k), arr)]


if __name__ == "__main__":
    raise SystemExit(main())
