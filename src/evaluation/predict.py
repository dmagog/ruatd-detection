"""Run a trained encoder over a CSV (e.g. RuATD-2022 test.csv) and produce
a Kaggle submission file.

The CSV must have at minimum the columns ``Id`` and ``Text`` (RuATD-2022
schema). Output is a CSV with ``Id, Class`` per the competition format.

Resumable: predictions are flushed to ``output_path`` every
``flush_every`` batches (default 50). On a re-run with the same
``output_path``, we read whichever ``Id``s have already been predicted and
skip them. This survives both Kaggle 12h limit and any flaky run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from src.data.loader import ID2LABEL, MULTICLASS_LABELS

BINARY_LABEL_MAP = {0: "H", 1: "M"}


@dataclass(frozen=True)
class PredictConfig:
    checkpoint: Path           # local path to a trained HF checkpoint
    csv_path: Path             # RuATD-2022 test.csv (or any CSV with Id/Text)
    output_path: Path          # where to write the submission
    task: str = "binary"       # "binary" or "multiclass"
    max_length: int = 256
    batch_size: int = 64
    device: str = "auto"       # "auto" | "cuda" | "mps" | "cpu"
    flush_every: int = 50      # flush to ``output_path`` every N batches
    resume: bool = True        # skip Ids already in output_path


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _decode_label(idx: int, task: str) -> str:
    """Map predicted int to the *competition's* string format.

    RuATD-2022 expects ``H``/``M`` for binary and the model name for
    multiclass (matching its train ``Class`` column).
    """
    if task == "binary":
        return BINARY_LABEL_MAP[idx]
    return ID2LABEL[idx]


def _atomic_csv_write(df: pd.DataFrame, path: Path) -> None:
    """Replace ``path`` with the contents of ``df`` atomically.

    We write to a sibling .tmp file then ``os.replace`` — that way a Ctrl+C
    or kill in the middle of writing never leaves the submission file
    partially written / corrupted.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def predict_to_submission(cfg: PredictConfig) -> Path:
    """Predict on the CSV and write a competition-format submission.

    Resumable: writes the submission file every ``cfg.flush_every`` batches.
    On restart with ``cfg.resume=True``, reads the existing submission file
    and skips any ``Id`` already present, so a crashed run picks up where
    it stopped.
    """
    df = pd.read_csv(cfg.csv_path)
    if not {"Id", "Text"}.issubset(df.columns):
        raise ValueError(
            f"expected columns Id, Text in {cfg.csv_path}, got {list(df.columns)}"
        )

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: load whichever Ids are already predicted from a prior run.
    done: dict[int, str] = {}
    if cfg.resume and cfg.output_path.exists():
        try:
            prev = pd.read_csv(cfg.output_path)
            done = dict(zip(prev["Id"].tolist(), prev["Class"].tolist()))
            print(f"  resume: {len(done):,} existing predictions in "
                  f"{cfg.output_path}")
        except Exception as e:  # pragma: no cover
            print(f"  resume: ignored existing file ({e!r}); starting fresh")

    todo_mask = ~df["Id"].isin(done)
    todo_df = df.loc[todo_mask].reset_index(drop=True)
    print(f"  total: {len(df):,}  remaining: {len(todo_df):,}")

    if len(todo_df) == 0:
        print("  nothing to predict; final file already complete.")
        return cfg.output_path

    device = _resolve_device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.checkpoint), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(cfg.checkpoint))
    model.to(device).eval()
    if cfg.task == "multiclass" and model.config.num_labels != len(MULTICLASS_LABELS):
        raise ValueError(
            f"checkpoint has {model.config.num_labels} labels, "
            f"expected {len(MULTICLASS_LABELS)}"
        )

    texts = todo_df["Text"].astype(str).tolist()
    ids = todo_df["Id"].tolist()
    new_classes: list[str] = []

    def _flush() -> None:
        # Build the full submission from {done} plus what we computed in this run.
        running = dict(done)
        for i, c in zip(ids[: len(new_classes)], new_classes):
            running[i] = c
        # Preserve original CSV row order — Kaggle competitions usually require
        # the same ``Id`` order as ``test.csv``.
        ordered = pd.DataFrame({"Id": df["Id"]})
        ordered["Class"] = ordered["Id"].map(running)
        # Drop any not-yet-predicted rows so we never write NaN to disk.
        ordered = ordered.dropna(subset=["Class"])
        _atomic_csv_write(ordered, cfg.output_path)

    with torch.inference_mode():
        n_batches = (len(texts) + cfg.batch_size - 1) // cfg.batch_size
        for bi in range(n_batches):
            i = bi * cfg.batch_size
            batch = texts[i:i + cfg.batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True,
                max_length=cfg.max_length, return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.float().cpu().numpy()
            preds = logits.argmax(axis=-1)
            new_classes.extend(_decode_label(int(p), cfg.task) for p in preds)

            if (bi + 1) % cfg.flush_every == 0 or bi + 1 == n_batches:
                _flush()
                pct = 100 * (bi + 1) / n_batches
                print(f"  batch {bi + 1}/{n_batches} ({pct:5.1f}%)  "
                      f"flushed {len(new_classes):,} new preds")

    _flush()
    return cfg.output_path
