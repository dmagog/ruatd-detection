"""CoAT / RuATD dataset loaders.

We support two task variants of the CoAT dataset:

* ``binary`` — human (0) vs machine (1) classification
* ``multiclass`` — 14-way authorship attribution

The dataset is published on HuggingFace Hub under ``RussianNLP/coat`` with
``configs`` for both task variants. We cache locally to ``data/raw/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from datasets import ClassLabel, DatasetDict, load_dataset

TaskName = Literal["binary", "multiclass"]

# Mapping: task -> (HF dataset id, HF subset name).
# CoAT on the Hub uses subset names ``binary`` and ``authorship`` — we keep
# ``multiclass`` as the public-facing task name in our codebase (matching the
# RuATD-2022 vocabulary) and translate to ``authorship`` when hitting HF.
_HF_SUBSETS: dict[TaskName, tuple[str, str]] = {
    "binary": ("RussianNLP/coat", "binary"),
    "multiclass": ("RussianNLP/coat", "authorship"),
}

# Authorship-attribution label set (14 classes). Order matches the CoAT paper.
MULTICLASS_LABELS: tuple[str, ...] = (
    "Human",
    "OPUS-MT",
    "M2M-100",
    "M-BART",
    "M-BART50",
    "ruGPT2-Large",
    "ruGPT3-Small",
    "ruGPT3-Medium",
    "ruGPT3-Large",
    "ruT5-Base",
    "ruT5-Large",
    "ruT5-Base-Multitask",
    "mT5-Small",
    "mT5-Large",
)
LABEL2ID = {label: i for i, label in enumerate(MULTICLASS_LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


@dataclass(frozen=True)
class LoadConfig:
    """Configuration for dataset loading."""

    task: TaskName = "binary"
    cache_dir: Path = Path("data/raw")
    streaming: bool = False


def load_coat(cfg: LoadConfig) -> DatasetDict:
    """Load CoAT dataset from HuggingFace Hub.

    Returns a :class:`DatasetDict` with ``train``/``validation``/``test`` splits.
    Each example has at minimum ``text`` and ``label`` fields.

    Notes:
        If the HF subset names diverge from what's hardcoded above, this will
        fail loudly — that's intentional. Users should fix the mapping in this
        module rather than silently fall back.
    """
    repo_id, subset = _HF_SUBSETS[cfg.task]
    cache_dir = cfg.cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    dsd = load_dataset(
        repo_id,
        name=subset,
        cache_dir=str(cache_dir),
        streaming=cfg.streaming,
    )
    if not isinstance(dsd, DatasetDict):  # streaming returns IterableDatasetDict
        # We don't support streaming in the rest of the pipeline yet.
        raise NotImplementedError(
            "streaming=True is not supported by downstream code; set False."
        )
    return dsd


def num_labels(task: TaskName) -> int:
    """Number of target classes for a given task."""
    if task == "binary":
        return 2
    if task == "multiclass":
        return len(MULTICLASS_LABELS)
    raise ValueError(f"unknown task: {task}")


def split_for_training(
    dsd: DatasetDict,
    *,
    inner_val_size: float = 0.1,
    seed: int = 42,
    task: TaskName = "binary",
) -> DatasetDict:
    """Re-split CoAT for training under hidden-test conditions.

    The HF dump ships:
      * ``train``      — 172k examples with real labels
      * ``validation`` — 24.6k with real labels
      * ``test``       — 48.7k with **placeholder labels** (-1 for binary,
        ``"0"`` for multiclass) — the gold labels are kept secret by the
        organisers for the Kaggle leaderboard.

    Standard practice in this situation is:

      * use ``validation`` as our held-out *test* set — we never train or
        select hyperparameters on it,
      * carve a small ``inner_val`` out of ``train`` (stratified) for
        early stopping / model selection during training,
      * ignore the official ``test`` split (we have no labels for it).

    This function performs the carve and returns a DatasetDict with keys
    ``train`` (≈90% of original train), ``validation`` (the carved 10%) and
    ``test`` (the original ``validation`` of CoAT).

    Args:
        dsd: a DatasetDict as returned by :func:`load_coat`.
        inner_val_size: fraction of original train to use as inner validation.
        seed: RNG seed for reproducible splitting.
        task: needed to pick the column to stratify on.
    """
    train = dsd["train"]
    held_out = dsd["validation"]  # this is what we will treat as test

    if inner_val_size == 0:
        # Full-train mode: use ALL of CoAT train (no inner-val split), and
        # use CoAT validation simultaneously as eval AND test. The model
        # will be selected on it but we still report numbers on it for
        # consistency with prior runs.
        return DatasetDict({
            "train": train,
            "validation": held_out,
            "test": held_out,
        })

    if not 0.0 < inner_val_size < 0.5:
        raise ValueError(f"inner_val_size out of range: {inner_val_size}")

    # ``train_test_split(stratify_by_column=...)`` requires a ClassLabel feature.
    # CoAT ships ``label`` as Value(int) for binary and Value(string) for
    # authorship — we normalize both to int first, then cast to ClassLabel.
    if task == "binary":
        names = ["human", "machine"]
        train_cl = train.cast_column("label", ClassLabel(names=names))
    else:
        names = list(MULTICLASS_LABELS)
        # Strings → ints aligned with MULTICLASS_LABELS index, then cast.
        train_cl = train.map(
            lambda ex: {"label": LABEL2ID[ex["label"]]
                        if isinstance(ex["label"], str) else int(ex["label"])},
            desc="encode labels (str → int)",
        )
        train_cl = train_cl.cast_column("label", ClassLabel(names=names))

    split = train_cl.train_test_split(
        test_size=inner_val_size,
        seed=seed,
        stratify_by_column="label",
    )
    return DatasetDict(
        {
            "train": split["train"],
            "validation": split["test"],
            "test": held_out,
        }
    )
