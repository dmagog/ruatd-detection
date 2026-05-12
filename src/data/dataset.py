"""Dataset preparation: tokenization + label encoding for CoAT.

We keep this thin — the heavy lifting is done by HF ``datasets`` and
``transformers``. This module just wires our schema (text/label) to the
encoder-specific tokenizer and produces a :class:`DatasetDict` ready for
``Trainer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .loader import LABEL2ID, TaskName

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"


@dataclass(frozen=True)
class TokenizeConfig:
    backbone: str
    max_length: int = 256
    truncation: str = "longest_first"


def build_tokenizer(cfg: TokenizeConfig) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(cfg.backbone, use_fast=True)


def _label_to_int(example: dict[str, Any], task: TaskName) -> dict[str, Any]:
    """Coerce label to int.

    The HF dump ships labels as strings for ``authorship`` (e.g. ``"Human"``)
    and integers for ``binary``. We normalize to int so HF Trainer can use
    them directly.
    """
    label = example[LABEL_COLUMN]
    if isinstance(label, str):
        if task == "binary":
            # Some dumps may use "H"/"M" — handle both.
            label = 1 if label.strip().lower().startswith("m") else 0
        else:
            label = LABEL2ID[label]
    example[LABEL_COLUMN] = int(label)
    return example


def encode(
    dsd: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    cfg: TokenizeConfig,
    task: TaskName,
) -> DatasetDict:
    """Tokenize and encode labels in-place. Returns a new DatasetDict."""
    # Normalize labels first
    dsd = dsd.map(lambda ex: _label_to_int(ex, task), desc="encode labels")

    def _tok(batch: dict[str, list]) -> dict[str, list]:
        return tokenizer(
            batch[TEXT_COLUMN],
            max_length=cfg.max_length,
            truncation=True,
            padding=False,  # dynamic padding via DataCollator
        )

    keep_cols = {LABEL_COLUMN}
    drop_cols = [c for c in dsd["train"].column_names if c not in keep_cols]

    dsd = dsd.map(
        _tok,
        batched=True,
        batch_size=512,
        remove_columns=drop_cols,
        desc="tokenize",
    )
    # HF Trainer expects column ``labels`` (plural); rename here.
    dsd = dsd.rename_column(LABEL_COLUMN, "labels")
    return dsd
