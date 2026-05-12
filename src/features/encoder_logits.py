"""Extract encoder logits as features for downstream stacking.

Given a fine-tuned sequence-classification checkpoint, run inference over a
list of texts and return the raw logit vector per example. We don't softmax
here — LightGBM/LR stackers are happy with logits and they preserve more
information than softmax-then-clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


@dataclass(frozen=True)
class EncoderConfig:
    checkpoint: Path
    max_length: int = 256
    batch_size: int = 64
    device: str = "auto"


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def compute_logits(texts: list[str], cfg: EncoderConfig) -> np.ndarray:
    """Return ``(N, num_labels)`` array of logits."""
    device = _resolve_device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.checkpoint), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(cfg.checkpoint))
    model.to(device).eval()

    all_logits: list[np.ndarray] = []
    for i in range(0, len(texts), cfg.batch_size):
        batch = texts[i:i + cfg.batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=cfg.max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc).logits.float().cpu().numpy()
        all_logits.append(out)
    return np.concatenate(all_logits, axis=0)
