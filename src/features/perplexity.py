"""Perplexity-based features from a Russian causal LM.

Inspired by DetectGPT (Mitchell et al., 2023) and Fast-DetectGPT (Bao et al.,
2024). Machine-generated text typically sits in local maxima of an LM's
log-probability landscape, so the *unmodified* log-perplexity is itself a
weak but useful signal — and so are simple aggregates of token-level surprisal.

For our setup we use ``ai-forever/rugpt3small_based_on_gpt2`` by default —
small enough to fit on RTX 2070 and run on Kaggle T4 in reasonable time, yet
trained on enough Russian to give meaningful surprisal estimates.

The features we compute per text:

  * ``ppl``         — exp(mean negative log-likelihood) over tokens.
  * ``mean_nll``    — mean negative log-likelihood (more numerically stable).
  * ``std_nll``     — std of token NLL (≈ surprisal volatility / "burstiness").
  * ``max_nll``     — worst-case token NLL.
  * ``mean_rank``   — mean rank of the realized token in the LM's distribution.
  * ``mean_log_rank`` — mean of log(rank+1).

Token rank is the position of the realised token when the next-token
distribution is sorted descending; it's the same idea as DetectGPT's "rank"
and is robust to scale of logits.

Notes:
    * We disable gradients and use ``torch.inference_mode``.
    * We process in mini-batches with manual padding so we can mask
      contributions from pad tokens out of all reductions.
    * The first token of each sequence has no preceding context for NLL —
      we always start the sum at index 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "ai-forever/rugpt3small_based_on_gpt2"


@dataclass(frozen=True)
class PPLConfig:
    model_name: str = DEFAULT_MODEL
    max_length: int = 512
    batch_size: int = 8
    device: str = "auto"
    dtype: str = "auto"      # "auto" | "fp32" | "fp16" | "bf16"


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_dtype(spec: str, device: torch.device) -> torch.dtype:
    if spec == "fp32":
        return torch.float32
    if spec == "fp16":
        return torch.float16
    if spec == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        # Use fp16 by default on CUDA — small loss in numerics for big speed
        # (and we don't differentiate so we don't need fp32 precision).
        return torch.float16
    return torch.float32


def _iter_batches(items: list[str], n: int) -> Iterator[list[str]]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


@torch.inference_mode()
def compute_features(
    texts: list[str],
    cfg: PPLConfig = PPLConfig(),
) -> np.ndarray:
    """Compute perplexity features for a list of texts.

    Returns:
        Array of shape ``(len(texts), 6)`` with columns
        ``[ppl, mean_nll, std_nll, max_nll, mean_rank, mean_log_rank]``.
    """
    device = _resolve_device(cfg.device)
    dtype = _resolve_dtype(cfg.dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        # ruGPT3 tokenizer has no pad — use eos as pad for batching.
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=dtype)
    model.to(device).eval()
    if hasattr(model.config, "pad_token_id") and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    out_rows: list[np.ndarray] = []
    for batch_texts in _iter_batches(texts, cfg.batch_size):
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=cfg.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        outputs = model(**enc)
        # logits: (B, T, V); shift so logits[:, :-1] predicts input_ids[:, 1:]
        logits = outputs.logits.float()
        shift_logits = logits[:, :-1, :]
        shift_labels = enc["input_ids"][:, 1:]
        shift_mask = enc["attention_mask"][:, 1:].bool()

        # Cross-entropy per token — done manually so we can also extract rank.
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        nll = -log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

        # Rank of the realised token: number of tokens with strictly higher
        # logit, +1 for 1-based rank.
        gt_logit = shift_logits.gather(2, shift_labels.unsqueeze(-1))
        rank = (shift_logits > gt_logit).sum(dim=-1) + 1  # (B, T-1)

        # Mask out padding contributions before reductions.
        mask = shift_mask.float()
        denom = mask.sum(dim=-1).clamp(min=1)

        nll_masked = nll * mask
        nll_sq = (nll * nll) * mask
        rank_masked = rank.float() * mask
        log_rank_masked = torch.log(rank.float().clamp(min=1)) * mask

        mean_nll = nll_masked.sum(dim=-1) / denom
        var_nll = nll_sq.sum(dim=-1) / denom - mean_nll * mean_nll
        std_nll = var_nll.clamp(min=0).sqrt()
        # max_nll: replace pad positions with -inf before max
        big_neg = torch.full_like(nll, -1e9)
        max_nll = torch.where(shift_mask, nll, big_neg).max(dim=-1).values

        mean_rank = rank_masked.sum(dim=-1) / denom
        mean_log_rank = log_rank_masked.sum(dim=-1) / denom

        ppl = torch.exp(mean_nll.clamp(max=50))  # avoid overflow

        rows = torch.stack(
            [ppl, mean_nll, std_nll, max_nll, mean_rank, mean_log_rank],
            dim=-1,
        ).cpu().numpy()
        out_rows.append(rows)

    return np.concatenate(out_rows, axis=0)


FEATURE_NAMES: tuple[str, ...] = (
    "ppl", "mean_nll", "std_nll", "max_nll", "mean_rank", "mean_log_rank",
)
