"""01 — EDA on CoAT (RuATD).

Run as a script (``python notebooks/01_eda.py``) or open in Jupyter via jupytext.
Outputs go to ``reports/figures/`` so they can be embedded in the Overleaf report
without any manual export step.

Sections:
  1. Sizes and split shapes
  2. Label distributions (binary + 14-class)
  3. Length statistics (chars + tokens) — global and per-class
  4. Sample peeks per class
  5. Leakage check — exact-text duplicates across splits
  6. Token budget — % of texts > 256 / 512 tokens for the planned encoders
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow `python notebooks/01_eda.py` from project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import LoadConfig, load_coat  # noqa: E402

FIGDIR = ROOT / "reports" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


def to_pandas(dsd, split: str) -> pd.DataFrame:
    return dsd[split].to_pandas()


def section_sizes(dsd_bin, dsd_mc) -> None:
    print("\n=== 1. Sizes ===")
    for name, dsd in [("binary", dsd_bin), ("multiclass", dsd_mc)]:
        for split, ds in dsd.items():
            print(f"  {name:>10} / {split:<10}: {len(ds):>8,} | features={list(ds.features)}")


def section_label_balance(dsd_bin, dsd_mc) -> None:
    print("\n=== 2. Label balance ===")
    for split in ("train", "validation", "test"):
        df = to_pandas(dsd_bin, split)
        c = df["label"].value_counts(dropna=False).sort_index()
        machine = c.get(1, 0)
        ratio = machine / c.sum() if c.sum() else float("nan")
        print(f"  binary / {split:<10}: {dict(c)}  (ratio: {ratio:.3f} machine)")

    print("\n  multiclass / per-split label distributions:")
    for split in ("train", "validation", "test"):
        df = to_pandas(dsd_mc, split)
        counts = df["label"].value_counts(dropna=False).sort_index()
        print(f"  multiclass / {split:<10}: {len(counts)} classes; "
              f"top: {dict(list(counts.items())[:3])}")

    # Plot from train only
    df = to_pandas(dsd_mc, "train")
    counts = df["label"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5))
    counts.plot.barh(ax=ax)
    ax.set_xlabel("count (train)")
    ax.set_title("CoAT — class distribution (14 classes, train)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    counts.sort_values().plot.barh(ax=ax)
    ax.set_xlabel("count (train)")
    ax.set_title("CoAT — class distribution (14 classes)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)


def section_lengths(dsd_bin, dsd_mc) -> None:
    print("\n=== 3. Length statistics ===")
    df = to_pandas(dsd_mc, "train").copy()
    df["chars"] = df["text"].str.len()
    df["words"] = df["text"].str.split().str.len()

    print(f"  chars   — mean {df.chars.mean():.0f}  p50 {df.chars.median():.0f}  "
          f"p90 {df.chars.quantile(0.9):.0f}  p99 {df.chars.quantile(0.99):.0f}  "
          f"max {df.chars.max()}")
    print(f"  words   — mean {df.words.mean():.0f}  p50 {df.words.median():.0f}  "
          f"p90 {df.words.quantile(0.9):.0f}  p99 {df.words.quantile(0.99):.0f}")

    # Per-class char length boxplot
    fig, ax = plt.subplots(figsize=(11, 5))
    order = df.groupby("label")["chars"].median().sort_values().index
    df.boxplot(column="chars", by="label", ax=ax, showfliers=False, rot=45)
    ax.set_yscale("log")
    ax.set_ylabel("text length (chars, log)")
    ax.set_title("Length per author (train)")
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(FIGDIR / "02_length_per_class.png", dpi=150)
    plt.close(fig)


def section_samples(dsd_mc) -> None:
    print("\n=== 4. Samples per class (first 1, truncated) ===")
    df = to_pandas(dsd_mc, "train")
    for lbl, sub in df.groupby("label"):
        text = sub["text"].iloc[0]
        snippet = text[:140].replace("\n", " ")
        print(f"  [{lbl:>22}] {snippet}…")


def section_leakage(dsd_bin) -> None:
    print("\n=== 5. Leakage check (exact-text duplicates across splits) ===")
    train = set(to_pandas(dsd_bin, "train")["text"])
    for split in ("validation", "test"):
        other = to_pandas(dsd_bin, split)["text"]
        dup = other.isin(train).sum()
        print(f"  train ∩ {split:<10}: {dup} / {len(other)}  ({dup / len(other):.4%})")


def section_token_budget(dsd_mc) -> None:
    print("\n=== 6. Token budget (rough — by whitespace-split words) ===")
    # We approximate token count by word count × 1.3 (typical BPE inflation
    # for Russian). Real tokenizer-based numbers come later when training.
    df = to_pandas(dsd_mc, "train").copy()
    approx_tokens = df["text"].str.split().str.len() * 1.3
    for budget in (128, 256, 384, 512):
        share = (approx_tokens > budget).mean()
        print(f"  texts > {budget:<3} tokens (approx): {share:.2%}")


def main() -> int:
    print("Loading CoAT (binary + authorship)…")
    dsd_bin = load_coat(LoadConfig(task="binary"))
    dsd_mc = load_coat(LoadConfig(task="multiclass"))

    section_sizes(dsd_bin, dsd_mc)
    section_label_balance(dsd_bin, dsd_mc)
    section_lengths(dsd_bin, dsd_mc)
    section_samples(dsd_mc)
    section_leakage(dsd_bin)
    section_token_budget(dsd_mc)

    print(f"\nFigures saved to {FIGDIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
