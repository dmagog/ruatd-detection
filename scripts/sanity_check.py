"""Light-weight pipeline sanity check that avoids HF Trainer.

Verifies:
  1. Loader / split / encoding produce sensible shapes.
  2. Model + tokenizer load and run a forward pass.
  3. ``predict_to_submission`` can write a Kaggle-format CSV from a tiny
     RuATD-2022 test sample.

This is what we run on the laptop instead of a real smoke test, because the
HF Trainer hits an Abseil mutex deadlock on macOS / Python 3.12 / torch 2.11.
The real smoke happens on Kaggle.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import TokenizeConfig, build_tokenizer, encode  # noqa: E402
from src.data.loader import LoadConfig, load_coat, split_for_training  # noqa: E402
from src.evaluation.predict import PredictConfig, predict_to_submission  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402


def step_data() -> None:
    print("\n[1/3] data pipeline")
    dsd = load_coat(LoadConfig(task="binary", cache_dir=Path("data/raw")))
    dsd = split_for_training(dsd, inner_val_size=0.1, seed=42, task="binary")
    print(f"  train      : {len(dsd['train']):,}")
    print(f"  validation : {len(dsd['validation']):,} (carved from train)")
    print(f"  test       : {len(dsd['test']):,} (= original CoAT validation)")

    # take a tiny subset to keep the sanity check seconds
    from datasets import DatasetDict as _DD
    small = dsd["train"].select(range(64))
    tiny_dsd = _DD({"train": small, "validation": small, "test": small})
    tok_cfg = TokenizeConfig(backbone="cointegrated/rubert-tiny2", max_length=128)
    tok = build_tokenizer(tok_cfg)
    enc = encode(tiny_dsd, tok, tok_cfg, task="binary")
    sample = enc["train"][0]
    print(f"  encoded keys: {list(sample)}")
    assert "input_ids" in sample and "labels" in sample, "encoder schema broken"
    print("  ✓ data pipeline OK")


def step_forward() -> None:
    print("\n[2/3] model forward pass")
    from transformers import AutoModelForSequenceClassification

    backbone = "cointegrated/rubert-tiny2"
    tok = build_tokenizer(TokenizeConfig(backbone=backbone, max_length=64))
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone, num_labels=2, hidden_dropout_prob=0.1
    ).eval()

    with torch.no_grad():
        enc = tok(["Тестовый текст.", "Сгенерировано моделью."],
                  padding=True, return_tensors="pt")
        out = model(**enc)
    assert out.logits.shape == (2, 2), out.logits.shape
    print(f"  logits shape: {tuple(out.logits.shape)}")
    print("  ✓ forward pass OK")


def step_submission() -> None:
    print("\n[3/3] submission writer")
    # Take 8 rows from the real RuATD-2022 binary test.csv
    src = Path("data/external/ruatd-2022/binary/test.csv")
    if not src.exists():
        print(f"  SKIP — {src} not found (Kaggle data not downloaded yet)")
        return

    sample = pd.read_csv(src).head(8)
    with tempfile.TemporaryDirectory() as tmp:
        sample_csv = Path(tmp) / "tiny_test.csv"
        sample.to_csv(sample_csv, index=False)
        out = Path(tmp) / "submission.csv"

        # We don't have a fine-tuned ckpt yet — use the raw rubert-tiny2 just
        # to exercise the I/O path. The predicted classes will be near-random.
        predict_to_submission(
            PredictConfig(
                checkpoint=Path("cointegrated/rubert-tiny2"),
                csv_path=sample_csv,
                output_path=out,
                task="binary",
                max_length=128,
                batch_size=8,
                device="cpu",
            )
        )
        sub = pd.read_csv(out)
        print(f"  submission columns: {list(sub.columns)}")
        print(f"  submission head:\n{sub.head().to_string(index=False)}")
        assert list(sub.columns) == ["Id", "Class"]
        assert set(sub["Class"]).issubset({"H", "M"}), sub["Class"].unique()
        print("  ✓ submission writer OK")


def main() -> int:
    seed_everything(42)
    step_data()
    step_forward()
    step_submission()
    print("\nALL SANITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
