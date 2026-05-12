"""CLI: predict on RuATD-2022 test.csv with a trained checkpoint and write a
Kaggle-format submission CSV.

Usage::

    python scripts/predict_ruatd.py \\
        --checkpoint checkpoints/baseline_rubert_binary_kaggle/checkpoint-best \\
        --csv data/external/ruatd-2022/binary/test.csv \\
        --output submissions/baseline_rubert_binary.csv \\
        --task binary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.predict import PredictConfig, predict_to_submission  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to HF checkpoint dir.")
    parser.add_argument("--csv", type=Path, required=True,
                        help="Path to RuATD-2022 test.csv.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output submission CSV path.")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()

    out = predict_to_submission(
        PredictConfig(
            checkpoint=args.checkpoint,
            csv_path=args.csv,
            output_path=args.output,
            task=args.task,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=args.device,
        )
    )
    print(f"\nWrote submission to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
