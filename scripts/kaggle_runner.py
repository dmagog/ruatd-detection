"""Kaggle Notebook runner for CoAT/RuATD experiments.

Paste this whole file into a single Kaggle Notebook cell, set the desired
``CONFIG`` and ``CODE_SOURCE`` constants below, and run.

The runner handles three pieces:

1. **Code source** — either ``git clone`` from a public GitHub repo,
   or use a Kaggle Dataset that you uploaded with the project tree.
2. **Dependencies** — installs anything not in the default Kaggle image.
3. **Training** — invokes :func:`src.training.train.run` with the chosen YAML
   config and writes ``test_metrics.json`` to ``/kaggle/working``.

Notes on the Kaggle image:
    Kaggle's default GPU notebook image already ships ``transformers``,
    ``datasets``, ``accelerate``, ``scikit-learn``, ``pandas``, ``matplotlib``,
    ``pyyaml`` — so we usually only need ``sentencepiece`` (already there for
    DeBERTa-v3) and possibly nothing else. If something's missing, add it
    to ``EXTRA_PACKAGES``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# ─────────────────────────── User config ──────────────────────────────────

# Pick your config. Examples (all live in ``configs/``):
#   "configs/baseline_rubert_kaggle.yaml"
#   "configs/mdeberta_v3_kaggle.yaml"
CONFIG = "configs/baseline_rubert_kaggle.yaml"

# How does the code get into the notebook?
#   "dataset" — code is uploaded as a Kaggle Dataset (default in this project,
#               see scripts/upload_code_to_kaggle.sh)
#   "git"     — clone from CODE_GIT_URL (alternative if you push to GitHub)
CODE_SOURCE = "dataset"
CODE_DATASET_PATH = "/kaggle/input/ruatd-detection-code"
CODE_GIT_URL = "https://github.com/<your-username>/ruatd-detection.git"
CODE_GIT_REF = "main"

# Anything not in the default Kaggle image. Most things are pre-installed.
EXTRA_PACKAGES: list[str] = [
    # "lightgbm",
    # "razdel",
]

WORKDIR = Path("/kaggle/working/ruatd-detection")

# ─────────────────────────── Implementation ───────────────────────────────


def sh(cmd: list[str], **kwargs) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kwargs)


def fetch_code() -> Path:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.parent.mkdir(parents=True, exist_ok=True)

    if CODE_SOURCE == "git":
        sh(["git", "clone", "--depth", "1", "--branch", CODE_GIT_REF,
            CODE_GIT_URL, str(WORKDIR)])
    elif CODE_SOURCE == "dataset":
        src = Path(CODE_DATASET_PATH)
        if not src.exists():
            raise FileNotFoundError(
                f"Code dataset not found at {src}. Add it to the notebook "
                f"via 'Add data' → your code dataset."
            )
        shutil.copytree(src, WORKDIR)
    else:
        raise ValueError(f"unknown CODE_SOURCE: {CODE_SOURCE!r}")

    return WORKDIR


def install_extras() -> None:
    if not EXTRA_PACKAGES:
        return
    sh([sys.executable, "-m", "pip", "install", "-q", *EXTRA_PACKAGES])


def run_training(repo_root: Path) -> None:
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    # Defer the import until after we've cloned the code.
    from src.training.train import run  # type: ignore  # noqa: PLC0415

    metrics = run(repo_root / CONFIG)
    print("\n=== test metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Surface results to /kaggle/working so they appear in the notebook output
    out = Path("/kaggle/working/final_test_metrics.json")
    out.write_text(__import__("json").dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}")


def main() -> None:
    print("=== 1/3 fetching code ===")
    repo_root = fetch_code()
    print(f"Repo at {repo_root}")

    print("\n=== 2/3 installing extras ===")
    install_extras()

    print("\n=== 3/3 training ===")
    run_training(repo_root)


if __name__ == "__main__":
    main()
