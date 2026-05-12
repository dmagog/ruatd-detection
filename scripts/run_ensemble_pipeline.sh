#!/usr/bin/env bash
# Full ensemble pipeline (run on Mac after features are downloaded from RTX 2070):
#   1. download feat_*.npz from remote
#   2. train LightGBM stacker on the three CoAT splits
#   3. compute features for the RuATD-2022 test CSV (encoder logits + ppl + sty)
#   4. predict the LightGBM model on those features
#   5. submit to RuATD-2022 leaderboard
#
# Inputs are environment variables; sane defaults are filled in.

set -euo pipefail

REMOTE="georgy@100.121.5.55"
KEY="$HOME/.ssh/id_ed25519_dz5_gpu"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

FEATURES_DIR="$PROJECT_ROOT/data/processed/features"
ENSEMBLE_DIR="$PROJECT_ROOT/checkpoints/ensemble_v1"
SUBMISSION="$PROJECT_ROOT/submissions/ensemble_v1_binary_submission.csv"

mkdir -p "$FEATURES_DIR" "$ENSEMBLE_DIR" "$(dirname "$SUBMISSION")"

echo "=== 1. download features from remote ==="
scp -i "$KEY" \
    "$REMOTE":'P:/gpu-tasks/ruatd/artifacts/features/feat_inner_train.npz' \
    "$REMOTE":'P:/gpu-tasks/ruatd/artifacts/features/feat_inner_val.npz' \
    "$REMOTE":'P:/gpu-tasks/ruatd/artifacts/features/feat_test.npz' \
    "$REMOTE":'P:/gpu-tasks/ruatd/artifacts/features/feat_ruatd_test.npz' \
    "$FEATURES_DIR/" 2>&1 | tail -3

echo
echo "=== 2. train LightGBM ensemble ==="
python3 "$PROJECT_ROOT/scripts/train_ensemble.py" \
    --train "$FEATURES_DIR/feat_inner_train.npz" \
    --val   "$FEATURES_DIR/feat_inner_val.npz" \
    --test  "$FEATURES_DIR/feat_test.npz" \
    --output "$ENSEMBLE_DIR"

echo
echo "=== 3. predict on RuATD-2022 test using the ensemble ==="
python3 "$PROJECT_ROOT/scripts/predict_ensemble.py" \
    --features "$FEATURES_DIR/feat_ruatd_test.npz" \
    --model    "$ENSEMBLE_DIR/model.txt" \
    --csv      "$PROJECT_ROOT/data/external/ruatd-2022/binary/test.csv" \
    --output   "$SUBMISSION" \
    --task binary

echo
echo "=== 4. submit ==="
"$PROJECT_ROOT/scripts/submit_ruatd.sh" binary "$SUBMISSION" \
    "ensemble v1: ruBERT + mDeBERTa-v3 + ruRoBERTa-large + ppl + sty (LightGBM stacker)"
