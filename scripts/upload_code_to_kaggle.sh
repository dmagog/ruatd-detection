#!/usr/bin/env bash
# Pack the project code (no data, no checkpoints) into a Kaggle Dataset so that
# Kaggle Notebooks can pull it via "Add data".
#
# First time:
#   scripts/upload_code_to_kaggle.sh init   # creates the dataset
# Subsequent updates:
#   scripts/upload_code_to_kaggle.sh update "what changed"

set -euo pipefail

DATASET_SLUG="ruatd-detection-code"   # change to your Kaggle username's slug
TITLE="RuATD Detection — code bundle"
LICENSE="apache-2.0"
STAGING="$(mktemp -d)"

cleanup() { rm -rf "$STAGING"; }
trap cleanup EXIT

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cmd="${1:-update}"
msg="${2:-update}"

echo "→ staging code into $STAGING"
rsync -a \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'data/raw' \
  --exclude 'data/processed' \
  --exclude 'data/external' \
  --exclude 'checkpoints' \
  --exclude 'logs' \
  --exclude 'wandb' \
  --exclude 'mlruns' \
  --exclude '__pycache__' \
  --exclude '.ipynb_checkpoints' \
  --exclude '.DS_Store' \
  --exclude '.pytest_cache' \
  --exclude 'reports/*.aux' \
  "$PROJECT_ROOT/" "$STAGING/"

# Kaggle requires a dataset-metadata.json
USERNAME="$(jq -r .username "$HOME/.kaggle/kaggle.json")"
cat > "$STAGING/dataset-metadata.json" <<EOF
{
  "title": "$TITLE",
  "id": "$USERNAME/$DATASET_SLUG",
  "licenses": [{"name": "$LICENSE"}]
}
EOF

case "$cmd" in
  init)
    echo "→ creating new Kaggle Dataset $USERNAME/$DATASET_SLUG"
    kaggle datasets create -p "$STAGING" --dir-mode zip
    ;;
  update)
    echo "→ pushing new version: $msg"
    kaggle datasets version -p "$STAGING" -m "$msg" --dir-mode zip
    ;;
  *)
    echo "usage: $0 [init|update] [message]" >&2
    exit 64
    ;;
esac

echo
echo "→ done. URL: https://www.kaggle.com/datasets/$USERNAME/$DATASET_SLUG"
