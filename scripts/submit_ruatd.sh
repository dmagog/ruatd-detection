#!/usr/bin/env bash
# Thin wrapper around `kaggle competitions submit` for RuATD-2022.
#
# Usage:
#   scripts/submit_ruatd.sh binary submissions/baseline_rubert.csv "ruBERT base, 3 epochs"
#   scripts/submit_ruatd.sh multi  submissions/baseline_rubert_mc.csv "ruBERT base, 3 epochs"

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <binary|multi> <submission.csv> <message>" >&2
  exit 64
fi

task="$1"
sub="$2"
msg="$3"

case "$task" in
  binary) comp="ruatd-2022-bi" ;;
  multi)  comp="ruatd-2022-multi-task" ;;
  *)
    echo "unknown task: $task (expected binary|multi)" >&2
    exit 64
    ;;
esac

echo "→ submitting $sub to $comp"
kaggle competitions submit -c "$comp" -f "$sub" -m "$msg"

echo
echo "→ recent submissions for $comp:"
kaggle competitions submissions -c "$comp" | head -10
