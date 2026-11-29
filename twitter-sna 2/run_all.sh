#!/usr/bin/env bash
# One-shot run. Edit DATASET if your file is somewhere else.
set -euo pipefail
DATASET="${1:-data/tweets.jsonl}"

if [ ! -f "$DATASET" ]; then
  echo "Dataset not found at '$DATASET'."
  echo "Put it at data/tweets.jsonl, or:  ./run_all.sh /path/to/tweets.jsonl"
  exit 1
fi

python run.py --input "$DATASET" --output outputs --rebuild
echo
echo "Done. Read outputs/REPORT.md and open outputs/figures/."
