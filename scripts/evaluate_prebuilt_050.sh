#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ! -f datasets/coco_050/annotations.json ]]; then
    echo 'Download the dataset first: bash scripts/download_prebuilt.sh 050' >&2
    exit 1
fi
exec bash scripts/evaluate_coco.sh --budget 0.5 --data datasets/coco_050 "$@"
