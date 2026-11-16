#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ! -f datasets/coco_025/annotations.json ]]; then
    echo 'This entry point uses datasets/coco_025 from the supplementary code package.' >&2
    exit 1
fi
exec bash scripts/evaluate_coco.sh --budget 0.25 --data datasets/coco_025 "$@"
