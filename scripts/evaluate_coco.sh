#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# A single-rank distributed runner matches the paper's single-GPU protocol.
exec python -m torch.distributed.run --standalone --nproc_per_node=1 \
    --module grasp.evaluate "$@"
