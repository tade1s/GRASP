#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p checkpoints
if [[ ! -s checkpoints/mae_pretrain_vit_base.pth ]]; then
    curl --fail --location --retry 3 \
        https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth \
        --output checkpoints/mae_pretrain_vit_base.pth.part
    mv checkpoints/mae_pretrain_vit_base.pth.part checkpoints/mae_pretrain_vit_base.pth
fi
# FRCNN resolves torchvision://resnet50 and caches it on first use.
