#!/usr/bin/env bash
# Reproduces every experiment in the report, in dependency order.
#
#   bash scripts/reproduce.sh            # all stages
#   bash scripts/reproduce.sh pretrain   # only self-supervised pretraining
#   bash scripts/reproduce.sh finetune   # only fine-tuning / supervised baselines
#
# Run from anywhere; the script switches to the repository root so the relative
# paths in configs/ (logs/, splits/) resolve correctly. Set DEVICE to choose a GPU.
set -euo pipefail

cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-0}"
STAGE="${1:-all}"

if [[ "$STAGE" == "all" || "$STAGE" == "pretrain" ]]; then
    # 1. Self-supervised pretraining (+ periodic frozen linear probe on CRC-VAL-HE-7K)
    python experiments/run_pretrain.py --config configs/config_jepa_pretrain.yaml --device "$DEVICE"
    python experiments/run_pretrain.py --config configs/config_dino_pretrain.yaml --device "$DEVICE"
fi

if [[ "$STAGE" == "all" || "$STAGE" == "finetune" ]]; then
    # 2. Fine-tuning of the pretrained encoders (reads logs/pretrain_*/<method>-latest.pt)
    python experiments/run_finetune.py --config configs/config_jepa_finetune.yaml --device "$DEVICE"
    python experiments/run_finetune.py --config configs/config_dino_finetune.yaml --device "$DEVICE"

    # 3. Fully supervised baselines (trained from random initialization)
    python experiments/run_finetune.py --config configs/config_resnet50_finetune.yaml --device "$DEVICE"
    python experiments/run_finetune.py --config configs/config_vit_finetune.yaml --device "$DEVICE"
fi
