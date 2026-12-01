#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
for seed in 2026 2027 2028; do
    python train.py --config "configs/eecf_seed_${seed}.json" --device "${1:-cuda:0}" --no-wandb
done
