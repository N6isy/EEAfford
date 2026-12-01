#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
seed=${1:-2026}
python evaluate.py --config "configs/eecf_seed_${seed}.json" \
    --checkpoint "checkpoints/eecf_seed_${seed}.pt" \
    --output-json "runs/eecf_seed_${seed}/evaluation.json" \
    --thresholds-json "runs/eecf_seed_${seed}/thresholds.json" \
    --device "${2:-cuda:0}"
