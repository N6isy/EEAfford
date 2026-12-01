#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python evaluate_ensemble.py \
    --configs configs/eecf_seed_2026.json configs/eecf_seed_2027.json configs/eecf_seed_2028.json \
    --checkpoints checkpoints/eecf_seed_2026.pt checkpoints/eecf_seed_2027.pt checkpoints/eecf_seed_2028.pt \
    --output-json runs/eecf_ensemble/evaluation.json \
    --device "${1:-cuda:0}"
