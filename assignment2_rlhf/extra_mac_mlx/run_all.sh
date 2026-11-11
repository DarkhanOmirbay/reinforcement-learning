#!/usr/bin/env bash
# The whole homework: baseline eval, DPO, DPO + RPO, their evals, curves, table.
#   bash run_all.sh            # Qwen3-0.6B, about 1.5 h on an M1 Pro
#   bash run_all.sh 1.7B       # Qwen3-1.7B, about 3x longer
# Run from hw2/ with the virtual environment active (see README).
set -euo pipefail
SIZE=${1:-0.6B}
MODEL=models/Qwen3-$SIZE-4bit
OUT=outputs/$SIZE

# QLoRA's "Q": the instruct model, quantized once to 4 bits (group size 64)
[ -d "$MODEL" ] || python -m mlx_lm convert --hf-path "Qwen/Qwen3-$SIZE" --mlx-path "$MODEL" -q --q-bits 4 --q-group-size 64

python eval.py --model "$MODEL" --tag "$SIZE/base"
python dpo.py --model "$MODEL" --out "$OUT/dpo"
python eval.py --model "$MODEL" --adapter "$OUT/dpo" --tag "$SIZE/dpo"
python dpo.py --model "$MODEL" --rpo-alpha 1.0 --out "$OUT/dpo_rpo"
python eval.py --model "$MODEL" --adapter "$OUT/dpo_rpo" --tag "$SIZE/dpo_rpo"

python plot.py "$OUT/dpo" "$OUT/dpo_rpo" --out "$OUT/curves.png"
python table.py "$SIZE/base" "$SIZE/dpo" "$SIZE/dpo_rpo"
