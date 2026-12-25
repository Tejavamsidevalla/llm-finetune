#!/bin/bash
# LoRA fine-tune: 600 steps x 8 tweets. Weights are saved in adapters/.
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/mlx_lm.lora --model Qwen/Qwen2.5-0.5B-Instruct --train --data data \
  --mask-prompt --num-layers -1 --batch-size 8 --iters 600 --learning-rate 1e-4 \
  --steps-per-report 50 --steps-per-eval 200 --val-batches 25 --save-every 200 \
  --seed 0 --adapter-path adapters
