#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

GRPO_V2="${GRPO_V2:-$(resolve_existing_lora qwen3-4b-grpo-v2)}"

echo "[$(date '+%F %T')] === STEP 1: GRPO v2 Vote-N=5 (T=0.6) Holdout (1000-1999) Eval ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
  --tasks sorting mapreader \
  --fold dev \
  --start_seed 1000 \
  --num_games 1000 \
  --batch_size 64 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --vote_n 5 \
  --vote_temperature 0.6 \
  --seed 42 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_grpo_v2_vote5_holdout1000"

echo "[$(date '+%F %T')] === STEP 2: GRPO v2 Vote-N=5 (T=0.6) dev1000 (0-999) Eval ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
  --tasks sorting mapreader \
  --fold dev \
  --start_seed 0 \
  --num_games 1000 \
  --batch_size 64 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --vote_n 5 \
  --vote_temperature 0.6 \
  --seed 42 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_grpo_v2_vote5_dev1000"

echo "[$(date '+%F %T')] === VOTE EVAL COMPLETE ==="
cat "${LOGS_DIR}/eval_4b_grpo_v2_vote5_holdout1000/metrics.json"
cat "${LOGS_DIR}/eval_4b_grpo_v2_vote5_dev1000/metrics.json"
