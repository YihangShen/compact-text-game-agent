#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

DPO_V1="${DPO_V1:-$(resolve_existing_lora qwen3-4b-dpo-v1)}"
assert_not_bundled_target "${MERGED_MODEL_DIR}"

echo "[$(date '+%F %T')] === STEP 1: Merge Qwen3-4B + Step-DPO v1 (${DPO_V1}) -> ${MERGED_MODEL_DIR} ==="
python train/merge_lora.py \
  --base_model "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
  --output_dir "${MERGED_MODEL_DIR}" \
  --device cuda

echo "[$(date '+%F %T')] === STEP 2: Verify Merged Model on dev1000 & holdout1000 ==="
python run.py \
  --model_dir "${MERGED_MODEL_DIR}" \
  --tasks sorting mapreader \
  --fold dev --start_seed 0 --num_games 1000 \
  --batch_size 128 --max_steps 10 --max_retries 2 \
  --enable_thinking --max_new_tokens 512 --temperature 0.0 \
  --dtype bf16 --backend vllm --gpu_memory_utilization 0.90 --max_model_len 4096 \
  --output_dir "${LOGS_DIR}/eval_merged_dpo_v1_dev1000"

python run.py \
  --model_dir "${MERGED_MODEL_DIR}" \
  --tasks sorting mapreader \
  --fold dev --start_seed 1000 --num_games 1000 \
  --batch_size 128 --max_steps 10 --max_retries 2 \
  --enable_thinking --max_new_tokens 512 --temperature 0.0 \
  --dtype bf16 --backend vllm --gpu_memory_utilization 0.90 --max_model_len 4096 \
  --output_dir "${LOGS_DIR}/eval_merged_dpo_v1_holdout1000"

echo "[$(date '+%F %T')] === MERGE & VERIFICATION COMPLETE ==="
