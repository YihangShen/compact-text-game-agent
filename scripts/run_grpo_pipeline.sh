#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

INIT_LORA="${INIT_LORA:-${OUTPUTS_DIR}/qwen3-4b-distill-v2}"
GRPO_OUT="${GRPO_OUT:-${OUTPUTS_DIR}/qwen3-4b-grpo-v1}"
EVAL_OUT="${EVAL_OUT:-${LOGS_DIR}/eval_4b_grpo_v1_dev1000}"
assert_not_bundled_target "${GRPO_OUT}"

echo "[$(date '+%F %T')] === STAGE 1: GRPO v1 Training -> ${GRPO_OUT} ==="
if ! python train/grpo_train.py \
  --model_path "${MODEL_DIR}" \
  --lora_path "${INIT_LORA}" \
  --data_path data/grpo_curated_train.json \
  --no_balance_tasks \
  --output_dir "${GRPO_OUT}" \
  --resume auto \
  --rollout_backend vllm \
  --vllm_gpu_memory_utilization 0.65 \
  --vllm_sleep_level 1 \
  --seeds_per_rollout 16 \
  --group_size 4 \
  --grad_accum_groups 8 \
  --backward_batch_size 4 \
  --ref_batch_size 8 \
  --max_kl_only_per_step 2 \
  --max_new_tokens 256 \
  --kl_beta 0.02 \
  --lr 5e-6 \
  --save_every 10; then
  echo "[$(date '+%F %T')] WARN: vLLM GRPO exited non-zero, falling back to batched HF rollout..."
  GRPO_HF_OUT="${GRPO_OUT}-hf-fallback"
  assert_not_bundled_target "${GRPO_HF_OUT}"
  python train/grpo_train.py \
    --model_path "${MODEL_DIR}" \
    --lora_path "${INIT_LORA}" \
    --data_path data/grpo_curated_train.json \
    --no_balance_tasks \
    --output_dir "${GRPO_HF_OUT}" \
    --resume auto \
    --rollout_backend hf \
    --seeds_per_rollout 16 \
    --group_size 4 \
    --grad_accum_groups 8 \
    --backward_batch_size 4 \
    --ref_batch_size 8 \
    --max_kl_only_per_step 2 \
    --max_new_tokens 256 \
    --kl_beta 0.02 \
    --lr 5e-6 \
    --save_every 10
  GRPO_OUT="${GRPO_HF_OUT}"
fi

echo "[$(date '+%F %T')] === STAGE 2: dev1000 Evaluation (vLLM) -> ${EVAL_OUT} ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_OUT}" \
  --tasks sorting mapreader \
  --fold dev \
  --start_seed 0 \
  --num_games 1000 \
  --batch_size 128 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${EVAL_OUT}"

echo "[$(date '+%F %T')] === dev1000 Metrics Summary ==="
cat "${EVAL_OUT}/metrics.json"

if [ "${FORCE_REMINE_R1:-0}" = "1" ] || [ ! -f "data/grpo_v2_curated_train.json" ]; then
  POST_TRACE_DIR="${OUTPUTS_DIR}/repro_grpo_v1_post_traces"
  echo "[$(date '+%F %T')] === STAGE 3: Post-GRPO Hard Seed Mining (seed 35000+) -> ${POST_TRACE_DIR} ==="
  python data/mine_hard.py \
    --tasks sorting mapreader \
    --candidates_file data/grpo_v2_candidates_s35000.json \
    --skip_prefilter \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_OUT}" \
    --backend vllm \
    --k_rollouts 4 \
    --batch_size 128 \
    --temperature 0.8 \
    --trace_dir "${POST_TRACE_DIR}"
  cat "${POST_TRACE_DIR}/grpo_hard_stats.json"
else
  echo "[$(date '+%F %T')] === STAGE 3: Skipping post-R1 re-mining (bundled data/grpo_v2_curated_train.json already present; set FORCE_REMINE_R1=1 to re-sample) ==="
fi

echo "[$(date '+%F %T')] === PIPELINE COMPLETE ==="
