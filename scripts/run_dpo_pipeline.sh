#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

GRPO_V2="${GRPO_V2:-$(resolve_existing_lora qwen3-4b-grpo-v2)}"
DPO_SMOKE="${DPO_SMOKE:-${OUTPUTS_DIR}/qwen3-4b-dpo-smoke-$(date +%Y%m%d_%H%M%S)}"
DPO_V1="${DPO_V1:-${OUTPUTS_DIR}/qwen3-4b-dpo-v1}"
DPO_PAIRS_FILE="${DPO_PAIRS_FILE:-data/dpo_step_pairs.jsonl}"
HARD_3K="data/hard_eval_3k_s80000.json"

assert_not_bundled_target "${DPO_SMOKE}"
assert_not_bundled_target "${DPO_V1}"
if [ -d "${DPO_SMOKE}" ] && [ -n "$(ls -A "${DPO_SMOKE}" 2>/dev/null)" ]; then
  echo "ERROR: Smoke directory already exists and is non-empty: ${DPO_SMOKE}" >&2
  exit 1
fi
if [ -f "${DPO_V1}/adapter_config.json" ]; then
  echo "ERROR: Target DPO_V1 directory already contains a trained adapter: ${DPO_V1}" >&2
  echo "Set a fresh OUTPUTS_DIR or DPO_V1 path instead of overwriting existing checkpoints." >&2
  exit 1
fi

echo "[$(date '+%F %T')] === STEP 1: Verify Fixed 3,000-Task Hard Benchmark (seed 80000+) ==="
if [ ! -f "${HARD_3K}" ]; then
  python -m data.mine_hard \
    --tasks sorting mapreader \
    --start_seed 80000 \
    --scan_games 15000 \
    --max_candidates 1500 \
    --sorting_unitless 500 \
    --candidates_file "${HARD_3K}" \
    --prefilter_only
fi

echo "[$(date '+%F %T')] === STEP 2 (Gate 2 Baseline): Eval GRPO v2 (${GRPO_V2}) on Hard-3K (T=0.0) ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
  --tasks sorting mapreader \
  --fold train \
  --seeds_file "${HARD_3K}" \
  --num_games 1500 \
  --batch_size 128 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_grpo_v2_hard3k"

if [ ! -f "${DPO_PAIRS_FILE}" ]; then
  GRPO_V1="$(resolve_existing_lora qwen3-4b-grpo-v1)"
  if [ ! -f "${GRPO_V1}/adapter_config.json" ]; then
    echo "ERROR: Rebuilding A/B/C rollouts from scratch requires GRPO-R1 adapter at ${GRPO_V1}." >&2
    exit 1
  fi
  TRACE_A="${OUTPUTS_DIR}/repro_traces_a"
  TRACE_B="${OUTPUTS_DIR}/repro_traces_b"
  TRACE_C="${OUTPUTS_DIR}/repro_traces_c"

  echo "[$(date '+%F %T')] === STEP 3A: Re-sample GRPO-R1 Rollouts Batch A (seed 35000-44999) ==="
  python -m data.mine_hard \
    --tasks sorting mapreader \
    --candidates_file data/grpo_v2_candidates_s35000.json \
    --skip_prefilter \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_V1}" \
    --backend vllm \
    --k_rollouts 4 \
    --batch_size 128 \
    --temperature 0.8 \
    --trace_dir "${TRACE_A}"

  echo "[$(date '+%F %T')] === STEP 3B: Re-sample GRPO-R1 Rollouts Batch B (seed 45000-54999) ==="
  python -m data.mine_hard \
    --tasks sorting mapreader \
    --candidates_file data/grpo_v2_candidates_s45000.json \
    --skip_prefilter \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_V1}" \
    --backend vllm \
    --k_rollouts 4 \
    --batch_size 128 \
    --temperature 0.8 \
    --trace_dir "${TRACE_B}"

  echo "[$(date '+%F %T')] === STEP 3C: Re-sample GRPO-R2 Rollouts Batch C (seed 58000-77999) ==="
  python -m data.mine_hard \
    --tasks sorting mapreader \
    --candidates_file data/dpo_candidates_s58000.json \
    --skip_prefilter \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_V2}" \
    --backend vllm \
    --k_rollouts 6 \
    --batch_size 128 \
    --temperature 0.85 \
    --trace_dir "${TRACE_C}"

  for td in "${TRACE_A}" "${TRACE_B}" "${TRACE_C}"; do
    for tk in sorting mapreader; do
      if [ ! -s "${td}/${tk}.jsonl" ]; then
        echo "ERROR: Missing rollout trace file ${td}/${tk}.jsonl" >&2
        exit 1
      fi
    done
  done

  echo "[$(date '+%F %T')] === STEP 4: Build Pure Self-Generated Bifurcation Step-DPO Pairs (Batch A+B+C) ==="
  python -m data.build_dpo_pairs \
    --trace_dirs "${TRACE_A}" "${TRACE_B}" "${TRACE_C}" \
    --max_pairs_per_seed 2 \
    --sorting_repeat 2 \
    --no-repair_all_fail \
    --output "${DPO_PAIRS_FILE}" \
    --stats_output "${OUTPUTS_DIR}/repro_dpo_step_stats.json"
else
  echo "[$(date '+%F %T')] === STEP 3-4: Using bundled ${DPO_PAIRS_FILE} ==="
fi

echo "[$(date '+%F %T')] === STEP 5 (Gate 1 Smoke): 12-Step DPO Identity & Direction Verification -> ${DPO_SMOKE} ==="
python -m train.dpo_train \
  --model_path "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
  --data_path "${DPO_PAIRS_FILE}" \
  --output_dir "${DPO_SMOKE}" \
  --epochs 1 \
  --batch_size 4 \
  --grad_accum_steps 2 \
  --lr 5e-6 \
  --beta 0.05 \
  --sft_alpha 0.05 \
  --max_steps 12 \
  --limit_samples 96 \
  --save_every 0

echo "[$(date '+%F %T')] === STEP 6: Full Step-DPO Training -> ${DPO_V1} ==="
python -m train.dpo_train \
  --model_path "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
  --data_path "${DPO_PAIRS_FILE}" \
  --output_dir "${DPO_V1}" \
  --epochs 2 \
  --batch_size 4 \
  --grad_accum_steps 4 \
  --lr 5e-6 \
  --beta 0.05 \
  --sft_alpha 0.05 \
  --save_every 25

echo "[$(date '+%F %T')] === STEP 7 (Gate 2 After): Eval DPO v1 (final + ckpt-25) on Hard-3K (T=0.0) ==="
if [ -d "${DPO_V1}/checkpoint-25" ]; then
  python -m harness.eval \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${DPO_V1}/checkpoint-25" \
    --tasks sorting mapreader \
    --fold train \
    --seeds_file "${HARD_3K}" \
    --num_games 1500 \
    --batch_size 128 \
    --max_steps 10 \
    --max_retries 2 \
    --enable_thinking \
    --max_new_tokens 512 \
    --temperature 0.0 \
    --backend vllm \
    --output_dir "${LOGS_DIR}/eval_4b_dpo_v1_ck25_hard3k"
fi

python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
  --tasks sorting mapreader \
  --fold train \
  --seeds_file "${HARD_3K}" \
  --num_games 1500 \
  --batch_size 128 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_dpo_v1_final_hard3k"

echo "[$(date '+%F %T')] === STEP 8: Evaluate DPO v1 on dev1000 & holdout1000 ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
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
  --output_dir "${LOGS_DIR}/eval_4b_dpo_v1_dev1000"

python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
  --tasks sorting mapreader \
  --fold dev \
  --start_seed 1000 \
  --num_games 1000 \
  --batch_size 128 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_dpo_v1_holdout1000"

echo "[$(date '+%F %T')] === STEP-DPO PIPELINE COMPLETE ==="
