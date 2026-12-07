#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

DPO_V1="${DPO_V1:-$(resolve_existing_lora qwen3-4b-dpo-v1)}"
GRPO_V2="${GRPO_V2:-$(resolve_existing_lora qwen3-4b-grpo-v2)}"
DISTILL_V2="${DISTILL_V2:-${OUTPUTS_DIR}/qwen3-4b-distill-v2}"
PURE4_FILE="data/map4_pure1k_s140000.json"

echo "[$(date '+%F %T')] === STEP 1: Step-DPO v1 on MapReader maxDistanceApart=4 dev1000 (max_steps=11) ==="
python -m tools.eval_map4_ood \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
  --fold dev \
  --start_seed 0 \
  --num_games 1000 \
  --game_params "maxDistanceApart=4" \
  --max_steps 11 \
  --batch_size 128 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_dpo_v1_map4_dev1000_s11"

if [ ! -f "${PURE4_FILE}" ]; then
  echo "[$(date '+%F %T')] === STEP 2: Prefilter 1,000 Pure 4-Hop Maps (seed 140000+) ==="
  python - <<'PY'
import json
from pathlib import Path
from textworld_express import TextWorldExpressEnv

env = TextWorldExpressEnv(envStepLimit=100)
env.load(gameName="mapreader", gameParams="maxDistanceApart=4")
cands = []
scanned = 0
for s in range(140000, 160000):
    scanned += 1
    env.reset(seed=s, gameFold="train", generateGoldPath=True)
    g = [a for a in env.getGoldActionSequence() if a not in ("look around", "task", "read map")]
    h = (len(g) - 2) // 2
    if h == 4:
        cands.append({"task": "mapreader", "seed": s, "hop": h, "optimal_steps": 11})
        if len(cands) >= 1000:
            break
env.close()
Path("data/map4_pure1k_s140000.json").write_text(json.dumps({"scanned": scanned, "candidates": {"mapreader": cands}}, indent=2))
print(f"Prefiltered {len(cands)} pure 4-hop seeds (scanned {scanned}).")
PY
fi

echo "[$(date '+%F %T')] === STEP 3: Step-DPO v1 on 1,000 Pure 4-Hop Maps (max_steps=11) ==="
python -m tools.eval_map4_ood \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
  --fold train \
  --seeds_file "${PURE4_FILE}" \
  --num_games 1000 \
  --game_params "maxDistanceApart=4" \
  --max_steps 11 \
  --batch_size 128 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${LOGS_DIR}/eval_4b_dpo_v1_map4_pure1k_s11"

if [ -f "${GRPO_V2}/adapter_config.json" ]; then
  echo "[$(date '+%F %T')] === STEP 4: GRPO-R2 on 1,000 Pure 4-Hop Maps (max_steps=11) ==="
  python -m tools.eval_map4_ood \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_V2}" \
    --fold train \
    --seeds_file "${PURE4_FILE}" \
    --num_games 1000 \
    --game_params "maxDistanceApart=4" \
    --max_steps 11 \
    --batch_size 128 \
    --max_retries 2 \
    --enable_thinking \
    --max_new_tokens 512 \
    --temperature 0.0 \
    --backend vllm \
    --output_dir "${LOGS_DIR}/eval_4b_grpo_v2_map4_pure1k_s11"
fi

if [ -f "${DISTILL_V2}/adapter_config.json" ]; then
  echo "[$(date '+%F %T')] === STEP 5: Distill v2 on 1,000 Pure 4-Hop Maps (max_steps=11) ==="
  python -m tools.eval_map4_ood \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${DISTILL_V2}" \
    --fold train \
    --seeds_file "${PURE4_FILE}" \
    --num_games 1000 \
    --game_params "maxDistanceApart=4" \
    --max_steps 11 \
    --batch_size 128 \
    --max_retries 2 \
    --enable_thinking \
    --max_new_tokens 512 \
    --temperature 0.0 \
    --backend vllm \
    --output_dir "${LOGS_DIR}/eval_4b_distill_v2_map4_pure1k_s11"
fi

echo "[$(date '+%F %T')] === MAP4 OOD EVAL COMPLETE ==="
