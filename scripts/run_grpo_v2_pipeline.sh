#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

GRPO_V1="${GRPO_V1:-${OUTPUTS_DIR}/qwen3-4b-grpo-v1}"
GRPO_V2="${GRPO_V2:-${OUTPUTS_DIR}/qwen3-4b-grpo-v2}"
CURATED_V2_FILE="${CURATED_V2_FILE:-data/grpo_v2_curated_train.json}"
assert_not_bundled_target "${GRPO_V2}"

echo "[$(date '+%F %T')] === STEP 1: GRPO v1 Holdout (dev 1000-1999) Eval ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_V1}" \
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
  --output_dir "${LOGS_DIR}/eval_4b_grpo_v1_holdout1000"

echo "[$(date '+%F %T')] === GRPO v1 Holdout Metrics ==="
cat "${LOGS_DIR}/eval_4b_grpo_v1_holdout1000/metrics.json"

if [ ! -f "${CURATED_V2_FILE}" ]; then
  TRACE_A="${OUTPUTS_DIR}/repro_grpo_v2_traces_a"
  TRACE_B="${OUTPUTS_DIR}/repro_grpo_v2_traces_b"

  echo "[$(date '+%F %T')] === STEP 2A: Hard Seed Mining Batch A (seed 35000+, 1200+1200) ==="
  python data/mine_hard.py \
    --tasks sorting mapreader \
    --candidates_file data/grpo_v2_candidates_s35000.json \
    --skip_prefilter \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_V1}" \
    --backend vllm \
    --k_rollouts 4 \
    --batch_size 128 \
    --temperature 0.8 \
    --trace_dir "${TRACE_A}" \
    --output_jsonl "${TRACE_A}/grpo_hard_seeds.jsonl" \
    --output_stats "${TRACE_A}/grpo_hard_stats.json" \
    --output_hard_json "${TRACE_A}/grpo_train_seeds.json"

  echo "[$(date '+%F %T')] === STEP 2B: Hard Seed Mining Batch B (seed 45000+, 1200+1200) ==="
  python data/mine_hard.py \
    --tasks sorting mapreader \
    --candidates_file data/grpo_v2_candidates_s45000.json \
    --skip_prefilter \
    --model_dir "${MODEL_DIR}" \
    --lora_path "${GRPO_V1}" \
    --backend vllm \
    --k_rollouts 4 \
    --batch_size 128 \
    --temperature 0.8 \
    --trace_dir "${TRACE_B}" \
    --output_jsonl "${TRACE_B}/grpo_hard_seeds.jsonl" \
    --output_stats "${TRACE_B}/grpo_hard_stats.json" \
    --output_hard_json "${TRACE_B}/grpo_train_seeds.json"

  echo "[$(date '+%F %T')] === STEP 2.5: Curate GRPO v2 Pool -> ${CURATED_V2_FILE} ==="
  TRACE_A="${TRACE_A}" TRACE_B="${TRACE_B}" CURATED_V2_FILE="${CURATED_V2_FILE}" python - <<'PY'
import json, os, random
from collections import Counter
from pathlib import Path

ta = Path(os.environ["TRACE_A"])
tb = Path(os.environ["TRACE_B"])
out_path = Path(os.environ["CURATED_V2_FILE"])

seeds_a = json.loads((ta / "grpo_train_seeds.json").read_text())["seeds"]
seeds_b = json.loads((tb / "grpo_train_seeds.json").read_text())["seeds"]

seen = set()
merged_hard = []
for row in seeds_a + seeds_b:
    key = (row["task"], int(row["seed"]))
    if key in seen:
        continue
    seen.add(key)
    merged_hard.append(row)

sorting_hard = [r for r in merged_hard if r["task"] == "sorting"]
mr_hard = [r for r in merged_hard if r["task"] == "mapreader"]

rng = random.Random(42)
anchors = []
for task in ("sorting", "mapreader"):
    opt_rows = []
    for p in (ta / f"{task}.jsonl", tb / f"{task}.jsonl"):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["task"], int(r["seed"]))
                if r.get("category") == "all_optimal" and key not in seen:
                    seen.add(key)
                    opt_rows.append(r)
    rng.shuffle(opt_rows)
    anchors.extend(opt_rows[:25])

curated = []
for _ in range(2):
    curated.extend(sorting_hard)
curated.extend(mr_hard)
curated.extend(anchors)

out = {
    "curation": {
        "sorting_hard_unique": len(sorting_hard),
        "sorting_hard_repeat": 2,
        "mapreader_hard_unique": len(mr_hard),
        "all_optimal_anchors": len(anchors),
        "total_entries": len(curated),
        "by_category": {f"{t}:{c}": n for (t, c), n in sorted(Counter((r["task"], r["category"]) for r in curated).items())},
    },
    "seeds": curated,
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out["curation"], indent=2, ensure_ascii=False))
PY
else
  echo "[$(date '+%F %T')] === STEP 2: Using bundled ${CURATED_V2_FILE} ==="
fi

echo "[$(date '+%F %T')] === STEP 3: GRPO v2 Training -> ${GRPO_V2} ==="
python train/grpo_train.py \
  --model_path "${MODEL_DIR}" \
  --lora_path "${GRPO_V1}" \
  --data_path "${CURATED_V2_FILE}" \
  --no_balance_tasks \
  --easy_per_task 30 \
  --easy_start_seed 56000 \
  --output_dir "${GRPO_V2}" \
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
  --lr 3e-6 \
  --save_every 10

echo "[$(date '+%F %T')] === STEP 4A: GRPO v2 dev1000 (0-999) Eval ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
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
  --output_dir "${LOGS_DIR}/eval_4b_grpo_v2_dev1000"

echo "[$(date '+%F %T')] === STEP 4B: GRPO v2 Holdout (1000-1999) Eval ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${GRPO_V2}" \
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
  --output_dir "${LOGS_DIR}/eval_4b_grpo_v2_holdout1000"

echo "[$(date '+%F %T')] === V2 PIPELINE COMPLETE ==="
cat "${LOGS_DIR}/eval_4b_grpo_v2_dev1000/metrics.json"
cat "${LOGS_DIR}/eval_4b_grpo_v2_holdout1000/metrics.json"
