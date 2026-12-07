#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_common.sh"

DPO_V1="${DPO_V1:-$(resolve_existing_lora qwen3-4b-dpo-v1)}"
HARD_20K="data/hard_eval_20k_s100000.json"
export OUT_DIR="${OUT_DIR:-${LOGS_DIR}/eval_4b_dpo_v1_hard20k}"

echo "[$(date '+%F %T')] === STEP 1: Verify 20,000 Hard Test Set (10k Sort + 10k 3-Hop Map, seed 100000+) ==="
if [ ! -f "${HARD_20K}" ]; then
  python -m data.mine_hard \
    --tasks sorting mapreader \
    --start_seed 100000 \
    --scan_games 35000 \
    --max_candidates 10000 \
    --sorting_unitless 3000 \
    --candidates_file "${HARD_20K}" \
    --prefilter_only
fi

echo "[$(date '+%F %T')] === STEP 2: Evaluate Step-DPO v1 (${DPO_V1}) on Hard-20K (T=0.0, vLLM bs=128) ==="
python -m harness.eval \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${DPO_V1}" \
  --tasks sorting mapreader \
  --fold train \
  --seeds_file "${HARD_20K}" \
  --num_games 10000 \
  --batch_size 128 \
  --max_steps 10 \
  --max_retries 2 \
  --enable_thinking \
  --max_new_tokens 512 \
  --temperature 0.0 \
  --backend vllm \
  --output_dir "${OUT_DIR}"

echo "[$(date '+%F %T')] === STEP 3: Breakdown Analysis ==="
python - <<'PY'
import json, os

cands = json.load(open("data/hard_eval_20k_s100000.json"))["candidates"]
sort_tags = {int(c["seed"]): set(c["tags"]) for c in cands["sorting"]}
out_dir = os.environ["OUT_DIR"]
metrics = json.load(open(f"{out_dir}/metrics.json"))["results"]
print("METRICS:", json.dumps(metrics, ensure_ascii=False, indent=2))

for task in ("sorting", "mapreader"):
    rows = [json.loads(l) for l in open(f"{out_dir}/{task}_trajectories.jsonl")]
    fails = [r for r in rows if not r["success"]]
    print(f"\n[{task}] total={len(rows)} success={len(rows)-len(fails)}/{len(rows)} ({100*(len(rows)-len(fails))/len(rows):.3f}%) fails={len(fails)}")
    if task == "sorting":
        ul_tot = sum(1 for r in rows if "unitless" in sort_tags.get(r["seed"], set()))
        ul_fail = sum(1 for r in fails if "unitless" in sort_tags.get(r["seed"], set()))
        print(f"  unitless fails: {ul_fail}/{ul_tot} | cross_unit fails: {len(fails)-ul_fail}/{len(rows)-ul_tot}")
    print(f"  failed seeds (first 15): {[r['seed'] for r in fails[:15]]}")
PY

echo "[$(date '+%F %T')] === HARD-20K EVAL COMPLETE ==="
