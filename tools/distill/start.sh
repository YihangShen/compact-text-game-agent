#!/usr/bin/env bash
# Start / resume v1 distillation generation for both tasks in the background.
# Prerequisite: export OPENAI_API_KEY="sk-..." (and optional OPENAI_BASE_URL)
# Usage: bash tools/distill/start.sh [concurrency per task, default 5] [target per task, default 2000]
set -euo pipefail
cd "$(dirname "$0")/../.."

if [ -z "${OPENAI_API_KEY:-}" ] && [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "ERROR: Please export OPENAI_API_KEY or DEEPSEEK_API_KEY before running distillation."
  exit 1
fi

if pgrep -f "gen_distill_ds\.py" >/dev/null; then
  echo "already running"
  exit 0
fi

mkdir -p logs
for t in sorting mapreader; do
  nohup python tools/distill/gen_distill_ds.py "$t" --target "${2:-2000}" --conc "${1:-5}" >> "logs/distill_$t.log" 2>&1 &
  echo "started $t (pid $!)"
done
echo "progress: python tools/distill/progress.py --dir data/distill"
