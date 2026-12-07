#!/usr/bin/env bash
# Pause v2 distillation generation. Saved episodes are kept; start_v2.sh resumes from where it stopped.
pkill -f gen_distill_ds_v2.py && echo "stopped" || echo "not running"
cd "$(dirname "$0")/../.." && wc -l data/distill_v2/sorting_ds.jsonl data/distill_v2/mapreader_ds.jsonl 2>/dev/null || true
