#!/usr/bin/env bash
# Pause distillation generation. Saved episodes are kept; start.sh resumes from where it stopped.
pkill -f gen_distill_ds.py && echo "stopped" || echo "not running"
cd "$(dirname "$0")/../.." && wc -l data/distill/sorting_ds.jsonl data/distill/mapreader_ds.jsonl 2>/dev/null
