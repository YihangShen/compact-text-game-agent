"""Pre-filter and mine hard training seeds from TextWorldExpress for GRPO.

Stage 1 (--prefilter_only):
    Fast CPU scan over unused ``gameFold="train"`` seeds (default >= 20000),
    deduplicated against ``dev`` fingerprints in ``data/distill/.{task}_dev_fp.json``
    and within the candidate pool itself. Extracts structurally hard puzzles:
      - mapreader: 3-hop paths (gold_len == 11)
      - sorting: cross-unit conversions, single- vs multi-digit mixes,
        duplicate object nouns, close converted values, and 4-5 item counts.

Stage 2 (default, or --skip_prefilter --candidates_file ...):
    Loads a causal LM + optional LoRA (via ``harness.eval.load_model_and_tokenizer``
    with vLLM or HF) and runs K stochastic rollouts (temperature=0.8) per
    candidate seed in batched multi-turn episodes to surface ``mixed_success``,
    ``all_fail``, and ``mixed_optimal`` / ``all_suboptimal`` seeds for GRPO.
    Pass --trace_dir to save each task's per-seed rollouts and verified solutions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from textworld_express import TextWorldExpressEnv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.eval import (
    DEFAULT_GAME_PARAMS,
    generate_batch,
    load_model_and_tokenizer,
    parse_action,
)
from harness.prompts import build_messages

_SORT_ITEM_RE = re.compile(
    r"^(\d+(?:\.\d+)?)(mm|cm|m|mg|g|kg|ml|l)?(?:\s+of\s+|\s+)(.+)$"
)
_UNIT_SCALE = {
    "": 1.0,
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "mg": 1.0,
    "g": 1000.0,
    "kg": 1_000_000.0,
    "ml": 1.0,
    "l": 1000.0,
}


def episode_fingerprint(task_desc: str, init_obs: str, gold: list[str]) -> str:
    payload = json.dumps([task_desc, init_obs, list(gold)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dev_fingerprints(fp_dir: Path, task: str) -> set[str]:
    fp_path = fp_dir / f".{task}_dev_fp.json"
    if not fp_path.exists():
        raise FileNotFoundError(f"Missing dev fingerprint file: {fp_path}")
    data = json.loads(fp_path.read_text(encoding="utf-8"))
    fps = data.get("fps")
    if not isinstance(fps, list):
        raise ValueError(f"Unexpected schema in {fp_path}: missing list 'fps'")
    return set(fps)


def _load_sft_fingerprints(task: str, dirs: list[str]) -> set[str]:
    fingerprints = set()
    for directory in dirs:
        with (Path(directory) / f"{task}_ds.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                fingerprints.add(episode_fingerprint(row["taskDescription"], row["init_obs"], row["gold"]))
    return fingerprints


def _retain_candidates(task: str, rows: list[dict], seen_fps: set[str]) -> list[dict]:
    retained = []
    with closing(TextWorldExpressEnv(envStepLimit=100)) as env:
        env.load(gameName=task, gameParams=DEFAULT_GAME_PARAMS[task])
        for row in rows:
            obs, info = env.reset(seed=row["seed"], gameFold="train", generateGoldPath=True)
            fp = episode_fingerprint(info["taskDescription"], obs, env.getGoldActionSequence())
            if fp not in seen_fps:
                seen_fps.add(fp)
                retained.append(row)
    return retained


def analyze_sorting_gold(gold: list[str]) -> tuple[int, list[str], int]:
    """Score structural difficulty of a Sorting episode from its gold path.

    Returns ``(risk_score, tags, num_items)``. Higher ``risk_score`` means more
    failure-prone traps (cross-unit conversion, <10 vs >=10 numbers, duplicate
    nouns, close normalized quantities, 4-5 items).
    """
    items = [act[len("take ") :] for act in gold[::2] if act.startswith("take ")]
    parsed: list[tuple[float, str, str, str]] = []
    for item in items:
        m = _SORT_ITEM_RE.match(item)
        if not m:
            continue
        num_str, unit, noun = m.group(1), m.group(2) or "", m.group(3).strip()
        val = float(num_str)
        parsed.append((val, unit, noun, num_str))

    if len(parsed) != len(items) or not parsed:
        return 0, ["unparsed"], len(items)

    tags: list[str] = []
    units = {u for _, u, _, _ in parsed if u}
    raw_vals = [v for v, _, _, _ in parsed]
    nouns = [n for _, _, n, _ in parsed]
    base_vals = sorted(v * _UNIT_SCALE[u] for v, u, _, _ in parsed)

    if len(units) >= 2:
        tags.append("cross_unit")
        if len(units) >= 3:
            tags.append("three_units")
    if any(v < 10 for v in raw_vals) and any(v >= 10 for v in raw_vals):
        tags.append("single_vs_multi_digit")
    if len(set(nouns)) < len(nouns):
        tags.append("duplicate_noun")
    if len(items) >= 4:
        tags.append("many_items")
    if len(items) == 5:
        tags.append("five_items")
    if any(a > 0 and (b / a) <= 1.25 for a, b in zip(base_vals, base_vals[1:])):
        tags.append("close_ratio")
    if not units:
        tags.append("unitless")

    weights = {
        "cross_unit": 3,
        "three_units": 2,
        "single_vs_multi_digit": 3,
        "duplicate_noun": 2,
        "close_ratio": 2,
        "many_items": 1,
        "five_items": 1,
        "unitless": 0,
    }
    risk_score = sum(weights[t] for t in tags)
    return risk_score, tags, len(items)


def prefilter_task(
    task: str,
    start_seed: int,
    scan_games: int,
    max_candidates: int,
    dev_fps: set[str],
    sorting_unitless: int = 0,
) -> tuple[list[dict], dict]:
    """Scan train seeds on CPU and extract deduplicated hard candidate seeds."""
    t0 = time.time()
    env = TextWorldExpressEnv(envStepLimit=100)
    env.load(gameName=task, gameParams=DEFAULT_GAME_PARAMS[task])

    seen_fps = set(dev_fps)
    dup_dev_or_seen = 0
    matched: list[dict] = []
    tag_counts: Counter[str] = Counter()

    try:
        for offset in range(scan_games):
            seed = start_seed + offset
            obs, infos = env.reset(seed=seed, gameFold="train", generateGoldPath=True)
            td = infos["taskDescription"]
            gold = env.getGoldActionSequence()
            fp = episode_fingerprint(td, obs, gold)
            if fp in seen_fps:
                dup_dev_or_seen += 1
                continue

            if task == "mapreader":
                if len(gold) != 11:
                    continue
                seen_fps.add(fp)
                matched.append(
                    {
                        "task": task,
                        "seed": seed,
                        "gold_len": len(gold),
                        "optimal_steps": len(gold) - 2,
                        "risk_score": 1,
                        "tags": ["3_hop"],
                    }
                )
                tag_counts["3_hop"] += 1
                if len(matched) >= max_candidates:
                    break
            elif task == "sorting":
                risk_score, tags, n_items = analyze_sorting_gold(gold)
                has_trap = any(
                    t in {"cross_unit", "single_vs_multi_digit", "duplicate_noun", "close_ratio"}
                    for t in tags
                )
                if not has_trap:
                    continue
                seen_fps.add(fp)
                matched.append(
                    {
                        "task": task,
                        "seed": seed,
                        "gold_len": len(gold),
                        "optimal_steps": len(gold),
                        "risk_score": risk_score,
                        "tags": tags,
                        "num_items": n_items,
                    }
                )
            else:
                raise ValueError(f"Unsupported task: {task}")
    finally:
        env.close()

    if task == "sorting":
        matched.sort(key=lambda x: (-x["risk_score"], -x.get("num_items", 0), x["seed"]))
        if sorting_unitless:
            unitless = [
                row for row in matched
                if "unitless" in row["tags"] and "single_vs_multi_digit" in row["tags"]
            ][:sorting_unitless]
            reserved = {row["seed"] for row in unitless}
            remaining = [row for row in matched if row["seed"] not in reserved]
            selected = unitless + remaining[:max_candidates - len(unitless)]
        else:
            selected = matched[:max_candidates]
        for row in selected:
            for t in row["tags"]:
                tag_counts[t] += 1
    else:
        selected = matched

    stats = {
        "task": task,
        "start_seed": start_seed,
        "scanned": offset + 1 if scan_games > 0 else 0,
        "skipped_dup": dup_dev_or_seen,
        "total_matched": len(matched),
        "selected": len(selected),
        "tag_counts": dict(tag_counts),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return selected, stats


@dataclass
class _RolloutSlot:
    cand: dict
    rollout_idx: int
    env: TextWorldExpressEnv
    td: str = ""
    init_obs: str = ""
    obs: str = ""
    valid_actions: list[str] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)
    steps: int = 0
    retries: int = 0
    invalid_count: int = 0
    score: float = 0.0
    task_success: bool = False
    done: bool = False
    stop_reason: str = ""
    attempts: list[dict] = field(default_factory=list)


def _categorize_seed(
    scores: list[float],
    task_successes: list[bool],
    steps_list: list[int],
    invalid_counts: list[int],
    optimal_steps: int,
) -> tuple[str, int, int]:
    k = len(scores)
    successes = [ok or (sc >= 1.0 - 1e-6) for ok, sc in zip(task_successes, scores)]
    success_count = sum(successes)
    optimal_count = sum(
        ok and st <= optimal_steps and inv == 0
        for ok, st, inv in zip(successes, steps_list, invalid_counts)
    )
    if success_count == 0:
        cat = "all_fail"
    elif success_count < k:
        cat = "mixed_success"
    elif optimal_count == k:
        cat = "all_optimal"
    elif optimal_count > 0:
        cat = "mixed_optimal"
    else:
        cat = "all_suboptimal"
    return cat, success_count, optimal_count


def _run_batch_rollouts(
    task: str,
    batch_cands: list[dict],
    k_rollouts: int,
    env_pool: list[TextWorldExpressEnv],
    model,
    tok,
    max_steps: int,
    max_retries: int,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    reference_env: TextWorldExpressEnv | None = None,
) -> list[dict]:
    """Run ``k_rollouts`` stochastic rollouts per seed in parallel."""
    slots: list[_RolloutSlot] = []
    for idx, cand in enumerate(batch_cands):
        for r in range(k_rollouts):
            env = env_pool[idx * k_rollouts + r]
            obs, infos = env.reset(
                seed=cand["seed"], gameFold="train", generateGoldPath=False
            )
            slots.append(
                _RolloutSlot(
                    cand=cand,
                    rollout_idx=r,
                    env=env,
                    td=infos["taskDescription"],
                    init_obs=obs,
                    obs=obs,
                    valid_actions=list(infos.get("validActions", [])),
                )
            )

    active = list(slots)
    while active:
        msgs = [
            build_messages(task, s.td, s.init_obs, s.history, s.valid_actions)
            for s in active
        ]
        raws = generate_batch(
            model,
            tok,
            msgs,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        if len(raws) != len(active):
            raise RuntimeError(f"Expected {len(active)} model outputs, received {len(raws)}")
        next_active: list[_RolloutSlot] = []
        for s, raw in zip(active, raws):
            action, is_valid, thought = parse_action(raw, s.valid_actions)
            attempt = {
                "obs": s.obs,
                "valid_actions": s.valid_actions,
                "raw_output": raw,
                "thought": thought,
                "action": action,
                "executed": is_valid,
            } if reference_env is not None else None
            if is_valid:
                s.retries = 0
                obs, reward, env_done, infos = s.env.step(action)
                s.history.append((action, obs))
                s.obs = obs
                s.steps += 1
                s.score = float(infos.get("score", s.score + float(reward)))
                s.task_success = bool(infos.get("tasksuccess", False))
                s.valid_actions = list(infos.get("validActions", []))
                if s.task_success or s.score >= 1.0 - 1e-6:
                    s.stop_reason = "success"
                elif infos.get("taskfailure", False):
                    s.stop_reason = "task_failure"
                elif env_done:
                    s.stop_reason = "environment_done"
                elif s.steps >= max_steps:
                    s.stop_reason = "step_limit"
                elif not s.valid_actions:
                    s.stop_reason = "no_valid_actions"
            else:
                reward = None
                s.invalid_count += 1
                s.retries += 1
                if s.retries > max_retries or s.invalid_count > max_retries * 3:
                    s.stop_reason = "invalid_output_limit"
                else:
                    s.history.append(
                        (
                            action or raw.strip()[:80],
                            "Invalid action. Choose one exact string from valid actions.",
                        )
                    )
            s.done = bool(s.stop_reason)
            if attempt is not None:
                attempt.update(
                    env_steps=s.steps,
                    next_obs=s.obs if is_valid else None,
                    reward=reward,
                    score=s.score,
                    done=s.done,
                )
                s.attempts.append(attempt)
            if not s.done:
                next_active.append(s)
        active = next_active

    records: list[dict] = []
    for idx, cand in enumerate(batch_cands):
        group = slots[idx * k_rollouts : (idx + 1) * k_rollouts]
        scores = [round(s.score, 4) for s in group]
        task_successes = [s.task_success for s in group]
        steps_list = [s.steps for s in group]
        invalid_counts = [s.invalid_count for s in group]
        cat, succ_cnt, opt_cnt = _categorize_seed(
            scores, task_successes, steps_list, invalid_counts, cand["optimal_steps"]
        )
        record = {
            "task": task,
            "seed": cand["seed"],
            "gold_len": cand["gold_len"],
            "optimal_steps": cand["optimal_steps"],
            "risk_score": cand["risk_score"],
            "tags": cand["tags"],
            "category": cat,
            "success_count": succ_cnt,
            "optimal_count": opt_cnt,
            "k_rollouts": k_rollouts,
            "scores": scores,
            "steps": steps_list,
            "invalid_counts": invalid_counts,
        }
        if reference_env is not None:
            record["fold"] = "train"
            record["game_params"] = DEFAULT_GAME_PARAMS[task]
            record["question"] = {
                "task_description": group[0].td,
                "initial_observation": group[0].init_obs,
            }
            record["reference_solution"] = _reference_solution(
                reference_env, task, cand, group[0].td, group[0].init_obs
            )
            record["rollouts"] = [
                {
                    "index": s.rollout_idx,
                    "stop_reason": s.stop_reason,
                    "success": s.task_success or s.score >= 1.0 - 1e-6,
                    "attempts": s.attempts,
                }
                for s in group
            ]
        records.append(record)
    return records


def _reference_solution(env, task: str, cand: dict, task_description: str, initial_obs: str) -> dict:
    """Replay the train-only reference in an environment separate from sampling."""
    seed = cand["seed"]
    obs, info = env.reset(seed=seed, gameFold="train", generateGoldPath=True)
    if (obs, info["taskDescription"]) != (initial_obs, task_description):
        raise ValueError(f"Reference and rollout start states differ for {task}/{seed}")
    actions = list(env.getGoldActionSequence())
    if task == "mapreader" and actions[:2] == ["look around", "task"]:
        actions = actions[2:]
    if len(actions) != cand["optimal_steps"]:
        raise ValueError(f"Unexpected reference length for {task}/{seed}: {len(actions)}")

    steps = []
    for action in actions:
        if action not in info["validActions"]:
            raise ValueError(f"Invalid reference action for {task}/{seed}: {action}")
        obs, reward, _, info = env.step(action)
        steps.append({"action": action, "next_obs": obs, "reward": reward, "score": info["score"]})
    if not info.get("tasksuccess", False) or float(info["score"]) < 1.0 - 1e-6:
        raise ValueError(f"Reference failed for {task}/{seed}")

    result = {"steps": steps}
    if task == "sorting":
        items = []
        for action in actions:
            if not action.startswith("take "):
                continue
            item = action.removeprefix("take ")
            amount, unit, _ = _SORT_ITEM_RE.fullmatch(item).groups()
            unit = unit or ""
            base_unit = {
                "mm": "mm", "cm": "mm", "m": "mm", "mg": "mg", "g": "mg", "kg": "mg",
                "ml": "ml", "l": "ml", "": "count",
            }[unit]
            items.append({"item": item, "value": float(amount) * _UNIT_SCALE[unit], "unit": base_unit})
        result["ordered_items"] = items
    return result


def _load_existing_keys(jsonl_path: Path) -> tuple[set[tuple[str, int]], list[dict]]:
    done_keys: set[tuple[str, int]] = set()
    rows: list[dict] = []
    if not jsonl_path.exists():
        return done_keys, rows
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done_keys.add((row["task"], int(row["seed"])))
            rows.append(row)
    return done_keys, rows


def _summarize_records(rows: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for task in ("sorting", "mapreader"):
        t_rows = [r for r in rows if r["task"] == task]
        if not t_rows:
            continue
        cats = Counter(r["category"] for r in t_rows)
        hard = cats["mixed_success"] + cats["all_fail"]
        subopt = cats["mixed_optimal"] + cats["all_suboptimal"]
        summary[task] = {
            "mined": len(t_rows),
            "categories": dict(cats),
            "hard_fail_or_mixed": hard,
            "hard_plus_suboptimal": hard + subopt,
        }
    return summary


def _write_json(path: Path, data: dict) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _summary_record(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in {"question", "reference_solution", "rollouts"}}


def _load_trace_summaries(path: Path, task: str, k: int) -> list[dict]:
    if not path.exists():
        return []
    summaries = []
    seen = set()
    with path.open("r+b") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))
                print(f"[resume] Removed incomplete final record from {path}", flush=True)
                break
            row = json.loads(line)
            if row["task"] != task or row["seed"] in seen or len(row["rollouts"]) != k:
                raise ValueError(f"Unexpected or duplicate record in {path}: {row['seed']}")
            seen.add(row["seed"])
            summaries.append(_summary_record(row))
    return summaries


def run_mining(args: argparse.Namespace) -> None:
    trace_dir = Path(args.trace_dir) if args.trace_dir else None
    if trace_dir is None:
        _run_mining(args, None)
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    with (trace_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_mining(args, trace_dir)


def _run_mining(args: argparse.Namespace, trace_dir: Path | None) -> None:
    cand_bytes = Path(args.candidates_file).read_bytes()
    cand_data = json.loads(cand_bytes)["candidates"]
    k = args.k_rollouts
    seeds_per_batch = max(1, args.batch_size // k)
    candidates = {task: cand_data[task][:args.limit_per_task or None] for task in args.tasks}
    all_rows = []
    if trace_dir is None:
        out_jsonl = Path(args.output_jsonl)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        trace_paths = {task: out_jsonl for task in args.tasks}
        all_rows = _load_existing_keys(out_jsonl)[1]
        out_stats = Path(args.output_stats)
        out_hard_json = Path(args.output_hard_json)
    else:
        trace_paths = {task: trace_dir / f"{task}.jsonl" for task in args.tasks}
        out_stats = trace_dir / "grpo_hard_stats.json"
        out_hard_json = trace_dir / "grpo_train_seeds.json"
        manifest_path = trace_dir / "manifest.json"
        manifest = {
            "schema_version": 1,
            "candidates_sha256": hashlib.sha256(cand_bytes).hexdigest(),
            "seeds_per_task": {task: len(rows) for task, rows in candidates.items()},
            "settings": vars(args),
        }
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"Run settings changed. Use a new --trace_dir: {trace_dir}")
        else:
            if any(path.exists() for path in trace_paths.values()):
                raise ValueError(f"Trace files already exist without a manifest: {trace_dir}")
            _write_json(manifest_path, manifest)
        for task, path in trace_paths.items():
            all_rows.extend(_load_trace_summaries(path, task, k))

    done_keys = {(r["task"], r["seed"]) for r in all_rows}
    todo_by_task = {}
    for task, cands in candidates.items():
        seeds = {c["seed"] for c in cands}
        if not cands or len(seeds) != len(cands):
            raise ValueError(f"Candidate seeds must be present and unique for {task}")
        completed = {seed for name, seed in done_keys if name == task}
        if trace_dir is not None and not completed <= seeds:
            raise ValueError(f"Found unexpected completed seeds for {task}")
        todo_by_task[task] = [c for c in cands if c["seed"] not in completed]
    if done_keys:
        print(f"[resume] Loaded {len(done_keys)} already-mined seeds", flush=True)

    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_hard_json.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def write_stats() -> None:
        _write_json(out_stats, {
            "elapsed_s": round(time.time() - t_start, 1),
            "summary": _summarize_records(all_rows),
        })

    with ExitStack() as stack:
        if any(todo_by_task.values()):
            print(f"Loading model={args.model_dir} lora={args.lora_path} backend={args.backend} ...", flush=True)
            model, tok = load_model_and_tokenizer(
                args.model_dir,
                lora_path=args.lora_path,
                dtype_str="bf16",
                backend=args.backend,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                max_lora_rank=args.max_lora_rank,
            )
            pool_size = min(seeds_per_batch, max(map(len, todo_by_task.values()))) * k
            env_pool = [stack.enter_context(closing(TextWorldExpressEnv(envStepLimit=100))) for _ in range(pool_size)]
            reference_env = (
                stack.enter_context(closing(TextWorldExpressEnv(envStepLimit=args.max_steps)))
                if trace_dir is not None else None
            )
        for task, todo in todo_by_task.items():
            total = len(candidates[task])
            already_done = total - len(todo)
            print(
                f"[{task}] total_cands={total}, remaining={len(todo)}, k={k}, seeds_per_batch={seeds_per_batch}",
                flush=True,
            )
            if not todo:
                continue

            for env in env_pool:
                env.load(gameName=task, gameParams=DEFAULT_GAME_PARAMS[task])
            if reference_env is not None:
                reference_env.load(gameName=task, gameParams=DEFAULT_GAME_PARAMS[task])

            task_t0 = time.time()
            with trace_paths[task].open("a", encoding="utf-8") as fout:
                for start in range(0, len(todo), seeds_per_batch):
                    chunk = todo[start : start + seeds_per_batch]
                    b_t0 = time.time()
                    recs = _run_batch_rollouts(
                        task=task,
                        batch_cands=chunk,
                        k_rollouts=k,
                        env_pool=env_pool,
                        model=model,
                        tok=tok,
                        max_steps=args.max_steps,
                        max_retries=args.max_retries,
                        enable_thinking=not args.no_thinking,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        reference_env=reference_env,
                    )
                    for rec in recs:
                        fout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                        all_rows.append(_summary_record(rec) if trace_dir is not None else rec)
                    fout.flush()
                    if trace_dir is not None:
                        os.fsync(fout.fileno())
                    write_stats()

                    done_cnt = min(start + len(chunk), len(todo))
                    b_sec = time.time() - b_t0
                    eta_s = (len(todo) - done_cnt) * ((time.time() - task_t0) / done_cnt)
                    t_sum = _summarize_records(all_rows)[task]
                    print(
                        f"  [{task}] {already_done + done_cnt}/{total} ({b_sec:.1f}s batch, "
                        f"ETA {eta_s / 60:.1f}m) | hard={t_sum.get('hard_fail_or_mixed', 0)} "
                        f"| cats={t_sum.get('categories', {})}",
                        flush=True,
                    )
    write_stats()
    hard_only = [
        r
        for r in all_rows
        if r["category"] in {"mixed_success", "all_fail", "mixed_optimal", "all_suboptimal"}
    ]
    _write_json(out_hard_json, {
        "summary": _summarize_records(all_rows),
        "num_selected": len(hard_only),
        "seeds": hard_only,
    })
    print(f"Saved {len(hard_only)} hard/suboptimal seeds -> {out_hard_json}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-filter and mine hard GRPO seeds")
    p.add_argument("--tasks", nargs="+", choices=["sorting", "mapreader"], default=["sorting", "mapreader"])
    p.add_argument("--start_seed", type=int, default=20000)
    p.add_argument("--scan_games", type=int, default=10000)
    p.add_argument("--max_candidates", type=int, default=1200)
    p.add_argument("--fp_dir", type=str, default="data/distill")
    p.add_argument("--exclude_sft_dirs", nargs="*", default=[], help="Distillation data directories to deduplicate against")
    p.add_argument("--extend_from", help="Keep existing candidates and fill the remainder with newly scanned seeds")
    p.add_argument("--sorting_unitless", type=int, default=0, help="Reserve this many newly screened Sorting slots for unitless mixed-digit puzzles")
    p.add_argument("--candidates_file", type=str, default="data/grpo_candidates_s20000.json")
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--prefilter_only", action="store_true")
    stage.add_argument("--skip_prefilter", action="store_true")

    p.add_argument("--model_dir", type=str, default="models/Qwen3-4B")
    p.add_argument("--lora_path", type=str, default="outputs/qwen3-4b-distill-v2")
    p.add_argument("--backend", choices=["hf", "vllm"], default="vllm")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--max_lora_rank", type=int, default=16)

    p.add_argument("--k_rollouts", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--no_thinking", action="store_true")
    p.add_argument("--limit_per_task", type=int, default=0)
    p.add_argument("--trace_dir", help="Save full per-task JSONL traces and resumable summaries here")

    p.add_argument("--output_jsonl", type=str, default="data/grpo_hard_seeds.jsonl")
    p.add_argument("--output_stats", type=str, default="data/grpo_hard_stats.json")
    p.add_argument("--output_hard_json", type=str, default="data/grpo_train_seeds.json")
    args = p.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        p.error("--tasks must not contain duplicates")
    if min(args.k_rollouts, args.batch_size, args.max_new_tokens, args.scan_games, args.max_candidates) < 1:
        p.error("Rollout, batch, generation, scan, and candidate counts must be positive")
    if not 1 <= args.max_steps <= 10 or args.max_retries < 0 or args.limit_per_task < 0:
        p.error("--max_steps must be 1–10 and retry/seed limits must be nonnegative")
    if not 0 <= args.sorting_unitless <= args.max_candidates:
        p.error("--sorting_unitless must be between 0 and --max_candidates")
    return args


def main() -> None:
    args = parse_args()
    if not args.skip_prefilter:
        fp_dir = Path(args.fp_dir)
        all_cands: dict[str, list[dict]] = {}
        all_stats: dict[str, dict] = {}
        retained_by_task = (
            json.loads(Path(args.extend_from).read_bytes())["candidates"] if args.extend_from else {}
        )
        for task in args.tasks:
            dev_fps = load_dev_fingerprints(fp_dir, task)
            dev_fps.update(_load_sft_fingerprints(task, args.exclude_sft_dirs))
            retained = _retain_candidates(task, retained_by_task[task], dev_fps) if task in retained_by_task else []
            retained = retained[:args.max_candidates]
            remaining = args.max_candidates - len(retained)
            if remaining:
                selected, stats = prefilter_task(
                    task=task,
                    start_seed=args.start_seed,
                    scan_games=args.scan_games,
                    max_candidates=remaining,
                    dev_fps=dev_fps,
                    sorting_unitless=min(args.sorting_unitless, remaining),
                )
            else:
                selected, stats = [], {"task": task, "scanned": 0}
            selected = retained + selected
            if args.extend_from and len(selected) != args.max_candidates:
                raise ValueError(f"Only found {len(selected)}/{args.max_candidates} unique candidates for {task}")
            stats.update(retained=len(retained), selected=len(selected))
            all_cands[task] = selected
            all_stats[task] = stats
            print(f"[prefilter:{task}] {json.dumps(stats, ensure_ascii=False)}")

        cand_path = Path(args.candidates_file)
        cand_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(cand_path, {"stats": all_stats, "candidates": all_cands})
        print(f"Saved pre-filtered candidates -> {cand_path}")

    if not args.prefilter_only:
        run_mining(args)


if __name__ == "__main__":
    main()
