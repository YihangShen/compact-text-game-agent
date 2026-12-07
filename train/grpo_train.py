"""Production multi-turn GRPO trainer for TextWorldExpress on a single 24GB GPU.

Companion to the user's ``train/GRPO.py`` (analogous to ``train/sft_resume.py``
vs ``train/sft.py``). Key features:
- Frozen reference policy via a second LoRA adapter (``ref``, ~126MB VRAM) so
  saved checkpoints remain directly loadable on top of base Qwen3-4B.
- Batched multi-turn HF rollouts across ``seeds_per_batch * group_size``
  concurrent TextWorldExpress environments using left-padded generation.
- Group-relative advantages with zero-std skipping, Schulman KL penalty,
  optional PPO clipping, gradient accumulation over valid groups, cosine LR
  warmup/decay, gradient clipping, and gradient checkpointing (dropout forced
  to 0 so rollout and backward logprobs align).
- Atomic checkpoint saving (``default`` adapter only), ``train_log.jsonl``,
  ``training_config.json``, and full ``--resume auto`` state recovery.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
from peft import PeftModel
from textworld_express import TextWorldExpressEnv
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.mine_hard import (  # noqa: E402
    analyze_sorting_gold,
    episode_fingerprint,
    load_dev_fingerprints,
)
from harness.eval import DEFAULT_GAME_PARAMS, parse_action  # noqa: E402
from harness.prompts import build_messages  # noqa: E402

_META_NAME = "resume_meta.json"
_STATE_NAME = "trainer_state.pt"


def _set_rng_states(state: dict) -> None:
    random.setstate(state["py_random_state"])
    np.random.set_state(state["np_random_state"])
    torch.set_rng_state(state["cpu_rng_state"])
    cuda_states = state.get("cuda_rng_state_all")
    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def _get_rng_states() -> dict:
    return {
        "py_random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }


def _is_valid_resume_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (path / "adapter_model.safetensors").is_file()
        and (path / _STATE_NAME).is_file()
        and (path / _META_NAME).is_file()
    )


def find_resume_checkpoint(output_dir: Path) -> Path | None:
    for name in ("checkpoint-latest", "checkpoint-latest.bak"):
        cand = output_dir / name
        if _is_valid_resume_dir(cand):
            return cand
    numbered = []
    for cand in output_dir.glob("checkpoint-*"):
        suffix = cand.name.removeprefix("checkpoint-")
        if suffix.isdigit() and _is_valid_resume_dir(cand):
            numbered.append((int(suffix), cand))
    if numbered:
        numbered.sort(key=lambda x: x[0], reverse=True)
        return numbered[0][1]
    return None


def _save_policy_checkpoint(
    model: PeftModel,
    tok,
    target_dir: Path,
    meta: dict | None = None,
    state: dict | None = None,
) -> None:
    """Atomically save only the trainable ``default`` LoRA adapter + state."""
    tmp_dir = target_dir.parent / f".{target_dir.name}.tmp"
    bak_dir = target_dir.parent / f".{target_dir.name}.bak"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(bak_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prev_use_cache = model.config.use_cache
    model.set_adapter("default")
    model.config.use_cache = True
    try:
        model.save_pretrained(tmp_dir, selected_adapters=["default"])
        tok.save_pretrained(tmp_dir)
        if state is not None:
            torch.save(state, tmp_dir / _STATE_NAME)
        if meta is not None:
            (tmp_dir / _META_NAME).write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    finally:
        model.config.use_cache = prev_use_cache

    if target_dir.exists():
        target_dir.rename(bak_dir)
    tmp_dir.rename(target_dir)
    shutil.rmtree(bak_dir, ignore_errors=True)


def _save_final_adapter(model: PeftModel, tok, output_dir: Path) -> None:
    """Save final ``default`` adapter files into ``output_dir`` without wiping logs/ckpts."""
    prev_use_cache = model.config.use_cache
    model.set_adapter("default")
    model.config.use_cache = True
    try:
        model.save_pretrained(output_dir, selected_adapters=["default"])
        tok.save_pretrained(output_dir)
    finally:
        model.config.use_cache = prev_use_cache


def load_training_pool(
    data_path: Path,
    replay_jsonl: Path | None,
    replay_ratio: float,
    balance_tasks: bool,
    min_seed: int,
    seed: int,
    num_seeds: int = 0,
) -> list[dict]:
    """Load GRPO hard seeds, optionally balance tasks and mix easy replay seeds."""
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    hard_rows = [
        r
        for r in raw["seeds"]
        if r.get("fold", "train") == "train" and int(r["seed"]) >= min_seed
    ]
    if num_seeds > 0:
        hard_rows = hard_rows[:num_seeds]

    by_task: dict[str, list[dict]] = {}
    for row in hard_rows:
        by_task.setdefault(row["task"], []).append(row)

    rng = random.Random(seed)
    pool: list[dict] = []
    if balance_tasks and len(by_task) > 1:
        max_n = max(len(v) for v in by_task.values())
        for task, rows in sorted(by_task.items()):
            reps = list(rows)
            while len(reps) < max_n:
                extra = list(rows)
                rng.shuffle(extra)
                reps.extend(extra[: max_n - len(reps)])
            pool.extend(reps)
    else:
        pool.extend(hard_rows)

    if replay_jsonl is not None and replay_jsonl.exists() and replay_ratio > 0:
        replay_by_task: dict[str, list[dict]] = {}
        with replay_jsonl.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if (
                    row.get("category") == "all_optimal"
                    and int(row["seed"]) >= min_seed
                ):
                    replay_by_task.setdefault(row["task"], []).append(row)
        target_replay = max(1, int(round(len(pool) * replay_ratio)))
        if replay_by_task:
            per_task = max(1, target_replay // len(replay_by_task))
            for task, rows in sorted(replay_by_task.items()):
                rng.shuffle(rows)
                pool.extend(rows[:per_task])

    return pool


def sample_easy_anchor_seeds(
    env: TextWorldExpressEnv,
    fp_dir: Path,
    per_task: int,
    start_seed: int,
    existing_seeds: dict[str, set[int]],
) -> list[dict]:
    """Sample dev-deduped easy/medium train seeds (1-2 hop & 3-4 item Sorting)."""
    if per_task <= 0:
        return []
    anchors: list[dict] = []

    # MapReader: split evenly between 1-hop (gold_len=7) and 2-hop (gold_len=9).
    mr_dev_fps = load_dev_fingerprints(fp_dir, "mapreader")
    seen_mr = set(mr_dev_fps)
    need_1h = per_task // 2
    need_2h = per_task - need_1h
    got_1h = got_2h = 0
    env.load(gameName="mapreader", gameParams=DEFAULT_GAME_PARAMS["mapreader"])
    seed = start_seed
    while (got_1h < need_1h or got_2h < need_2h) and seed < start_seed + 5000:
        if seed not in existing_seeds.get("mapreader", set()):
            obs, infos = env.reset(seed=seed, gameFold="train", generateGoldPath=True)
            gold = env.getGoldActionSequence()
            fp = episode_fingerprint(infos["taskDescription"], obs, gold)
            if fp not in seen_mr:
                if len(gold) == 7 and got_1h < need_1h:
                    seen_mr.add(fp)
                    got_1h += 1
                    anchors.append(
                        {"task": "mapreader", "seed": seed, "gold_len": 7, "optimal_steps": 5, "category": "easy_1hop"}
                    )
                elif len(gold) == 9 and got_2h < need_2h:
                    seen_mr.add(fp)
                    got_2h += 1
                    anchors.append(
                        {"task": "mapreader", "seed": seed, "gold_len": 9, "optimal_steps": 7, "category": "easy_2hop"}
                    )
        seed += 1

    # Sorting: non-cross-unit 3-4 item puzzles (gold_len in {6, 8}).
    sort_dev_fps = load_dev_fingerprints(fp_dir, "sorting")
    seen_sort = set(sort_dev_fps)
    got_sort = 0
    env.load(gameName="sorting", gameParams=DEFAULT_GAME_PARAMS["sorting"])
    seed = start_seed
    while got_sort < per_task and seed < start_seed + 5000:
        if seed not in existing_seeds.get("sorting", set()):
            obs, infos = env.reset(seed=seed, gameFold="train", generateGoldPath=True)
            gold = env.getGoldActionSequence()
            fp = episode_fingerprint(infos["taskDescription"], obs, gold)
            if fp not in seen_sort and len(gold) in (6, 8):
                _, tags, _ = analyze_sorting_gold(gold)
                if "cross_unit" not in tags:
                    seen_sort.add(fp)
                    got_sort += 1
                    anchors.append(
                        {"task": "sorting", "seed": seed, "gold_len": len(gold), "optimal_steps": len(gold), "category": "easy_sort"}
                    )
        seed += 1

    return anchors


def _disable_all_dropout(model: torch.nn.Module) -> None:
    """Keep dropout off in train() mode so rollout and backward logprobs match."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
            mod.eval()


def _format_prompt_ids(tok, messages: list[dict[str, str]], enable_thinking: bool) -> list[int]:
    text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tok(text, add_special_tokens=False)["input_ids"]


class _VLLMRolloutEngine:
    """vLLM rollout wrapper with LoRA hot-reload and sleep/wake VRAM handoff."""

    def __init__(
        self,
        model_path: str,
        tok,
        gpu_memory_utilization: float = 0.70,
        max_model_len: int = 4096,
        max_lora_rank: int = 16,
        sleep_level: int = 1,
    ) -> None:
        from vllm import LLM

        self.tok = tok
        self.sleep_level = sleep_level
        self.round_id = 0
        self.lora_request = None
        self.llm = LLM(
            model=model_path,
            dtype="bfloat16",
            enable_lora=True,
            max_loras=1,
            max_lora_rank=max_lora_rank,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enable_sleep_mode=True,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.sleeping = False

    def sleep(self) -> None:
        if not self.sleeping:
            self.llm.sleep(level=self.sleep_level)
            self.sleeping = True
            torch.cuda.empty_cache()

    def wake_with_lora(self, lora_dir: Path) -> None:
        from vllm.lora.request import LoRARequest

        if self.sleeping:
            self.llm.wake_up()
            self.sleeping = False
        self.round_id += 1
        self.lora_request = LoRARequest(
            f"policy_{self.round_id}", self.round_id, str(lora_dir)
        )

    def generate_ids(
        self,
        prompt_ids_list: list[list[int]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[tuple[list[int], bool]]:
        from vllm import SamplingParams

        sp_kwargs = {
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "skip_special_tokens": False,
        }
        if self.tok.eos_token_id is not None:
            sp_kwargs["stop_token_ids"] = [self.tok.eos_token_id]

        prompt_inputs = [{"prompt_token_ids": p} for p in prompt_ids_list]
        outputs = self.llm.generate(
            prompt_inputs,
            SamplingParams(**sp_kwargs),
            lora_request=self.lora_request,
            use_tqdm=False,
        )
        results: list[tuple[list[int], bool]] = []
        for out in outputs:
            comp_out = out.outputs[0]
            token_ids = list(comp_out.token_ids)
            truncated = comp_out.finish_reason == "length"
            results.append((token_ids, truncated))
        return results


def _batched_generate_ids(
    model: PeftModel,
    tok,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[tuple[list[int], bool]]:
    """Left-pad prompts and generate completions; return ``(completion_ids, truncated)``."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_p = max(len(ids) for ids in prompt_ids_list)
    padded = []
    attn = []
    for ids in prompt_ids_list:
        pad_len = max_p - len(ids)
        padded.append([pad_id] * pad_len + ids)
        attn.append([0] * pad_len + [1] * len(ids))

    device = next(model.parameters()).device
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention_mask = torch.tensor(attn, dtype=torch.long, device=device)

    eos_cfg = model.generation_config.eos_token_id
    eos_set = set(eos_cfg) if isinstance(eos_cfg, (list, tuple)) else {eos_cfg}
    if tok.eos_token_id is not None:
        eos_set.add(tok.eos_token_id)

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        use_cache=True,
    )

    results: list[tuple[list[int], bool]] = []
    for row in outputs:
        gen = row[max_p:].tolist()
        # Trim trailing pad tokens beyond the first EOS token.
        cut = len(gen)
        ended_with_eos = False
        for idx, tid in enumerate(gen):
            if tid in eos_set:
                cut = idx + 1
                ended_with_eos = True
                break
        comp = gen[:cut]
        truncated = (not ended_with_eos) and (len(comp) >= max_new_tokens)
        results.append((comp, truncated))
    return results


def _compute_episode_reward(
    task_success: bool,
    raw_score: float,
    env_steps: int,
    optimal_steps: int | None,
    invalid_actions: int,
    truncated_turns: int,
    args: argparse.Namespace,
) -> float:
    if task_success:
        reward = 1.0
        if optimal_steps is not None and env_steps > optimal_steps:
            reward -= min(0.25, args.step_penalty * (env_steps - optimal_steps))
    elif raw_score < 0:
        reward = -0.3
    else:
        reward = 0.2 * raw_score
    reward -= args.invalid_penalty * invalid_actions
    reward -= args.trunc_penalty * truncated_turns
    return float(reward)


@torch.no_grad()
def rollout_seed_batch(
    task: str,
    seed_rows: list[dict],
    env_pool: list[TextWorldExpressEnv],
    model: PeftModel,
    tok,
    args: argparse.Namespace,
    vllm_engine: _VLLMRolloutEngine | None = None,
) -> list[list[dict]]:
    """Run ``group_size`` parallel multi-turn episodes for each seed in ``seed_rows``."""
    g = args.group_size
    need_envs = len(seed_rows) * g
    assert need_envs <= len(env_pool)

    game_params = seed_rows[0].get("game_params", DEFAULT_GAME_PARAMS[task])
    for i in range(need_envs):
        env_pool[i].load(gameName=task, gameParams=game_params)

    slots: list[dict] = []
    for s_idx, row in enumerate(seed_rows):
        for r_idx in range(g):
            env = env_pool[s_idx * g + r_idx]
            obs, infos = env.reset(
                seed=int(row["seed"]), gameFold="train", generateGoldPath=False
            )
            slots.append(
                {
                    "seed_idx": s_idx,
                    "row": row,
                    "env": env,
                    "td": infos["taskDescription"],
                    "init_obs": obs,
                    "valid_actions": list(infos.get("validActions", [])),
                    "history": [],
                    "turns": [],
                    "steps": 0,
                    "retries": 0,
                    "invalid_actions": 0,
                    "truncated_turns": 0,
                    "raw_score": 0.0,
                    "task_success": False,
                    "done": False,
                }
            )

    if vllm_engine is None:
        model.set_adapter("default")
        model.eval()
    active = list(slots)
    while active:
        prompts = [
            _format_prompt_ids(
                tok,
                build_messages(
                    task, s["td"], s["init_obs"], s["history"], s["valid_actions"]
                ),
                enable_thinking=True,
            )
            for s in active
        ]
        if vllm_engine is not None:
            gens = vllm_engine.generate_ids(
                prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        else:
            gens = _batched_generate_ids(
                model,
                tok,
                prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        next_active: list[dict] = []
        for s, p_ids, (c_ids, truncated) in zip(active, prompts, gens):
            if c_ids:
                s["turns"].append(
                    (
                        torch.tensor(p_ids, dtype=torch.long),
                        torch.tensor(c_ids, dtype=torch.long),
                    )
                )
            if truncated:
                s["truncated_turns"] += 1

            response = tok.decode(c_ids, skip_special_tokens=True)
            action, is_valid, _ = parse_action(response, s["valid_actions"])
            if is_valid:
                s["retries"] = 0
                obs, _, env_done, infos = s["env"].step(action)
                s["history"].append((action, obs))
                s["steps"] += 1
                s["raw_score"] = float(infos.get("score", s["raw_score"]))
                s["task_success"] = bool(infos.get("tasksuccess", False)) or (
                    s["raw_score"] >= 1.0 - 1e-6
                )
                s["valid_actions"] = list(infos.get("validActions", []))
                if env_done or s["steps"] >= args.max_steps or not s["valid_actions"]:
                    s["done"] = True
            else:
                s["invalid_actions"] += 1
                s["retries"] += 1
                if s["retries"] > args.max_retries:
                    s["done"] = True
                else:
                    s["history"].append(
                        (
                            action or response.strip()[:80],
                            "Invalid action. Choose one exact string from valid actions.",
                        )
                    )
            if not s["done"]:
                next_active.append(s)
        active = next_active

    groups: list[list[dict]] = [[] for _ in range(len(seed_rows))]
    for s in slots:
        opt_steps = s["row"].get("optimal_steps")
        reward = _compute_episode_reward(
            task_success=s["task_success"],
            raw_score=s["raw_score"],
            env_steps=s["steps"],
            optimal_steps=opt_steps,
            invalid_actions=s["invalid_actions"],
            truncated_turns=s["truncated_turns"],
            args=args,
        )
        groups[s["seed_idx"]].append(
            {
                "turns": s["turns"],
                "reward": reward,
                "task_success": s["task_success"],
                "optimal_success": (
                    s["task_success"]
                    and (opt_steps is None or s["steps"] <= opt_steps)
                    and s["invalid_actions"] == 0
                ),
                "steps": s["steps"],
                "invalid_actions": s["invalid_actions"],
                "truncated_turns": s["truncated_turns"],
                "comp_tokens": sum(len(c) for _, c in s["turns"]),
            }
        )
    return groups


def _batched_turn_logprobs(
    model: PeftModel,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    temperature: float,
) -> list[torch.Tensor]:
    """Compute per-token completion logprobs for a micro-batch of ``(prompt, completion)`` pairs."""
    if not pairs:
        return []
    device = next(model.parameters()).device
    if len(pairs) == 1:
        p_ids, c_ids = pairs[0]
        tokens = torch.cat((p_ids, c_ids)).to(device)
        logits = model(
            input_ids=tokens[:-1].unsqueeze(0),
            logits_to_keep=len(c_ids),
            use_cache=False,
        ).logits[0]
        return [
            -F.cross_entropy(
                logits.float() / temperature, tokens[-len(c_ids) :], reduction="none"
            )
        ]

    seqs = [torch.cat((p_ids, c_ids))[:-1] for p_ids, c_ids in pairs]
    max_len = max(len(s) for s in seqs)
    batch_ids = torch.full((len(pairs), max_len), pad_id, dtype=torch.long, device=device)
    batch_mask = torch.zeros((len(pairs), max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(seqs):
        n = len(seq)
        batch_ids[i, :n] = seq.to(device)
        batch_mask[i, :n] = 1

    logits = model(
        input_ids=batch_ids,
        attention_mask=batch_mask,
        use_cache=False,
    ).logits

    out: list[torch.Tensor] = []
    for i, (p_ids, c_ids) in enumerate(pairs):
        p_len = len(p_ids)
        c_len = len(c_ids)
        row_logits = logits[i, p_len - 1 : p_len - 1 + c_len].float() / temperature
        lp = -F.cross_entropy(row_logits, c_ids.to(device), reduction="none")
        out.append(lp)
    return out


def _compute_group_turn_logprobs(
    model: PeftModel,
    valid_groups: list[list[dict]],
    key: str,
    pad_id: int,
    temperature: float,
    batch_size: int = 8,
    skip_kl_only: bool = False,
) -> None:
    """Populate ``ep[key]`` with batched no_grad logprobs sorted by length."""
    work: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    for g_idx, episodes in enumerate(valid_groups):
        for e_idx, ep in enumerate(episodes):
            if skip_kl_only and ep.get("kl_only"):
                continue
            ep[key] = [None] * len(ep["turns"])
            for t_idx, (p_ids, c_ids) in enumerate(ep["turns"]):
                work.append((g_idx, e_idx, t_idx, p_ids, c_ids))
    work.sort(key=lambda x: len(x[3]) + len(x[4]))
    for start in range(0, len(work), batch_size):
        chunk = work[start : start + batch_size]
        lps = _batched_turn_logprobs(
            model, [(w[3], w[4]) for w in chunk], pad_id, temperature
        )
        for (g_idx, e_idx, t_idx, _, _), lp in zip(chunk, lps):
            valid_groups[g_idx][e_idx][key][t_idx] = lp.cpu()


def _score_groups_cpu(
    groups: list[list[dict]],
    kl_beta: float,
    kl_on_zero_std: bool = True,
    max_kl_only: int = 2,
) -> tuple[list[list[dict]], dict]:
    """Compute advantages on CPU and cap kl_only anchor groups."""
    stats = {
        "total_groups": len(groups),
        "pg_groups": 0,
        "kl_only_groups": 0,
        "skipped_zero_std": 0,
        "rewards": [],
        "succ": [],
        "opt": [],
        "inv": [],
        "trunc": [],
        "comp_tokens": [],
    }
    valid_groups: list[list[dict]] = []
    for episodes in groups:
        for ep in episodes:
            stats["rewards"].append(ep["reward"])
            stats["succ"].append(1.0 if ep["task_success"] else 0.0)
            stats["opt"].append(1.0 if ep["optimal_success"] else 0.0)
            stats["inv"].append(ep["invalid_actions"])
            stats["trunc"].append(ep["truncated_turns"])
            stats["comp_tokens"].append(ep["comp_tokens"])

        rewards = torch.tensor([ep["reward"] for ep in episodes], dtype=torch.float32)
        std = rewards.std(correction=0).item()
        if all(ep["comp_tokens"] == 0 for ep in episodes):
            stats["skipped_zero_std"] += 1
            continue
        if std < 1e-6:
            if (
                kl_on_zero_std
                and kl_beta > 0
                and (max_kl_only < 0 or stats["kl_only_groups"] < max_kl_only)
            ):
                anchor = next((ep for ep in episodes if ep["comp_tokens"] > 0), None)
                if anchor is not None:
                    anchor["advantage"] = 0.0
                    anchor["kl_only"] = True
                    anchor["ref_lps"] = []
                    anchor["old_lps"] = []
                    valid_groups.append([anchor])
                    stats["kl_only_groups"] += 1
                    continue
            stats["skipped_zero_std"] += 1
            continue

        advs = torch.clamp((rewards - rewards.mean()) / (std + 1e-8), -5.0, 5.0).tolist()
        for ep, adv in zip(episodes, advs):
            ep["advantage"] = float(adv)
            ep["kl_only"] = False
            ep["ref_lps"] = []
            ep["old_lps"] = []
        valid_groups.append(episodes)
        stats["pg_groups"] += 1
    return valid_groups, stats


def _cache_group_logprobs(
    model: PeftModel,
    valid_groups: list[list[dict]],
    pad_id: int,
    temperature: float,
    kl_beta: float,
    ppo_epochs: int,
    ref_batch_size: int = 8,
) -> None:
    if not valid_groups or (kl_beta <= 0 and ppo_epochs <= 1):
        return
    with torch.no_grad():
        model.eval()
        if kl_beta > 0:
            model.set_adapter("ref")
            _compute_group_turn_logprobs(
                model, valid_groups, "ref_lps", pad_id, temperature, ref_batch_size
            )
        if ppo_epochs > 1:
            model.set_adapter("default")
            _compute_group_turn_logprobs(
                model,
                valid_groups,
                "old_lps",
                pad_id,
                temperature,
                ref_batch_size,
                skip_kl_only=True,
            )


def _prepare_valid_groups(
    model: PeftModel,
    groups: list[list[dict]],
    pad_id: int,
    temperature: float,
    kl_beta: float,
    ppo_epochs: int,
    kl_on_zero_std: bool = True,
    max_kl_only: int = 2,
    ref_batch_size: int = 8,
) -> tuple[list[list[dict]], dict]:
    """Compute advantages, cap kl_only anchors, and cache ``ref_lps`` / ``old_lps``."""
    valid_groups, stats = _score_groups_cpu(
        groups, kl_beta, kl_on_zero_std=kl_on_zero_std, max_kl_only=max_kl_only
    )
    _cache_group_logprobs(
        model, valid_groups, pad_id, temperature, kl_beta, ppo_epochs, ref_batch_size
    )
    return valid_groups, stats


def _backward_valid_groups(
    model: PeftModel,
    valid_groups: list[list[dict]],
    pad_id: int,
    temperature: float,
    kl_beta: float,
    clip_eps: float,
    ppo_epoch_idx: int,
    backward_batch_size: int = 4,
) -> tuple[float, float, float]:
    """Run micro-batched turn forward/backward over ``valid_groups`` and return metrics."""
    model.set_adapter("default")
    model.train()
    _disable_all_dropout(model)

    n_groups = len(valid_groups)
    tasks: list[dict] = []
    for episodes in valid_groups:
        n_eps = len(episodes)
        for ep in episodes:
            tok_cnt = ep["comp_tokens"]
            if tok_cnt == 0:
                continue
            ep_scale = 1.0 / (n_groups * n_eps * tok_cnt)
            for t_idx, (p_ids, c_ids) in enumerate(ep["turns"]):
                tasks.append(
                    {
                        "p_ids": p_ids,
                        "c_ids": c_ids,
                        "adv": ep["advantage"],
                        "ep_scale": ep_scale,
                        "kl_only": ep.get("kl_only", False),
                        "ref_lp": ep["ref_lps"][t_idx] if ep["ref_lps"] else None,
                        "old_lp": ep["old_lps"][t_idx] if ep["old_lps"] else None,
                    }
                )

    tasks.sort(key=lambda t: len(t["p_ids"]) + len(t["c_ids"]))
    total_pg = 0.0
    total_kl = 0.0
    total_toks = 0

    for start in range(0, len(tasks), max(1, backward_batch_size)):
        chunk = tasks[start : start + max(1, backward_batch_size)]
        cur_lps = _batched_turn_logprobs(
            model, [(t["p_ids"], t["c_ids"]) for t in chunk], pad_id, temperature
        )
        chunk_loss = None
        for t, cur_lp in zip(chunk, cur_lps):
            adv = t["adv"]
            ep_scale = t["ep_scale"]
            if t["kl_only"]:
                pg_loss = cur_lp.sum() * 0.0
            elif ppo_epoch_idx > 0 and t["old_lp"] is not None:
                old_lp = t["old_lp"].to(cur_lp.device)
                ratio = torch.exp(torch.clamp(cur_lp - old_lp, -20.0, 20.0))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_loss = -torch.min(surr1, surr2).sum() * ep_scale
            else:
                pg_loss = -adv * cur_lp.sum() * ep_scale

            if kl_beta > 0 and t["ref_lp"] is not None:
                ref_lp = t["ref_lp"].to(cur_lp.device)
                diff = torch.clamp(ref_lp - cur_lp, -20.0, 20.0)
                kl_tok = torch.exp(diff) - diff - 1.0
                kl_loss = kl_beta * kl_tok.sum() * ep_scale
            else:
                kl_tok = torch.zeros_like(cur_lp)
                kl_loss = cur_lp.sum() * 0.0

            item_loss = pg_loss + kl_loss
            chunk_loss = item_loss if chunk_loss is None else (chunk_loss + item_loss)
            total_pg += float(pg_loss.detach().item())
            total_kl += float(kl_tok.detach().sum().item())
            total_toks += len(t["c_ids"])

        if chunk_loss is not None:
            chunk_loss.backward()

    mean_kl = total_kl / max(1, total_toks)
    return total_pg + kl_beta * mean_kl, total_pg, mean_kl


def _build_lr_lambda(total_steps: int, warmup_ratio: float, min_lr_ratio: float):
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Production multi-turn GRPO trainer")
    p.add_argument("--model_path", required=True)
    p.add_argument("--lora_path", default="outputs/qwen3-4b-distill-v2")
    p.add_argument("--data_path", default="data/grpo_train_seeds.json")
    p.add_argument("--replay_jsonl", default="data/grpo_hard_seeds.jsonl")
    p.add_argument("--replay_ratio", type=float, default=0.0)
    p.add_argument("--easy_per_task", type=int, default=30)
    p.add_argument("--easy_start_seed", type=int, default=30000)
    p.add_argument("--fp_dir", default="data/distill")
    p.add_argument("--no_kl_on_zero_std", action="store_true")
    p.add_argument("--no_balance_tasks", action="store_true")
    p.add_argument("--min_seed", type=int, default=20000)
    p.add_argument("--num_seeds", type=int, default=0)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resume", default="none", help="none | auto | <ckpt_dir>")

    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--rollout_backend", choices=["hf", "vllm"], default="vllm")
    p.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.70)
    p.add_argument("--vllm_max_model_len", type=int, default=4096)
    p.add_argument("--vllm_sleep_level", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seeds_per_rollout", type=int, default=16)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--grad_accum_groups", type=int, default=8)
    p.add_argument("--backward_batch_size", type=int, default=4)
    p.add_argument("--ref_batch_size", type=int, default=8)
    p.add_argument("--max_kl_only_per_step", type=int, default=2)
    p.add_argument("--ppo_epochs", type=int, default=1)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_beta", type=float, default=0.02)

    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--invalid_penalty", type=float, default=0.25)
    p.add_argument("--trunc_penalty", type=float, default=0.15)
    p.add_argument("--step_penalty", type=float, default=0.03)

    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--max_train_updates", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU 不可用")
    dtype = torch.bfloat16 if (device.type == "cuda" and args.dtype == "bf16") else torch.float32

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    replay_path = Path(args.replay_jsonl) if args.replay_jsonl else None
    pool = load_training_pool(
        data_path=Path(args.data_path),
        replay_jsonl=replay_path,
        replay_ratio=args.replay_ratio,
        balance_tasks=not args.no_balance_tasks,
        min_seed=args.min_seed,
        seed=args.seed,
        num_seeds=args.num_seeds,
    )
    if not pool:
        raise ValueError("训练种子池为空")

    resume_dir: Path | None = None
    if args.resume == "auto":
        resume_dir = find_resume_checkpoint(output_dir)
    elif args.resume != "none":
        cand = Path(args.resume)
        if not _is_valid_resume_dir(cand):
            raise FileNotFoundError(f"无效的断点目录: {cand}")
        resume_dir = cand

    init_adapter = str(resume_dir) if resume_dir is not None else args.lora_path
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=dtype)
    base.generation_config.pad_token_id = tok.pad_token_id
    base.enable_input_require_grads()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model = PeftModel.from_pretrained(base, init_adapter, adapter_name="default", is_trainable=True)
    if args.kl_beta > 0:
        model.load_adapter(args.lora_path, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    _disable_all_dropout(model)
    model_on_gpu = False
    if args.rollout_backend == "hf":
        model = model.to(device)
        model_on_gpu = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )

    pool_est = len(pool) + (2 * args.easy_per_task if args.easy_per_task > 0 else 0)
    est_updates = max(
        1,
        (args.epochs * pool_est) // max(1, args.grad_accum_groups) * args.ppo_epochs,
    )
    if args.max_train_updates > 0:
        est_updates = min(est_updates, args.max_train_updates)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _build_lr_lambda(est_updates, args.warmup_ratio, args.min_lr_ratio)
    )

    start_epoch = 0
    cursor_in_epoch = 0
    global_step = 0
    if resume_dir is not None:
        state = torch.load(resume_dir / _STATE_NAME, map_location="cpu", weights_only=False)
        meta = json.loads((resume_dir / _META_NAME).read_text(encoding="utf-8"))
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        _set_rng_states(state["rng_states"])
        start_epoch = int(meta["epoch"])
        cursor_in_epoch = int(meta["cursor_in_epoch"])
        global_step = int(meta["global_step"])
        print(
            f"[resume] Loaded {resume_dir} at epoch={start_epoch}, "
            f"cursor={cursor_in_epoch}, global_step={global_step}",
            flush=True,
        )

    config = {
        **vars(args),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pool_size": len(pool),
        "est_updates": est_updates,
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
        "peft_version": version("peft"),
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    env_count = args.seeds_per_rollout * args.group_size
    env_pool = [TextWorldExpressEnv(envStepLimit=100) for _ in range(env_count)]
    vllm_engine: _VLLMRolloutEngine | None = None
    rollout_lora_dir = output_dir / ".rollout_lora"
    if args.rollout_backend == "vllm":
        _save_final_adapter(model, tok, rollout_lora_dir)
        vllm_engine = _VLLMRolloutEngine(
            model_path=args.model_path,
            tok=tok,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            max_model_len=args.vllm_max_model_len,
            sleep_level=args.vllm_sleep_level,
        )
    log_mode = "a" if resume_dir is not None and (output_dir / "train_log.jsonl").exists() else "w"
    t0 = time.time()
    stop_early = False
    next_save_step = (global_step + args.save_every) if args.save_every > 0 else 0

    try:
        if args.easy_per_task > 0:
            existing_seeds = {
                t: {int(r["seed"]) for r in pool if r["task"] == t}
                for t in ("sorting", "mapreader")
            }
            anchors = sample_easy_anchor_seeds(
                env_pool[0],
                Path(args.fp_dir),
                args.easy_per_task,
                args.easy_start_seed,
                existing_seeds,
            )
            pool.extend(anchors)
            print(
                f"[pool] Added {len(anchors)} easy/medium anchor seeds "
                f"(total pool={len(pool)})",
                flush=True,
            )
            config["pool_size"] = len(pool)
            (output_dir / "training_config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        with (output_dir / "train_log.jsonl").open(log_mode, encoding="utf-8") as log_f:
            for epoch in range(start_epoch, args.epochs):
                rng = random.Random(args.seed + epoch * 1009)
                epoch_pool = list(pool)
                rng.shuffle(epoch_pool)
                # Group consecutive batches by task while keeping task order mixed.
                task_buckets = {
                    t: [r for r in epoch_pool if r["task"] == t]
                    for t in sorted({r["task"] for r in epoch_pool})
                }
                batches: list[tuple[str, list[dict]]] = []
                for t, rows in task_buckets.items():
                    for i in range(0, len(rows), args.seeds_per_rollout):
                        batches.append((t, rows[i : i + args.seeds_per_rollout]))
                rng.shuffle(batches)

                start_b = cursor_in_epoch if epoch == start_epoch else 0
                accum_valid: list[list[dict]] = []
                accum_stats: list[dict] = []
                accum_kl_count = 0

                for b_idx in range(start_b, len(batches)):
                    task, seed_rows = batches[b_idx]
                    rb_t0 = time.time()
                    if vllm_engine is not None:
                        if model_on_gpu:
                            _save_final_adapter(model, tok, rollout_lora_dir)
                            model.to("cpu")
                            model_on_gpu = False
                            gc.collect()
                            torch.cuda.empty_cache()
                        vllm_engine.wake_with_lora(rollout_lora_dir)

                    groups = rollout_seed_batch(
                        task, seed_rows, env_pool, model, tok, args, vllm_engine=vllm_engine
                    )
                    rem_kl = (
                        -1
                        if args.max_kl_only_per_step < 0
                        else max(0, args.max_kl_only_per_step - accum_kl_count)
                    )
                    valid_groups, st = _score_groups_cpu(
                        groups,
                        args.kl_beta,
                        kl_on_zero_std=not args.no_kl_on_zero_std,
                        max_kl_only=rem_kl,
                    )
                    accum_valid.extend(valid_groups)
                    accum_stats.append(st)
                    accum_kl_count += st["kl_only_groups"]

                    pg_count = sum(d["pg_groups"] for d in accum_stats)
                    succ_b = sum(st["succ"])
                    tot_b = len(st["succ"])
                    print(
                        f"  [rollout] b={b_idx + 1}/{len(batches)} task={task} "
                        f"({time.time() - rb_t0:.1f}s) succ={int(succ_b)}/{tot_b} "
                        f"pg=+{st['pg_groups']} (accum={pg_count}/{args.grad_accum_groups}) "
                        f"kl0=+{st['kl_only_groups']}",
                        flush=True,
                    )
                    is_last_batch = b_idx + 1 == len(batches)
                    if (
                        pg_count < args.grad_accum_groups
                        and len(accum_valid) < args.grad_accum_groups * 3
                        and not (is_last_batch and accum_valid)
                    ):
                        continue
                    if not accum_valid:
                        continue

                    step_t0 = time.time()
                    if vllm_engine is not None:
                        vllm_engine.sleep()
                        gc.collect()
                        torch.cuda.empty_cache()
                    if not model_on_gpu:
                        model = model.to(device)
                        model_on_gpu = True

                    _cache_group_logprobs(
                        model,
                        accum_valid,
                        tok.pad_token_id,
                        args.temperature,
                        args.kl_beta,
                        args.ppo_epochs,
                        ref_batch_size=args.ref_batch_size,
                    )

                    for ppo_ep in range(args.ppo_epochs):
                        optimizer.zero_grad(set_to_none=True)
                        loss_v, pg_v, kl_v = _backward_valid_groups(
                            model,
                            accum_valid,
                            tok.pad_token_id,
                            args.temperature,
                            args.kl_beta,
                            args.clip_eps,
                            ppo_ep,
                            backward_batch_size=args.backward_batch_size,
                        )
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, args.max_grad_norm
                            ).item()
                        )
                        optimizer.step()
                        scheduler.step()
                        global_step += 1

                        all_r = [x for d in accum_stats for x in d["rewards"]]
                        all_s = [x for d in accum_stats for x in d["succ"]]
                        all_o = [x for d in accum_stats for x in d["opt"]]
                        all_inv = [x for d in accum_stats for x in d["inv"]]
                        all_tr = [x for d in accum_stats for x in d["trunc"]]
                        tot_g = sum(d["total_groups"] for d in accum_stats)
                        pg_g = sum(d["pg_groups"] for d in accum_stats)
                        kl_g = sum(d["kl_only_groups"] for d in accum_stats)
                        skip_g = sum(d["skipped_zero_std"] for d in accum_stats)
                        rec = {
                            "epoch": epoch + 1,
                            "batch_idx": b_idx + 1,
                            "total_batches": len(batches),
                            "global_step": global_step,
                            "loss": round(loss_v, 5),
                            "pg_loss": round(pg_v, 5),
                            "kl": round(kl_v, 6),
                            "grad_norm": round(grad_norm, 4),
                            "lr": scheduler.get_last_lr()[0],
                            "reward_mean": round(sum(all_r) / max(1, len(all_r)), 4),
                            "rollout_succ": round(sum(all_s) / max(1, len(all_s)), 4),
                            "rollout_opt": round(sum(all_o) / max(1, len(all_o)), 4),
                            "invalid_eps": sum(all_inv),
                            "trunc_turns": sum(all_tr),
                            "pg_groups": pg_g,
                            "kl_only_groups": kl_g,
                            "skip_zero_std_rate": round(skip_g / max(1, tot_g), 4),
                            "step_s": round(time.time() - step_t0, 1),
                            "elapsed_m": round((time.time() - t0) / 60.0, 2),
                        }
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                        print(
                            f"ep={rec['epoch']} step={global_step}/{est_updates} "
                            f"b={b_idx + 1}/{len(batches)} loss={rec['loss']:.4f} "
                            f"kl={rec['kl']:.4f} r={rec['reward_mean']:.3f} "
                            f"succ={rec['rollout_succ']*100:.1f}% pg={pg_g} kl0={kl_g} "
                            f"lr={rec['lr']:.2e}",
                            flush=True,
                        )

                        if args.max_train_updates > 0 and global_step >= args.max_train_updates:
                            stop_early = True
                            break

                    accum_valid = []
                    accum_stats = []
                    accum_kl_count = 0

                    if args.save_every > 0 and global_step >= next_save_step:
                        while next_save_step <= global_step:
                            next_save_step += args.save_every
                        meta = {
                            "epoch": epoch,
                            "cursor_in_epoch": b_idx + 1,
                            "global_step": global_step,
                        }
                        st_obj = {
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "rng_states": _get_rng_states(),
                        }
                        _save_policy_checkpoint(
                            model, tok, output_dir / f"checkpoint-{global_step}", meta, st_obj
                        )
                        _save_policy_checkpoint(
                            model, tok, output_dir / "checkpoint-latest", meta, st_obj
                        )
                        print(f"[ckpt] Saved checkpoint-{global_step}", flush=True)

                    if stop_early:
                        break
                if stop_early:
                    break
    finally:
        if vllm_engine is not None:
            del vllm_engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        shutil.rmtree(rollout_lora_dir, ignore_errors=True)
        for env in env_pool:
            try:
                env.close()
            except Exception:
                pass

    _save_final_adapter(model, tok, output_dir)
    print(f"Saved final GRPO LoRA adapter -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
