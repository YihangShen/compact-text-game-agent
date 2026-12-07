"""Batched evaluation harness for TextWorldExpress (Sorting & MapReader)."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

import argparse
from collections import Counter
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from textworld_express import TextWorldExpressEnv
from transformers import AutoModelForCausalLM, AutoTokenizer

from harness.prompts import build_messages

DEFAULT_GAME_PARAMS = {
    "sorting": "",
    "mapreader": "maxDistanceApart=3",
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def parse_action(raw_text: str, valid_actions: list[str]) -> tuple[str, bool, str]:
    """Extract optional <think>...</think> and match an action against valid_actions."""
    thought = ""
    rest = raw_text
    m = _THINK_RE.search(raw_text)
    if m:
        thought = m.group(1).strip()
        rest = raw_text[m.end() :]
    elif "<think>" in raw_text:
        # Truncated before </think>
        return raw_text.strip(), False, raw_text.split("<think>", 1)[1].strip()

    lines = [ln.strip() for ln in rest.splitlines() if ln.strip()]
    candidate = lines[0] if lines else ""
    if candidate.lower().startswith("action:"):
        candidate = candidate.split(":", 1)[1].strip()
    candidate = candidate.strip("`\"'")

    if candidate in valid_actions:
        return candidate, True, thought

    lower_map = {a.lower(): a for a in valid_actions}
    if candidate.lower() in lower_map:
        return lower_map[candidate.lower()], True, thought

    return candidate, False, thought


class _VLLMRunner:
    """Thin wrapper pairing a vLLM LLM instance with an optional LoRARequest."""

    def __init__(self, llm, lora_request=None):
        self.llm = llm
        self.lora_request = lora_request


def load_model_and_tokenizer(
    model_dir: str,
    lora_path: str | None = None,
    dtype_str: str = "bf16",
    backend: str = "hf",
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 4096,
    max_lora_rank: int = 16,
):
    model_path = Path(model_dir)
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {model_dir}")
    if lora_path is not None and not Path(lora_path).is_dir():
        raise FileNotFoundError(f"Local LoRA adapter directory not found: {lora_path}")

    tok_dir = lora_path if lora_path and (Path(lora_path) / "tokenizer_config.json").exists() else model_dir
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if backend == "vllm":
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        vllm_dtype = "bfloat16" if dtype_str == "bf16" else "float32"
        llm_kwargs = {
            "model": str(model_path.resolve()),
            "tokenizer": str(Path(tok_dir).resolve()),
            "dtype": vllm_dtype,
            "max_model_len": max_model_len,
            "enable_prefix_caching": True,
            "gpu_memory_utilization": gpu_memory_utilization,
        }
        lora_req = None
        if lora_path:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = max_lora_rank
            lora_req = LoRARequest("adapter", 1, str(Path(lora_path).resolve()))
        return _VLLMRunner(LLM(**llm_kwargs), lora_req), tok

    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            device_map="auto",
            local_files_only=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map="auto",
            local_files_only=True,
        )
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path, local_files_only=True)
    model.eval()
    return model, tok


@torch.inference_mode()
def generate_candidates_batch(
    model,
    tok,
    messages_list: list[list[dict[str, str]]],
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    num_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]:
    prompts = [
        tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for msgs in messages_list
    ]
    if isinstance(model, _VLLMRunner):
        from vllm import SamplingParams

        prompt_inputs = [
            {"prompt_token_ids": tok(p, add_special_tokens=False)["input_ids"]}
            for p in prompts
        ]
        sp_kwargs = {
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "skip_special_tokens": True,
        }
        if num_samples > 1:
            sp_kwargs["n"] = num_samples
            sp_kwargs["seed"] = seed
        if tok.eos_token_id is not None:
            sp_kwargs["stop_token_ids"] = [tok.eos_token_id]
        outputs = model.llm.generate(
            prompt_inputs,
            SamplingParams(**sp_kwargs),
            lora_request=model.lora_request,
            use_tqdm=False,
        )
        return [[cand.text for cand in out.outputs] for out in outputs]

    inputs = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
        "use_cache": True,
    }
    if temperature > 0 or num_samples > 1:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature if temperature > 0 else 0.6
    else:
        gen_kwargs["do_sample"] = False
    if num_samples > 1:
        gen_kwargs["num_return_sequences"] = num_samples

    outputs = model.generate(**inputs, **gen_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    texts = [tok.decode(row[prompt_len:], skip_special_tokens=True) for row in outputs]
    return [texts[i * num_samples : (i + 1) * num_samples] for i in range(len(prompts))]


@torch.inference_mode()
def generate_batch(
    model,
    tok,
    messages_list: list[list[dict[str, str]]],
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    cands = generate_candidates_batch(
        model, tok, messages_list, enable_thinking, max_new_tokens, temperature, num_samples=1
    )
    return [c[0] for c in cands]


def select_voted_action(
    candidates: list[str],
    valid_actions: list[str],
) -> tuple[str, bool, str, str, dict, list[str]]:
    """Majority-vote over valid parsed actions; return (action, is_valid, thought, raw, meta, tied_actions)."""
    parsed_all = [parse_action(raw, valid_actions) + (raw,) for raw in candidates]
    valid_cands = [(act, th, raw) for act, ok, th, raw in parsed_all if ok]
    if not valid_cands:
        act0, ok0, th0, raw0 = parsed_all[0]
        return act0, ok0, th0, raw0, {"votes": {}, "valid_votes": 0}, []

    counts = Counter(act for act, _, _ in valid_cands)
    max_votes = max(counts.values())
    top_actions = [act for act, cnt in counts.items() if cnt == max_votes]
    chosen_act = top_actions[0]
    chosen_th, chosen_raw = next((th, raw) for act, th, raw in valid_cands if act == chosen_act)
    tied = top_actions if len(top_actions) > 1 else []
    meta = {"votes": dict(counts), "valid_votes": len(valid_cands)}
    return chosen_act, True, chosen_th, chosen_raw, meta, tied


def load_eval_seeds(seeds_file: str | None, task: str, start_seed: int, num_games: int) -> list[int]:
    """Resolve evaluation seeds either from a candidate/seed JSON file or a contiguous range."""
    if not seeds_file:
        return list(range(start_seed, start_seed + num_games))
    payload = json.loads(Path(seeds_file).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        seeds = [int(x["seed"] if isinstance(x, dict) else x) for x in payload]
    elif isinstance(payload, dict) and "candidates" in payload and task in payload["candidates"]:
        seeds = [int(r["seed"] if isinstance(r, dict) else r) for r in payload["candidates"][task]]
    elif isinstance(payload, dict) and "seeds" in payload:
        seeds = [int(r["seed"]) for r in payload["seeds"] if r.get("task") == task]
    elif isinstance(payload, dict) and task in payload:
        seeds = [int(x["seed"] if isinstance(x, dict) else x) for x in payload[task]]
    else:
        raise ValueError(f"Could not find task '{task}' seeds in {seeds_file}")
    if num_games > 0 and num_games < len(seeds):
        seeds = seeds[:num_games]
    return seeds


def evaluate_task(
    task: str,
    model,
    tok,
    fold: str,
    start_seed: int,
    num_games: int,
    batch_size: int,
    max_steps: int,
    max_retries: int,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    output_dir: Path,
    vote_n: int = 1,
    vote_temperature: float = 0.6,
    rng_seed: int = 42,
    seeds_file: str | None = None,
) -> dict:
    game_params = DEFAULT_GAME_PARAMS[task]
    seeds = load_eval_seeds(seeds_file, task, start_seed, num_games)
    traj_path = output_dir / f"{task}_trajectories.jsonl"

    total_env_steps = 0
    total_invalid_actions = 0
    num_success = 0
    success_steps: list[int] = []
    scores: list[float] = []

    env_pool = [TextWorldExpressEnv(envStepLimit=max_steps) for _ in range(min(batch_size, len(seeds)))]
    for env in env_pool:
        env.load(gameName=task, gameParams=game_params)

    try:
        with traj_path.open("w", encoding="utf-8") as traj_f:
            for offset in range(0, len(seeds), batch_size):
                batch_seeds = seeds[offset : offset + batch_size]
                states = []
                for idx, seed in enumerate(batch_seeds):
                    env = env_pool[idx]
                    obs, infos = env.reset(seed=seed, gameFold=fold, generateGoldPath=False)
                    states.append(
                        {
                            "env": env,
                            "seed": seed,
                            "task_desc": infos["taskDescription"],
                            "init_obs": obs,
                            "obs": obs,
                            "valid_actions": infos["validActions"],
                            "history": [],
                            "trajectory": [],
                            "done": bool(infos.get("done", False)),
                            "score": float(infos.get("score", 0.0)),
                            "success": bool(infos.get("tasksuccess", False)),
                        }
                    )

                for step_idx in range(1, max_steps + 1):
                    active = [st for st in states if not st["done"]]
                    if not active:
                        break

                    base_msgs = [
                        build_messages(
                            task=task,
                            task_description=st["task_desc"],
                            init_obs=st["init_obs"],
                            history=st["history"],
                            valid_actions=st["valid_actions"],
                        )
                        for st in active
                    ]
                    vote_metas: list[dict | None] = [None] * len(active)
                    if vote_n > 1:
                        eff_temp = temperature if temperature > 0 else vote_temperature
                        cand_groups = generate_candidates_batch(
                            model,
                            tok,
                            base_msgs,
                            enable_thinking,
                            max_new_tokens,
                            eff_temp,
                            num_samples=vote_n,
                            seed=rng_seed + offset + step_idx,
                        )
                        raw_outputs = []
                        parsed = []
                        tied_indices = []
                        tied_choices = []
                        for i, (cands, st) in enumerate(zip(cand_groups, active)):
                            act, ok, th, raw, meta, tied = select_voted_action(cands, st["valid_actions"])
                            raw_outputs.append(raw)
                            parsed.append((act, ok, th))
                            vote_metas[i] = meta
                            if tied:
                                tied_indices.append(i)
                                tied_choices.append(tied)

                        if tied_indices:
                            greedy_raws = generate_batch(
                                model,
                                tok,
                                [base_msgs[i] for i in tied_indices],
                                enable_thinking,
                                max_new_tokens,
                                0.0,
                            )
                            for i, g_raw, top_acts in zip(tied_indices, greedy_raws, tied_choices):
                                g_act, g_ok, g_th = parse_action(g_raw, active[i]["valid_actions"])
                                if g_ok and g_act in top_acts:
                                    parsed[i] = (g_act, True, g_th)
                                    raw_outputs[i] = g_raw
                                    vote_metas[i]["tie_broken"] = "greedy"
                                else:
                                    vote_metas[i]["tie_broken"] = "first_valid"
                    else:
                        raw_outputs = generate_batch(
                            model, tok, base_msgs, enable_thinking, max_new_tokens, temperature
                        )
                        parsed = [
                            parse_action(raw, st["valid_actions"])
                            for raw, st in zip(raw_outputs, active)
                        ]
                    retries_used = [0] * len(active)

                    # Retry only invalid/unparseable outputs without stepping the env.
                    for retry_round in range(1, max_retries + 1):
                        need_retry = [i for i, (_, is_valid, _) in enumerate(parsed) if not is_valid]
                        if not need_retry:
                            break
                        retry_msgs = []
                        for i in need_retry:
                            msgs = [dict(m) for m in base_msgs[i]]
                            msgs[-1] = {
                                "role": "user",
                                "content": msgs[-1]["content"]
                                + "\n\n[Format reminder: your previous output was not in Valid actions. "
                                + "Output ONLY one exact action from Valid actions.]",
                            }
                            retry_msgs.append(msgs)
                        retry_raws = generate_batch(
                            model, tok, retry_msgs, enable_thinking, max_new_tokens, temperature
                        )
                        for i, raw in zip(need_retry, retry_raws):
                            raw_outputs[i] = raw
                            parsed[i] = parse_action(raw, active[i]["valid_actions"])
                            retries_used[i] = retry_round

                    for i, st in enumerate(active):
                        action, is_valid, thought = parsed[i]
                        total_env_steps += 1
                        if not is_valid:
                            total_invalid_actions += 1

                        next_obs, _reward, done, infos = st["env"].step(action)
                        score = float(infos.get("score", 0.0))
                        success = bool(infos.get("tasksuccess", False)) or score >= 1.0

                        step_rec = {
                            "step": step_idx,
                            "obs": st["obs"],
                            "valid_actions": st["valid_actions"],
                            "thought": thought,
                            "raw_output": raw_outputs[i],
                            "action": action,
                            "is_valid": is_valid,
                            "retries_used": retries_used[i],
                            "next_obs": next_obs,
                            "score": score,
                            "done": bool(done),
                        }
                        if vote_metas[i] is not None:
                            step_rec["vote_meta"] = vote_metas[i]
                        st["trajectory"].append(step_rec)
                        if not is_valid and ("<think>" in action or "\n" in action or len(action) > 80):
                            hist_action = "[invalid: truncated or malformed output]"
                        else:
                            hist_action = action
                        st["history"].append((hist_action, next_obs))
                        st["obs"] = next_obs
                        st["valid_actions"] = infos["validActions"]
                        st["done"] = bool(done) or success
                        st["score"] = score
                        st["success"] = success

                for st in states:
                    scores.append(st["score"])
                    if st["success"]:
                        num_success += 1
                        success_steps.append(len(st["trajectory"]))
                    record = {
                        "task": task,
                        "fold": fold,
                        "seed": st["seed"],
                        "success": st["success"],
                        "score": st["score"],
                        "num_steps": len(st["trajectory"]),
                        "steps": st["trajectory"],
                    }
                    traj_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                done_games = min(offset + len(batch_seeds), len(seeds))
                print(
                    f"[{task}] {done_games}/{len(seeds)} "
                    f"success={num_success}/{done_games} ({num_success / done_games:.1%})",
                    flush=True,
                )
    finally:
        for env in env_pool:
            env.close()

    return {
        "task": task,
        "fold": fold,
        "game_params": game_params,
        "total_games": len(seeds),
        "num_success": num_success,
        "success_rate": num_success / len(seeds) if seeds else 0.0,
        "avg_steps_on_success": (sum(success_steps) / len(success_steps)) if success_steps else None,
        "total_env_steps": total_env_steps,
        "invalid_actions": total_invalid_actions,
        "invalid_action_rate": (total_invalid_actions / total_env_steps) if total_env_steps else 0.0,
        "avg_score": (sum(scores) / len(scores)) if scores else 0.0,
        "trajectories_path": str(traj_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TextWorldExpress agent harness.")
    parser.add_argument("--model_dir", type=str, required=True, help="Base or merged HF model directory")
    parser.add_argument("--lora_path", type=str, default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--tasks", nargs="+", default=["sorting", "mapreader"], choices=["sorting", "mapreader"])
    parser.add_argument("--fold", type=str, default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--num_games", type=int, default=1000)
    parser.add_argument("--seeds_file", type=str, default=None, help="Optional JSON file specifying explicit seeds per task")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=10)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--vote_n", type=int, default=1, help="Number of samples per step for majority voting (1 = off)")
    parser.add_argument("--vote_temperature", type=float, default=0.6, help="Sampling temperature when --vote_n > 1 and --temperature == 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--max_lora_rank", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="logs/eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (1 <= args.max_steps <= 10):
        raise ValueError("--max_steps 必须在 1 到 10 之间（课程评测上限为 10 步）")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.num_games < 1:
        raise ValueError("--num_games must be >= 1")
    if args.vote_n < 1:
        raise ValueError("--vote_n must be >= 1")
    max_new_tokens = args.max_new_tokens or (512 if args.enable_thinking else 64)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_model_and_tokenizer(
        args.model_dir,
        args.lora_path,
        args.dtype,
        backend=args.backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_lora_rank=args.max_lora_rank,
    )
    results = {}
    for task in args.tasks:
        res = evaluate_task(
            task=task,
            model=model,
            tok=tok,
            fold=args.fold,
            start_seed=args.start_seed,
            num_games=args.num_games,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            max_retries=args.max_retries,
            enable_thinking=args.enable_thinking,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            output_dir=output_dir,
            vote_n=args.vote_n,
            vote_temperature=args.vote_temperature,
            rng_seed=args.seed,
            seeds_file=args.seeds_file,
        )
        results[task] = res

    overall = {}
    if results:
        sr_list = [r["success_rate"] for r in results.values()]
        step_list = [r["avg_steps_on_success"] for r in results.values() if r["avg_steps_on_success"] is not None]
        iar_list = [r["invalid_action_rate"] for r in results.values()]
        overall = {
            "equal_weight_success_rate": sum(sr_list) / len(sr_list),
            "mean_avg_steps_on_success": (sum(step_list) / len(step_list)) if step_list else None,
            "mean_invalid_action_rate": sum(iar_list) / len(iar_list),
            "total_games": sum(r["total_games"] for r in results.values()),
            "total_success": sum(r["num_success"] for r in results.values()),
            "total_env_steps": sum(r["total_env_steps"] for r in results.values()),
            "total_invalid_actions": sum(r["invalid_actions"] for r in results.values()),
        }

    summary = {
        "config": vars(args) | {"max_new_tokens": max_new_tokens},
        "overall": overall,
        "results": results,
    }
    summary_path = output_dir / "metrics.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved metrics to {summary_path}")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
