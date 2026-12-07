"""Temporary standalone OOD evaluation runner for MapReader (maxDistanceApart=4, max_steps > 10).

Keeps the submission harness/eval.py untouched with strict <= 10 step enforcement.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import argparse  # noqa: E402
import json  # noqa: E402

from textworld_express import TextWorldExpressEnv  # noqa: E402

from harness.eval import generate_batch, load_eval_seeds, load_model_and_tokenizer, parse_action  # noqa: E402
from harness.prompts import build_messages  # noqa: E402


def eval_mapreader_ood(
    model,
    tok,
    fold: str,
    start_seed: int,
    num_games: int,
    seeds_file: str | None,
    game_params: str,
    batch_size: int,
    max_steps: int,
    max_retries: int,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    output_dir: Path,
) -> dict:
    seeds = load_eval_seeds(seeds_file, "mapreader", start_seed, num_games)
    traj_path = output_dir / "mapreader_trajectories.jsonl"

    total_env_steps = 0
    total_invalid = 0
    num_success = 0
    success_steps: list[int] = []
    scores: list[float] = []

    env_pool = [TextWorldExpressEnv(envStepLimit=max_steps) for _ in range(min(batch_size, len(seeds)))]
    for env in env_pool:
        env.load(gameName="mapreader", gameParams=game_params)

    try:
        with traj_path.open("w", encoding="utf-8") as traj_f:
            for offset in range(0, len(seeds), batch_size):
                batch_seeds = seeds[offset : offset + batch_size]
                states = []
                for idx, seed in enumerate(batch_seeds):
                    obs, infos = env_pool[idx].reset(seed=seed, gameFold=fold, generateGoldPath=False)
                    states.append({
                        "env": env_pool[idx],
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
                    })

                for step_idx in range(1, max_steps + 1):
                    active = [st for st in states if not st["done"]]
                    if not active:
                        break
                    base_msgs = [
                        build_messages("mapreader", st["task_desc"], st["init_obs"], st["history"], st["valid_actions"])
                        for st in active
                    ]
                    raws = generate_batch(model, tok, base_msgs, enable_thinking, max_new_tokens, temperature)
                    parsed = [parse_action(r, st["valid_actions"]) for r, st in zip(raws, active)]
                    retries_used = [0] * len(active)

                    for retry_round in range(1, max_retries + 1):
                        need = [i for i, (_, ok, _) in enumerate(parsed) if not ok]
                        if not need:
                            break
                        retry_msgs = []
                        for i in need:
                            m = [dict(x) for x in base_msgs[i]]
                            m[-1] = {
                                "role": "user",
                                "content": m[-1]["content"] + "\n\n[Format reminder: your previous output was not in Valid actions. Output ONLY one exact action from Valid actions.]",
                            }
                            retry_msgs.append(m)
                        r_raws = generate_batch(model, tok, retry_msgs, enable_thinking, max_new_tokens, temperature)
                        for i, r in zip(need, r_raws):
                            raws[i] = r
                            parsed[i] = parse_action(r, active[i]["valid_actions"])
                            retries_used[i] = retry_round

                    for i, st in enumerate(active):
                        action, ok, thought = parsed[i]
                        total_env_steps += 1
                        if not ok:
                            total_invalid += 1
                        next_obs, _rew, done, infos = st["env"].step(action)
                        score = float(infos.get("score", 0.0))
                        success = bool(infos.get("tasksuccess", False)) or score >= 1.0
                        st["trajectory"].append({
                            "step": step_idx,
                            "obs": st["obs"],
                            "valid_actions": st["valid_actions"],
                            "thought": thought,
                            "raw_output": raws[i],
                            "action": action,
                            "is_valid": ok,
                            "retries_used": retries_used[i],
                            "next_obs": next_obs,
                            "score": score,
                            "done": bool(done),
                        })
                        hist_action = "[invalid: truncated or malformed output]" if (not ok and ("<think>" in action or "\n" in action or len(action) > 80)) else action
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
                    traj_f.write(json.dumps({
                        "task": "mapreader",
                        "fold": fold,
                        "seed": st["seed"],
                        "success": st["success"],
                        "score": st["score"],
                        "num_steps": len(st["trajectory"]),
                        "steps": st["trajectory"],
                    }, ensure_ascii=False) + "\n")

                done_n = min(offset + len(batch_seeds), len(seeds))
                print(f"[mapreader ({game_params}, max_steps={max_steps})] {done_n}/{len(seeds)} success={num_success}/{done_n} ({num_success/done_n:.1%})", flush=True)
    finally:
        for env in env_pool:
            env.close()

    return {
        "task": "mapreader",
        "fold": fold,
        "game_params": game_params,
        "max_steps": max_steps,
        "total_games": len(seeds),
        "num_success": num_success,
        "success_rate": num_success / len(seeds) if seeds else 0.0,
        "avg_steps_on_success": (sum(success_steps) / len(success_steps)) if success_steps else None,
        "total_env_steps": total_env_steps,
        "invalid_actions": total_invalid,
        "invalid_action_rate": (total_invalid / total_env_steps) if total_env_steps else 0.0,
        "avg_score": (sum(scores) / len(scores)) if scores else 0.0,
        "trajectories_path": str(traj_path),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--lora_path", default=None)
    p.add_argument("--fold", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--start_seed", type=int, default=0)
    p.add_argument("--num_games", type=int, default=1000)
    p.add_argument("--seeds_file", default=None)
    p.add_argument("--game_params", default="maxDistanceApart=4")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=11)
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.num_games < 1:
        raise ValueError("--num_games must be >= 1")
    if args.max_steps < 1:
        raise ValueError("--max_steps must be >= 1")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_model_and_tokenizer(
        args.model_dir,
        args.lora_path,
        "bf16",
        backend=args.backend,
        max_model_len=args.max_model_len,
    )
    res = eval_mapreader_ood(
        model, tok, args.fold, args.start_seed, args.num_games, args.seeds_file,
        args.game_params, args.batch_size, args.max_steps, args.max_retries,
        args.enable_thinking, args.max_new_tokens, args.temperature, out,
    )
    summary = {"config": vars(args), "results": {"mapreader": res}}
    (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
