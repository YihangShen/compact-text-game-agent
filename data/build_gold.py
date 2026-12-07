"""Generate per-step gold SFT jsonl for train/sft.py using TextWorldExpress gold paths."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from textworld_express import TextWorldExpressEnv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.prompts import build_messages

GAME_PARAMS = {
    "sorting": "",
    "mapreader": "maxDistanceApart=3",
}


def load_distill_seeds(path: Path, max_games: int | None = None) -> list[tuple[str, int]]:
    seeds: list[tuple[str, int]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            game = json.loads(line)
            if game.get("fold") != "train":
                continue
            seed = game.get("seed")
            if seed is None or not (0 <= seed < 10000):
                continue
            seeds.append((game["task"], int(seed)))
            if max_games is not None and len(seeds) >= max_games:
                break
    return seeds


def replay_gold_samples(
    env: TextWorldExpressEnv,
    task: str,
    seed: int,
    max_steps: int | None = 10,
) -> list[dict] | None:
    init_obs, infos = env.reset(seed=seed, gameFold="train", generateGoldPath=True)
    gold = list(env.getGoldActionSequence())
    if task == "mapreader":
        while gold and gold[0] in ("look around", "task"):
            gold.pop(0)
    task_desc = infos["taskDescription"]

    obs = init_obs
    history: list[tuple[str, str]] = []
    samples: list[dict] = []

    for step_idx, act in enumerate(gold):
        if max_steps is not None and step_idx >= max_steps:
            return None
        valid_actions = list(infos["validActions"])
        messages = build_messages(
            task=task,
            task_description=task_desc,
            init_obs=init_obs,
            history=history,
            valid_actions=valid_actions,
        )
        samples.append(
            {
                "messages": messages,
                "completion": act.strip(),
                "enable_thinking": False,
            }
        )
        obs, _, done, infos = env.step(act)
        history.append((act.strip(), obs))
        if done:
            break

    if infos.get("score") != 1:
        return None
    return samples


def generate_for_task(
    task: str,
    seeds: list[int],
    max_steps: int | None = 10,
) -> tuple[list[dict], int, int]:
    env = TextWorldExpressEnv(envStepLimit=100)
    env.load(task, GAME_PARAMS[task])
    all_samples: list[dict] = []
    ok_games = 0
    skipped = 0
    try:
        for seed in seeds:
            samples = replay_gold_samples(env, task=task, seed=seed, max_steps=max_steps)
            if samples is None:
                skipped += 1
                continue
            ok_games += 1
            all_samples.extend(samples)
    finally:
        env.close()
    return all_samples, ok_games, skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--distill_inputs",
        nargs="+",
        default=[
            "data/distill/sorting_ds.jsonl",
            "data/distill/mapreader_ds.jsonl",
        ],
        help="Match the exact (task, seed) pairs from these distill jsonl files.",
    )
    parser.add_argument("--output", default="data/sft_gold_train.jsonl")
    parser.add_argument("--max_games_per_task", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=10)
    args = parser.parse_args()

    by_task: dict[str, list[int]] = {}
    for raw_path in args.distill_inputs:
        for task, seed in load_distill_seeds(Path(raw_path), max_games=args.max_games_per_task):
            by_task.setdefault(task, []).append(seed)

    all_samples: list[dict] = []
    for task, seeds in by_task.items():
        samples, ok_games, skipped = generate_for_task(
            task=task,
            seeds=seeds,
            max_steps=args.max_steps,
        )
        print(f"{task}: {ok_games} games (skipped={skipped}) -> {len(samples)} step samples")
        all_samples.extend(samples)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_samples)} total samples to {out_path}")


if __name__ == "__main__":
    main()
