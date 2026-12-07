"""Convert per-game distill trajectories into per-step SFT jsonl for train/sft.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.prompts import build_messages


def build_samples_from_file(path: Path, max_games: int | None = None) -> tuple[list[dict], int]:
    samples: list[dict] = []
    num_games = 0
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
            if max_games is not None and num_games >= max_games:
                break

            num_games += 1
            task = game["task"]
            task_desc = game["taskDescription"]
            init_obs = game["init_obs"]
            steps = game["steps"]

            history: list[tuple[str, str]] = []
            for idx, step in enumerate(steps):
                if idx > 0:
                    history.append((steps[idx - 1]["action"], step["obs"]))
                messages = build_messages(
                    task=task,
                    task_description=task_desc,
                    init_obs=init_obs,
                    history=history,
                    valid_actions=step["validActions"],
                )
                thought = step["thought"].strip()
                action = step["action"].strip()
                completion = f"<think>\n{thought}\n</think>\n\n{action}"
                samples.append(
                    {
                        "messages": messages,
                        "completion": completion,
                        "enable_thinking": True,
                    }
                )
    return samples, num_games


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "data/distill/sorting_ds.jsonl",
            "data/distill/mapreader_ds.jsonl",
        ],
    )
    parser.add_argument("--output", default="data/sft_distill_train.jsonl")
    parser.add_argument("--max_games_per_file", type=int, default=None)
    args = parser.parse_args()

    all_samples: list[dict] = []
    for raw_path in args.inputs:
        p = Path(raw_path)
        samples, n_games = build_samples_from_file(p, max_games=args.max_games_per_file)
        print(f"{p}: {n_games} games -> {len(samples)} step samples")
        all_samples.extend(samples)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_samples)} total samples to {out_path}")


if __name__ == "__main__":
    main()
