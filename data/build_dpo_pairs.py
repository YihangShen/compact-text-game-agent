"""Build step-level verified DPO preference pairs from mined rollout traces.

Extracts clean (prompt_messages, chosen, rejected) pairs at the exact first
divergence step between successful/optimal and failed rollouts, with objective
step-level optimality checks (canonical value order for Sorting, graph BFS
shortest-path distance for MapReader). Optionally constructs deterministic
v2-style Chosen completions for 0/k all-fail Sorting episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, deque
from pathlib import Path

from harness.prompts import build_messages

_UNIT_SCALE = {
    "": 1.0,
    "count": 1.0,
    "mg": 1.0,
    "g": 1e3,
    "kg": 1e6,
    "ml": 1.0,
    "l": 1e3,
    "mm": 1.0,
    "cm": 10.0,
    "m": 1e3,
}
_BASE_UNIT = {
    "mg": "mg",
    "g": "mg",
    "kg": "mg",
    "ml": "ml",
    "l": "ml",
    "mm": "mm",
    "cm": "mm",
    "m": "mm",
    "count": "",
    "": "",
}
_OPPOSITE_MOVE = {
    "move north": "move south",
    "move south": "move north",
    "move east": "move west",
    "move west": "move east",
}
_ROOM_RE = re.compile(r"You are in the ([a-z ]+?)\.")
_EXIT_RE = re.compile(r"To the (North|South|East|West) you see the ([a-z ]+?)\.")
_MAP_LINE_RE = re.compile(r"The ([a-z ]+?) connects to (.+?)\.")
_DEST_COIN_RE = re.compile(r"coin (?:that is located )?in the ([a-z ]+?)(?:\.|,| and )")


def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-6:
        return str(int(round(x)))
    return f"{x:g}"


def _build_sorting_chosen_raw(remaining: list[dict], holding: str | None) -> str:
    """Build a deterministic v2-style <think>+action completion for Sorting."""
    if holding is not None:
        thought = f"Holding {holding}, the smallest remaining item; put it in the box now."
        return f"<think>\n{thought}\n</think>\n\nput {holding} in box"

    target = remaining[0]
    unit0 = target.get("unit", "count")
    if unit0 in ("", "count"):
        listed = ", ".join(x["item"] for x in remaining)
        order = " < ".join(_fmt_num(float(x["value"])) for x in remaining)
    else:
        base_u = _BASE_UNIT.get(unit0, unit0)
        parts = []
        order_parts = []
        for x in remaining:
            item_str = x["item"]
            qty_token = item_str.split(" of ", 1)[0]
            noun = item_str.split(" of ", 1)[1] if " of " in item_str else item_str
            v_str = _fmt_num(float(x["value"])) + base_u
            parts.append(f"{qty_token}={v_str} ({noun})")
            order_parts.append(v_str)
        listed = ", ".join(parts)
        order = " < ".join(order_parts)

    thought = (
        f"Not in box: {listed}. Order: {order}. "
        f"Smallest is {target['item']}, so take {target['item']}."
    )
    return f"<think>\n{thought}\n</think>\n\ntake {target['item']}"


def _sorting_state_before(ordered_items: list[dict], prefix_attempts: list[dict]) -> tuple[list[tuple[str, str]], list[dict], str | None]:
    """Replay executed prefix attempts to get (history, remaining_sorted_items, holding)."""
    history: list[tuple[str, str]] = []
    placed_counts: Counter[str] = Counter()
    holding: str | None = None

    for att in prefix_attempts:
        act = att["action"]
        if att.get("executed"):
            obs_after = att.get("next_obs") or ""
            history.append((act, obs_after))
            if act.startswith("take "):
                holding = act[len("take ") :]
            elif act.startswith("put ") and act.endswith(" in box") and "You put " in obs_after:
                item = act[len("put ") : -len(" in box")]
                placed_counts[item] += 1
                holding = None
        else:
            history.append(
                (act or (att.get("raw_output") or "").strip()[:80],
                 "Invalid action. Choose one exact string from valid actions.")
            )

    rem_counts = Counter(placed_counts)
    remaining: list[dict] = []
    for entry in ordered_items:
        name = entry["item"]
        if rem_counts[name] > 0:
            rem_counts[name] -= 1
            continue
        remaining.append(entry)
    return history, remaining, holding


def _expected_sorting_action(remaining: list[dict], holding: str | None) -> str | None:
    if holding is not None:
        return f"put {holding} in box"
    if remaining:
        return f"take {remaining[0]['item']}"
    return None


def _is_clean_sorting_thought(thought: str) -> bool:
    if not thought or len(thought.split()) > 120:
        return False
    if re.search(r"\?|\bNo:|\bwait\b|\bactually\b", thought, re.I):
        return False
    return True


def _parse_map_graph(map_text: str) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for src, dsts_raw in _MAP_LINE_RE.findall(map_text):
        src = src.strip()
        cleaned = re.sub(r"\s+and\s+(?:the\s+)?", ",", dsts_raw)
        for d in cleaned.split(","):
            dst = re.sub(r"^\s*the\s+", "", d.strip())
            if dst:
                graph.setdefault(src, set()).add(dst)
                graph.setdefault(dst, set()).add(src)
    return graph


def _bfs_dists(graph: dict[str, set[str]], target: str) -> dict[str, int]:
    if target not in graph:
        return {}
    dist = {target: 0}
    q = deque([target])
    while q:
        u = q.popleft()
        for v in graph.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _init_obs(row: dict) -> str:
    q = row["question"]
    return q.get("initial_observation") or q["initial_obs"]


def _find_map_graph_and_rooms(row: dict) -> tuple[dict[str, set[str]], str | None, str | None]:
    init_obs = _init_obs(row)
    td = row["question"]["task_description"]
    m_box = _ROOM_RE.search(init_obs)
    box_room = m_box.group(1).strip() if m_box else None
    m_coin = _DEST_COIN_RE.search(td)
    coin_room = m_coin.group(1).strip() if m_coin else None

    map_text = ""
    for ro in row.get("rollouts", []):
        for att in ro.get("attempts", []):
            nxt = att.get("next_obs") or ""
            if "The map reads:" in nxt:
                map_text = nxt
                break
        if map_text:
            break
    graph = _parse_map_graph(map_text) if map_text else {}
    return graph, box_room, coin_room


def _mapreader_state_before(
    row: dict,
    prefix_attempts: list[dict],
    dist_to_coin: dict[str, int],
    dist_to_box: dict[str, int],
    step_obs: str,
) -> tuple[list[tuple[str, str]], set[str], str | None]:
    """Replay prefix attempts to compute history, optimal valid actions, and last move."""
    history: list[tuple[str, str]] = []
    holding_coin = False
    has_read_map = False
    last_room_obs = _init_obs(row)
    last_move: str | None = None

    for att in prefix_attempts:
        act = att["action"]
        if att.get("executed"):
            obs_after = att.get("next_obs") or ""
            history.append((act, obs_after))
            if act == "read map" or "The map reads:" in obs_after:
                has_read_map = True
            if act == "take coin" and "You take the coin" in obs_after:
                holding_coin = True
            if act.startswith("move "):
                last_move = act
            if _ROOM_RE.search(obs_after):
                last_room_obs = obs_after
        else:
            history.append(
                (act or (att.get("raw_output") or "").strip()[:80],
                 "Invalid action. Choose one exact string from valid actions.")
            )

    cur_room_obs = step_obs if _ROOM_RE.search(step_obs) else last_room_obs
    m_room = _ROOM_RE.search(cur_room_obs)
    cur_room = m_room.group(1).strip() if m_room else None
    exits = {f"move {d.lower()}": r.strip() for d, r in _EXIT_RE.findall(cur_room_obs)}
    dists = dist_to_box if holding_coin else dist_to_coin

    optimal: set[str] = set()
    if cur_room and cur_room in dists:
        cur_d = dists[cur_room]
        if cur_d == 0:
            optimal = {"put coin in box" if holding_coin else "take coin"}
        else:
            if not has_read_map and not prefix_attempts:
                optimal.add("read map")
            for act, nbr in exits.items():
                if dists.get(nbr, 999) == cur_d - 1:
                    optimal.add(act)
    return history, optimal, last_move


def extract_sorting_pairs(
    row: dict,
    max_pairs_per_seed: int = 2,
    repair_all_fail: bool = True,
) -> list[dict]:
    td = row["question"]["task_description"]
    init_obs = _init_obs(row)
    ordered_items = row["reference_solution"]["ordered_items"]
    succ_ros = sorted(
        [ro for ro in row["rollouts"] if ro.get("success")],
        key=lambda r: len(r.get("attempts", [])),
    )
    fail_ros = [ro for ro in row["rollouts"] if not ro.get("success")]

    pairs: list[dict] = []
    seen_keys: set[tuple] = set()

    for sr in succ_ros:
        sa = sr["attempts"]
        for fr in fail_ros:
            fa = fr["attempts"]
            k = 0
            while k < len(sa) and k < len(fa) and sa[k]["action"] == fa[k]["action"]:
                k += 1
            if k >= len(sa) or k >= len(fa):
                continue
            good_att, bad_att = sa[k], fa[k]
            if not good_att.get("executed"):
                continue
            if not _is_clean_sorting_thought(good_att.get("thought", "")):
                continue

            history, remaining, holding = _sorting_state_before(ordered_items, sa[:k])
            expected_act = _expected_sorting_action(remaining, holding)
            if not expected_act or good_att["action"] != expected_act or bad_att["action"] == expected_act:
                continue
            if not good_att.get("raw_output") or not bad_att.get("raw_output"):
                continue
            if good_att["raw_output"] == bad_att["raw_output"]:
                continue

            key = (k, good_att["action"], bad_att["action"])
            if key in seen_keys:
                continue
            seen_keys.add(key)

            msgs = build_messages("sorting", td, init_obs, history, good_att["valid_actions"])
            pairs.append({
                "task": "sorting",
                "seed": row["seed"],
                "step_idx": k,
                "source": "branch_on_policy",
                "tags": row.get("tags", []),
                "messages": msgs,
                "chosen": good_att["raw_output"],
                "rejected": bad_att["raw_output"],
                "chosen_action": good_att["action"],
                "rejected_action": bad_att["action"],
            })
            if len(pairs) >= max_pairs_per_seed:
                return pairs

    if not pairs and repair_all_fail and fail_ros:
        for fr in fail_ros:
            fa = fr["attempts"]
            for k, bad_att in enumerate(fa):
                history, remaining, holding = _sorting_state_before(ordered_items, fa[:k])
                expected_act = _expected_sorting_action(remaining, holding)
                if not expected_act:
                    break
                if bad_att["action"] != expected_act and bad_att.get("raw_output"):
                    chosen_raw = _build_sorting_chosen_raw(remaining, holding)
                    if chosen_raw == bad_att["raw_output"]:
                        break
                    key = (k, expected_act, bad_att["action"])
                    if key in seen_keys:
                        break
                    seen_keys.add(key)
                    msgs = build_messages("sorting", td, init_obs, history, bad_att["valid_actions"])
                    pairs.append({
                        "task": "sorting",
                        "seed": row["seed"],
                        "step_idx": k,
                        "source": "repaired_all_fail",
                        "tags": row.get("tags", []),
                        "messages": msgs,
                        "chosen": chosen_raw,
                        "rejected": bad_att["raw_output"],
                        "chosen_action": expected_act,
                        "rejected_action": bad_att["action"],
                    })
                    break
            if len(pairs) >= max_pairs_per_seed:
                break
    return pairs


def extract_mapreader_pairs(row: dict, max_pairs_per_seed: int = 2) -> list[dict]:
    graph, box_room, coin_room = _find_map_graph_and_rooms(row)
    if not graph or not box_room or not coin_room:
        return []
    dist_to_coin = _bfs_dists(graph, coin_room)
    dist_to_box = _bfs_dists(graph, box_room)

    td = row["question"]["task_description"]
    init_obs = _init_obs(row)
    succ_ros = sorted(
        [ro for ro in row["rollouts"] if ro.get("success")],
        key=lambda r: len(r.get("attempts", [])),
    )
    fail_ros = [ro for ro in row["rollouts"] if not ro.get("success")]

    pairs: list[dict] = []
    seen_keys: set[tuple] = set()

    for sr in succ_ros:
        sa = sr["attempts"]
        for fr in fail_ros:
            fa = fr["attempts"]
            k = 0
            while k < len(sa) and k < len(fa) and sa[k]["action"] == fa[k]["action"]:
                k += 1
            if k >= len(sa) or k >= len(fa):
                continue
            good_att, bad_att = sa[k], fa[k]
            if not good_att.get("executed") or not good_att.get("raw_output") or not bad_att.get("raw_output"):
                continue
            if good_att["raw_output"] == bad_att["raw_output"]:
                continue

            history, optimal, last_move = _mapreader_state_before(
                row, sa[:k], dist_to_coin, dist_to_box, good_att.get("obs", "")
            )
            if not optimal:
                continue
            if good_att["action"] not in optimal or bad_att["action"] in optimal:
                continue

            key = (k, good_att["action"], bad_att["action"])
            if key in seen_keys:
                continue
            seen_keys.add(key)

            is_ping_pong = bool(last_move and _OPPOSITE_MOVE.get(last_move) == bad_att["action"])
            msgs = build_messages("mapreader", td, init_obs, history, good_att["valid_actions"])
            pairs.append({
                "task": "mapreader",
                "seed": row["seed"],
                "step_idx": k,
                "source": "branch_ping_pong" if is_ping_pong else "branch_on_policy",
                "tags": row.get("tags", []),
                "messages": msgs,
                "chosen": good_att["raw_output"],
                "rejected": bad_att["raw_output"],
                "chosen_action": good_att["action"],
                "rejected_action": bad_att["action"],
            })
            if len(pairs) >= max_pairs_per_seed:
                return pairs
    return pairs


def _prompt_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_dataset(
    trace_dirs: list[Path],
    output_path: Path,
    stats_path: Path,
    max_pairs_per_seed: int = 2,
    sorting_repeat: int = 1,
    repair_all_fail: bool = True,
) -> dict:
    all_pairs: list[dict] = []
    seen_global: set[tuple[str, str, str, str]] = set()
    counts: Counter[str] = Counter()

    for tdir in trace_dirs:
        for task, extractor in (("sorting", extract_sorting_pairs), ("mapreader", extract_mapreader_pairs)):
            p = tdir / f"{task}.jsonl"
            if not p.exists():
                continue
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("category") == "all_optimal":
                        continue
                    extracted = (
                        extractor(row, max_pairs_per_seed=max_pairs_per_seed, repair_all_fail=repair_all_fail)
                        if task == "sorting"
                        else extractor(row, max_pairs_per_seed=max_pairs_per_seed)
                    )
                    for item in extracted:
                        gkey = (task, _prompt_hash(item["messages"]), item["chosen_action"], item["rejected_action"])
                        if gkey in seen_global:
                            continue
                        seen_global.add(gkey)
                        item["trace_dir"] = str(tdir)
                        reps = sorting_repeat if task == "sorting" else 1
                        for _ in range(reps):
                            all_pairs.append(item)
                        counts[f"{task}:{item['source']}"] += reps
                        counts[f"unique_{task}"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_f:
        for item in all_pairs:
            out_f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "total_pairs": len(all_pairs),
        "trace_dirs": [str(d) for d in trace_dirs],
        "sorting_repeat": sorting_repeat,
        "counts": dict(sorted(counts.items())),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build step-level verified DPO pairs from trace JSONLs.")
    p.add_argument("--trace_dirs", nargs="+", required=True)
    p.add_argument("--output", type=str, default="data/dpo_step_pairs.jsonl")
    p.add_argument("--stats_output", type=str, default="data/dpo_step_stats.json")
    p.add_argument("--max_pairs_per_seed", type=int, default=2)
    p.add_argument("--sorting_repeat", type=int, default=1)
    p.add_argument("--repair_all_fail", action=argparse.BooleanOptionalAction, default=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stats = build_dataset(
        trace_dirs=[Path(d) for d in args.trace_dirs],
        output_path=Path(args.output),
        stats_path=Path(args.stats_output),
        max_pairs_per_seed=args.max_pairs_per_seed,
        sorting_repeat=args.sorting_repeat,
        repair_all_fail=args.repair_all_fail,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
