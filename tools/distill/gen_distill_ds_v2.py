"""Generate structured think-then-condense distillation data (v2, <=100 words).

Configured for OpenAI-compatible DeepSeek endpoints (e.g., `deepseek-v4-1-flash-261017`
via Volcengine Ark), writing to `data/distill_v2/` so `data/distill/` remains intact.

Usage (from code/ directory, after exporting OPENAI_API_KEY):
    python tools/distill/gen_distill_ds_v2.py sorting   --target 2000 --conc 4
    python tools/distill/gen_distill_ds_v2.py mapreader --target 2000 --conc 4

Auth lookup order (environment variables only, never hardcoded):
    1. `os.environ[args.api_key_env]` (default `OPENAI_API_KEY`)
    2. `os.environ["DEEPSEEK_API_KEY"]`

Train seeds 0-9999 only (SFT range). Resumable: rerun the same command.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

from textworld_express import TextWorldExpressEnv

PARAMS = {"sorting": "", "mapreader": "maxDistanceApart=3"}
DEFAULT_API = os.environ.get("OPENAI_BASE_URL", "https://ark.cn-beijing.volces.com/api/plan/v3/chat/completions")
DEFAULT_MODEL = "deepseek-v4-1-flash-261017"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
UNIT = {"mg": 1, "g": 1e3, "kg": 1e6, "ml": 1, "l": 1e3, "mm": 1, "cm": 10, "m": 1e3}

SYSTEM_COMMON = (
    "You are an expert player of a text game. You may think as long as you need privately. "
    "After thinking, output ONLY these two lines:\n"
    "Thought: <a single-line condensed rationale, at most 100 English words, no line breaks>\n"
    "Action: <copy exactly one action from the VALID ACTIONS list>\n\n"
    "The condensed Thought is a teaching example for a small student model, so:\n"
    "- It must contain the key facts, unit conversions, ascending ordering, or map route that lead to the action, "
    "so that the action follows from the Thought alone.\n"
    "- State only correct, final reasoning: no self-corrections, no questions, no 'wait'/'actually'/'No:'.\n"
    "- Use a step-adaptive budget: keep trivial actions (putting a held item or continuing an already-clear step) "
    "brief (~10-25 words), and use more space (up to 100 words) only on comparison or route-planning steps.\n"
    "- Be specific to the current state; do not restate the rules.\n"
    "- No quotes, bullets or markdown.\n"
)

SYSTEM_TASK = {
    "sorting": (
        "\nSorting game: put all objects into the box in increasing order of quantity, one take + one put per object. "
        "Quantities may use different units: 1 kg = 1000 g, 1 g = 1000 mg; 1 l = 1000 ml; 1 m = 100 cm = 1000 mm. "
        "Never compare numbers with different units directly. Objects already put in the box are finished: never take them again.\n"
        "Thought style when choosing what to take: list ONLY objects not yet in the box with converted values "
        "(no thousands commas), sort them in ascending order (a < b < ...), then name the smallest item verbatim.\n"
        "Example (take): 'Not in box: 16l=16000ml (sand), 19l=19000ml (water), 18ml=18ml (marble). "
        "Order: 18ml < 16000ml < 19000ml. Smallest is 18ml of marble, so take 18ml of marble.'\n"
        "Thought style when holding an object: keep it concise (~10-15 words).\n"
        "Example (put): 'Holding 18ml of marble, the smallest item; put it in the box now.'\n"
        "Never use look around, inventory or task: they waste steps."
    ),
    "mapreader": (
        "\nMap Reader game: bring the coin to the box with as few actions as possible (hard limit: 10 actions in total). "
        "If the coin's room is not adjacent and you have not read the map, use 'read map' first. "
        "After that go directly along the shortest path: never use look around, inventory or task, and never take detours.\n"
        "Thought style: always start with 'In <current room>; ...'. On a route-planning step (right after reading the map "
        "or picking up the coin), trace the shortest verified map connections before stating Route and the next move; "
        "on intermediate steps keep it brief (~15-25 words).\n"
        "Example (planning): 'In steam room; coin is in canteen. Map links: steam room -(north)-> bathroom -(west)-> washroom "
        "-(north)-> canteen. Route: steam room -> bathroom -> washroom -> canteen. Bathroom is north, so move north.'\n"
        "Example (intermediate): 'In washroom; coin is in canteen. Route: washroom -> canteen. Canteen is north, so move north.'"
    ),
}


def load_api_key(env_name: str) -> str:
    """Resolve API key strictly from standard environment variables."""
    for name in (env_name, "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise RuntimeError(f"API key not found in environment ({env_name} / OPENAI_API_KEY / DEEPSEEK_API_KEY)")


def build(task, td, init_obs, obs, va, hist):
    parts = [f"TASK DESCRIPTION:\n{td}"]
    if hist:
        parts.append(f"INITIAL OBSERVATION (before any action):\n{init_obs}")
        parts.append("PREVIOUS STEPS:\n" + "\n".join(
            f"Step {i}: Action: {h['action']}\nObservation: {h['observation']}" for i, h in enumerate(hist, 1)))
    else:
        parts.append("PREVIOUS STEPS: none")
    if task == "sorting":
        placed = [h["action"][4:-7] for h in hist if h["action"].startswith("put ") and h["action"].endswith(" in box")]
        parts.append("ALREADY IN THE BOX (finished): " + (", ".join(placed) or "none"))
    parts.append(f"CURRENT OBSERVATION:\n{obs}")
    parts.append(f"ACTIONS USED SO FAR: {len(hist)} of 10")
    parts.append("VALID ACTIONS:\n" + "\n".join(f"- {a}" for a in va))
    return [{"role": "system", "content": SYSTEM_COMMON + SYSTEM_TASK[task]},
            {"role": "user", "content": "\n\n".join(parts)}]


def check_sorting(th):
    if re.search(r"\?|\bNo:|\bwait\b|\bactually\b", th, re.I):
        return "self-correction"
    for q, u, v, u2 in re.findall(
        r"(\d+(?:\.\d+)?)\s?(mg|kg|g|ml|l|mm|cm|m)\s?=\s?(\d+(?:\.\d+)?)\s?(mg|kg|g|ml|l|mm|cm|m)\b", th
    ):
        a, b = float(q) * UNIT[u], float(v) * UNIT[u2]
        if abs(a - b) > 1e-6 * max(a, 1):
            return f"bad conversion {q}{u}={v}{u2}"
    order_m = re.search(r"Order:\s*([^\.\n]+)", th)
    if order_m and "<" in order_m.group(1):
        vals = []
        for q, u in re.findall(r"(\d+(?:\.\d+)?)\s*(mg|kg|g|ml|l|mm|cm|m)?(?=\s*(?:<|$))", order_m.group(1)):
            vals.append(float(q) * (UNIT[u] if u else 1.0))
        if len(vals) >= 2 and any(vals[i] > vals[i + 1] + 1e-9 for i in range(len(vals) - 1)):
            return f"bad order {order_m.group(1).strip()}"
    return None


def check_map(th, room_obs):
    if re.search(r"\?|\bNo:|\bwait\b|\bactually\b", th, re.I):
        return "self-correction"
    here = re.search(r"You are in the ([a-z ]+?)\.", room_obs)
    exits = {r.strip(): d.lower() for d, r in re.findall(r"To the (North|South|East|West) you see the ([a-z ]+?)\.", room_obs)}
    m = re.match(r"In (?:the )?([a-z ]+?)[;,.]", th)
    if here and m and not m.group(1).strip().startswith(here.group(1).strip()):
        return f"says in {m.group(1)}, actually in {here.group(1)}"
    for room, d in re.findall(r"([a-z]+(?: [a-z]+)?) is (?:directly |to the )?(north|south|east|west)\b", th.lower()):
        c = [r for r in exits if r == room or r.endswith(room) or room.endswith(r)]
        if c and exits[c[0]] != d:
            return f"says {room} is {d}, actually {exits[c[0]]}"
    return None


def parse(task, raw, va, room_obs, hard_max_words=130):
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    if len(lines) < 2 or not lines[0].startswith("Thought:") or not lines[-1].startswith("Action:"):
        return None, None, "format" + ("(empty)" if not raw.strip() else "")
    th_lines = [lines[0][8:].strip(), *lines[1:-1]]
    if any(l.startswith("Action:") for l in th_lines):
        return None, None, "format(multi-action)"
    th = " ".join(l for l in th_lines if l).strip()
    act = lines[-1][7:].strip()
    if not th or len(th.split()) > hard_max_words:
        return None, None, "thought length"
    if act not in va:
        return None, None, "invalid action"
    bad = check_sorting(th) if task == "sorting" else check_map(th, room_obs)
    return (None, None, bad) if bad else (th, act, None)


class Client:
    def __init__(self, api: str, model: str, api_key: str, reasoning_effort: str | None = None):
        self.api = api
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.lock = threading.Lock()
        self.u = {"calls": 0, "in": 0, "cached": 0, "out": 0, "reasoning": 0, "http_errors": {}}

    def chat(self, msgs):
        payload = {"model": self.model, "messages": msgs, "max_tokens": 16384}
        if self.reasoning_effort and self.reasoning_effort != "off":
            payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(payload).encode()
        err = None
        for k in range(10):
            try:
                req = urllib.request.Request(
                    self.api,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + self.api_key,
                    },
                )
                r = json.loads(urllib.request.urlopen(req, timeout=600).read())
                u = r.get("usage", {})
                with self.lock:
                    self.u["calls"] += 1
                    self.u["in"] += u.get("prompt_tokens", 0)
                    self.u["out"] += u.get("completion_tokens", 0)
                    self.u["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    self.u["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                m = r["choices"][0]["message"]
                return m.get("content") or "", m.get("reasoning_content") or ""
            except Exception as e:
                err = e
                key = str(getattr(e, "code", type(e).__name__))
                with self.lock:
                    self.u["http_errors"][key] = self.u["http_errors"].get(key, 0) + 1
                time.sleep(min(120, 5 * 2 ** k))
        raise RuntimeError(f"API failed: {err}")


def fingerprint(td, obs, gold):
    return hashlib.sha256(json.dumps([td, obs, list(gold)]).encode()).hexdigest()


def dev_fps(task, path):
    if path.exists():
        return set(json.loads(path.read_text())["fps"])
    env = TextWorldExpressEnv(envStepLimit=100)
    env.load(task, PARAMS[task])
    fps = []
    for s in range(2000):
        obs, inf = env.reset(seed=s, gameFold="dev", generateGoldPath=True)
        fps.append(fingerprint(inf["taskDescription"], obs, env.getGoldActionSequence()))
    env.close()
    path.write_text(json.dumps({"task": task, "params": PARAMS[task], "dev_seeds": "0-1999", "fps": fps}))
    return set(fps)


def play(task, env, seed, client, hard_max_words=130):
    obs, infos = env.reset(seed=seed, gameFold="train", generateGoldPath=True)
    gold = env.getGoldActionSequence()
    td = infos["taskDescription"]
    props = env.getGenerationProperties()
    init_obs = room_obs = obs
    hist, steps = [], []
    for _ in range(10):
        if "You are in" in obs:
            room_obs = obs
        va = list(infos["validActions"])
        act = None
        rejected = []
        for _ in range(3):
            raw, reasoning = client.chat(build(task, td, init_obs, obs, va, hist))
            th, act, err = parse(task, raw, va, room_obs, hard_max_words=hard_max_words)
            if act:
                break
            rejected.append(err)
        if not act:
            return {"status": "rejected_thought", "reason": rejected[-1], "step": len(steps) + 1}, None
        steps.append({"obs": obs, "validActions": va, "thought": th, "action": act,
                      "reasoning": reasoning, "rejected": rejected})
        obs, _, done, infos = env.step(act)
        hist.append({"action": act, "observation": obs})
        if done:
            break
    optimal = len(gold) - (2 if task == "mapreader" else 0)
    if infos.get("score") != 1:
        return {"status": "failed", "steps": len(steps)}, None
    if len(steps) > optimal:
        return {"status": "suboptimal", "steps": len(steps), "optimal": optimal}, None
    ep = {"task": task, "seed": seed, "fold": "train", "gameParams": PARAMS[task], "teacher": client.model,
          "taskDescription": td, "init_obs": init_obs, "steps": steps, "final_obs": obs,
          "num_steps": len(steps), "gold": gold, "generation_properties": props}
    return {"status": "ok", "steps": len(steps)}, ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(PARAMS))
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--max-seed", type=int, default=9999)
    ap.add_argument("--out-dir", type=Path, default=Path("data/distill_v2"))
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    ap.add_argument("--reasoning-effort", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    ap.add_argument("--hard-max-words", type=int, default=130)
    a = ap.parse_args()

    task = a.task
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{task}_ds.jsonl"
    att = a.out_dir / f".{task}_ds_attempts.jsonl"
    stats_p = a.out_dir / f"{task}_ds_stats.json"

    done_seeds, n_ok, seen_fps = set(), 0, set()
    if att.exists():
        for l in att.open():
            rec = json.loads(l)
            done_seeds.add(rec["seed"])
            if rec.get("fp"):
                seen_fps.add(rec["fp"])
    if out.exists():
        n_ok = sum(1 for l in out.open() if l.strip())
    if n_ok >= a.target:
        print(f"[{task}] already has {n_ok}/{a.target} qualified episodes in {out}; nothing to do. "
              f"(Pass --out-dir to sample into a new directory.)", flush=True)
        return

    api_key = load_api_key(a.api_key_env)
    fps = dev_fps(task, a.out_dir / f".{task}_dev_fp.json")
    print(f"[{task}] model={a.model} resume: {n_ok} qualified, {len(done_seeds)} seeds attempted; "
          f"{len(fps)} dev fingerprints -> {a.out_dir}", flush=True)

    client = Client(api=a.api, model=a.model, api_key=api_key, reasoning_effort=a.reasoning_effort)
    lock = threading.Lock()
    stop = threading.Event()
    counts = {}
    state = {"next": a.start_seed, "ok": n_ok, "t0": time.time(), "new": 0}

    def claim():
        with lock:
            while state["next"] <= a.max_seed and not stop.is_set():
                s = state["next"]
                state["next"] += 1
                if s not in done_seeds:
                    return s
            return None

    def record(seed, info, ep):
        with lock:
            if ep is not None and state["ok"] < a.target:
                with out.open("a") as f:
                    f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                state["ok"] += 1
                if state["ok"] >= a.target:
                    stop.set()
            with att.open("a") as f:
                f.write(json.dumps({"seed": seed, **info, "time": time.strftime("%H:%M:%S")}) + "\n")
            counts[info["status"]] = counts.get(info["status"], 0) + 1
            state["new"] += 1
            el = time.time() - state["t0"]
            st = {"task": task, "qualified_total": state["ok"], "target": a.target, "this_run_attempts": state["new"],
                  "status_counts": counts, "elapsed_s": round(el), "usage": client.u}
            stats_p.write_text(json.dumps(st, indent=1))
            if state["new"] % 20 == 0 or stop.is_set():
                rate = state["new"] / el * 3600 if el else 0
                print(f"[{task}] {time.strftime('%H:%M:%S')} qualified {state['ok']}/{a.target} | attempts {state['new']} "
                      f"{counts} | {rate:.0f} games/h | http_err {client.u['http_errors']}", flush=True)

    def worker():
        env = TextWorldExpressEnv(envStepLimit=100)
        env.load(task, PARAMS[task])
        try:
            while not stop.is_set():
                s = claim()
                if s is None:
                    break
                obs, inf = env.reset(seed=s, gameFold="train", generateGoldPath=True)
                fp = fingerprint(inf["taskDescription"], obs, env.getGoldActionSequence())
                with lock:
                    dup = fp in fps or fp in seen_fps
                    seen_fps.add(fp)
                if dup:
                    record(s, {"status": "duplicate", "fp": fp}, None)
                    continue
                try:
                    info, ep = play(task, env, s, client, hard_max_words=a.hard_max_words)
                except Exception as e:
                    info, ep = {"status": "error", "error": str(e)[:200]}, None
                info["fp"] = fp
                record(s, info, ep)
        finally:
            env.close()

    with cf.ThreadPoolExecutor(a.conc) as ex:
        for f in [ex.submit(worker) for _ in range(a.conc)]:
            f.result()
    print(f"[{task}] finished: qualified {state['ok']}/{a.target}, {counts}, usage {client.u}", flush=True)


if __name__ == "__main__":
    main()
