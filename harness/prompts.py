"""Shared prompt construction for SFT data generation and evaluation harness."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an agent playing a text-based game. "
    "At each step, choose exactly one action from the provided valid actions."
)


def _boxed_items(history: list[tuple[str, str]]) -> list[str]:
    items: list[str] = []
    for action, obs in history:
        if action.startswith("put ") and action.endswith(" in box") and "You put " in obs:
            item = action[len("put ") : -len(" in box")]
            items.append(item)
    return items


def build_messages(
    task: str,
    task_description: str,
    init_obs: str,
    history: list[tuple[str, str]],
    valid_actions: list[str],
) -> list[dict[str, str]]:
    """Build chat messages identically for both training and evaluation.

    Args:
        task: Task name ("sorting" or "mapreader").
        task_description: Game task description string.
        init_obs: Initial observation at step 0 (always preserved).
        history: List of (action, observation_after_action) from past steps.
            Must NOT include past thoughts.
        valid_actions: Valid actions available at the current step.
    """
    parts = [
        f"Task: {task_description.strip()}",
        f"Initial observation:\n{init_obs.strip()}",
    ]

    if history:
        hist_lines = []
        for idx, (action, obs) in enumerate(history, start=1):
            hist_lines.append(f"Step {idx} action: {action}\nObservation: {obs.strip()}")
        parts.append("History:\n" + "\n".join(hist_lines))

    if task == "sorting":
        boxed = _boxed_items(history)
        if boxed:
            parts.append("Already in box: " + ", ".join(boxed))

    parts.append("Valid actions: " + ", ".join(valid_actions))

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
