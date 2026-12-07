import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from textworld_express import TextWorldExpressEnv
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.eval import DEFAULT_GAME_PARAMS, parse_action
from harness.prompts import build_messages

DEFAULT_DATA_PATH = "results/grpo_mine_2k_k8/grpo_round1_seeds.json"


def load_seeds(path=DEFAULT_DATA_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)["seeds"]


def encode(messages, tok):
    prompt = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return tok(prompt, add_special_tokens=False, return_tensors="pt")


def build_model(model_path, lora_path, device):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    model.generation_config = GenerationConfig(
        eos_token_id=model.generation_config.eos_token_id,
    )
    model = PeftModel.from_pretrained(model, lora_path, is_trainable=True)
    return model


@torch.no_grad()
def play_episode(env, task, seed, model, tok, max_steps, max_new_tokens, temperature):
    initial_obs, info = env.reset(seed=seed, gameFold="train")
    history = []
    turns = []

    for _ in range(max_steps):
        if info["done"] or not info["validActions"]:
            break
        messages = build_messages(
            task, info["taskDescription"], initial_obs, history, info["validActions"]
        )
        inputs = encode(messages, tok).to(model.device)
        output = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_k=0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        prompt_ids = inputs["input_ids"][0]
        completion_ids = output[0, len(prompt_ids):]
        turns.append((prompt_ids.cpu(), completion_ids.cpu()))

        response = tok.decode(completion_ids, skip_special_tokens=True)
        action, _, _ = parse_action(response, info["validActions"])
        obs, _, _, info = env.step(action)
        history.append((action, obs))

    return turns, float(info["score"])


def completion_logprobs(model, prompt_ids, completion_ids, temperature):
    tokens = torch.cat((prompt_ids, completion_ids)).to(model.device)
    # 最后一个 prompt 位置预测第一个回答 token。
    logits = model(
        input_ids=tokens[:-1].unsqueeze(0),
        logits_to_keep=len(completion_ids),
        use_cache=False,
    ).logits[0]
    return -F.cross_entropy(logits.float() / temperature, tokens[-len(completion_ids):], reduction="none")


def update_group(model, optimizer, episodes, temperature):
    rewards = torch.tensor([score for _, score in episodes])
    reward_std = rewards.std(unbiased=False)
    if reward_std < 1e-8:
        return

    advantages = ((rewards - rewards.mean()) / reward_std).tolist()
    optimizer.zero_grad(set_to_none=True)
    for (turns, _), advantage in zip(episodes, advantages):
        token_count = sum(len(completion_ids) for _, completion_ids in turns)
        for prompt_ids, completion_ids in turns:
            logprobs = completion_logprobs(model, prompt_ids, completion_ids, temperature)
            # 一组只更新一次，此时的梯度等价于 GRPO 在采样权重上的梯度。
            loss = -advantage * logprobs.sum() / (len(episodes) * token_count)
            loss.backward()
    optimizer.step()


def train(
    model, seeds, tok, device, lr, epochs, group_size, max_steps, max_new_tokens, temperature
):
    model = model.to(device)
    model.eval()  # 关闭 dropout，采样和计算概率时使用同样的设置。
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
    )
    env = TextWorldExpressEnv(envStepLimit=max_steps)
    try:
        for _ in range(epochs):
            for row in seeds:
                task, seed = row["task"], row["seed"]
                env.load(gameName=task, gameParams=row.get("game_params", DEFAULT_GAME_PARAMS[task]))
                episodes = []
                for _ in range(group_size):
                    episode = play_episode(env, task, seed, model, tok, max_steps, max_new_tokens, temperature)
                    episodes.append(episode)
                update_group(model, optimizer, episodes, temperature)
    finally:
        env.close()


def parse_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, default="outputs/qwen3-4b-distill-v2")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_seeds", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--max_steps", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_arg()
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.lora_path)

    seeds = load_seeds(args.data_path)
    if args.num_seeds:
        seeds = seeds[:args.num_seeds]

    model = build_model(args.model_path, args.lora_path, args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True)
    train(
        model, seeds, tok, args.device, args.lr, args.epochs, args.group_size,
        args.max_steps, args.max_new_tokens, args.temperature,
    )
    model.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
