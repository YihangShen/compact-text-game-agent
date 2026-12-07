"""Step-level Direct Preference Optimization (DPO) trainer for Qwen3 LoRA agents.

Uses a dual-adapter PeftModel (trainable 'default' + frozen 'ref' adapter)
initialized from the current best LoRA (e.g., GRPO v2) to push up verified
optimal step completions while explicitly suppressing single-step mistakes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def _disable_all_dropout(model: torch.nn.Module) -> None:
    """Disable all dropout layers so initial 'default' and 'ref' match exactly."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
            mod.eval()


def _encode_pair(sample: dict, tok) -> dict:
    prompt = tok.apply_chat_template(
        sample["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    chosen_text = sample["chosen"] + "<|im_end|>"
    rejected_text = sample["rejected"] + "<|im_end|>"

    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    w_ids = tok(chosen_text, add_special_tokens=False)["input_ids"]
    l_ids = tok(rejected_text, add_special_tokens=False)["input_ids"]
    return {
        "p_ids": p_ids,
        "w_ids": w_ids,
        "l_ids": l_ids,
        "chosen_text": chosen_text,
        "rejected_text": rejected_text,
        "task": sample.get("task", "unknown"),
    }


def _verify_token_masks(encoded: list[dict], tok, check_n: int = 8) -> None:
    """Verify prompt/completion split decodes back cleanly with no duplicated tags."""
    for idx, ex in enumerate(encoded[:check_n]):
        full_w = ex["p_ids"] + ex["w_ids"]
        full_l = ex["p_ids"] + ex["l_ids"]
        labels_w = [-100] * len(ex["p_ids"]) + ex["w_ids"]
        labels_l = [-100] * len(ex["p_ids"]) + ex["l_ids"]
        dec_w = tok.decode([t for t, m in zip(full_w, labels_w) if m != -100])
        dec_l = tok.decode([t for t, m in zip(full_l, labels_l) if m != -100])
        if dec_w != ex["chosen_text"] or dec_l != ex["rejected_text"]:
            raise AssertionError(
                f"Mask decode mismatch on sample {idx}: "
                f"chosen={dec_w!r} vs {ex['chosen_text']!r}"
            )


def _batched_seq_logprobs(
    model: PeftModel,
    pairs: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (sum_logprob, mean_logprob) over completion tokens for (p_ids, c_ids) pairs."""
    seqs = [torch.tensor(p + c[:-1], dtype=torch.long) for p, c in pairs]
    max_len = max(len(s) for s in seqs)
    batch_ids = torch.full((len(pairs), max_len), pad_id, dtype=torch.long, device=device)
    batch_mask = torch.zeros((len(pairs), max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        batch_ids[i, :n] = s.to(device)
        batch_mask[i, :n] = 1

    logits = model(
        input_ids=batch_ids,
        attention_mask=batch_mask,
        use_cache=False,
    ).logits

    sums = []
    means = []
    for i, (p_ids, c_ids) in enumerate(pairs):
        p_len = len(p_ids)
        c_len = len(c_ids)
        row_logits = logits[i, p_len - 1 : p_len - 1 + c_len].float()
        targets = torch.tensor(c_ids, dtype=torch.long, device=device)
        tok_lp = -F.cross_entropy(row_logits, targets, reduction="none")
        sums.append(tok_lp.sum())
        means.append(tok_lp.mean())
    return torch.stack(sums), torch.stack(means)


def _compute_dpo_batch(
    model: PeftModel,
    batch: list[dict],
    pad_id: int,
    device: torch.device,
    beta: float,
    sft_alpha: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    w_pairs = [(ex["p_ids"], ex["w_ids"]) for ex in batch]
    l_pairs = [(ex["p_ids"], ex["l_ids"]) for ex in batch]

    cur_sum_w, cur_mean_w = _batched_seq_logprobs(model, w_pairs, pad_id, device)
    cur_sum_l, cur_mean_l = _batched_seq_logprobs(model, l_pairs, pad_id, device)

    ref_sum_w = torch.tensor([ex["ref_sum_w"] for ex in batch], dtype=torch.float32, device=device)
    ref_sum_l = torch.tensor([ex["ref_sum_l"] for ex in batch], dtype=torch.float32, device=device)

    delta_w = cur_sum_w - ref_sum_w
    delta_l = cur_sum_l - ref_sum_l
    logits = beta * (delta_w - delta_l)
    dpo_loss = -F.logsigmoid(logits).mean()
    sft_loss = -cur_mean_w.mean()
    total_loss = dpo_loss + (sft_alpha * sft_loss if sft_alpha > 0 else 0.0)

    metrics = {
        "dpo_loss": float(dpo_loss.detach().item()),
        "sft_loss": float(sft_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "chosen_lp": float(cur_sum_w.detach().mean().item()),
        "rejected_lp": float(cur_sum_l.detach().mean().item()),
        "chosen_delta": float(delta_w.detach().mean().item()),
        "rejected_delta": float(delta_l.detach().mean().item()),
        "margin": float((delta_w - delta_l).detach().mean().item()),
        "acc": float((delta_w > delta_l).float().mean().detach().item()),
        "kl_abs": float(0.5 * (delta_w.abs().mean() + delta_l.abs().mean()).detach().item()),
        "ref_chosen_lp": float(ref_sum_w.mean().item()),
        "ref_rejected_lp": float(ref_sum_l.mean().item()),
    }
    return total_loss, metrics


@torch.no_grad()
def _precompute_ref_logprobs(
    model: PeftModel,
    encoded: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int,
) -> None:
    model.set_adapter("ref")
    model.eval()
    for off in range(0, len(encoded), batch_size):
        chunk = encoded[off : off + batch_size]
        w_pairs = [(ex["p_ids"], ex["w_ids"]) for ex in chunk]
        l_pairs = [(ex["p_ids"], ex["l_ids"]) for ex in chunk]
        ref_sum_w, ref_mean_w = _batched_seq_logprobs(model, w_pairs, pad_id, device)
        ref_sum_l, ref_mean_l = _batched_seq_logprobs(model, l_pairs, pad_id, device)
        for idx, ex in enumerate(chunk):
            ex["ref_sum_w"] = float(ref_sum_w[idx].item())
            ex["ref_mean_w"] = float(ref_mean_w[idx].item())
            ex["ref_sum_l"] = float(ref_sum_l[idx].item())
            ex["ref_mean_l"] = float(ref_mean_l[idx].item())
    model.set_adapter("default")
    model.train()
    _disable_all_dropout(model)


@torch.no_grad()
def _verify_step0_identity(
    model: PeftModel,
    batch: list[dict],
    pad_id: int,
    device: torch.device,
    beta: float,
) -> dict[str, float]:
    """Gate 1 check: when theta == ref, DPO loss must equal ln(2) and KL == 0."""
    model.eval()
    w_pairs = [(ex["p_ids"], ex["w_ids"]) for ex in batch]
    l_pairs = [(ex["p_ids"], ex["l_ids"]) for ex in batch]
    cur_sum_w, _ = _batched_seq_logprobs(model, w_pairs, pad_id, device)
    cur_sum_l, _ = _batched_seq_logprobs(model, l_pairs, pad_id, device)
    ref_sum_w = torch.tensor([ex["ref_sum_w"] for ex in batch], dtype=torch.float32, device=device)
    ref_sum_l = torch.tensor([ex["ref_sum_l"] for ex in batch], dtype=torch.float32, device=device)
    max_diff = float(max((cur_sum_w - ref_sum_w).abs().max().item(), (cur_sum_l - ref_sum_l).abs().max().item()))
    dpo_loss = float((-F.logsigmoid(beta * ((cur_sum_w - ref_sum_w) - (cur_sum_l - ref_sum_l)))).mean().item())
    model.train()
    _disable_all_dropout(model)
    expected_ln2 = math.log(2.0)
    if abs(dpo_loss - expected_ln2) > 1e-3 or max_diff > 1e-2:
        raise AssertionError(
            f"Step-0 DPO identity failed: loss={dpo_loss:.6f} (expected {expected_ln2:.6f}), max_ref_diff={max_diff:.6f}"
        )
    return {"step0_dpo_loss": dpo_loss, "expected_ln2": expected_ln2, "max_ref_diff": max_diff}


def _build_lr_lambda(total_steps: int, warmup_ratio: float, min_lr_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def _save_adapter(model: PeftModel, tok, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), selected_adapters=["default"])
    tok.save_pretrained(str(out_dir))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Step-level DPO on Qwen3 LoRA.")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--lora_path", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.10)
    p.add_argument("--min_lr_ratio", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--sft_alpha", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=15)
    p.add_argument("--max_steps", type=int, default=0, help="Stop after N optimizer steps if > 0")
    p.add_argument("--limit_samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(l) for l in Path(args.data_path).open(encoding="utf-8") if l.strip()]
    if args.limit_samples > 0:
        raw_rows = raw_rows[: args.limit_samples]
    if not raw_rows:
        raise ValueError(f"Empty DPO dataset: {args.data_path}")

    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    encoded = [_encode_pair(r, tok) for r in raw_rows]
    _verify_token_masks(encoded, tok)
    print(f"[gate1-mask] Verified token masks on {len(encoded)} pairs.", flush=True)

    base = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    base.enable_input_require_grads()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model = PeftModel.from_pretrained(base, args.lora_path, adapter_name="default", is_trainable=True)
    model.load_adapter(args.lora_path, adapter_name="ref", is_trainable=False)
    model = model.to(device)
    _disable_all_dropout(model)

    print("[ref] Precomputing frozen reference logprobs...", flush=True)
    t_ref = time.time()
    _precompute_ref_logprobs(model, encoded, tok.pad_token_id, device, batch_size=max(4, args.batch_size * 2))
    print(f"[ref] Done in {time.time() - t_ref:.1f}s.", flush=True)

    gate1_step0 = _verify_step0_identity(model, encoded[: min(8, len(encoded))], tok.pad_token_id, device, args.beta)
    print(f"[gate1-step0] {json.dumps(gate1_step0)}", flush=True)

    steps_per_epoch = max(1, math.ceil(math.ceil(len(encoded) / args.batch_size) / args.grad_accum_steps))
    total_steps = args.epochs * steps_per_epoch
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _build_lr_lambda(total_steps, args.warmup_ratio, args.min_lr_ratio)
    )

    cfg = {
        **vars(args),
        "num_pairs": len(encoded),
        "total_steps": total_steps,
        "gate1_step0": gate1_step0,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
        "peft_version": version("peft"),
    }
    (output_dir / "training_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    log_f = (output_dir / "train_log.jsonl").open("w", encoding="utf-8")
    global_step = 0
    micro_in_accum = 0
    accum_metrics: list[dict[str, float]] = []
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()

    try:
        for ep in range(1, args.epochs + 1):
            order = list(range(len(encoded)))
            random.Random(args.seed + ep).shuffle(order)
            num_micro_in_ep = math.ceil(len(order) / args.batch_size)
            group_denom = args.grad_accum_steps

            for micro_idx, off in enumerate(range(0, len(order), args.batch_size)):
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
                if micro_in_accum == 0:
                    group_denom = min(args.grad_accum_steps, num_micro_in_ep - micro_idx)
                batch = [encoded[i] for i in order[off : off + args.batch_size]]
                loss, m = _compute_dpo_batch(model, batch, tok.pad_token_id, device, args.beta, args.sft_alpha)
                is_last_in_ep = (micro_idx + 1 >= num_micro_in_ep)
                (loss / group_denom).backward()
                accum_metrics.append(m)
                micro_in_accum += 1

                if micro_in_accum >= args.grad_accum_steps or is_last_in_ep:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    avg_m = {
                        k: round(sum(x[k] for x in accum_metrics) / len(accum_metrics), 5)
                        for k in accum_metrics[0]
                    }
                    lr_now = scheduler.get_last_lr()[0]
                    rec = {
                        "epoch": ep,
                        "step": global_step,
                        "total_steps": total_steps,
                        "lr": lr_now,
                        "grad_norm": round(grad_norm, 4),
                        "elapsed_s": round(time.time() - t0, 1),
                        **avg_m,
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(
                        f"ep={ep} step={global_step}/{total_steps} dpo={avg_m['dpo_loss']:.4f} "
                        f"sft={avg_m['sft_loss']:.4f} margin={avg_m['margin']:+.4f} "
                        f"chosen_d={avg_m['chosen_delta']:+.3f} rej_d={avg_m['rejected_delta']:+.3f} "
                        f"acc={avg_m['acc']*100:.1f}% kl={avg_m['kl_abs']:.4f} lr={lr_now:.2e}",
                        flush=True,
                    )
                    accum_metrics.clear()
                    micro_in_accum = 0

                    if args.save_every > 0 and global_step % args.save_every == 0 and global_step < total_steps:
                        ckpt_dir = output_dir / f"checkpoint-{global_step}"
                        _save_adapter(model, tok, ckpt_dir)
                        print(f"[ckpt] Saved {ckpt_dir}", flush=True)

            if args.max_steps > 0 and global_step >= args.max_steps:
                break
    finally:
        log_f.close()

    _save_adapter(model, tok, output_dir)
    print(f"[done] Saved final DPO adapter to {output_dir} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
