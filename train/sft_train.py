"""带断点续训与原子 checkpoint 保存的 LoRA SFT 训练脚本（不修改原版 train/sft.py）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from sft import check_mask, collate, encode  # noqa: E402

_META_NAME = "resume_meta.json"
_STATE_NAME = "trainer_state.pt"


def _build_seeded_loader(encoded_samples: list[dict], tok, batch_size: int, seed: int) -> DataLoader:
    """Build a DataLoader with an isolated RNG generator so crash-resume replays the exact shuffle order."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        encoded_samples,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=lambda batch: collate(batch, tok),
    )


def _build_lora_model(model_path: str, dtype: torch.dtype):
    """Load base model in the requested dtype and attach the standard LoRA config."""
    try:
        base_model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base_model, lora_config)


def _set_rng_states(state: dict) -> None:
    """Restore Python, NumPy, CPU PyTorch, and CUDA/ROCm RNG states."""
    random.setstate(state["py_random_state"])
    np.random.set_state(state["np_random_state"])
    torch.set_rng_state(state["cpu_rng_state"])
    cuda_states = state.get("cuda_rng_state_all")
    if cuda_states is not None and torch.cuda.is_available():
        current_count = torch.cuda.device_count()
        if len(cuda_states) == current_count:
            torch.cuda.set_rng_state_all(cuda_states)


def _get_rng_states() -> dict:
    """Capture Python, NumPy, CPU PyTorch, and CUDA/ROCm RNG states."""
    return {
        "py_random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _is_valid_resume_dir(path: Path) -> bool:
    """Check that a checkpoint directory has a complete adapter and trainer state."""
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (path / "adapter_model.safetensors").is_file()
        and (path / _STATE_NAME).is_file()
        and (path / _META_NAME).is_file()
    )


def find_resume_checkpoint(output_dir: Path) -> Path | None:
    """Return the latest complete resume checkpoint directory, if any."""
    for name in ("checkpoint-latest", "checkpoint-latest.bak"):
        candidate = output_dir / name
        if _is_valid_resume_dir(candidate):
            return candidate

    numbered = []
    for candidate in output_dir.glob("checkpoint-*"):
        suffix = candidate.name.removeprefix("checkpoint-")
        if suffix.isdigit() and _is_valid_resume_dir(candidate):
            numbered.append((int(suffix), candidate))
    if numbered:
        numbered.sort(key=lambda item: item[0], reverse=True)
        return numbered[0][1]
    return None


def _save_adapter_checkpoint(model, tok, target_dir: Path) -> None:
    """Atomically write an evaluation-ready LoRA checkpoint directory."""
    tmp_dir = target_dir.parent / f".{target_dir.name}.tmp"
    bak_dir = target_dir.parent / f".{target_dir.name}.bak"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(bak_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prev_use_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        model.save_pretrained(tmp_dir)
        if tok is not None:
            tok.save_pretrained(tmp_dir)
    finally:
        model.config.use_cache = prev_use_cache

    if target_dir.exists():
        target_dir.rename(bak_dir)
    tmp_dir.rename(target_dir)
    shutil.rmtree(bak_dir, ignore_errors=True)


def _save_resume_checkpoint(
    output_dir: Path,
    model,
    tok,
    optimizer,
    epoch: int,
    batch_step_in_epoch: int,
    global_step: int,
    run_signature: dict,
) -> None:
    """Atomically write rolling checkpoint-latest with full trainer and RNG state."""
    latest_dir = output_dir / "checkpoint-latest"
    tmp_dir = output_dir / "checkpoint-latest.tmp"
    bak_dir = output_dir / "checkpoint-latest.bak"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prev_use_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        model.save_pretrained(tmp_dir)
        if tok is not None:
            tok.save_pretrained(tmp_dir)
    finally:
        model.config.use_cache = prev_use_cache

    state = {
        "epoch": epoch,
        "batch_step_in_epoch": batch_step_in_epoch,
        "global_step": global_step,
        "optimizer_state_dict": optimizer.state_dict(),
        "run_signature": run_signature,
        **_get_rng_states(),
    }
    torch.save(state, tmp_dir / _STATE_NAME)
    meta = {
        "epoch": epoch,
        "batch_step_in_epoch": batch_step_in_epoch,
        "global_step": global_step,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Last file written: guarantees partial saves are never treated as valid.
    (tmp_dir / _META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    shutil.rmtree(bak_dir, ignore_errors=True)
    if latest_dir.exists():
        latest_dir.rename(bak_dir)
    tmp_dir.rename(latest_dir)
    shutil.rmtree(bak_dir, ignore_errors=True)


def _prepare_log_file(log_path: Path, resume_global_step: int | None):
    """Open train_log.jsonl for fresh write or truncate cleanly to resume_global_step."""
    if resume_global_step is None or not log_path.exists():
        return log_path.open("w", encoding="utf-8")

    kept_lines = []
    with log_path.open("r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                break
            if rec.get("global_step", 0) <= resume_global_step:
                kept_lines.append(stripped + "\n")
            else:
                break

    tmp_log = log_path.with_suffix(".jsonl.tmp")
    tmp_log.write_text("".join(kept_lines), encoding="utf-8")
    tmp_log.replace(log_path)
    return log_path.open("a", encoding="utf-8")


def train(
    model,
    loader,
    device,
    lr,
    epochs,
    grad_accum_steps,
    output_dir,
    log_every=10,
    save_every=0,
    resume_every=60,
    tok=None,
    optimizer=None,
    resume_state=None,
    run_signature=None,
):
    """Run LoRA SFT training with atomic checkpoint saving and optional crash resume."""
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps 必须是大于等于 1 的整数")
    if log_every < 1:
        raise ValueError("log_every 必须大于等于 1")
    if save_every < 0:
        raise ValueError("save_every 必须大于等于 0")
    if resume_every < 0:
        raise ValueError("resume_every 必须大于等于 0")

    model = model.to(device)
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = False
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=lr,
        )

    start_epoch = 0
    skip_batches = 0
    global_step = 0
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        start_epoch = resume_state["epoch"]
        skip_batches = resume_state["batch_step_in_epoch"]
        global_step = resume_state["global_step"]
        if skip_batches >= len(loader):
            start_epoch += 1
            skip_batches = 0
        _set_rng_states(resume_state)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total_updates = epochs * math.ceil(len(loader) / grad_accum_steps)
    run_signature = run_signature or {}

    if global_step >= total_updates:
        print(f"Already completed {global_step}/{total_updates} updates; skipping training loop.", flush=True)
        return

    with _prepare_log_file(output_dir / "train_log.jsonl", global_step if resume_state else None) as log_file:
        for epoch in range(epochs):
            if epoch < start_epoch:
                # Consume one epoch permutation so DataLoader RNG aligns for later epochs.
                for _ in loader:
                    pass
                continue

            optimizer.zero_grad()
            for step, batch in enumerate(loader, start=1):
                if epoch == start_epoch and step <= skip_batches:
                    continue

                if (step - 1) % grad_accum_steps == 0:
                    accum_size = min(grad_accum_steps, len(loader) - step + 1)
                    group_loss = 0.0

                batch = {key: value.to(device) for key, value in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"loss 非有限值：epoch={epoch + 1}, batch={step}")
                group_loss += loss.detach().float().item()
                (loss / accum_size).backward()

                if step % grad_accum_steps == 0 or step == len(loader):
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1
                    record = {
                        "epoch": epoch + 1,
                        "batch_step": step,
                        "global_step": global_step,
                        "loss": group_loss / accum_size,
                        "lr": optimizer.param_groups[0]["lr"],
                        "accumulated_batches": accum_size,
                    }
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()
                    if global_step == 1 or global_step % log_every == 0 or global_step == total_updates:
                        print(
                            f"epoch={epoch + 1}/{epochs} "
                            f"step={global_step}/{total_updates} "
                            f"loss={record['loss']:.4f} lr={record['lr']:.2e}",
                            flush=True,
                        )
                    saved_eval_ckpt = False
                    if save_every > 0 and global_step % save_every == 0 and global_step < total_updates:
                        ckpt_dir = output_dir / f"checkpoint-{global_step}"
                        _save_adapter_checkpoint(model, tok, ckpt_dir)
                        saved_eval_ckpt = True
                        print(f"Saved checkpoint to {ckpt_dir}", flush=True)

                    need_resume_ckpt = (
                        global_step < total_updates
                        and ((resume_every > 0 and global_step % resume_every == 0) or saved_eval_ckpt)
                    )
                    if need_resume_ckpt:
                        _save_resume_checkpoint(
                            output_dir,
                            model,
                            tok,
                            optimizer,
                            epoch,
                            step,
                            global_step,
                            run_signature,
                        )
                        print(f"Updated resume state at step={global_step}", flush=True)


def parse_arg():
    """Parse CLI arguments matching train/sft.py with added resume options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Auto-resume from latest valid checkpoint in output_dir")
    parser.add_argument("--resume_every", type=int, default=60, help="Save rolling resume state every N global steps (0 disables)")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "grad_accum_steps", "log_every"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} 必须大于等于 1")
    for name in ("save_every", "resume_every"):
        if getattr(args, name) < 0:
            parser.error(f"--{name} 必须大于等于 0")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须是有限的正数")
    return args


def main():
    args = parse_arg()
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/ROCm GPU 不可用；CPU 调试请显式指定 --device cpu --dtype fp32")
        with torch.cuda.device(device):
            if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("当前 GPU 不支持 bf16，请使用 --dtype fp32")

    tok = AutoTokenizer.from_pretrained(args.model_path)
    with open(args.data_path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]
    if not samples:
        raise ValueError("训练数据不能为空")

    encoded_samples = [encode(sample, tok) for sample in samples]
    for sample, encoded in zip(samples, encoded_samples):
        assert check_mask(encoded["labels"], sample["completion"], tok), "训练目标检查失败"

    loader = _build_seeded_loader(encoded_samples, tok, args.batch_size, args.seed)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    data_sha256 = hashlib.sha256(Path(args.data_path).read_bytes()).hexdigest()
    run_signature = {
        "model_path": str(args.model_path),
        "data_sha256": data_sha256,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "epochs": args.epochs,
        "dtype": args.dtype,
        "seed": args.seed,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = find_resume_checkpoint(output_dir) if args.resume else None
    resume_state = None

    if resume_dir is not None:
        resume_state = torch.load(resume_dir / _STATE_NAME, map_location="cpu", weights_only=False)
        saved_sig = resume_state.get("run_signature", {})
        for key in ("data_sha256", "batch_size", "grad_accum_steps", "lr", "epochs", "dtype", "seed"):
            if saved_sig.get(key) != run_signature[key]:
                raise ValueError(
                    f"断点 {resume_dir} 的 {key}={saved_sig.get(key)} 与当前配置 {run_signature[key]} 不一致，拒绝续训"
                )
        try:
            base_model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=dtype)
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype)
        model = PeftModel.from_pretrained(base_model, resume_dir, is_trainable=True)
        print(
            f"Resuming from {resume_dir}: global_step={resume_state['global_step']} "
            f"(epoch={resume_state['epoch'] + 1}, batch_step={resume_state['batch_step_in_epoch']})",
            flush=True,
        )
    else:
        model = _build_lora_model(args.model_path, dtype)

    config_path = output_dir / "training_config.json"
    if resume_state is not None and config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.setdefault("resumed_events", []).append(
            {
                "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
                "from_checkpoint": str(resume_dir),
                "from_global_step": resume_state["global_step"],
            }
        )
    else:
        config = {
            **vars(args),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "num_samples": len(samples),
            "data_sha256": data_sha256,
            "effective_batch_size": args.batch_size * args.grad_accum_steps,
            "gradient_checkpointing": True,
            "optimizer": {
                "name": "AdamW",
                "lr": args.lr,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-08,
            },
            "scheduler": None,
            "loss_reduction": "mean of microbatch token-mean losses per accumulation group",
            "lora": {
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "target_modules": "all-linear",
                "task_type": "CAUSAL_LM",
            },
            "torch_version": torch.__version__,
            "transformers_version": version("transformers"),
            "peft_version": version("peft"),
            "cuda_version": torch.version.cuda,
            "rocm_version": torch.version.hip,
        }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    train(
        model,
        loader,
        args.device,
        args.lr,
        args.epochs,
        args.grad_accum_steps,
        args.output_dir,
        args.log_every,
        args.save_every,
        args.resume_every,
        tok,
        resume_state=resume_state,
        run_signature=run_signature,
    )

    model.config.use_cache = True
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    for rolling in ("checkpoint-latest", "checkpoint-latest.tmp", "checkpoint-latest.bak"):
        shutil.rmtree(output_dir / rolling, ignore_errors=True)


if __name__ == "__main__":
    main()
