"""Merge a Qwen3 LoRA adapter into a standalone HuggingFace model directory.

Performs exact merging in float32 before casting to bfloat16, copies all
tokenizer and chat-template files, and verifies top-level `rope_theta` in
`config.json` so both vLLM and Transformers 4.x/5.x load the model identically.

Example:
    python train/merge_lora.py \
        --base_model models/Qwen3-4B \
        --lora_path checkpoints_repro/qwen3-4b-dpo-v1 \
        --output_dir checkpoints_repro/merged-model \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

TOKENIZER_FILES = (
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "generation_config.json",
)


def parse_args() -> argparse.Namespace:
    default_code_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Merge Qwen3 base model and LoRA adapter into full HF weights.")
    parser.add_argument(
        "--base_model",
        type=str,
        default="models/Qwen3-4B",
        help="Path to base Qwen3-4B HuggingFace directory (default: models/Qwen3-4B).",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=str(default_code_dir / "checkpoints" / "qwen3-4b-dpo-v1"),
        help="Path to trained LoRA adapter directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_code_dir / "checkpoints_repro" / "merged-model"),
        help="Target directory for merged HuggingFace weights.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device used for fp32 LoRA merging (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--max_shard_size",
        type=str,
        default="4GB",
        help="Maximum safetensors shard size.",
    )
    return parser.parse_args()


def _load_base_fp32(base_dir: str, device: str):
    try:
        return AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, device_map=device)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32, device_map=device)


def _ensure_rope_theta(base_dir: Path, out_dir: Path) -> None:
    """Guarantee top-level `rope_theta` exists in config.json for vLLM / Transformers 4.x compatibility."""
    cfg_path = out_dir / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "rope_theta" not in cfg:
        base_cfg_path = base_dir / "config.json"
        base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8")) if base_cfg_path.exists() else {}
        rope_theta = (
            base_cfg.get("rope_theta")
            or (cfg.get("rope_parameters") or {}).get("rope_theta")
            or 1000000
        )
        cfg["rope_theta"] = rope_theta
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Restored top-level rope_theta={rope_theta} in {cfg_path}", flush=True)


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_model)
    lora_dir = Path(args.lora_path)
    out_dir = Path(args.output_dir)

    if not base_dir.exists():
        raise FileNotFoundError(f"Base model directory not found: {base_dir}")
    if not (lora_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"LoRA adapter_config.json not found in: {lora_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading base model in fp32 from {base_dir} ...", flush=True)
    base = _load_base_fp32(str(base_dir), args.device)

    print(f"[2/4] Loading and merging LoRA adapter from {lora_dir} ...", flush=True)
    peft_model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = peft_model.merge_and_unload()

    print(f"[3/4] Casting merged weights to bfloat16 (on CPU) and saving to {out_dir} ...", flush=True)
    merged = merged.to(device="cpu", dtype=torch.bfloat16)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size=args.max_shard_size)

    print("[4/4] Copying tokenizer & chat template files and verifying config.json ...", flush=True)
    for fname in TOKENIZER_FILES:
        src = lora_dir / fname
        if not src.exists():
            src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    _ensure_rope_theta(base_dir, out_dir)
    placeholder = out_dir / "PLACEHOLDER.md"
    if placeholder.exists():
        placeholder.unlink()
    print(f"Done! Standalone merged model saved to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
