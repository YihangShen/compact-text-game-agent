# From CoT Distillation to Bifurcation Step-DPO: Efficient Post-Training of Compact Text-Game Agents

[![Paper](https://img.shields.io/badge/Paper-PDF%20(10%20pages)-b31b1b.svg)](report/paper.pdf)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen3--4B-blue.svg)](#)
[![Hardware](https://img.shields.io/badge/Budget-Single%20RTX%204090-76b900.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Author:** Yihang Shen (Fudan University, School of Computing and Intelligent Innovation)  
> **Paper:** [From CoT Distillation to Bifurcation Step-DPO: Efficient Post-Training of Compact Text-Game Agents (PDF)](report/paper.pdf)

---

## Overview

Training compact language models for tight-horizon multi-turn decision making is challenging: on **TextWorldExpress** (`Sorting` & `MapReader`, 10-step limit), `Qwen3-4B` averages only **38.40%** success without thinking, while enabling native thinking under a 512-token turn cap causes frequent truncation and drops `Sorting` accuracy to 22.0%.

This repository implements a lightweight, single-GPU (**1× RTX 4090, 24 GB**) **three-stage post-training pipeline** with **zero external solvers at inference time**:

1. **Stage 1 — Structured CoT Distillation SFT**: Cold-starts `Qwen3-4B` with concise teacher rationales (29,195 step pairs) to compress reasoning within token budget and eliminate invalid actions (`0.00%` IAR).
2. **Stage 2 — Two-Round Hard-Example GRPO**: Mines mixed-outcome hard seeds (3-hop maps & 5-item mixed-unit sorting) with easy anchors and Schulman KL regularization ($\beta_{\text{KL}} = 0.02$), using same-GPU `vLLM` sleep/wake rollout sharing.
3. **Stage 3 — Bifurcation Step-DPO**: Addresses high-accuracy trajectory-RL bottlenecks (>80% zero-variance groups & blurred turn-level credit assignment) by aligning self-generated passing and failing rollout branches at their **first diverging step** under offline rule verification — using only **671 unique pairs** (799 training samples, **2.7% of SFT steps**, **10 min** optimization).

<p align="center">
  <img src="assets/fig1_evolution.png" width="90%" alt="Success rate evolution across training stages" />
</p>

---

## Key Results

All models are evaluated under **single-path greedy decoding** (`temperature=0.0`, `max_new_tokens=512`, `generateGoldPath=False`, no external search/solvers).

### Standard & Holdout Splits (1,000 episodes / task, $T_{\max}=10$)

| Model | Think | dev1000 Sort / Map (Avg) | dev1000 IAR (Sort / Map) | holdout1000 Sort / Map (Avg) |
| :--- | :---: | :---: | :---: | :---: |
| Qwen3-1.7B Base | No | 7.7% / 6.2% (6.95%) | 2.60% / 2.12% | — |
| Qwen3-4B Base | No | 27.6% / 49.2% (38.40%) | 4.78% / 8.18% | — |
| 4B Gold SFT (best ck900) | No | 98.2% / 98.2% (98.20%) | 0.00% / 0.21% | — |
| 4B Distill v2 (CoT SFT) | Yes | 99.1% / 99.4% (99.25%) | 0.00% / 0.00% | 99.3% / 98.6% (98.95%) |
| 4B GRPO-R1 | Yes | 99.7% / 99.8% (99.75%) | 0.00% / 0.00% | 99.4% / 99.4% (99.40%) |
| 4B GRPO-R2 | Yes | 99.7% / 99.9% (99.80%) | 0.00% / 0.00% | 99.4% / 99.4% (99.40%) |
| **4B Step-DPO v1 (Ours)** | **Yes** | **99.9% / 99.9% (99.90%)** | **0.00% / 0.00%** | **99.7% / 100.0% (99.85%)** |

### High-Difficulty Stress Tests & Zero-Shot 3-to-4-Hop OOD Transfer

| Benchmark | Model | Sorting SR | MapReader SR [95% CI] | Map Failures | Map IAR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Hard-3K (1.5K/task, 10-step) | 4B Distill v2 | 99.53% | 96.13% [95.03, 97.00] | 58 | 0.01% |
| Hard-3K (1.5K/task, 10-step) | 4B GRPO-R2 | 100.00% | 98.27% [97.47, 98.81] | 26 | 0.00% |
| **Hard-3K (1.5K/task, 10-step)** | **4B Step-DPO v1** | **100.00%** | **99.73% [99.32, 99.90]** | **4** (-84.6% vs R2) | **0.00%** |
| **Hard-20K (10K/task, 10-step)** | **4B Step-DPO v1** | **100.00%** | **99.88% [99.79, 99.93]** | **12** (181,683 steps) | **0.00%** |
| Pure 4-Hop 1K OOD (11-step) | 4B Distill v2 | — | 77.70% [75.02, 80.17] | 223 | 0.50% |
| Pure 4-Hop 1K OOD (11-step) | 4B GRPO-R2 | — | 81.70% [79.18, 83.97] | 183 | 0.31% |
| **Pure 4-Hop 1K OOD (11-step)** | **4B Step-DPO v1** | — | **94.50% [92.91, 95.75]** | **55** (+12.80 pp vs R2) | **0.00%** |

<p align="center">
  <img src="assets/fig3_stress_and_ood.png" width="90%" alt="Stress tests, zero-shot 4-hop transfer and Hard-20K failure breakdown" />
</p>

---

## Repository Structure

```text
compact-text-game-agent/
├── run.py                          # Unified offline evaluation entrypoint (Sorting & MapReader)
├── requirements.txt                # Python dependencies (PyTorch, Transformers, PEFT, vLLM, TextWorldExpress)
├── harness/
│   ├── prompts.py                  # Shared multi-turn POMDP prompt builder (retains o_0, drops past thoughts)
│   └── eval.py                     # Batched synchronous evaluator supporting vLLM & HuggingFace backends
├── train/
│   ├── sft.py                      # From-scratch LoRA SFT reference implementation (mask verification & grad accum)
│   ├── GRPO.py                     # From-scratch multi-turn online GRPO reference implementation
│   ├── sft_train.py                # Stage 1 CoT / Gold SFT experiment trainer with checkpointing & resume
│   ├── grpo_train.py               # Stage 2 Hard-Example GRPO trainer (vLLM sleep/wake + dual-adapter KL)
│   ├── dpo_train.py                # Stage 3 Bifurcation Step-DPO trainer (with step-0 ln 2 sanity check & NLL reg)
│   └── merge_lora.py               # Exact float32 LoRA merge -> bfloat16 standalone HF checkpoint export
├── data/
│   ├── build_sft.py / build_gold.py # Per-turn SFT & action-only Gold dataset builders
│   ├── mine_hard.py                # Structural pre-filter + vLLM multi-rollout hard-seed mining
│   ├── build_dpo_pairs.py          # Offline rule-verified first-divergence Step-DPO pair constructor
│   ├── dpo_step_pairs.jsonl        # Released 799 Stage 3 training pairs (671 unique bifurcations)
│   ├── grpo_*curated_train.json    # Curated GRPO-R1 / GRPO-R2 hard pools
│   ├── hard_eval_{3k,20k}_*.json   # Hard-3K & Hard-20K stress-test seed splits
│   └── map4_pure1k_s140000.json    # Pure 4-Hop 1K zero-shot OOD evaluation seeds
├── tools/
│   ├── distill/                    # Teacher CoT distillation pipeline (OpenAI-compatible API)
│   ├── eval_map4_ood.py            # Zero-shot 4-hop MapReader (11-step budget) OOD evaluation tool
│   └── plot_iclr_figures.py        # Publication figure generation script
├── scripts/                        # End-to-end pipeline scripts (GRPO R1/R2, Step-DPO, Hard-20K, 4-Hop OOD)
└── report/
    ├── paper.pdf                   # Complete 10-page ICLR-style research report
    ├── main.tex & references.bib   # Full LaTeX source & vector figures
    └── figures/                    # Vector PDF plots
```

> **Note on large artifacts:** Model weights (`Qwen3-4B`, LoRA `.safetensors` >100 MB) and the 29K-step raw distilled SFT `.jsonl` corpora (~50 MB each) are excluded from git; they can be regenerated using `tools/distill/gen_distill_ds_v2.py` and `data/build_sft.py`. All Stage 2 curated hard pools, Stage 3 bifurcation Step-DPO pairs (`data/dpo_step_pairs.jsonl`), and Hard-3K / Hard-20K / Pure 4-Hop 1K benchmark seeds are directly included.

---

## Quick Start

### 1. Environment Setup

Requires **Python 3.10–3.12**, **Java 11+ / JDK 17** (`java` in `PATH`, needed by `textworld-express` via `py4j`), and a CUDA GPU (verified on a single **RTX 4090 24 GB**).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Evaluation (`run.py`)

```bash
python run.py \
  --model_dir /path/to/merged-qwen3-4b-dpo-v1 \
  --tasks sorting mapreader \
  --fold dev --start_seed 0 --num_games 1000 \
  --batch_size 128 --max_steps 10 --max_retries 2 \
  --enable_thinking --max_new_tokens 512 --temperature 0.0 --vote_n 1 \
  --dtype bf16 --backend vllm \
  --output_dir logs_repro/dev1000
```

### 3. Three-Stage Post-Training Pipeline

```bash
export MODEL_DIR="/path/to/Qwen3-4B"

# Stage 1: Distill concise CoT traces & run LoRA SFT (1 epoch)
python tools/distill/gen_distill_ds_v2.py sorting   --target 2000 --out-dir data/distill_v2
python tools/distill/gen_distill_ds_v2.py mapreader --target 2000 --out-dir data/distill_v2
python data/build_sft.py \
  --inputs data/distill_v2/sorting_ds.jsonl data/distill_v2/mapreader_ds.jsonl \
  --output data/sft_distill_v2_train.jsonl
python train/sft_train.py \
  --model_path "${MODEL_DIR}" \
  --data_path data/sft_distill_v2_train.jsonl \
  --output_dir checkpoints_repro/qwen3-4b-distill-v2 \
  --epochs 1 --batch_size 2 --grad_accum_steps 8 --lr 1e-4

# Stage 2: Two-round Hard-Example GRPO (vLLM sleep/wake + Schulman KL)
bash scripts/run_grpo_pipeline.sh
bash scripts/run_grpo_v2_pipeline.sh

# Stage 3: Bifurcation Step-DPO (799 pairs / 671 unique, ~10 min on RTX 4090) & LoRA merge
bash scripts/run_dpo_pipeline.sh
bash scripts/run_merge_and_eval.sh

# Large-scale stress test & zero-shot 4-hop OOD evaluation
bash scripts/run_hard20k_eval.sh
bash scripts/run_map4_ood_eval.sh
```

Core algorithmic reference implementations written from scratch can also be inspected or smoke-tested standalone:
- `train/sft.py`: Chat-template encoding, `-100` prompt loss masking with decode verification (`check_mask`), dynamic padding, and gradient accumulation.
- `train/GRPO.py`: Multi-turn on-policy rollout collection, token-level completion log-probs, zero-variance group skipping, and group-normalized policy updates.

---

## License

This project is released under the [MIT License](LICENSE).
