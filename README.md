<div align="center">

# CAPR

### Read the Trace, Steer the Path
**Trajectory-Aware Reinforcement Learning for Diffusion Language Models**

Cached-Amortized Path Refinement

[![Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E)](https://huggingface.co/collections/anantk/capr-checkpoints-6a1da89dcff89db09a7400ab)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Overview](#overview) | [Paper results](#paper-results) | [Checkpoints](#checkpoints) | [Quick start](#quick-start) | [Training](#training)

<img src="assets/capr-overview.svg" alt="CAPR: cache the denoising trace, branch and prune continuations, and learn with a block critic" width="100%">

</div>

## Overview

Diffusion language models leave a useful trace as they progressively reveal an
answer. **CAPR turns that trace into a learning signal**, reusing partial
trajectories instead of expanding a full rollout tree.

- **Cache and Steer:** summarize token confidence, entropy, and stability in a
  compact path state that guides denoising.
- **Branch and Prune:** fork sibling continuations from a shared prefix and
  concentrate computation on promising paths.
- **Block Critic:** distribute outcome rewards across decoding blocks and learn
  block-level advantages for policy optimization.
- **Self-distillation:** reuse successful trajectories as supervised targets.

The paper studies both dense **LLaDA-8B-Instruct** and sparse
**LLaDA-MoE-7B-A1B-Instruct** on four verifiable reasoning tasks.

## Paper results

The released task-specific checkpoints are the checkpoints used for the CAPR
results in *Read the Trace, Steer the Path: Trajectory-Aware Reinforcement
Learning for Diffusion Language Models*.

**Zero-shot deterministic pass@1 (%).** Each entry is **256 / 512 generated
tokens**. Decoding uses temperature 0, block length 32, and `L / 2` denoising steps.

| Backbone | 4x4 Sudoku | Countdown | GSM8K | MATH-500 |
|---|---:|---:|---:|---:|
| LLaDA-8B-Instruct + CAPR | 93.0 / 92.7 | 72.7 / 69.9 | 82.4 / 82.4 | 37.9 / 39.8 |
| LLaDA-MoE-7B-A1B-Instruct + CAPR | 84.8 / 81.0 | 68.8 / 72.7 | 79.4 / 77.5 | 41.6 / 50.4 |

Use the standard single-path evaluator for this protocol. The optional
multi-rollout CAPR search evaluator is a separate inference setting.

## Checkpoints

All eight releases are **PEFT LoRA adapters**, not standalone base models.
Each includes tokenizer assets and CAPR auxiliary state. Download only the
adapter for your task; obtain its base model separately.

| Task | LLaDA-8B-Instruct adapter | LLaDA-MoE-7B-A1B-Instruct adapter |
|---|---|---|
| 4x4 Sudoku | [Dense Sudoku](https://huggingface.co/anantk/llada_sudoku_adapter_capr) | [MoE Sudoku](https://huggingface.co/anantk/llada_moe_sudoku_adapter_capr) |
| Countdown | [Dense Countdown](https://huggingface.co/anantk/llada_countdown_adapter_capr) | [MoE Countdown](https://huggingface.co/anantk/llada_moe_countdown_adapter_capr) |
| GSM8K | [Dense GSM8K](https://huggingface.co/anantk/llada_gsm8k_adapter_capr) | [MoE GSM8K](https://huggingface.co/anantk/llada_moe_gsm8k_adapter_capr) |
| MATH-500 | [Dense MATH](https://huggingface.co/anantk/llada_math_adapter_capr) | [MoE MATH](https://huggingface.co/anantk/llada_moe_math_adapter_capr) |

**Base models:** [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct)
and [inclusionAI/LLaDA-MoE-7B-A1B-Instruct](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct).

## Quick start

### 1. Install

Training and inference target **Linux with NVIDIA CUDA GPUs**, Python 3.10, and
the research dependency versions in [requirements.txt](requirements.txt).
The paper reports training on 8 A100-80GB GPUs.

```bash
git clone https://github.com/infusion-zero-edit/CAPR.git
cd CAPR
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The upstream base models use custom modeling code. Review that code before
enabling `trust_remote_code`, and pin reviewed model revisions in deployments.
The code repository contains no tokens, model weights, or private experiment logs.

### 2. Evaluate a released checkpoint

From the repository root:

```bash
python scripts/run_eval.py --backbone llada --task gsm8k --length 256
python scripts/run_eval.py --backbone llada_moe --task gsm8k --length 512
```

The launcher selects the correct base, task adapter, and mask token:
`126336` for LLaDA and `156895` for LLaDA-MoE. It sets the paper's deterministic
decoding parameters and runs on one GPU by default.

```bash
# Inspect the exact command without loading a model.
python scripts/run_eval.py --backbone llada --task math --length 512 --dry-run

# Override the adapter with a downloaded checkpoint directory.
python scripts/run_eval.py --backbone llada --task gsm8k \
  --adapter /path/to/adapter --length 256 --batch-size 1 --limit 8
```

`--limit 8` is a smoke run, not the full benchmark. Sudoku and Countdown require
the original benchmark files described in [dataset/README.md](dataset/README.md).
The launcher sets the working directory expected by the supplied data loaders.
Use `--num-processes N` for multi-GPU inference; check distributed sampler
padding as explained in [docs/reproducibility.md](docs/reproducibility.md).

### 3. Score generations

```bash
python eval/parse_and_get_acc.py results/llada/gsm8k/gen256
python eval/parse_and_get_acc.py results/llada_moe/gsm8k/gen512
```

The scorer accepts a directory or individual JSON files. For Sudoku it prints
**cell accuracy and whole-puzzle exact match separately**; keep those metrics
distinct when reporting results.

## Training

The supplied source includes the CAPR trainer, reward functions, data loaders,
and optional search evaluator. Start with the portable
[GSM8K research configuration](configs/capr_gsm8k.yaml):

```bash
cd capr
accelerate launch --config_file ../configs/accelerate_zero2.yaml \
  capr_train.py --config ../configs/capr_gsm8k.yaml
```

For the MoE backbone, override both the base model and mask token:

```bash
accelerate launch --config_file ../configs/accelerate_zero2.yaml \
  capr_train.py --config ../configs/capr_gsm8k.yaml \
  --model_path inclusionAI/LLaDA-MoE-7B-A1B-Instruct \
  --mask_id 156895 --output_dir ../outputs/llada-moe-gsm8k
```

This is a portable starting configuration, not a reconstruction of every
historical experiment. The saved adapters record rank 128 and alpha 64; the
manuscript describes rank 64. Use each adapter's actual configuration when
loading it, and consult the [reproducibility notes](docs/reproducibility.md)
before launching new training experiments.

Released adapters contain policy weights, tokenizer files, `capr_state.json`,
and `td_value_head.pt`. They omit full policy optimizer partitions, RNG state,
and competence-anchor snapshots, so they are not exact full-state training
resume bundles.

## Repository guide

```text
capr/       Training entrypoint, configuration, policy trainer, rewards, data
eval/       Standard diffusion evaluation, optional CAPR search, answer parsers
configs/    Portable GSM8K example and DeepSpeed ZeRO-2 launcher configuration
scripts/    Paper-protocol evaluation launcher
dataset/    Benchmark data requirements; no datasets redistributed
docs/       Reproducibility, protocol, and local publication notes
assets/     Original CAPR method illustration
```

The implementation retains legacy internal names (`MetaState`, `DiffCon`,
`HTS`, and `DiSPO`) for compatibility with saved configurations. Their connection
to the paper is documented in [docs/reproducibility.md](docs/reproducibility.md).

## Paper and citation

**Read the Trace, Steer the Path: Trajectory-Aware Reinforcement Learning for
Diffusion Language Models.**
```
@article{khandelwal2026read,
  title={Read the Trace, Steer the Path: Trajectory-Aware Reinforcement Learning for Diffusion Language Models},
  author={Khandelwal, Anant and Gupta, Manish},
  journal={arXiv preprint arXiv:2606.04396},
  year={2026}
}
```
## Acknowledgements and license

CAPR builds on [d-TreeRPO](https://github.com/THU-BPM/d-TreeRPO),
[LLaDA](https://github.com/ML-GSAI/LLaDA),
[LLaDA-MoE](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct),
Hugging Face Transformers, TRL, PEFT, and Accelerate.

Original CAPR contributions and adapter releases are licensed under
[MIT](LICENSE). Upstream components and base models retain their own
licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
