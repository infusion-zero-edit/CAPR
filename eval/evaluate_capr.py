"""
CAPR (Cached-Amortized Path Refinement) Evaluation Script.

Unlike the d-TreeRPO evaluator which uses vanilla diffusion decoding,
this script re-implements the full CAPR generation pipeline at inference:

  1. MetaState GRU  (Mixer → Updater → Injector)
  2. DiffCon controller  (LS-MDP logit steering)
    3. HTS search  (oversample + prune by model-side quality)
  4. DiSPO trunk-and-branch  (logit-cache diversification)
    5. Single train-aligned final selection  (return one model-selected trajectory)

Usage:
    accelerate launch --num_processes 1 \
        evaluate_capr.py \
        --model_path /path/to/LLaDA-8B-Instruct \
        --checkpoint_path /path/to/checkpoint \
        --dataset sudoku \
        --output_dir eval_results/capr/sudoku \
    --gen_length 256 --block_length 32 --temperature 1.0 \
        --mask_id 126336
"""

import argparse
import ast
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, PreTrainedModel, BitsAndBytesConfig
from peft import PeftModel
from trl.data_utils import maybe_apply_chat_template
from datasets import load_dataset, Dataset
from accelerate import Accelerator
from accelerate.utils import gather_object


from torch import nn


# ======================================================================
#  0.  DiffusionValueHead  (loaded from checkpoint)
# ======================================================================

class DiffusionValueHead(nn.Module):
    """Difficulty-conditioned, token-aware value head for per-block value estimation.

    Combines three feature streams:
      1. Statistical (4D): [mean_hidden, std_hidden, frac_masked, block_progress]
      2. Difficulty (2D): [prompt_reward_mean, prompt_reward_std]
      3. Token-Aware (model_dim D): Pooled embeddings of tokens placed so far

    At eval time, the difficulty features are set to 0 (unknown) — the VH
    was trained to handle this via the noise injection during training.
    """

    def __init__(self, stat_dim: int = 6, model_dim: int = 0, hidden_dim: int = 128):
        super().__init__()
        self.stat_dim = stat_dim
        if model_dim > 0:
            self.emb_proj = nn.Sequential(
                nn.Linear(model_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.05),
            )
            combined_dim = hidden_dim + stat_dim
            with torch.no_grad():
                self.emb_proj[0].weight.mul_(0.01)
                self.emb_proj[0].bias.zero_()
        else:
            self.emb_proj = None
            combined_dim = stat_dim

        self.net = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, stat_features, emb_features=None):
        if self.emb_proj is not None and emb_features is not None:
            proj = self.emb_proj(emb_features)
            x = torch.cat([proj, stat_features], dim=-1)
        else:
            x = stat_features
        return self.net(x).squeeze(-1)


# Global value head — loaded once in main(), used by generation functions.
_VALUE_HEAD: Optional[DiffusionValueHead] = None


# ======================================================================
#  1.  Utility functions
# ======================================================================

def init_seed(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Match training: do NOT set deterministic=True or benchmark=False.
    # Training's set_random_seed() only sets manual seeds.
    # deterministic=True forces slower algorithms (~1.5-2× overhead).
    # benchmark=True lets cuDNN autotune for fixed-size inputs (denoising).
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def add_gumbel_noise(logits: torch.Tensor, temperature: float,
                     dtype=torch.float64) -> torch.Tensor:
    if temperature <= 0.0:
        return logits
    logits = logits.to(dtype)
    noise = torch.rand_like(logits, dtype=dtype)
    gumbel_noise = (-torch.log(noise.clamp_min(1e-9))) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index: torch.Tensor,
                            steps: int) -> torch.Tensor:
    if steps <= 0:
        return torch.zeros(mask_index.size(0), 0,
                           device=mask_index.device, dtype=torch.int64)
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = base.expand(-1, steps).clone()
    if (remainder > 0).any():
        idx = torch.arange(steps, device=mask_index.device)
        front_mask = idx.unsqueeze(0) < remainder
        num_transfer_tokens[front_mask] += 1
    return num_transfer_tokens.to(torch.int64)


# ======================================================================
#  2.  MetaState GRU  (Mixer → Updater → Injector)
# ======================================================================

def metastate_step(
    hidden: torch.Tensor,       # [mb, L]
    p: torch.Tensor,            # [mb, L, V]  softmax probs
    x0: torch.Tensor,           # [mb, L]  predicted clean tokens
    prev_x0: Optional[torch.Tensor],  # [mb, L]
    mask_index: torch.Tensor,   # [mb, L] bool
    gate_entropy_scale: float = 4.0,
    gate_stability_scale: float = 5.0,
    inject_scale: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Analytic GRU with no learnable parameters."""
    # Mixer
    entropy = -(p * (p + 1e-8).log()).sum(dim=-1)
    ent_max = entropy.max(dim=-1, keepdim=True).values.clamp_min(1e-8)
    ent_norm = entropy / ent_max
    confidence = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
    confidence_signed = 2.0 * confidence - 1.0
    stability = (
        (x0 == prev_x0).float()
        if prev_x0 is not None
        else torch.zeros_like(confidence)
    )
    certainty = confidence * (1.0 - ent_norm)
    # Updater
    r = torch.sigmoid(gate_entropy_scale * (0.5 - ent_norm))
    u = torch.sigmoid(gate_stability_scale * (((stability + certainty) * 0.5) - 0.5))
    evidence = confidence_signed * (0.5 + 0.5 * certainty)
    if prev_x0 is not None:
        evidence = evidence * (0.5 + 0.5 * stability)
    h_tilde = torch.tanh(r * hidden + (1.0 - r) * evidence)
    new_hidden = u * hidden + (1.0 - u) * h_tilde
    hidden_rms = new_hidden.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    new_hidden = new_hidden / hidden_rms.clamp_min(1.0)
    # Injector
    inject_gate = certainty * (0.5 + 0.5 * stability)
    inject_boost = inject_scale * new_hidden * inject_gate * mask_index.float()
    return new_hidden, inject_boost


# ======================================================================
#  3.  DiffCon controller  (LS-MDP logit steering)
# ======================================================================

def diffcon_control(
    logits: torch.Tensor,         # [mb, L, V]
    prev_x0: torch.Tensor,       # [mb, L]
    current_x0: torch.Tensor,    # [mb, L]
    current_confidence: torch.Tensor,  # [mb, L]
    metastate_hidden: torch.Tensor,  # [mb, L]
    mask_index: torch.Tensor,    # [mb, L] bool
    controller_scale: float = 1.0,
) -> torch.Tensor:
    """Boost logit of the stably-predicted token at each masked position."""
    lam = max(controller_scale, 1e-6)
    agreement = (current_x0 == prev_x0).float()
    signed_agreement = 2.0 * agreement - 1.0
    boost = (
        (metastate_hidden * current_confidence * signed_agreement / lam)
        * mask_index.float()
    ).unsqueeze(-1).to(logits.dtype)
    logits.scatter_add_(2, prev_x0.unsqueeze(-1).long(), boost)
    return logits


# ======================================================================
#  4.  CAPR denoising loop  (full inference pipeline)
# ======================================================================

@torch.no_grad()
def capr_denoise_loop(
    model: PreTrainedModel,
    x: torch.Tensor,                # [N_total, L]
    prompt_len: int,
    args: argparse.Namespace,
    B: int = 1,
    prev_x0: Optional[torch.Tensor] = None,
    metastate_hidden: Optional[torch.Tensor] = None,
    start_block: int = 0,
    start_step_in_block: int = 0,
    cache_logits_at_step: int = -1,
    enable_hts: bool = True,
    collect_block_features: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor],
           int, Optional[Dict], Optional[Dict]]:
    """
    Full CAPR denoising with MetaState + DiffCon + Value-Head features.

    Returns (x, prev_x0, metastate_hidden, N_active, dispo_cache, block_data).
    """
    device = x.device
    # Force bfloat16 for Gumbel noise compute dtype.
    # PeftModel.dtype returns float32 (LoRA adapter default), but training
    # uses bfloat16 (bnb_4bit_compute_dtype). Float32 Gumbel noise on
    # [batch, seq_len, 126K] is 2× slower and 2× more memory, 128× per gen.
    dtype = torch.bfloat16
    N_total = x.shape[0]
    N_active = N_total // B
    seq_len = x.shape[1]
    gen_length = seq_len - prompt_len

    block_length = args.block_length
    steps = args.diffusion_steps
    temperature = args.temperature
    cfg_scale = args.cfg_scale
    remasking = args.remasking
    mask_id = args.mask_id
    gen_batch = getattr(args, 'gen_batch_size', N_total)

    num_blocks = gen_length // block_length
    steps_per_block = max(1, steps // num_blocks)

    if args.use_ar_training:
        pos_pri_base = (
            torch.arange(seq_len, 0, -1, device=device, dtype=torch.float32)
            / seq_len
        )
    else:
        pos_pri_base = None

    # MetaState hidden
    if metastate_hidden is None and args.use_metastate:
        metastate_hidden = torch.zeros(N_total, seq_len, device=device)

    prompt_index_vec = torch.zeros(seq_len, dtype=torch.bool, device=device)
    prompt_index_vec[:prompt_len] = True

    # Block-level features for Value Head scoring
    td_block_features: List[torch.Tensor] = []    # per-block [N_total, 6]
    td_block_embs: List[torch.Tensor] = []         # per-block [N_total, model_dim]

    dispo_cache: Optional[Dict] = None
    global_step_counter = start_block * steps_per_block + start_step_in_block

    # --- HTS prune schedule (optional: oversample then prune) ---
    hts_prune_blocks: Dict[int, int] = {}
    if enable_hts and args.use_hts:
        for frac in [args.hts_prune_frac_1, args.hts_prune_frac_2]:
            blk = int(frac * num_blocks)
            if 0 < blk < num_blocks:
                target = max(1, int(N_active * args.hts_keep_ratio))
                hts_prune_blocks[blk] = target

    for num_block in range(start_block, num_blocks):
        # --- HTS: prune at block boundary ---
        if num_block in hts_prune_blocks and metastate_hidden is not None:
            target_N = hts_prune_blocks[num_block]
            if target_N < N_active:
                if not (_VALUE_HEAD is not None and collect_block_features and td_block_features):
                    raise RuntimeError(
                        "Value Head features unavailable during HTS pruning. "
                        "Train-aligned eval requires td_value_head.pt and collected block features."
                    )
                quality = _VALUE_HEAD(
                    td_block_features[-1],
                    emb_features=(
                        td_block_embs[-1] if td_block_embs else None
                    ),
                )
                keep_indices = []
                for b in range(B):
                    start = b * N_active
                    group_q = quality[start: start + N_active]
                    _, top_idx = torch.topk(group_q, k=target_N)
                    keep_indices.append(start + top_idx)
                keep_idx = torch.cat(keep_indices).to(device)
                x = x[keep_idx]
                metastate_hidden = metastate_hidden[keep_idx]
                if prev_x0 is not None:
                    prev_x0 = prev_x0[keep_idx]
                N_active = target_N
                N_total = B * N_active
                # Filter accumulated block data to surviving trajectories
                if collect_block_features and td_block_features:
                    td_block_features = [f[keep_idx] for f in td_block_features]
                    if td_block_embs:
                        td_block_embs = [e[keep_idx] for e in td_block_embs]
                # Update remaining prune points
                for blk_idx in list(hts_prune_blocks.keys()):
                    if blk_idx > num_block:
                        hts_prune_blocks[blk_idx] = max(
                            1, int(N_active * args.hts_keep_ratio)
                        )

        blk_start = prompt_len + num_block * block_length
        blk_end = prompt_len + (num_block + 1) * block_length

        first_step = start_step_in_block if num_block == start_block else 0
        steps_remaining = steps_per_block - first_step

        # Collect block-level features for Value Head
        if collect_block_features and metastate_hidden is not None:
            _blk_h = metastate_hidden[:, blk_start:blk_end]
            _blk_mask = (x[:, blk_start:blk_end] == mask_id)
            _td_feat = torch.stack([
                _blk_h.mean(dim=-1),
                _blk_h.std(dim=-1).clamp_min(1e-8),
                _blk_mask.float().mean(dim=-1),
                torch.full((x.shape[0],),
                           num_block / max(1, num_blocks - 1),
                           device=device, dtype=torch.float32),
                # Difficulty features: zero at eval (no reward stats)
                torch.zeros(x.shape[0], device=device, dtype=torch.float32),
                torch.zeros(x.shape[0], device=device, dtype=torch.float32),
            ], dim=-1)  # [N_total, 6]
            td_block_features.append(_td_feat)
            # Token-aware: pooled embeddings of placed tokens in this block
            _blk_tokens = x[:, blk_start:blk_end]
            _blk_placed = (_blk_tokens != mask_id).unsqueeze(-1).float()
            _blk_embs = model.get_input_embeddings()(_blk_tokens).float()
            _emb_sum = (_blk_embs * _blk_placed).sum(dim=1)
            _emb_count = _blk_placed.sum(dim=1).clamp_min(1.0)
            td_block_embs.append(_emb_sum / _emb_count)
            del _blk_embs

        block_mask_index = x[:, blk_start:blk_end] == mask_id
        if not block_mask_index.any():
            global_step_counter += steps_remaining
            continue

        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_remaining)

        # Single mini-batch fast path: skip clone when all seqs fit in
        # one forward, since new_prev_x0 is fully overwritten.
        _single_mb = gen_batch >= N_total

        with torch.amp.autocast('cuda', enabled=True):
            for step_offset in range(steps_remaining):
                capture_now = (
                    cache_logits_at_step >= 0
                    and global_step_counter == cache_logits_at_step
                    and dispo_cache is None
                )

                if _single_mb and prev_x0 is not None:
                    new_prev_x0 = prev_x0
                elif prev_x0 is not None:
                    new_prev_x0 = prev_x0.clone()
                else:
                    new_prev_x0 = torch.zeros_like(x)

                dispo_logits_parts = []
                x_pre_transfer = x.clone() if capture_now else None

                for bs in range(0, N_total, gen_batch):
                    be = min(bs + gen_batch, N_total)
                    x_b = x[bs:be]
                    mask_idx_b = x_b == mask_id

                    # Model forward
                    if cfg_scale > 0.0:
                        un_x = x_b.clone()
                        un_x[prompt_index_vec.unsqueeze(0).expand_as(x_b)] = mask_id
                        logits = model(torch.cat([x_b, un_x], 0)).logits
                        logits, un_logits = torch.chunk(logits, 2, dim=0)
                        logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                    else:
                        logits = model(x_b).logits

                    # DiSPO cache
                    if capture_now:
                        dispo_logits_parts.append(logits.clone().half())

                    # Shared softmax
                    p_full = F.softmax(logits.float(), dim=-1)

                    # MetaState
                    inject_boost = None
                    x0_pre = torch.argmax(logits, dim=-1)
                    conf_pre = torch.gather(
                        p_full, -1, x0_pre.unsqueeze(-1)
                    ).squeeze(-1)
                    if args.use_metastate and metastate_hidden is not None:
                        batch_prev = prev_x0[bs:be] if prev_x0 is not None else None
                        metastate_hidden[bs:be], inject_boost = metastate_step(
                            hidden=metastate_hidden[bs:be],
                            p=p_full,
                            x0=x0_pre,
                            prev_x0=batch_prev,
                            mask_index=mask_idx_b,
                            gate_entropy_scale=args.metastate_gate_entropy_scale,
                            gate_stability_scale=args.metastate_gate_stability_scale,
                            inject_scale=args.metastate_inject_scale,
                        )

                    # DiffCon controller
                    if (
                        args.use_diffcon
                        and args.diffcon_controller_scale > 0
                        and prev_x0 is not None
                        and metastate_hidden is not None
                    ):
                        logits = diffcon_control(
                            logits=logits,
                            prev_x0=prev_x0[bs:be],
                            current_x0=x0_pre,
                            current_confidence=conf_pre,
                            metastate_hidden=metastate_hidden[bs:be],
                            mask_index=mask_idx_b,
                            controller_scale=args.diffcon_controller_scale,
                        )
                    if args.use_metastate:
                        del x0_pre

                    # Sample tokens
                    logits_noisy = add_gumbel_noise(logits, temperature, dtype)
                    x0 = torch.argmax(logits_noisy, dim=-1)
                    del logits_noisy

                    # Confidence
                    if remasking == "low_confidence":
                        x0_p = torch.gather(
                            p_full, -1, x0.unsqueeze(-1)
                        ).squeeze(-1)
                    elif remasking == "random":
                        x0_p = torch.rand(x0.shape, device=device, dtype=torch.float32)
                    else:
                        raise NotImplementedError(remasking)
                    del p_full

                    # Inject boost
                    if inject_boost is not None:
                        x0_p = x0_p + inject_boost

                    if pos_pri_base is not None:
                        blend = args.ar_blend_ratio
                        x0_p = (1.0 - blend) * x0_p + blend * pos_pri_base.unsqueeze(0)

                    x0_p[:, blk_end:] = -np.inf

                    x0 = torch.where(mask_idx_b, x0, x_b)
                    confidence = torch.where(mask_idx_b, x0_p, -torch.inf)

                    # Vectorised top-k transfer
                    mb = be - bs
                    tfer_k = num_transfer_tokens[bs:be, step_offset]
                    max_k = int(tfer_k.max().item())
                    if max_k > 0:
                        max_k = min(max_k, confidence.shape[1])
                        _, top_indices = torch.topk(confidence, k=max_k, dim=1)
                        col_idx = torch.arange(max_k, device=device).unsqueeze(0).expand(mb, -1)
                        keep = col_idx < tfer_k.unsqueeze(1)
                        transfer = torch.zeros(mb, seq_len, dtype=torch.bool, device=device)
                        transfer.scatter_(1, top_indices * keep, keep)
                        transfer &= mask_idx_b
                        x[bs:be] = torch.where(transfer, x0, x_b)

                    new_prev_x0[bs:be] = x0
                    del logits, x0, x0_p, confidence

                # DiSPO cache
                if capture_now and dispo_logits_parts:
                    dispo_cache = {
                        "logits": torch.cat(dispo_logits_parts, dim=0),
                        "x": x_pre_transfer,
                        "prev_x0": prev_x0.clone() if prev_x0 is not None else None,
                        "metastate_hidden": (
                            metastate_hidden.clone()
                            if metastate_hidden is not None else None
                        ),
                        "block_idx": num_block,
                        "step_in_block": first_step + step_offset,
                        "N_at_cache": N_active,
                    }

                prev_x0 = new_prev_x0
                global_step_counter += 1

    # Finalize block data
    block_data = None
    if collect_block_features and td_block_features:
        block_data = {
            "block_features": torch.stack(td_block_features, dim=1),  # [N, T, 6]
            "block_emb_features": (
                torch.stack(td_block_embs, dim=1) if td_block_embs else None
            ),  # [N, T, D] or None
        }

    return x, prev_x0, metastate_hidden, N_active, dispo_cache, block_data


# ======================================================================
#  5.  DiSPO branch generation
# ======================================================================

@torch.no_grad()
def dispo_generate_branches(
    model: PreTrainedModel,
    dispo_cache: Dict,
    B: int,
    N_trunk_final: int,
    N_branch: int,
    prompt_len: int,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Generate branch completions from cached trunk logits."""
    device = dispo_cache["x"].device
    seq_len = dispo_cache["x"].shape[1]
    mask_id = args.mask_id
    temperature = args.temperature
    remasking = args.remasking
    dtype = torch.bfloat16  # Match training compute dtype (not PeftModel.dtype which is float32)

    N_cache = dispo_cache["N_at_cache"]
    cached_logits = dispo_cache["logits"].float()
    cached_x = dispo_cache["x"]
    cached_prev = dispo_cache["prev_x0"]
    cached_hidden = dispo_cache["metastate_hidden"]
    block_idx = dispo_cache["block_idx"]
    step_in_block = dispo_cache["step_in_block"]

    # Build branch starting states
    branch_x = torch.zeros(B * N_branch, seq_len, dtype=torch.long, device=device)
    branch_hidden = (
        torch.zeros(B * N_branch, seq_len, device=device)
        if cached_hidden is not None else None
    )
    branch_prev = (
        torch.zeros(B * N_branch, seq_len, dtype=torch.long, device=device)
        if cached_prev is not None else None
    )
    branch_logits = torch.zeros(
        B * N_branch, seq_len, cached_logits.shape[2],
        dtype=torch.float32, device=device,
    )

    for b in range(B):
        for r in range(N_branch):
            idx_out = b * N_branch + r
            idx_src = b * N_cache + (r % N_cache)
            branch_x[idx_out] = cached_x[idx_src]
            branch_logits[idx_out] = cached_logits[idx_src]
            if branch_hidden is not None:
                branch_hidden[idx_out] = cached_hidden[idx_src]
            if branch_prev is not None:
                branch_prev[idx_out] = cached_prev[idx_src]

    # Resample from cached logits with fresh Gumbel noise
    mask_idx = branch_x == mask_id
    fresh_noisy = add_gumbel_noise(branch_logits, temperature, dtype)
    new_x0 = torch.argmax(fresh_noisy, dim=-1)
    del fresh_noisy

    if remasking == "low_confidence":
        p = F.softmax(branch_logits.to(dtype), dim=-1)
        x0_p = torch.gather(p, -1, new_x0.unsqueeze(-1)).squeeze(-1)
    elif remasking == "random":
        x0_p = torch.rand(new_x0.shape, device=device)
    else:
        raise NotImplementedError(remasking)

    # MetaState inject at branch step
    if branch_hidden is not None and args.use_metastate:
        inject_boost = args.metastate_inject_scale * branch_hidden
        x0_p = x0_p + inject_boost * mask_idx.float()

    if args.use_ar_training:
        pos_pri = (
            torch.arange(seq_len, 0, -1, device=device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(B * N_branch, -1)
            / seq_len
        )
        blend = args.ar_blend_ratio
        x0_p = (1.0 - blend) * x0_p + blend * pos_pri

    # Block boundary
    gen_length = seq_len - prompt_len
    blk_end = prompt_len + (block_idx + 1) * args.block_length
    x0_p[:, blk_end:] = -np.inf

    new_x0 = torch.where(mask_idx, new_x0, branch_x)
    confidence = torch.where(mask_idx, x0_p, -torch.inf)

    # Transfer tokens
    block_start = prompt_len + block_idx * args.block_length
    block_mask = branch_x[:, block_start:blk_end] == mask_id
    steps_per_block = max(1, args.diffusion_steps // max(1, gen_length // args.block_length))
    remaining_steps = steps_per_block - step_in_block
    budget_schedule = get_num_transfer_tokens(block_mask, max(1, remaining_steps))
    for j in range(confidence.shape[0]):
        k = int(budget_schedule[j, 0].item())
        if k <= 0:
            continue
        k = min(k, int(mask_idx[j].sum().item()))
        if k > 0:
            _, sel = torch.topk(confidence[j], k=k)
            transfer_j = torch.zeros(seq_len, dtype=torch.bool, device=device)
            transfer_j[sel] = True
            branch_x[j] = torch.where(transfer_j, new_x0[j], branch_x[j])

    del branch_logits, cached_logits, new_x0, confidence, x0_p

    # Continue denoising from step+1 onwards
    # HTS must be DISABLED for branches — branches should not be pruned,
    # since the caller expects exactly B*N_branch completions back.
    branch_x, _, branch_hidden, _, _, _ = capr_denoise_loop(
        model=model,
        x=branch_x,
        prompt_len=prompt_len,
        args=args,
        B=B,
        prev_x0=branch_prev,
        metastate_hidden=branch_hidden,
        start_block=block_idx,
        start_step_in_block=step_in_block + 1,
        cache_logits_at_step=-1,
        enable_hts=False,
    )

    return branch_x, branch_hidden  # [B*N_branch, seq_len], [B*N_branch, seq_len]


@torch.no_grad()
def score_final_trajectories(
    model: PreTrainedModel,
    x: torch.Tensor,
    metastate_hidden: Optional[torch.Tensor],
    prompt_len: int,
    args: argparse.Namespace,
) -> torch.Tensor:
    """Score completed trajectories using only model-side signals."""
    if _VALUE_HEAD is None:
        raise RuntimeError(
            "Value Head is required for final trajectory selection in train-aligned eval."
        )
    if metastate_hidden is None:
        raise RuntimeError(
            "MetaState hidden states are unavailable for final Value Head scoring."
        )

    device = x.device

    blk_start = prompt_len + max(0, args.gen_length - args.block_length)
    blk_end = prompt_len + args.gen_length
    blk_hidden = metastate_hidden[:, blk_start:blk_end]

    blk_tokens = x[:, blk_start:blk_end]
    blk_mask = (blk_tokens == args.mask_id)
    td_feat = torch.stack([
        blk_hidden.mean(dim=-1),
        blk_hidden.std(dim=-1).clamp_min(1e-8),
        blk_mask.float().mean(dim=-1),
        torch.ones(x.shape[0], device=device, dtype=torch.float32),
        torch.zeros(x.shape[0], device=device, dtype=torch.float32),
        torch.zeros(x.shape[0], device=device, dtype=torch.float32),
    ], dim=-1)
    blk_placed = (~blk_mask).unsqueeze(-1).float()
    blk_embs = model.get_input_embeddings()(blk_tokens).float()
    emb_sum = (blk_embs * blk_placed).sum(dim=1)
    emb_count = blk_placed.sum(dim=1).clamp_min(1.0)
    emb_feat = emb_sum / emb_count
    return _VALUE_HEAD(td_feat, emb_features=emb_feat)


# ======================================================================
#  6.  Full CAPR generation  (trunk + branches + best-of-N)
# ======================================================================

@torch.no_grad()
def capr_generate(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,     # [B, prompt_len]
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate completions using the full CAPR pipeline.

    Returns:
        best_x: [B, seq_len]            — best completion per prompt
                           selected by Value Head score
        N_total: int                    — total searched trajectories per prompt
        best_scores: [B]                — Value Head score of selected trajectory
        all_x: [B, N_total, seq_len]    — all searched trajectories per prompt
        all_scores: [B, N_total]        — Value Head scores for all trajectories
    """
    B = prompt_ids.shape[0]
    N = args.num_rollouts
    device = prompt_ids.device
    mask_id = args.mask_id
    prompt_len = prompt_ids.shape[1]
    gen_length = args.gen_length
    seq_len = prompt_len + gen_length

    # Trunk / branch split
    if args.use_dispo:
        N_branch = max(1, int(N * args.dispo_branch_fraction))
        N_trunk = N - N_branch
    else:
        N_trunk = N
        N_branch = 0

    # HTS: oversample trunks
    if args.use_hts:
        N_trunk_init = max(N_trunk, int(math.ceil(N_trunk * args.hts_oversample_ratio)))
    else:
        N_trunk_init = N_trunk

    # DiSPO timing
    num_blocks = gen_length // args.block_length
    steps_per_block = max(1, args.diffusion_steps // num_blocks)
    total_steps = num_blocks * steps_per_block
    cache_step = (
        int(total_steps * args.dispo_branch_step_frac)
        if args.use_dispo and N_branch > 0 else -1
    )

    # Phase 1: Trunk rollouts
    trunk_x = torch.full(
        (B * N_trunk_init, seq_len), mask_id, dtype=torch.long, device=device
    )
    trunk_x[:, :prompt_len] = prompt_ids.repeat_interleave(N_trunk_init, dim=0)

    _collect = (_VALUE_HEAD is not None)
    trunk_x, _, trunk_hidden, N_trunk_final, dispo_cache, _ = capr_denoise_loop(
        model=model,
        x=trunk_x,
        prompt_len=prompt_len,
        args=args,
        B=B,
        cache_logits_at_step=cache_step,
        collect_block_features=_collect,
    )

    # Phase 2: DiSPO branches
    branch_x = None
    branch_hidden = None
    if args.use_dispo and N_branch > 0 and dispo_cache is not None:
        branch_x, branch_hidden = dispo_generate_branches(
            model=model,
            dispo_cache=dispo_cache,
            B=B,
            N_trunk_final=N_trunk_final,
            N_branch=N_branch,
            prompt_len=prompt_len,
            args=args,
        )
        del dispo_cache

    if branch_x is not None:
        N_total = N_trunk_final + N_branch
    else:
        N_total = N_trunk_final

    trunk_scores = score_final_trajectories(
        model=model,
        x=trunk_x,
        metastate_hidden=trunk_hidden,
        prompt_len=prompt_len,
        args=args,
    )
    if branch_x is not None:
        branch_scores = score_final_trajectories(
            model=model,
            x=branch_x,
            metastate_hidden=branch_hidden,
            prompt_len=prompt_len,
            args=args,
        )
    else:
        branch_scores = None

    all_x = torch.zeros(B, N_total, seq_len, dtype=torch.long, device=device)
    all_scores = torch.empty(B, N_total, dtype=trunk_scores.dtype, device=device)
    for b in range(B):
        trunk_start = b * N_trunk_final
        trunk_slice = trunk_scores[trunk_start:trunk_start + N_trunk_final]
        all_x[b, :N_trunk_final] = trunk_x[trunk_start:trunk_start + N_trunk_final]
        all_scores[b, :N_trunk_final] = trunk_slice

        if branch_x is not None:
            branch_start = b * N_branch
            branch_slice = branch_scores[branch_start:branch_start + N_branch]
            all_x[b, N_trunk_final:] = branch_x[branch_start:branch_start + N_branch]
            all_scores[b, N_trunk_final:] = branch_slice

    best_indices = torch.argmax(all_scores, dim=1)
    batch_indices = torch.arange(B, device=device)
    best_x = all_x[batch_indices, best_indices]
    best_scores = all_scores[batch_indices, best_indices]

    return best_x, N_total, best_scores, all_x, all_scores


# ======================================================================
#  8.  Answer parsers  (task-specific)
# ======================================================================

import re

def parse_sudoku_answer(text: str) -> Optional[str]:
    """Extract 16-digit sudoku solution from generated text.

    Handles many output formats:
      - Single 16-digit string in <answer>
      - Multi-line grid rows (4 lines of 4 digits each) in <answer>
      - Digits scattered across lines with whitespace
      - Grid patterns inside <reasoning> as fallback
    """
    # --- Strategy 1: Extract from <answer> block ---
    answer_match = re.search(r"<answer>(.*?)(?:</answer>|<\|eot_id\|>|<\|endoftext\|>|$)", text, re.DOTALL)
    if answer_match:
        answer_content = answer_match.group(1).strip()

        # 1a: Strip all non-digits and check if we get 16
        digits_only = re.sub(r'[^0-9]', '', answer_content)
        if len(digits_only) >= 16:
            return digits_only[:16]

        # 1b: Concatenate lines that are purely digits (grid rows)
        lines = answer_content.strip().split('\n')
        grid_digits = ''
        for line in lines:
            line_d = re.sub(r'[^0-9]', '', line.strip())
            if line_d:  # has digits
                grid_digits += line_d
        if len(grid_digits) >= 16:
            return grid_digits[:16]

    # --- Strategy 2: Look for 16-digit string anywhere ---
    m16 = re.search(r'(\d{16})', text)
    if m16:
        return m16.group(1)

    # --- Strategy 3: Concatenate 4 consecutive lines of 4 digits (grid rows) ---
    # Search in reverse (last grid in text is most likely the final answer)
    lines = text.split('\n')
    for start in range(len(lines) - 3, -1, -1):
        grid = []
        for j in range(4):
            line_digits = re.sub(r'[^0-9]', '', lines[start + j])
            if len(line_digits) == 4:
                grid.append(line_digits)
            else:
                break
        if len(grid) == 4:
            return ''.join(grid)

    # --- Strategy 4: Grab all digits from answer area ---
    if answer_match:
        digits_only = re.sub(r'[^0-9]', '', answer_match.group(1))
        if len(digits_only) >= 16:
            return digits_only[:16]

    return None


def parse_gsm_answer(text: str) -> Optional[str]:
    """Extract numeric answer from GSM8K format."""
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_match:
        content = answer_match.group(1).strip()
        # Look for boxed
        if "\\boxed{" in content:
            try:
                from parser_helper import last_boxed_only_string, remove_boxed
                boxed = last_boxed_only_string(content)
                if boxed:
                    return remove_boxed(boxed)
            except:
                pass
        # Plain numeric
        cleaned = re.sub(r'\\text(?:normal)?\{.*?\}', '', content)
        cleaned = cleaned.replace(',', '').strip()
        match = re.search(r"[-+]?\d*\.?\d+", cleaned)
        if match:
            return match.group(0)
    # Fallback: last boxed in full text
    try:
        from parser_helper import last_boxed_only_string, remove_boxed
        boxed = last_boxed_only_string(text)
        if boxed:
            result = remove_boxed(boxed)
            cleaned = re.sub(r'\\text(?:normal)?\{.*?\}', '', str(result))
            cleaned = cleaned.replace(',', '').strip()
            match = re.search(r"[-+]?\d*\.?\d+", cleaned)
            if match:
                return match.group(0)
    except:
        pass
    return None


def parse_math_answer(text: str) -> Optional[str]:
    """Extract math answer from MATH format."""
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_match:
        content = answer_match.group(1).strip()
        try:
            from parser_helper import last_boxed_only_string, remove_boxed
            boxed = last_boxed_only_string(content)
            if boxed:
                return remove_boxed(boxed)
        except:
            pass
    try:
        from parser_helper import last_boxed_only_string, remove_boxed
        boxed = last_boxed_only_string(text)
        if boxed:
            return remove_boxed(boxed)
    except:
        pass
    return None


def parse_countdown_answer(text: str) -> Optional[str]:
    """Extract arithmetic expression from countdown format."""
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    equation = answer_match.group(1).strip() if answer_match else text.strip()
    # Clean up
    equation = equation.replace(r"\div", "/").replace(r"\times", "*").replace(r"\cdot", "*")
    if "=" in equation:
        parts = [p.strip() for p in equation.split("=")]
        parts = [p for p in parts if p and re.fullmatch(r"[0-9+\-*/().\s]+", p)]
        equation = parts[0] if parts else ""
    if re.fullmatch(r"[0-9+\-*/().\s]+", equation or ""):
        return equation
    return None


def extract_answer_sudoku(text: str) -> Optional[str]:
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not answer_match:
        return None
    digits = "".join(char for char in answer_match.group(1).strip() if char.isdigit())
    return digits or None


def _valid_digits_score(solution_str: str) -> float:
    if not solution_str or len(solution_str) < 16:
        return 0.0
    valid = sum(1 for char in solution_str[:16] if char in "1234")
    return valid / 16.0


def _given_preservation_score(solution_str: str, puzzle: str) -> float:
    if not solution_str or len(solution_str) < 16:
        return 0.0
    given_indices = [index for index in range(16) if puzzle[index] != "0"]
    if not given_indices:
        return 1.0
    preserved = sum(1 for index in given_indices if solution_str[index] == puzzle[index])
    return preserved / len(given_indices)


def _candidate_aware_cell_score(solution_str: str, ground_truth: str, puzzle: str) -> float:
    if not solution_str or len(solution_str) < 16:
        return 0.0

    empty_indices = [index for index in range(16) if puzzle[index] == "0"]
    if not empty_indices:
        return 1.0

    given_in_row = [set() for _ in range(4)]
    given_in_col = [set() for _ in range(4)]
    given_in_box = [set() for _ in range(4)]
    for index in range(16):
        if puzzle[index] == "0":
            continue
        digit = puzzle[index]
        row_index, col_index = divmod(index, 4)
        given_in_row[row_index].add(digit)
        given_in_col[col_index].add(digit)
        given_in_box[(row_index // 2) * 2 + col_index // 2].add(digit)

    total = 0.0
    for index in empty_indices:
        pred = solution_str[index]
        if pred == ground_truth[index]:
            total += 1.0
            continue
        if pred not in "1234":
            continue
        row_index, col_index = divmod(index, 4)
        box_index = (row_index // 2) * 2 + col_index // 2
        if (
            pred not in given_in_row[row_index]
            and pred not in given_in_col[col_index]
            and pred not in given_in_box[box_index]
        ):
            total += 0.25

    return total / len(empty_indices)


def _constraint_satisfaction_score_4x4(solution_str: str) -> float:
    target = {1, 2, 3, 4}
    try:
        grid = [int(char) for char in solution_str[:16]]
    except (TypeError, ValueError):
        return 0.0

    if len(grid) < 16:
        return 0.0

    def _unit_score(values: List[int]) -> float:
        present = set(values) & target
        if present == target:
            return 1.0
        if len(present) >= 3:
            return 0.5
        if len(present) >= 2:
            return 0.2
        return 0.0

    total = 0.0
    for row_index in range(4):
        total += _unit_score(grid[row_index * 4:(row_index + 1) * 4])
    for col_index in range(4):
        total += _unit_score(grid[col_index::4])
    for box_row in (0, 2):
        for box_col in (0, 2):
            box = [grid[row * 4 + col] for row in range(box_row, box_row + 2) for col in range(box_col, box_col + 2)]
            total += _unit_score(box)
    return total / 12.0


def _degeneracy_penalty_4x4(solution_str: str) -> float:
    try:
        grid = [int(char) for char in solution_str[:16]]
    except (TypeError, ValueError):
        return 1.0

    counts = [0] * 5
    for digit in grid:
        if 1 <= digit <= 4:
            counts[digit] += 1
    freq_deviation = sum(abs(counts[digit] - 4) for digit in range(1, 5))
    freq_penalty = freq_deviation / 24.0

    rows = [tuple(grid[row * 4:(row + 1) * 4]) for row in range(4)]
    cols = [tuple(grid[col::4]) for col in range(4)]
    row_repeat = 1.0 - (len(set(rows)) - 1) / 3.0
    col_repeat = 1.0 - (len(set(cols)) - 1) / 3.0
    struct_penalty = max(row_repeat, col_repeat)
    return max(freq_penalty, struct_penalty)


def validate_sudoku_solution(solution_str: Optional[str], ground_truth: str, puzzle: str) -> float:
    if solution_str is None or len(solution_str) == 0:
        return 0.0

    if len(solution_str) < 16:
        solution_str = solution_str + "0" * (16 - len(solution_str))
    elif len(solution_str) > 16:
        solution_str = solution_str[:16]

    fmt_score = _valid_digits_score(solution_str)
    given_score = _given_preservation_score(solution_str, puzzle)
    constraint_raw = _constraint_satisfaction_score_4x4(solution_str)
    degeneracy = _degeneracy_penalty_4x4(solution_str)
    constraint_score = max(0.0, constraint_raw - 0.6 * degeneracy)
    cell_score = _candidate_aware_cell_score(solution_str, ground_truth, puzzle)

    target = {1, 2, 3, 4}
    try:
        grid = [int(char) for char in solution_str[:16]]
    except (TypeError, ValueError):
        grid = [0] * 16
    complete_units = 0
    for row_index in range(4):
        if set(grid[row_index * 4:(row_index + 1) * 4]) == target:
            complete_units += 1
    for col_index in range(4):
        if set(grid[col_index::4]) == target:
            complete_units += 1
    for box_row in (0, 2):
        for box_col in (0, 2):
            box = {grid[row * 4 + col] for row in range(box_row, box_row + 2) for col in range(box_col, box_col + 2)}
            if box == target:
                complete_units += 1
    unit_bonus = complete_units / 12.0

    return (
        0.05 * fmt_score
        + 0.10 * given_score
        + 0.20 * constraint_score
        + 0.55 * cell_score
        + 0.10 * unit_bonus
    )


def parse_countdown_question(question: str) -> Tuple[List[int], Optional[int]]:
    numbers_match = re.search(r"Numbers:\s*\[(.*?)\]", question, re.IGNORECASE)
    target_match = re.search(r"Target:\s*(-?\d+)", question, re.IGNORECASE)
    numbers = []
    if numbers_match:
        numbers = [int(num.strip()) for num in numbers_match.group(1).split(",") if num.strip()]
    target = int(target_match.group(1)) if target_match else None
    return numbers, target


def safe_eval_countdown(expression: str) -> Optional[float]:
    allowed_ops = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.FloorDiv: lambda left, right: left // right,
        ast.UAdd: lambda value: value,
        ast.USub: lambda value: -value,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Num):
            return float(node.n)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported expression")

    try:
        tree = ast.parse(expression, mode="eval")
        return _eval(tree)
    except Exception:
        return None


def countdown_uses_exact_numbers_once(expression: str, available_numbers: List[int]) -> bool:
    try:
        numbers_in_expr = [int(num) for num in re.findall(r"\d+", expression)]
    except Exception:
        return False
    return sorted(numbers_in_expr) == sorted(available_numbers)


def score_completion(
    dataset: str,
    generated_text: str,
    ground_truth: str,
    question: str,
) -> Dict[str, Any]:
    parsed = TASK_PARSERS[dataset](generated_text)
    exact = False
    task_score = 0.0

    if dataset == "sudoku":
        sudoku_answer = extract_answer_sudoku(generated_text) or parsed
        task_score = validate_sudoku_solution(sudoku_answer, ground_truth, question)
        exact = sudoku_answer is not None and sudoku_answer[:16] == ground_truth[:16]
        parsed = sudoku_answer
    elif dataset == "gsm8k":
        try:
            from parser_helper import is_num_equiv
            exact = parsed is not None and is_num_equiv(parsed, ground_truth)
        except Exception:
            exact = parsed is not None and str(parsed).strip() == str(ground_truth).strip()
        task_score = 1.0 if exact else 0.0
    elif dataset == "math":
        try:
            from parser_helper import is_equiv
            exact = parsed is not None and is_equiv(parsed, ground_truth)
        except Exception:
            exact = parsed is not None and str(parsed).strip() == str(ground_truth).strip()
        task_score = 1.0 if exact else 0.0
    elif dataset == "countdown":
        numbers, target = parse_countdown_question(question)
        if parsed and target is not None and countdown_uses_exact_numbers_once(parsed, numbers):
            result = safe_eval_countdown(parsed)
            exact = result is not None and abs(result - target) < 1e-5
        task_score = 1.0 if exact else 0.0

    return {
        "parsed": parsed,
        "exact": exact,
        "task_score": float(task_score),
    }


TASK_PARSERS = {
    "sudoku": parse_sudoku_answer,
    "gsm8k": parse_gsm_answer,
    "math": parse_math_answer,
    "countdown": parse_countdown_answer,
}


# ======================================================================
#  9.  Dataset loading  (reused from d-TreeRPO evaluator)
# ======================================================================

SYSTEM_PROMPT = "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>"

SUDOKU_SYSTEM_PROMPT = """
Please solve the following 4x4 Sudoku puzzle. The puzzle is provided as a 16-character string reading left-to-right, top-to-bottom, where '0' represents empty cells.

Rules:
- Fill empty cells with digits 1-4
- Each row must contain digits 1-4 exactly once
- Each column must contain digits 1-4 exactly once
- Each 2x2 box must contain digits 1-4 exactly once

Important: Your solution must be a COMPLETE 16-character string with only the digits 1-4, representing your final solved grid.

Respond in this exact format:
<reasoning>
Your step-by-step solving process
</reasoning>
<answer>
[16-character solution string with no spaces or separators]
</answer>
"""

GSM_SYSTEM_PROMPT = """You are a math expert. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{}.
Respond in the following format:
<reasoning>
Your reasoning here
</reasoning>
<answer>
\\boxed{...}
</answer>"""


def extract_hash_answer(text: str) -> str:
    match = text.split("####")
    return match[1].strip() if len(match) > 1 else ""


def get_gsm8k_questions(split="test") -> Dataset:
    data = load_dataset("openai/gsm8k", "main")[split]
    return data.map(lambda x: {
        "prompt_text": GSM_SYSTEM_PROMPT + "\n\n" + x["question"],
        "ground_truth": extract_hash_answer(x["answer"]),
        "question": x["question"],
    })


def get_math_questions(split="test") -> Dataset:
    try:
        data = load_dataset("HuggingFaceH4/MATH-500", split=split)
    except FileNotFoundError:
        print("Warning: MATH dataset not found.")
        return None
    return data.map(lambda x: {
        "prompt_text": f"{SYSTEM_PROMPT}\n\nYou are a math expert. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{{}}. \n\n{x['problem']}",
        "ground_truth": x["answer"],
        "question": x["problem"],
    })


def get_sudoku_questions() -> Dataset:
    sudoku_file_path = "../dataset/4x4_test_sudoku.csv"
    try:
        df = pd.read_csv(sudoku_file_path, dtype={"Puzzle": str, "Solution": str})
    except FileNotFoundError:
        print(f"Error: Sudoku dataset not found at '{sudoku_file_path}'.")
        return None
    data = Dataset.from_pandas(df)
    return data.map(lambda x: {
        "prompt_text": f"{SUDOKU_SYSTEM_PROMPT}\n\nSolve the following Sudoku puzzle: {x['Puzzle']}\n",
        "ground_truth": x["Solution"],
        "question": x["Puzzle"],
    })


def get_countdown_questions() -> Dataset:
    countdown_file_path = "../dataset/countdown_cd3_test.jsonl"
    try:
        examples = []
        with open(countdown_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                nums_str = obj.get("input", "")
                target = int(obj.get("output"))
                nums = [int(x) for x in nums_str.split(",")] if isinstance(nums_str, str) else list(nums_str)
                if len(nums) != 3:
                    continue
                content = (
                    f"{SYSTEM_PROMPT}\n"
                    f"Using only the numbers {nums}, create an arithmetic expression that evaluates to exactly {target}. "
                    f"You must use all numbers from the list, and each number must be used exactly once. "
                    f"You may use the operations +, -, *, and / as needed. "
                    f"After reasoning, provide only your final expression inside <answer></answer> tags without including an equals sign or the target number. "
                    f"For example, if the numbers are [2, 3, 4] and the target is 5, a valid answer is: <answer>\n2*4-3\n</answer>"
                )
                examples.append({
                    "prompt_text": content,
                    "target": target,
                    "numbers": nums,
                    "question": f"Numbers: {nums}\nTarget: {target}",
                    "ground_truth": str(target),
                })
        return Dataset.from_list(examples)
    except FileNotFoundError:
        print(f"Error: Countdown dataset not found.")
        return None


DATASET_MAP = {
    "gsm8k": get_gsm8k_questions,
    "math": get_math_questions,
    "sudoku": get_sudoku_questions,
    "countdown": get_countdown_questions,
}


# ======================================================================
#  10. Main evaluation loop
# ======================================================================

def main():
    accelerator = Accelerator()

    parser = argparse.ArgumentParser(description="CAPR evaluation with full generation pipeline.")

    # Model
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default="")

    # Dataset
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["gsm8k", "math", "sudoku", "countdown"])
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--output_file", type=str, default="")
    parser.add_argument("--limit", type=int, default=-1)

    # Diffusion params
    parser.add_argument("--gen_length", type=int, default=256)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Must match training temperature.  0.0=greedy (no diversity, "
                            "search diversity collapses).  Training uses 1.0.")
    parser.add_argument("--cfg_scale", type=float, default=0.0)
    parser.add_argument("--mask_id", type=int, default=126336)
    parser.add_argument("--remasking", type=str, default="low_confidence",
                        choices=["low_confidence", "random"])
    parser.add_argument("--use_ar_training", type=lambda x: x.lower() == "true",
                        default=False,
                        help="Enable AR-constrained transfer at eval time. The trainer only gates this inside the training path.")
    parser.add_argument("--ar_blend_ratio", type=float, default=0.8,
                        help="Blend between AR position priority and confidence. Must match training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_prompt_length", type=int, default=200,
                        help="Left-truncate prompts to match training max_prompt_length.")
    parser.add_argument("--selection_mode", type=str, default="model",
                        choices=["model", "oracle"],
                        help="How to choose the final reported rollout. 'model' uses the value head. 'oracle' uses task correctness with ground truth.")
    parser.add_argument("--save_all_rollouts", type=lambda x: x.lower() == "true",
                        default=False,
                        help="Save all rollout texts and metrics to the output JSON.")

    # CAPR components
    parser.add_argument("--use_metastate", type=lambda x: x.lower() == "true",
                        default=True,
                        help="Enable MetaState GRU at inference.")
    parser.add_argument("--metastate_gate_entropy_scale", type=float, default=4.0)
    parser.add_argument("--metastate_gate_stability_scale", type=float, default=5.0)
    parser.add_argument("--metastate_inject_scale", type=float, default=0.15)

    parser.add_argument("--use_diffcon", type=lambda x: x.lower() == "true",
                        default=True,
                        help="Enable DiffCon logit steering at inference.")
    parser.add_argument("--diffcon_controller_scale", type=float, default=1.0)

    parser.add_argument("--use_hts", type=lambda x: x.lower() == "true",
                        default=True,
                        help="Enable HTS oversampling + pruning.")
    parser.add_argument("--hts_oversample_ratio", type=float, default=2.0)
    parser.add_argument("--hts_prune_frac_1", type=float, default=0.33)
    parser.add_argument("--hts_prune_frac_2", type=float, default=0.67)
    parser.add_argument("--hts_keep_ratio", type=float, default=0.75)

    parser.add_argument("--use_dispo", type=lambda x: x.lower() == "true",
                        default=True,
                        help="Enable DiSPO trunk-and-branch.")
    parser.add_argument("--dispo_branch_fraction", type=float, default=0.25)
    parser.add_argument("--dispo_branch_step_frac", type=float, default=0.5)

    parser.add_argument("--num_rollouts", type=int, default=8,
                        help="Number of rollouts per prompt (N) used by train-aligned search.")
    parser.add_argument("--gen_batch_size", type=int, default=16,
                        help="Mini-batch for CAPR model forwards during generation. Match training capr_generation_batch_size.")

    args = parser.parse_args()
    init_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Use diffusion_steps from CLI (default 128, must match training).
    # Previous hardcode to gen_length//2 silently overrode the CLI value.

    selection_mode = args.selection_mode
    if accelerator.is_main_process:
        print(
            "[CAPR] Evaluating full CAPR search with model-selected and "
            "oracle best-of-N metrics."
        )
        if args.temperature <= 0.0 and args.num_rollouts > 1:
            print("[CAPR] WARNING: temperature<=0 with multiple rollouts collapses search diversity.")
        if args.use_ar_training:
            print("[CAPR] WARNING: AR-constrained transfer is enabled at eval time; the trainer only applies it in the training path.")

    # --- Load model (match training: 4-bit NF4 quantization) ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    if accelerator.is_main_process:
        print(f"Loading model from {args.model_path} (4-bit NF4)...")
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.config.use_cache = False

    if args.checkpoint_path:
        if accelerator.is_main_process:
            print(f"Loading PEFT adapter from {args.checkpoint_path}...")
        model = PeftModel.from_pretrained(model, args.checkpoint_path)
        # Merge LoRA adapters into base weights for faster inference.
        # Un-merged adapters compute W + BA on every forward pass (~1.8× slower).
        # Training's unwrap_model_for_generation does this implicitly via TRL.
        if accelerator.is_main_process:
            print("[CAPR] Merging LoRA adapters into base weights for faster inference...")
        model = model.merge_and_unload()
        if accelerator.is_main_process:
            print("[CAPR] LoRA adapters merged successfully.")

    # --- Load Value Head (if saved with checkpoint) ---
    global _VALUE_HEAD
    vh_path = os.path.join(args.checkpoint_path, "td_value_head.pt") if args.checkpoint_path else ""
    if vh_path and os.path.exists(vh_path):
        model_dim = getattr(model.config, 'hidden_size', 0)
        _VALUE_HEAD = DiffusionValueHead(
            stat_dim=6, model_dim=model_dim, hidden_dim=128
        ).to(accelerator.device)
        checkpoint_data = torch.load(vh_path, map_location=accelerator.device)
        try:
            _VALUE_HEAD.load_state_dict(checkpoint_data["model_state_dict"])
            _VALUE_HEAD.eval()
            if accelerator.is_main_process:
                print(f"[CAPR] Loaded Value Head from {vh_path}")
                print(f"[CAPR]   model_dim={model_dim}, hidden_dim=128")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load required Value Head from {vh_path}: {e}"
            ) from e
    else:
        raise FileNotFoundError(
            f"Train-aligned evaluation requires td_value_head.pt, but it was not found at {vh_path}"
        )

    # --- Load dataset ---
    if accelerator.is_main_process:
        print(f"Loading dataset '{args.dataset}'...")
    dataset_func = DATASET_MAP.get(args.dataset)
    if not dataset_func:
        raise ValueError(f"Dataset '{args.dataset}' not supported.")
    dataset = dataset_func()
    if dataset is None:
        return
    if args.limit > 0:
        dataset = dataset.select(range(args.limit))

    def collate_fn(batch):
        collated = {}
        for key in batch[0].keys():
            collated[key] = [d[key] for d in batch]
        return collated

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        shuffle=False,
    )

    # Only prepare the dataloader, NOT the model.
    # accelerator.prepare(model) wraps in DDP, adding synchronization barriers
    # on every forward call (~450 per batch). Generation doesn't need DDP since
    # each GPU independently generates for its own prompts with no gradient sync.
    # Training avoids this: unwrap_model_for_generation strips DDP before generation.
    dataloader = accelerator.prepare(dataloader)
    # Ensure model and all buffers are on the correct per-rank device.
    # Without this, merge_and_unload() can leave some buffers on cuda:0.
    model = model.to(accelerator.device)
    if accelerator.is_main_process:
        print(f"[CAPR] Model on device: {accelerator.device}")

    all_results = []
    start_time = time.time()

    if accelerator.is_main_process:
        print(f"\n{'='*70}")
        print(f"  CAPR Evaluation")
        print(f"  Dataset: {args.dataset}")
        print(f"  Rollouts per prompt: {args.num_rollouts}")
        print(f"  Selection mode: {selection_mode}")
        print(f"  AR-constrained transfer: {args.use_ar_training} (blend={args.ar_blend_ratio})")
        print(f"  MetaState: {args.use_metastate}")
        print(f"  DiffCon: {args.use_diffcon}")
        print(f"  HTS: {args.use_hts} (oversample={args.hts_oversample_ratio}×)")
        print(f"  DiSPO: {args.use_dispo} (branch_frac={args.dispo_branch_fraction})")
        print(f"  Value Head: required and loaded")
        print(f"  Gen length: {args.gen_length}, Block: {args.block_length}")
        print(f"  Temperature: {args.temperature}")
        print(f"{'='*70}\n")

    # Model is not DDP-wrapped, so use it directly (no unwrapping needed).
    with torch.no_grad():
        unwrapped_model = model
        _first_batch = True
        for batch_data in tqdm(dataloader,
                               disable=not accelerator.is_main_process,
                               desc=f"Evaluating {args.dataset}"):

            # Format prompts with chat template
            prompts_with_template = []
            for text in batch_data["prompt_text"]:
                example_dict = {"prompt": [{"role": "user", "content": text}]}
                formatted_prompt = maybe_apply_chat_template(example_dict, tokenizer)["prompt"]
                prompts_with_template.append(formatted_prompt)

            inputs = tokenizer(
                prompts_with_template,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(accelerator.device)

            if args.max_prompt_length is not None:
                inputs.input_ids = inputs.input_ids[:, -args.max_prompt_length:]
                inputs.attention_mask = inputs.attention_mask[:, -args.max_prompt_length:]

            B = inputs.input_ids.shape[0]

            if _first_batch and accelerator.is_main_process:
                print(f"[TIMING] prompt_len={inputs.input_ids.shape[1]}, "
                      f"seq_len={inputs.input_ids.shape[1] + args.gen_length}, "
                      f"B={B}, N_trunk_init={B * max(args.num_rollouts - max(1, int(args.num_rollouts * args.dispo_branch_fraction)), args.num_rollouts) * (int(math.ceil(args.hts_oversample_ratio)) if args.use_hts else 1)}")

            # --- Full CAPR generation ---
            _t0 = time.time()
            best_x, N_total, best_scores, all_x, all_scores = capr_generate(
                unwrapped_model, inputs.input_ids, args
            )
            torch.cuda.synchronize()
            _t1 = time.time()

            if _first_batch and accelerator.is_main_process:
                print(f"[TIMING] capr_generate: {_t1 - _t0:.2f}s for {B} prompts, {N_total} rollouts/prompt")
                _first_batch = False

            prompt_len = inputs.input_ids.shape[1]
            all_completion_ids = all_x[:, :, prompt_len:].reshape(B * N_total, -1)
            all_completion_text = tokenizer.batch_decode(
                all_completion_ids, skip_special_tokens=True
            )

            for j in range(B):
                gt = batch_data["ground_truth"][j]
                question = batch_data["question"][j]
                rollout_texts = all_completion_text[j * N_total:(j + 1) * N_total]
                rollout_model_scores = [float(score) for score in all_scores[j].tolist()]
                rollout_metrics = [
                    score_completion(args.dataset, rollout_text, gt, question)
                    for rollout_text in rollout_texts
                ]
                model_selected_index = int(torch.argmax(all_scores[j]).item())
                oracle_index = max(
                    range(N_total),
                    key=lambda index: (
                        rollout_metrics[index]["exact"],
                        rollout_metrics[index]["task_score"],
                        rollout_model_scores[index],
                    ),
                )
                selected_index = oracle_index if args.selection_mode == "oracle" else model_selected_index
                selected_text = rollout_texts[selected_index]
                selected_metrics = rollout_metrics[selected_index]
                model_selected_metrics = rollout_metrics[model_selected_index]
                oracle_metrics = rollout_metrics[oracle_index]
                selected_score = rollout_model_scores[selected_index]
                rollout_exact_flags = [bool(metrics["exact"]) for metrics in rollout_metrics]

                result_entry = {
                    "question": question,
                    "prompt_with_template": prompts_with_template[j],
                    "generated_answer": selected_text,
                    "ground_truth": gt,
                    "num_rollouts": N_total,
                    "selection_mode": selection_mode,
                    "selected_model_score": selected_score,
                    "selected_rollout_index": selected_index,
                    "selected_parsed_answer": selected_metrics["parsed"],
                    "selected_exact": bool(selected_metrics["exact"]),
                    "selected_task_score": float(selected_metrics["task_score"]),
                    "model_selected_rollout_index": model_selected_index,
                    "model_selected_exact": bool(model_selected_metrics["exact"]),
                    "model_selected_task_score": float(model_selected_metrics["task_score"]),
                    "oracle_rollout_index": oracle_index,
                    "oracle_exact": bool(any(rollout_exact_flags)),
                    "oracle_parsed_answer": oracle_metrics["parsed"],
                    "oracle_task_score": float(oracle_metrics["task_score"]),
                    "rollout_exact_flags": rollout_exact_flags,
                    "rollout_model_scores": rollout_model_scores,
                }
                if args.save_all_rollouts:
                    result_entry["all_rollout_text"] = rollout_texts
                    result_entry["all_rollout_metrics"] = rollout_metrics
                all_results.append(result_entry)

    # Gather results from all GPUs
    all_results_gathered = gather_object(all_results)

    if accelerator.is_main_process:
        end_time = time.time()
        print(f"\nEvaluation finished in {end_time - start_time:.2f} seconds.")
        print(f"Gathered {len(all_results_gathered)} results from all processes.")

        # Deduplicate (accelerate gathers may duplicate for padding)
        seen_questions = set()
        unique_results = []
        for r in all_results_gathered:
            q = r["question"]
            if q not in seen_questions:
                seen_questions.add(q)
                unique_results.append(r)
        all_results_gathered = unique_results
        print(f"Unique results: {len(all_results_gathered)}")

        if not args.output_file:
            model_name = os.path.basename(args.checkpoint_path) if args.checkpoint_path else "base"
            output_filename = f"{args.dataset}_{model_name}_capr_{selection_mode}_seed{args.seed}.json"
        else:
            output_filename = args.output_file

        output_path = os.path.join(args.output_dir, output_filename)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results_gathered, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_path}")

        # --- Comprehensive accuracy summary ---
        total = len(all_results_gathered)
        exact_correct = 0
        model_exact_correct = 0
        oracle_exact_correct = 0
        parse_success = 0
        score_sum = 0.0
        selected_task_score_sum = 0.0
        oracle_task_score_sum = 0.0
        for r in all_results_gathered:
            if r.get("selected_parsed_answer") is not None:
                parse_success += 1
            if r.get("selected_exact"):
                exact_correct += 1
            if r.get("model_selected_exact"):
                model_exact_correct += 1
            if r.get("oracle_exact"):
                oracle_exact_correct += 1

            score_sum += r.get("selected_model_score", 0.0)
            selected_task_score_sum += r.get("selected_task_score", 0.0)
            oracle_task_score_sum += r.get("oracle_task_score", 0.0)

        exact_acc = exact_correct / max(1, total) * 100
        model_exact_acc = model_exact_correct / max(1, total) * 100
        oracle_exact_acc = oracle_exact_correct / max(1, total) * 100
        parse_rate = parse_success / max(1, total) * 100
        mean_score = score_sum / max(1, total)
        mean_selected_task_score = selected_task_score_sum / max(1, total)
        mean_oracle_task_score = oracle_task_score_sum / max(1, total)

        print(f"\n{'='*70}")
        print(f"  CAPR Evaluation Results ({selection_mode.upper()})")
        print(f"{'='*70}")
        print(f"  Total puzzles:      {total}")
        print(f"  Parse success rate: {parse_success}/{total} = {parse_rate:.1f}%")
        print(f"  Reported exact acc: {exact_correct}/{total} = {exact_acc:.2f}%")
        print(f"  Model top-1 acc:    {model_exact_correct}/{total} = {model_exact_acc:.2f}%")
        print(f"  Oracle best-of-N:   {oracle_exact_correct}/{total} = {oracle_exact_acc:.2f}%")
        print(f"  Mean model score:   {mean_score:.4f}")
        print(f"  Mean sel. task sc.: {mean_selected_task_score:.4f}")
        print(f"  Mean oracle task sc:{mean_oracle_task_score:.4f}")
        print(f"  Selection gap:      {oracle_exact_correct - model_exact_correct}")
        print(f"{'='*70}")
        print(f"")
        print(f"  NOTE: 'Model top-1' uses reward-free value-head selection; 'Oracle best-of-N' uses ground truth.")


if __name__ == "__main__":
    main()
