"""
CAPR (Cached-Amortized Path Refinement) Trainer for Diffusion Language Models.

Properly implements the four CAPR breakthroughs:

1. **DiffCon** – LS-MDP optimal controller that steers logits during
   generation (biases toward stably-predicted tokens) + chi-squared
   f-divergence regularisation in the training loss.

2. **AR-Constrained Training** – Force left-to-right unmasking order
   during training generation (JustGRPO).  Confidence-based during eval.

3. **MetaState** – GRU-structured cross-step working memory:
     - Mixer: fuses per-position entropy, stability, confidence into input.
     - Updater: GRU with analytic reset/update gates.
     - Injector: hidden state → confidence boost for token selection.

4. **HTS + DiSPO**
     - HTS Geometric Prism: mid-generation progressive pruning of weak
       trajectories at block-boundary checkpoints.
     - DiSPO: trunk logit caching at branch step; branches resample from
       cached logits with fresh Gumbel noise (no extra model forward at
       the branch step) then continue independently.

Inherits from DiffuGRPOTrainer (flat diffusion GRPO).
"""

import math
import json
import os
import re
import torch
import torch.nn.functional as F
import numpy as np
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
)
from datasets import Dataset, IterableDataset
from torch import nn
from trl.extras.profiling import profiling_decorator, profiling_context
from trl.models import unwrap_model_for_generation
from trl.data_utils import maybe_apply_chat_template, is_conversational
from trl.import_utils import is_rich_available
from trl.trainer.utils import print_prompt_completions_sample
from accelerate.utils import gather, gather_object
import wandb

from diffu_grpo_trainer import DiffuGRPOTrainer
from capr_config import CAPRConfig


# ===================================================================
#  Diffusion Value Head  (TD advantage estimation)
# ===================================================================

class DiffusionValueHead(nn.Module):
    """Difficulty-conditioned, token-aware value head for per-block value estimation.

    Combines three feature streams:
      1. **Statistical** (4D): [mean_hidden, std_hidden, frac_masked, block_progress]
      2. **Difficulty** (2D): [prompt_reward_mean, prompt_reward_std]
         — tells the VH whether this is an easy or hard puzzle so it can
         predict appropriate value baselines per difficulty level.
      3. **Token-Aware** (model_dim D): Pooled embeddings of tokens placed so far

    The difficulty conditioning is the key model-side fix for zigzag:
    without it the VH learns a single value function that's wrong for both
    hard batches (predicts too high) and easy batches (predicts too low),
    causing oscillating GAE → oscillating per-token advantages → zigzag.
    """

    def __init__(self, stat_dim: int = 6, model_dim: int = 0, hidden_dim: int = 128):
        super().__init__()
        self.stat_dim = stat_dim

        # Optional projection for model token-embedding features
        if model_dim > 0:
            self.emb_proj = nn.Sequential(
                nn.Linear(model_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.05),
            )
            combined_dim = hidden_dim + stat_dim
            # Small init for emb_proj so random projections don't
            # swamp the stat features early in training.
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

        # Initialize final layer weights/bias to 0 so early value targets are near 0.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        stat_features: torch.Tensor,
        emb_features: torch.Tensor = None,
    ) -> torch.Tensor:
        """stat_features: [..., stat_dim], emb_features: [..., model_dim] or None."""
        if self.emb_proj is not None and emb_features is not None:
            proj = self.emb_proj(emb_features)
            x = torch.cat([proj, stat_features], dim=-1)
        else:
            x = stat_features
        return self.net(x).squeeze(-1)


# ===================================================================
#  Trainer
# ===================================================================

class CAPRTrainer(DiffuGRPOTrainer):
    """CAPR trainer – flat GRPO rollouts with GRU MetaState, DiffCon
    controller, Geometric-Prism HTS, and logit-cache DiSPO."""

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[Any, list[Any]],
        args: Optional[CAPRConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[
            Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]
        ] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[
            Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]
        ] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple = (None, None),
        peft_config: Optional[Any] = None,
    ):
        if not isinstance(args, CAPRConfig):
            raise ValueError("args must be an instance of CAPRConfig")

        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )

        # Persistent CAPR training state (saved/loaded with checkpoints)
        self._capr_state: Dict[str, Any] = {
            "best_reward": float("-inf"),
            "best_step": 0,
            "reward_history": [],     # [(global_step, mean_reward), ...]
            "total_episodes": 0,      # cumulative rollout count
        }
        self._consecutive_zero_reward_batches: int = 0
        self._solve_rate_ema: float = 0.0
        self._peak_solve_rate: float = 0.0
        self._competence_anchor_state: Dict[str, torch.Tensor] = {}
        self._competence_anchor_ready: bool = False
        # Generic collapse-detector bookkeeping (cold-start drift defense).
        self._consec_short_completion_batches: int = 0
        self._consec_capped_completion_batches: int = 0
        self._consec_low_std_batches: int = 0
        self._generic_collapse_active: bool = False

        # ---- Diffusion TD: Difficulty-Conditioned Value Head ----
        # stat_dim=6: [mean_hidden, std_hidden, frac_masked, block_progress,
        #              prompt_reward_mean, prompt_reward_std]
        # The extra 2 difficulty features let the VH learn different value
        # baselines for easy vs hard puzzles, preventing the oscillation
        # that causes zigzag rewards.
        if self.args.use_td_advantage:
            _model_dim = getattr(self.model.config, 'hidden_size', 0)
            self._td_model_dim = _model_dim

            self.td_value_head = DiffusionValueHead(
                stat_dim=6,
                model_dim=_model_dim,
                hidden_dim=self.args.td_value_hidden_dim,
            ).to(self.accelerator.device)
            self.td_value_optimizer = torch.optim.AdamW(
                self.td_value_head.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
            )

            # ---- Target Value Network (Polyak-averaged) ----
            # Used ONLY for computing GAE advantages.  Moves slowly via
            # exponential moving average of the online VH weights.
            # This decouples VH learning noise from advantage computation:
            # even if the online VH spikes on a hard batch, the target VH
            # stays stable → advantages stay reasonable → no zigzag.
            self.td_target_head = DiffusionValueHead(
                stat_dim=6,
                model_dim=_model_dim,
                hidden_dim=self.args.td_value_hidden_dim,
            ).to(self.accelerator.device)
            # Initialize target = online
            self.td_target_head.load_state_dict(self.td_value_head.state_dict())
            self.td_target_head.requires_grad_(False)  # never directly trained
            self._td_target_tau = self.args.td_target_tau

            # ---- Replay buffer for VH training ----
            # Store recent (features, targets) to mix with current batch.
            # Prevents VH from catastrophically forgetting hard/easy patterns.
            self._vh_replay_buffer: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
            self._vh_replay_max_size = self.args.td_replay_buffer_size

            # ---- VH calibration tracking (for adaptive TD blend) ----
            # When the value head is miscalibrated (high loss), the TD blend
            # is automatically reduced to prevent wrong per-token credit
            # assignment from corrupting the policy gradient.
            self._td_loss_history: List[float] = []
            self._td_loss_baseline: float = 0.03  # initial calibration estimate
            self._vh_base_lr: float = self.args.learning_rate
        else:
            self.td_value_head = None
            self.td_value_optimizer = None
            self.td_target_head = None

    # ================================================================
    #  Checkpoint  save / load  (CAPR-specific state)
    # ================================================================

    def _save_capr_state(self, output_dir: str) -> None:
        """Persist ``_capr_state`` as JSON + auxiliary trainer state alongside a checkpoint."""
        state_to_save = {
            **self._capr_state,
            "solve_rate_ema": self._solve_rate_ema,
            "peak_solve_rate": self._peak_solve_rate,
            "competence_anchor_ready": self._competence_anchor_ready,
            "config_snapshot": {
                "use_ar_training": self.args.use_ar_training,
                "use_metastate": self.args.use_metastate,
                "use_hts": self.args.use_hts,
                "use_dispo": self.args.use_dispo,
                "use_diffcon": self.args.use_diffcon,
                "num_capr_rollouts": self.args.num_capr_rollouts,
                "ar_blend_ratio": self.args.ar_blend_ratio,
                "diffcon_weight": self.args.diffcon_weight,
                "diffcon_controller_scale": self.args.diffcon_controller_scale,
            },
        }
        if self.accelerator.is_main_process:
            os.makedirs(output_dir, exist_ok=True)
            path = os.path.join(output_dir, "capr_state.json")
            with open(path, "w") as f:
                json.dump(state_to_save, f, indent=2)

        # Save Value Head weights + optimizer state + target network
        if self.td_value_head is not None:
            vh_path = os.path.join(output_dir, "td_value_head.pt")
            if self.accelerator.is_main_process:
                save_dict = {
                    "model_state_dict": self.td_value_head.state_dict(),
                    "optimizer_state_dict": self.td_value_optimizer.state_dict(),
                }
                if self.td_target_head is not None:
                    save_dict["target_state_dict"] = self.td_target_head.state_dict()
                torch.save(save_dict, vh_path)

        if self._competence_anchor_ready and self.accelerator.is_main_process:
            anchor_path = os.path.join(output_dir, "competence_anchor.pt")
            torch.save(self._competence_anchor_state, anchor_path)

    def _load_capr_state(self, checkpoint_path: str) -> None:
        """Restore ``_capr_state`` from a checkpoint directory."""
        path = os.path.join(checkpoint_path, "capr_state.json")
        if not os.path.exists(path):
            if self.accelerator.is_main_process:
                print(
                    f"[CAPR] No capr_state.json in {checkpoint_path} — "
                    "starting with fresh CAPR state."
                )
            return

        with open(path, "r") as f:
            loaded = json.load(f)

        for key in ("best_reward", "best_step", "reward_history", "total_episodes"):
            if key in loaded:
                self._capr_state[key] = loaded[key]

        if "solve_rate_ema" in loaded:
            self._solve_rate_ema = float(loaded["solve_rate_ema"])
        if "peak_solve_rate" in loaded:
            self._peak_solve_rate = float(loaded["peak_solve_rate"])
        self._competence_anchor_ready = bool(loaded.get("competence_anchor_ready", False))

        # Warn if CAPR config changed since the checkpoint was saved
        snap = loaded.get("config_snapshot", {})
        for k, v in snap.items():
            current = getattr(self.args, k, None)
            if current is not None and current != v:
                warnings.warn(
                    f"[CAPR] Config mismatch on resume: {k} was {v}, "
                    f"now {current}"
                )

        if self.accelerator.is_main_process:
            print(f"[CAPR] Restored state from {path}")
            print(
                f"[CAPR]   best_reward={self._capr_state['best_reward']:.4f} "
                f"at step {self._capr_state['best_step']}"
            )
            print(f"[CAPR]   total_episodes={self._capr_state['total_episodes']}")
            print(
                f"[CAPR]   reward_history has "
                f"{len(self._capr_state['reward_history'])} entries"
            )

        # Restore Value Head weights + optimizer state + target network
        if self.td_value_head is not None:
            vh_path = os.path.join(checkpoint_path, "td_value_head.pt")
            if os.path.exists(vh_path):
                checkpoint_data = torch.load(
                    vh_path, map_location=self.accelerator.device
                )
                try:
                    self.td_value_head.load_state_dict(
                        checkpoint_data["model_state_dict"]
                    )
                    self.td_value_optimizer.load_state_dict(
                        checkpoint_data["optimizer_state_dict"]
                    )
                    # Restore target network (or sync from online if missing)
                    if (
                        self.td_target_head is not None
                        and "target_state_dict" in checkpoint_data
                    ):
                        self.td_target_head.load_state_dict(
                            checkpoint_data["target_state_dict"]
                        )
                    elif self.td_target_head is not None:
                        self.td_target_head.load_state_dict(
                            self.td_value_head.state_dict()
                        )
                    if self.accelerator.is_main_process:
                        print("[CAPR] Restored Value Head + target network + optimizer from checkpoint")
                except Exception as e:
                    if self.accelerator.is_main_process:
                        print(
                            f"[CAPR] WARNING: Value Head architecture changed ({e}). "
                            "Starting fresh — TD loss will spike initially."
                        )
            else:
                if self.accelerator.is_main_process:
                    print(
                        f"[CAPR] WARNING: No td_value_head.pt in {checkpoint_path} "
                        "— Value Head starts fresh (TD loss will spike)"
                    )

        anchor_path = os.path.join(checkpoint_path, "competence_anchor.pt")
        if os.path.exists(anchor_path):
            self._competence_anchor_state = torch.load(anchor_path, map_location="cpu")
            self._competence_anchor_ready = len(self._competence_anchor_state) > 0
            if self.accelerator.is_main_process:
                print("[CAPR] Restored competence anchor from checkpoint")
        else:
            self._competence_anchor_state = {}
            self._competence_anchor_ready = False

    def _capture_competence_anchor(self) -> None:
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        anchor_state: Dict[str, torch.Tensor] = {}
        for name, param in unwrapped_model.named_parameters():
            if param.requires_grad:
                anchor_state[name] = param.detach().cpu().clone()
        self._competence_anchor_state = anchor_state
        self._competence_anchor_ready = len(anchor_state) > 0

    def _get_competence_anchor_per_token_logps(
        self,
        prompt_completion_ids: torch.Tensor,
        logits_to_keep: int,
        mask_seeds: List[int],
    ) -> Optional[torch.Tensor]:
        """Evaluate the last competent policy on the current batch.

        A parameter-space anchor is a weak proxy for policy stability in LoRA:
        small adapter movements can still produce large log-prob drift.  The
        correct object to anchor is the policy itself, measured on the current
        batch under the same diffusion masks.
        """
        if not self._competence_anchor_ready:
            return None

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        backups: Dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, param in unwrapped_model.named_parameters():
                    if not param.requires_grad:
                        continue
                    anchor_param = self._competence_anchor_state.get(name)
                    if anchor_param is None:
                        continue
                    backups[name] = param.data.detach().clone()
                    param.data.copy_(anchor_param.to(param.device, dtype=param.dtype))

                return self._get_per_token_logps(
                    self.model,
                    prompt_completion_ids,
                    logits_to_keep,
                    mask_seeds,
                )
        finally:
            with torch.no_grad():
                for name, param in unwrapped_model.named_parameters():
                    if name in backups:
                        param.data.copy_(backups[name])

    # -- override Trainer._save_checkpoint --
    def _save_checkpoint(self, model, trial, metrics=None):
        """Save standard HF checkpoint + CAPR persistent state + best model."""
        super()._save_checkpoint(model, trial)

        # Reconstruct the checkpoint directory path
        checkpoint_folder = f"checkpoint-{self.state.global_step}"
        run_dir = self.args.output_dir
        ckpt_dir = os.path.join(run_dir, checkpoint_folder)
        self._save_capr_state(ckpt_dir)

        # Save best checkpoint if best_step was set since the last checkpoint.
        # best_step is updated every step in _generate_and_score_completions,
        # but _save_checkpoint only runs every save_steps.  Using >= instead of
        # == ensures we don't miss the window.
        last_ckpt_step = max(0, self.state.global_step - self.args.save_steps)
        if self._capr_state["best_step"] > last_ckpt_step:
            best_dir = os.path.join(self.args.output_dir, "best_checkpoint")
            self.save_model(best_dir)
            self._save_capr_state(best_dir)
            if self.accelerator.is_main_process:
                print(
                    f"[CAPR] ★ New best model! "
                    f"avg_reward={self._capr_state['best_reward']:.4f} "
                    f"(best at step {self._capr_state['best_step']}, "
                    f"saved at checkpoint step {self.state.global_step})"
                )

    # -- override train() to load CAPR state on resume --
    def train(
        self,
        resume_from_checkpoint: Optional[Union[str, bool]] = None,
        **kwargs,
    ):
        if resume_from_checkpoint and isinstance(resume_from_checkpoint, str):
            self._load_capr_state(resume_from_checkpoint)
        return super().train(
            resume_from_checkpoint=resume_from_checkpoint, **kwargs
        )

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        """Reuse one prepared CAPR batch across the PPO iteration cycle.

        This restores true PPO semantics: rollout generation happens once at the
        start of the cycle and the same prepared batch is reused for the
        remaining `num_iterations - 1` updates.
        """
        mode = "eval" if self.control.should_evaluate else "train"
        if mode == "eval":
            prepared = self._generate_and_score_completions(inputs)
            self._last_prepared_inputs = prepared
            self._last_generation_was_fresh = True
            return prepared

        this_itr_idx = self._step % self.num_iterations
        if this_itr_idx == 0 or not hasattr(self, "_current_capr_batch_for_reuse"):
            prepared = self._generate_and_score_completions(inputs)
            self._current_capr_batch_for_reuse = prepared
            self._last_generation_was_fresh = True
        else:
            prepared = self._current_capr_batch_for_reuse
            self._last_generation_was_fresh = False

        self._last_prepared_inputs = prepared
        self._step += 1
        return prepared

    # ================================================================
    #  MetaState  GRU  (Mixer → Updater → Injector)
    # ================================================================

    def _metastate_step(
        self,
        hidden: torch.Tensor,       # [mb, L]  GRU hidden state
        p: torch.Tensor,             # [mb, L, V]  softmax probs (float32, pre-computed)
        x0: torch.Tensor,            # [mb, L]  predicted clean tokens
        prev_x0: Optional[torch.Tensor],  # [mb, L]  previous step's x0
        mask_index: torch.Tensor,    # [mb, L]  bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Mixer → Updater → Injector.

        Parameters
        ----------
        p : softmax of model logits, pre-computed once per step and shared
            with the confidence computation to avoid a redundant full-vocab
            softmax.

        Returns
        -------
        new_hidden   : [mb, L]  updated GRU hidden state
        inject_boost : [mb, L]  additive confidence boost (only at masked pos)
        """
        # ---- Mixer: extract per-position features ----
        entropy = -(p * (p + 1e-8).log()).sum(dim=-1)  # [mb, L]
        ent_max = entropy.max(dim=-1, keepdim=True).values.clamp_min(1e-8)
        ent_norm = entropy / ent_max  # 0..1

        confidence = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)  # [mb, L]
        confidence_signed = 2.0 * confidence - 1.0  # [-1, 1]

        stability = (
            (x0 == prev_x0).float()
            if prev_x0 is not None
            else torch.zeros_like(confidence)
        )
        certainty = confidence * (1.0 - ent_norm)

        # ---- Updater: GRU with analytic gates ----
        # Reset gate: high entropy → low r → more reset (forget old memory)
        r = torch.sigmoid(
            self.args.metastate_gate_entropy_scale * (0.5 - ent_norm)
        )
        # Update gate: keep memory only when the token is both stable and certain.
        u = torch.sigmoid(
            self.args.metastate_gate_stability_scale
            * (((stability + certainty) * 0.5) - 0.5)
        )

        # Candidate hidden:
        # use SIGNED evidence instead of raw confidence.  The previous version
        # only accumulated positive confidence, so MetaState quickly became a
        # one-way booster that could only increase commitment and never express
        # "this token is currently dubious".  That created self-reinforcing
        # controller pushes, large policy drift, and late KL/grad spikes.
        evidence = confidence_signed * (0.5 + 0.5 * certainty)
        if prev_x0 is not None:
            evidence = evidence * (0.5 + 0.5 * stability)
        h_tilde = torch.tanh(r * hidden + (1.0 - r) * evidence)

        # New hidden
        new_hidden = u * hidden + (1.0 - u) * h_tilde
        # Per-sequence RMS normalization prevents batch-dependent hidden-scale
        # drift from turning DiffCon into an abrupt logit amplifier later in
        # training.
        hidden_rms = new_hidden.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        new_hidden = new_hidden / hidden_rms.clamp_min(1.0)

        # ---- Injector: hidden → confidence boost ----
        inject_gate = certainty * (0.5 + 0.5 * stability)
        inject_boost = self.args.metastate_inject_scale * new_hidden * inject_gate
        inject_boost = inject_boost * mask_index.float()

        return new_hidden, inject_boost

    # ================================================================
    #  DiffCon  LS-MDP Controller  (logit steering during generation)
    # ================================================================

    def _diffcon_control(
        self,
        logits: torch.Tensor,         # [mb, L, V]
        prev_x0: torch.Tensor,        # [mb, L]
        current_x0: torch.Tensor,     # [mb, L]
        current_confidence: torch.Tensor,  # [mb, L]
        metastate_hidden: torch.Tensor,  # [mb, L]
        mask_index: torch.Tensor,      # [mb, L] bool
    ) -> torch.Tensor:
        """
        LS-MDP controller: for each masked position, boost the logit of
        the token that has been stably predicted (recorded in prev_x0),
        scaled by MetaState hidden state / λ.

        This steers denoising toward committing to stable predictions —
        the generation-time half of DiffCon.
        """
        lam = max(self.args.diffcon_controller_scale, 1e-6)
        agreement = (current_x0 == prev_x0).float()
        signed_agreement = 2.0 * agreement - 1.0
        # In-place scatter-add: avoids allocating a full [mb, L, V] tensor
        # (~700 MB per call at V=126K).  Only touches one logit per position.
        boost = (
            (metastate_hidden * current_confidence * signed_agreement / lam)
            * mask_index.float()
        ).unsqueeze(-1).to(logits.dtype)
        logits.scatter_add_(2, prev_x0.unsqueeze(-1).long(), boost)
        return logits

    # ================================================================
    #  HTS  Geometric Prism  (mid-generation trajectory pruning)
    # ================================================================

    def _hts_prune(
        self,
        x: torch.Tensor,               # [B*N_active, L]
        metastate_hidden: torch.Tensor, # [B*N_active, L]
        prev_x0: Optional[torch.Tensor],
        B: int,
        N_active: int,
        target_N: int,
        quality_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, torch.Tensor]:
        """
                Adaptive Geometric Prism: prune trajectories per prompt, with
                prompt-local dynamic intensity based on quality spread.

        If ``quality_scores`` are provided, they are used as the pruning
        criterion (preferred: Value-Head estimate of terminal reward).
        Otherwise, fall back to ``metastate_hidden.mean()`` as a weaker
        confidence proxy.

                When all trajectories for a prompt have similar quality (low
                coefficient of variation), pruning is relaxed for that prompt
                (keeps more). When there is a clear quality gap (high CV),
                pruning is aggressive (towards ``target_N``).  This prevents
                removing good rollouts when the model is already performing well,
                which would otherwise cause gradient variance spikes and reward
                drops.

                Because the rest of CAPR expects a uniform number of active
                trajectories per prompt, prompt-local keep counts are projected to
                a shared ``new_N_active`` via their mean. Prompts that would keep
                fewer trajectories than the shared count are padded by repeating
                their best survivors, which is materially safer than forcing every
                prompt to prune with the same aggression.

        CV thresholds (hardcoded, empirically robust):
          • CV < 0.05  →  no pruning  (all trajectories ≈ equal)
          • CV > 0.30  →  full pruning to target_N
          • in-between →  linear interpolation

        Returns (x, metastate_hidden, prev_x0, new_N_active, keep_idx).
        """
        if target_N >= N_active:
            identity_idx = torch.arange(B * N_active, device=x.device)
            return x, metastate_hidden, prev_x0, N_active, identity_idx

        device = x.device
        quality = (
            quality_scores
            if quality_scores is not None
            else metastate_hidden.mean(dim=-1)
        )  # [B*N_active]

        # ---- Prompt-local adaptive pruning based on quality spread ----
        # Compute per-group coefficient of variation (CV = std / |mean|).
        group_cvs: List[torch.Tensor] = []
        for b in range(B):
            start = b * N_active
            gq = quality[start : start + N_active]
            cv = gq.std() / gq.mean().abs().clamp_min(1e-8)
            group_cvs.append(cv)
        group_cvs_t = torch.stack(group_cvs)  # [B]

        # Linear ramp: CV ∈ [0.05, 0.30] → prune_strength ∈ [0, 1]
        CV_LOW, CV_HIGH = 0.05, 0.30
        prune_strength = torch.clamp(
            (group_cvs_t - CV_LOW) / (CV_HIGH - CV_LOW),
            min=0.0,
            max=1.0,
        )  # [B]

        # Interpolate prompt-local keep counts:
        #   N_active (no prune) ↔ target_N (full prune)
        local_targets = torch.round(
            N_active * (1.0 - prune_strength) + target_N * prune_strength
        ).to(torch.long)
        local_targets = torch.clamp(local_targets, min=target_N, max=N_active)

        # CAPR currently requires a uniform active rollout count per prompt.
        # Use the mean prompt-local target as the shared count.
        effective_target = int(torch.round(local_targets.float().mean()).item())
        effective_target = max(target_N, min(N_active, effective_target))

        # Keep rollout counts identical across ranks. Otherwise later gather/all_gather
        # calls see shape mismatches such as 13x1 vs 14x1 after HTS pruning.
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            effective_target_t = torch.tensor([effective_target], device=device, dtype=torch.long)
            torch.distributed.all_reduce(effective_target_t, op=torch.distributed.ReduceOp.MAX)
            effective_target = int(effective_target_t.item())
            effective_target = max(target_N, min(N_active, effective_target))

        if effective_target >= N_active and bool(torch.all(local_targets >= N_active)):
            # All prompts indicate low spread → skip pruning entirely.
            identity_idx = torch.arange(B * N_active, device=device)
            return x, metastate_hidden, prev_x0, N_active, identity_idx

        # ---- Select top-quality trajectories ----
        keep_indices: List[torch.Tensor] = []
        for b in range(B):
            start = b * N_active
            group_q = quality[start : start + N_active]
            local_k = int(local_targets[b].item())
            _, top_idx = torch.topk(group_q, k=local_k)

            if local_k < effective_target:
                pad_needed = effective_target - local_k
                if local_k == 1:
                    pad_idx = top_idx.repeat(pad_needed)
                else:
                    repeats = (pad_needed + local_k - 1) // local_k
                    pad_idx = top_idx.repeat(repeats)[:pad_needed]
                top_idx = torch.cat([top_idx, pad_idx], dim=0)
            elif local_k > effective_target:
                top_idx = top_idx[:effective_target]

            keep_indices.append(start + top_idx)

        keep_idx = torch.cat(keep_indices).to(device)

        new_x = x[keep_idx]
        new_hidden = metastate_hidden[keep_idx]
        new_prev = prev_x0[keep_idx] if prev_x0 is not None else None

        return new_x, new_hidden, new_prev, effective_target, keep_idx

    # ================================================================
    #  Core CAPR Denoising Loop
    # ================================================================

    def _capr_denoise_loop(
        self,
        model,
        x: torch.Tensor,
        prompt_len: int,
        is_training: bool,
        B: int = 1,
        prev_x0: Optional[torch.Tensor] = None,
        metastate_hidden: Optional[torch.Tensor] = None,
        start_block: int = 0,
        start_step_in_block: int = 0,
        cache_logits_at_step: int = -1,
        enable_hts_pruning: bool = False,
        collect_td_features: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, Optional[Dict], Optional[Dict]]:
        """
        CAPR denoising with all four components:
          • MetaState GRU (Mixer→Updater→Injector)
          • DiffCon controller (LS-MDP logit steering)
          • HTS Geometric Prism (mid-gen trajectory pruning)
          • DiSPO logit caching (for branch resampling)

        Returns (x, prev_x0, metastate_hidden, N_active, dispo_cache, td_block_data).
        """
        device = x.device
        dtype = model.dtype
        N_total = x.shape[0]
        N_active = N_total // B
        seq_len = x.shape[1]
        gen_length = seq_len - prompt_len

        block_length = self.args.block_length
        steps = self.args.diffusion_steps
        temperature = self.args.temperature or 0.0
        cfg_scale = self.args.cfg_scale
        remasking = self.args.remasking
        mask_id = self.args.mask_id
        gen_batch = self.args.capr_generation_batch_size

        num_blocks = gen_length // block_length
        steps_per_block = max(1, steps // num_blocks)

        # MetaState GRU hidden state
        if metastate_hidden is None and self.args.use_metastate:
            metastate_hidden = torch.zeros(N_total, seq_len, device=device)

        # ---- Diffusion TD: block-level feature collection ----
        td_block_features: List[torch.Tensor] = []   # per-block [N_total, 4]
        td_block_pre_masks: List[torch.Tensor] = []   # per-block [N_total, gen_length] bool
        td_block_embs: List[torch.Tensor] = []        # per-block [N_total, model_dim]

        prompt_index_vec = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index_vec[:prompt_len] = True

        # Pre-compute AR position priority (reused every step)
        if is_training and self.args.use_ar_training:
            _pos_pri_base = (
                torch.arange(seq_len, 0, -1, device=device, dtype=torch.float32)
                / seq_len
            )  # [L]
        else:
            _pos_pri_base = None

        dispo_cache: Optional[Dict] = None
        global_step_counter = start_block * steps_per_block + start_step_in_block

        # HTS prune schedule (block indices)
        hts_prune_blocks: Dict[int, int] = {}
        if enable_hts_pruning and self.args.use_hts:
            for frac in [self.args.hts_prune_frac_1, self.args.hts_prune_frac_2]:
                blk = int(frac * num_blocks)
                if 0 < blk < num_blocks:
                    target = max(1, int(N_active * self.args.hts_keep_ratio))
                    hts_prune_blocks[blk] = target

        for num_block in range(start_block, num_blocks):
            # ---- HTS: Geometric Prism prune at block boundary ----
            if num_block in hts_prune_blocks and metastate_hidden is not None:
                target_N = hts_prune_blocks[num_block]
                if target_N < N_active:
                    quality_scores = None
                    if (
                        collect_td_features
                        and td_block_features
                        and self.td_value_head is not None
                    ):
                        with torch.no_grad():
                            # Pad 4D block features to 6D (zero difficulty) for VH compatibility
                            _hts_feat = td_block_features[-1]
                            _hts_pad = torch.zeros(
                                _hts_feat.shape[0], 2, device=_hts_feat.device, dtype=_hts_feat.dtype
                            )
                            _hts_feat_6d = torch.cat([_hts_feat, _hts_pad], dim=-1)
                            quality_scores = self.td_value_head(
                                _hts_feat_6d,
                                emb_features=(
                                    td_block_embs[-1]
                                    if td_block_embs else None
                                ),
                            )

                    x, metastate_hidden, prev_x0, N_active, keep_idx = self._hts_prune(
                        x,
                        metastate_hidden,
                        prev_x0,
                        B,
                        N_active,
                        target_N,
                        quality_scores=quality_scores,
                    )
                    N_total = B * N_active

                    # ---- Filter accumulated TD block data to surviving
                    #      trajectories so torch.stack works at the end ----
                    if collect_td_features and td_block_features:
                        td_block_features = [f[keep_idx] for f in td_block_features]
                        td_block_pre_masks = [m[keep_idx] for m in td_block_pre_masks]
                        if td_block_embs:
                            td_block_embs = [e[keep_idx] for e in td_block_embs]

                    # Recompute prune targets for remaining prune points
                    for blk_idx in list(hts_prune_blocks.keys()):
                        if blk_idx > num_block:
                            hts_prune_blocks[blk_idx] = max(
                                1, int(N_active * self.args.hts_keep_ratio)
                            )

            blk_start = prompt_len + num_block * block_length
            blk_end = prompt_len + (num_block + 1) * block_length

            # Token-transfer budget for this block
            first_step = start_step_in_block if num_block == start_block else 0
            steps_remaining = steps_per_block - first_step

            block_mask_index = x[:, blk_start:blk_end] == mask_id

            # ---- Diffusion TD: snapshot pre-block MetaState state ----
            if collect_td_features and metastate_hidden is not None:
                _pre_mask = (x[:, prompt_len:] == mask_id)  # [N_total, gen_length]
                # Use BLOCK-LOCAL features so the Value Head can distinguish
                # good blocks from bad blocks (not global averages).
                _blk_h = metastate_hidden[:, blk_start:blk_end]  # [N_total, block_length]
                _blk_mask = (x[:, blk_start:blk_end] == mask_id)
                _td_feat = torch.stack([
                    _blk_h.mean(dim=-1),                     # mean MetaState hidden (block-local)
                    _blk_h.std(dim=-1).clamp_min(1e-8),      # std MetaState hidden (block-local)
                    _blk_mask.float().mean(dim=-1),           # fraction still masked (block-local)
                    torch.full((x.shape[0],),                 # normalised block progress
                               num_block / max(1, num_blocks - 1),
                               device=device, dtype=torch.float32),
                ], dim=-1)  # [N_total, 4]
                td_block_features.append(_td_feat)
                td_block_pre_masks.append(_pre_mask)

                # Token-aware: pooled embeddings of tokens in THIS BLOCK RANGE
                # (block-local, not cumulative).  This lets the Value Head
                # distinguish "block 3 placed a wrong digit" from
                # "block 3 inherited good tokens from earlier blocks".
                with torch.no_grad():
                    _blk_tokens = x[:, blk_start:blk_end]  # [N_total, block_len]
                    _blk_placed = (_blk_tokens != mask_id).unsqueeze(-1).float()
                    _blk_embs = model.get_input_embeddings()(_blk_tokens).float()
                    _emb_sum = (_blk_embs * _blk_placed).sum(dim=1)
                    _emb_count = _blk_placed.sum(dim=1).clamp_min(1.0)
                    td_block_embs.append(_emb_sum / _emb_count)
                    del _blk_embs  # free [N_total, block_len, D]

            # Fast-path: skip block if nothing left to unmask
            if not block_mask_index.any():
                global_step_counter += steps_remaining
                continue

            num_transfer_tokens = self.get_num_transfer_tokens(
                block_mask_index, steps_remaining
            )  # [N_total, steps_remaining]

            # Single mini-batch fast-path flag (skip clone when all seqs
            # fit in one forward, since new_prev_x0 is fully overwritten).
            _single_mb = gen_batch >= N_total

            # Hoist autocast + no_grad outside the step loop to avoid
            # repeated context-manager overhead (was 128 × ceil(N/gen_batch)).
            with torch.amp.autocast('cuda', enabled=True), torch.no_grad():
             for step_offset in range(steps_remaining):
                # ---- DiSPO: cache logits at branch step ----
                capture_now = (
                    cache_logits_at_step >= 0
                    and global_step_counter == cache_logits_at_step
                    and dispo_cache is None
                )

                # Lazily initialise prev_x0 tracking tensor.
                # When all sequences fit in one mini-batch the tensor
                # is fully overwritten, so skip the expensive clone.
                if _single_mb and prev_x0 is not None:
                    new_prev_x0 = prev_x0  # will be replaced by x0 below
                elif prev_x0 is not None:
                    new_prev_x0 = prev_x0.clone()
                else:
                    new_prev_x0 = torch.zeros_like(x)

                dispo_logits_parts: List[torch.Tensor] = []

                # Save pre-transfer x for DiSPO cache (branches
                # must diverge from the same unmasking state as trunks).
                x_pre_transfer = x.clone() if capture_now else None

                for bs in range(0, N_total, gen_batch):
                    be = min(bs + gen_batch, N_total)
                    x_b = x[bs:be]
                    mask_idx_b = x_b == mask_id

                    # ---- Model forward ----
                    if cfg_scale > 0.0:
                        un_x = x_b.clone()
                        un_x[prompt_index_vec.unsqueeze(0).expand_as(x_b)] = mask_id
                        logits = model(torch.cat([x_b, un_x], 0)).logits
                        logits, un_logits = torch.chunk(logits, 2, dim=0)
                        logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                    else:
                        logits = model(x_b).logits

                    # ---- DiSPO: save logits for branch resampling ----
                    if capture_now:
                        dispo_logits_parts.append(logits.clone().half())

                    # ---- Shared softmax (computed ONCE per step; reused
                    #      by MetaState AND confidence — saves a full
                    #      [mb,L,V] softmax + ~700 MB alloc per step). ----
                    p_full = F.softmax(logits.float(), dim=-1)

                    # ---- MetaState GRU: Mixer → Updater → Injector ----
                    inject_boost = None
                    if self.args.use_metastate and metastate_hidden is not None:
                        batch_prev = (
                            prev_x0[bs:be] if prev_x0 is not None else None
                        )
                        x0_pre = torch.argmax(logits, dim=-1)
                        conf_pre = torch.gather(
                            p_full, -1, x0_pre.unsqueeze(-1)
                        ).squeeze(-1)
                        metastate_hidden[bs:be], inject_boost = (
                            self._metastate_step(
                                hidden=metastate_hidden[bs:be],
                                p=p_full,
                                x0=x0_pre,
                                prev_x0=batch_prev,
                                mask_index=mask_idx_b,
                            )
                        )

                    # ---- DiffCon controller: in-place logit steering ----
                    if (
                        self.args.use_diffcon
                        and self.args.diffcon_controller_scale > 0
                        and prev_x0 is not None
                        and metastate_hidden is not None
                    ):
                        logits = self._diffcon_control(
                            logits=logits,
                            prev_x0=prev_x0[bs:be],
                            current_x0=x0_pre,
                            current_confidence=conf_pre,
                            metastate_hidden=metastate_hidden[bs:be],
                            mask_index=mask_idx_b,
                        )
                    if self.args.use_metastate and metastate_hidden is not None:
                        del x0_pre

                    # ---- Sample tokens (Gumbel-Max) ----
                    logits_noisy = self.add_gumbel_noise(
                        logits, temperature, dtype
                    )
                    x0 = torch.argmax(logits_noisy, dim=-1)
                    del logits_noisy

                    # ---- Confidence (remasking strategy) ----
                    if remasking == "low_confidence":
                        x0_p = torch.gather(
                            p_full, -1, x0.unsqueeze(-1)
                        ).squeeze(-1)
                    elif remasking == "random":
                        x0_p = torch.rand(
                            x0.shape, device=device, dtype=torch.float32
                        )
                    else:
                        raise NotImplementedError(remasking)
                    del p_full

                    # MetaState Injector: boost confidence
                    if inject_boost is not None:
                        x0_p = x0_p + inject_boost

                    # ---- AR Constraint (training only, pre-computed) ----
                    if _pos_pri_base is not None:
                        blend = self.args.ar_blend_ratio
                        x0_p = (
                            (1 - blend) * x0_p
                            + blend * _pos_pri_base.unsqueeze(0)
                        )

                    # Block boundary
                    x0_p[:, blk_end:] = -np.inf

                    # Only masked positions
                    x0 = torch.where(mask_idx_b, x0, x_b)
                    confidence = torch.where(mask_idx_b, x0_p, -torch.inf)

                    # ---- Vectorised top-k transfer ----
                    mb = be - bs
                    tfer_k = num_transfer_tokens[bs:be, step_offset]  # [mb]
                    max_k = int(tfer_k.max().item())
                    if max_k > 0:
                        # topk on the full mini-batch at once
                        max_k = min(max_k, confidence.shape[1])
                        _, top_indices = torch.topk(
                            confidence, k=max_k, dim=1
                        )  # [mb, max_k]
                        # Build per-row mask: only keep first k[j] indices
                        col_idx = torch.arange(
                            max_k, device=device
                        ).unsqueeze(0).expand(mb, -1)
                        keep = col_idx < tfer_k.unsqueeze(1)  # [mb, max_k]
                        transfer = torch.zeros(
                            mb, seq_len, dtype=torch.bool, device=device
                        )
                        # Scatter True at the selected positions
                        transfer.scatter_(
                            1,
                            top_indices * keep,
                            keep,
                        )
                        # Column 0 may have spurious True from masked-out
                        # rows (where keep is False) — clear those rows.
                        transfer &= mask_idx_b
                        x[bs:be] = torch.where(transfer, x0, x_b)
                    else:
                        pass  # no tokens to transfer this step

                    new_prev_x0[bs:be] = x0
                    del logits, x0, x0_p, confidence

                # ---- DiSPO: finalise cache for this step ----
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
                    del dispo_logits_parts

                prev_x0 = new_prev_x0
                global_step_counter += 1

        # ---- Diffusion TD: finalize block-level data ----
        td_block_data = None
        if collect_td_features and td_block_features:
            post_final_mask = (x[:, prompt_len:] == mask_id)  # after all denoising
            block_unmask_masks = []
            for blk_idx in range(len(td_block_pre_masks)):
                pre_mask = td_block_pre_masks[blk_idx]
                if blk_idx + 1 < len(td_block_pre_masks):
                    next_mask = td_block_pre_masks[blk_idx + 1]
                else:
                    next_mask = post_final_mask
                # Tokens that transitioned from masked → unmasked during this block
                newly_unmasked = pre_mask & ~next_mask
                block_unmask_masks.append(newly_unmasked)

            td_block_data = {
                "block_features": torch.stack(td_block_features, dim=1),    # [N, T, 4]
                "block_unmask_mask": torch.stack(block_unmask_masks, dim=1), # [N, T, gen_len]
                "block_emb_features": (
                    torch.stack(td_block_embs, dim=1) if td_block_embs else None
                ),  # [N, T, model_dim] or None
            }

        return x, prev_x0, metastate_hidden, N_active, dispo_cache, td_block_data

    # ================================================================
    #  DiSPO  Branch Generation  (logit-cache resampling)
    # ================================================================

    def _dispo_generate_branches(
        self,
        model,
        dispo_cache: Dict,
        B: int,
        N_trunk_final: int,
        N_branch: int,
        prompt_len: int,
        is_training: bool,
        collect_td_features: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Create *N_branch* branches per prompt by resampling from the
        trunk's cached logits with fresh Gumbel noise (no extra model
        forward at the branch step), then continue denoising normally.

        Returns (branch_x, branch_td_block_data).
        """
        device = dispo_cache["x"].device
        seq_len = dispo_cache["x"].shape[1]
        mask_id = self.args.mask_id
        temperature = self.args.temperature or 0.0
        remasking = self.args.remasking
        dtype = model.dtype

        N_cache = dispo_cache["N_at_cache"]  # N per prompt when cache was taken
        cached_logits = dispo_cache["logits"].float()  # [B*N_cache, L, V]
        cached_x = dispo_cache["x"]                    # [B*N_cache, L]
        cached_prev = dispo_cache["prev_x0"]           # [B*N_cache, L] or None
        cached_hidden = dispo_cache["metastate_hidden"] # [B*N_cache, L] or None

        block_idx = dispo_cache["block_idx"]
        step_in_block = dispo_cache["step_in_block"]

        # ---- Build branch starting states (round-robin from cached trunks) ----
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
                idx_src = b * N_cache + (r % N_cache)  # round-robin
                branch_x[idx_out] = cached_x[idx_src]
                branch_logits[idx_out] = cached_logits[idx_src]
                if branch_hidden is not None:
                    branch_hidden[idx_out] = cached_hidden[idx_src]
                if branch_prev is not None:
                    branch_prev[idx_out] = cached_prev[idx_src]

        # ---- Resample from cached logits with FRESH Gumbel noise ----
        # This is the key DiSPO step: no model forward required.
        mask_idx = branch_x == mask_id
        fresh_noisy = self.add_gumbel_noise(branch_logits, temperature, dtype)
        new_x0 = torch.argmax(fresh_noisy, dim=-1)
        del fresh_noisy

        if remasking == "low_confidence":
            p = F.softmax(branch_logits.to(dtype), dim=-1)
            x0_p = torch.gather(p, -1, new_x0.unsqueeze(-1)).squeeze(-1)
        elif remasking == "random":
            x0_p = torch.rand(new_x0.shape, device=device)
        else:
            raise NotImplementedError(remasking)

        # MetaState inject boost at resampled step
        if branch_hidden is not None and self.args.use_metastate:
            inject_boost = self.args.metastate_inject_scale * branch_hidden
            x0_p = x0_p + inject_boost * mask_idx.float()

        # AR constraint
        if is_training and self.args.use_ar_training:
            pos_pri = torch.arange(
                seq_len, 0, -1, device=device, dtype=torch.float32
            ).unsqueeze(0).expand(B * N_branch, -1) / seq_len
            blend = self.args.ar_blend_ratio
            x0_p = (1 - blend) * x0_p + blend * pos_pri

        # Block boundary
        gen_length = seq_len - prompt_len
        blk_end = prompt_len + (block_idx + 1) * self.args.block_length
        x0_p[:, blk_end:] = -np.inf

        new_x0 = torch.where(mask_idx, new_x0, branch_x)
        confidence = torch.where(mask_idx, x0_p, -torch.inf)

        # Transfer tokens using the same budget as the cached step
        block_start = prompt_len + block_idx * self.args.block_length
        block_mask = branch_x[:, block_start:blk_end] == mask_id
        steps_per_block = max(1, self.args.diffusion_steps // max(1, gen_length // self.args.block_length))
        # Budget: 1 step worth of remaining tokens in this block
        # Approximate: use total budget / remaining steps
        remaining_steps = steps_per_block - step_in_block
        budget_schedule = self.get_num_transfer_tokens(block_mask, max(1, remaining_steps))
        # Use budget for the first step of remaining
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

        # ---- Continue denoising from step+1 onwards (normal model forwards) ----
        branch_x, _, _, _, _, branch_td_block_data = self._capr_denoise_loop(
            model=model,
            x=branch_x,
            prompt_len=prompt_len,
            is_training=is_training,
            B=B,
            prev_x0=branch_prev,
            metastate_hidden=branch_hidden,
            start_block=block_idx,
            start_step_in_block=step_in_block + 1,
            cache_logits_at_step=-1,
            enable_hts_pruning=False,
            collect_td_features=collect_td_features,
        )

        return branch_x, branch_td_block_data  # [B*N_branch, seq_len], Optional[Dict]

    # ================================================================
    #  Full CAPR Generation  (trunks + HTS pruning + DiSPO branches)
    # ================================================================

    def _capr_generate_all(
        self,
        model,
        prompt_ids: torch.Tensor,
        is_training: bool,
    ) -> Tuple[torch.Tensor, int, Optional[Dict], Optional[Dict]]:
        """
        Generate ``B × N`` completions per prompt batch.

        Returns (all_x, N_per_prompt, td_block_data).
        """
        B = prompt_ids.shape[0]
        N = self.args.num_capr_rollouts
        device = prompt_ids.device
        mask_id = self.args.mask_id
        prompt_len = prompt_ids.shape[1]
        gen_length = self.args.max_completion_length
        seq_len = prompt_len + gen_length

        td_active = self.args.use_td_advantage and is_training

        # ---- Trunk / branch split ----
        if self.args.use_dispo:
            N_branch = max(1, int(N * self.args.dispo_branch_fraction))
            N_trunk = N - N_branch
        else:
            N_trunk = N
            N_branch = 0

        # HTS: oversample trunks for geometric pruning
        if self.args.use_hts:
            N_trunk_init = max(
                N_trunk, int(math.ceil(N_trunk * self.args.hts_oversample_ratio))
            )
        else:
            N_trunk_init = N_trunk

        # DiSPO branch timing
        num_blocks = gen_length // self.args.block_length
        steps_per_block = max(1, self.args.diffusion_steps // num_blocks)
        total_steps = num_blocks * steps_per_block
        cache_step = (
            int(total_steps * self.args.dispo_branch_step_frac)
            if self.args.use_dispo and N_branch > 0
            else -1
        )
        split_block = cache_step // steps_per_block if cache_step > 0 else num_blocks

        # ---- Phase 1: Trunk rollouts with HTS pruning + DiSPO caching ----
        trunk_x = torch.full(
            (B * N_trunk_init, seq_len), mask_id, dtype=torch.long, device=device
        )
        trunk_x[:, :prompt_len] = prompt_ids.repeat_interleave(
            N_trunk_init, dim=0
        )

        trunk_x, _, _, N_trunk_final, dispo_cache, td_block_data = self._capr_denoise_loop(
            model=model,
            x=trunk_x,
            prompt_len=prompt_len,
            is_training=is_training,
            B=B,
            cache_logits_at_step=cache_step,
            enable_hts_pruning=self.args.use_hts,
            collect_td_features=td_active,
        )
        # trunk_x: [B * N_trunk_final, seq_len]

        # ---- Phase 2: DiSPO branches from cached logits ----
        branch_x = None
        branch_td_block_data = None
        if self.args.use_dispo and N_branch > 0 and dispo_cache is not None:
            branch_block_idx = dispo_cache["block_idx"]
            branch_x, branch_td_block_data = self._dispo_generate_branches(
                model=model,
                dispo_cache=dispo_cache,
                B=B,
                N_trunk_final=N_trunk_final,
                N_branch=N_branch,
                prompt_len=prompt_len,
                is_training=is_training,
                collect_td_features=td_active,
            )
            del dispo_cache

        # ---- Interleave trunks + branches per prompt ----
        if branch_x is not None:
            N_total = N_trunk_final + N_branch
            reorder: List[int] = []
            for b in range(B):
                for t in range(N_trunk_final):
                    reorder.append(b * N_trunk_final + t)
                for r in range(N_branch):
                    reorder.append(B * N_trunk_final + b * N_branch + r)
            reorder_idx = torch.tensor(reorder, device=device, dtype=torch.long)
            all_x = torch.cat([trunk_x, branch_x], dim=0)[reorder_idx]

            # ---- Merge trunk + branch TD block data ----
            if td_block_data is not None and branch_td_block_data is not None:
                T_full = td_block_data["block_features"].shape[1]  # total blocks
                T_branch = branch_td_block_data["block_features"].shape[1]
                T_pad = T_full - T_branch  # blocks that branches missed (early blocks)

                def _pad_and_cat(trunk_t, branch_t):
                    """Prefix branch tensor with parent trunk's early blocks, then cat."""
                    if trunk_t is None or branch_t is None:
                        return trunk_t
                    # branch_t is [B * N_branch, T_branch, ...]
                    # We need to construct prefix of shape [B * N_branch, T_pad, ...]
                    branch_prefix = branch_t.new_empty(B * N_branch, T_pad, *branch_t.shape[2:])
                    for b in range(B):
                        for r in range(N_branch):
                            idx_out = b * N_branch + r
                            idx_src = b * N_trunk_final + (r % N_trunk_final)
                            branch_prefix[idx_out] = trunk_t[idx_src, 0:T_pad]
                    
                    padded = torch.cat([branch_prefix, branch_t], dim=1)
                    return torch.cat([trunk_t, padded], dim=0)[reorder_idx]

                td_block_data = {
                    "block_features": _pad_and_cat(
                        td_block_data["block_features"],
                        branch_td_block_data["block_features"],
                    ),
                    "block_unmask_mask": _pad_and_cat(
                        td_block_data["block_unmask_mask"],
                        branch_td_block_data["block_unmask_mask"],
                    ),
                    "block_emb_features": _pad_and_cat(
                        td_block_data.get("block_emb_features"),
                        branch_td_block_data.get("block_emb_features"),
                    ),
                }
            elif td_block_data is not None:
                # No branch TD data — keep trunk only but still reorder
                pass
        else:
            all_x = trunk_x
            N_total = N_trunk_final

        return all_x, N_total, td_block_data

    # ================================================================
    #  Student (Raw Diffusion) Rollout Generation
    # ================================================================

    def _generate_student_rollouts(
        self,
        model,
        x: torch.Tensor,
        prompt_len: int,
        B: int,
        N_student: int,
    ) -> torch.Tensor:
        """Generate student rollouts using bare diffusion — NO CAPR components.

        This uses the same denoising logic as the base DiffuGRPOTrainer.generate()
        but operates on the current LoRA weights.  No MetaState, DiffCon, HTS,
        DiSPO, or AR constraints are applied.  The result represents "what the
        LoRA can produce on its own" — the contrastive counterpart to
        CAPR teacher rollouts.
        """
        device = x.device
        dtype = model.dtype
        seq_len = x.shape[1]
        gen_length = seq_len - prompt_len
        mask_id = self.args.mask_id
        block_length = self.args.block_length
        steps = self.args.diffusion_steps
        temperature = self.args.temperature or 0.0
        cfg_scale = self.args.cfg_scale
        remasking = self.args.remasking
        gen_batch = self.args.capr_generation_batch_size

        num_blocks = gen_length // block_length
        steps_per_block = max(1, steps // num_blocks)
        N_total = B * N_student

        prompt_index_vec = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index_vec[:prompt_len] = True

        with torch.amp.autocast('cuda', enabled=True), torch.no_grad():
            for num_block in range(num_blocks):
                blk_start = prompt_len + num_block * block_length
                blk_end = prompt_len + (num_block + 1) * block_length

                block_mask_index = x[:, blk_start:blk_end] == mask_id
                if not block_mask_index.any():
                    continue

                num_transfer_tokens = self.get_num_transfer_tokens(
                    block_mask_index, steps_per_block
                )

                for step_i in range(steps_per_block):
                    for bs in range(0, N_total, gen_batch):
                        be = min(bs + gen_batch, N_total)
                        x_b = x[bs:be]
                        mask_idx_b = x_b == mask_id

                        if cfg_scale > 0.0:
                            un_x = x_b.clone()
                            un_x[prompt_index_vec.unsqueeze(0).expand_as(x_b)] = mask_id
                            logits = model(torch.cat([x_b, un_x], 0)).logits
                            logits, un_logits = torch.chunk(logits, 2, dim=0)
                            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                        else:
                            logits = model(x_b).logits

                        logits_noisy = self.add_gumbel_noise(logits, temperature, dtype)
                        x0 = torch.argmax(logits_noisy, dim=-1)
                        del logits_noisy

                        if remasking == "low_confidence":
                            p = F.softmax(logits.float(), dim=-1)
                            x0_p = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
                        elif remasking == "random":
                            x0_p = torch.rand(x0.shape, device=device, dtype=torch.float32)
                        else:
                            raise NotImplementedError(remasking)
                        del logits, p

                        x0_p[:, blk_end:] = -np.inf
                        x0 = torch.where(mask_idx_b, x0, x_b)
                        confidence = torch.where(mask_idx_b, x0_p, -torch.inf)

                        mb = be - bs
                        tfer_k = num_transfer_tokens[bs:be, step_i]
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

                        del x0, x0_p, confidence

        return x

    def _trim_completion_mask_to_answer(
        self,
        completions_text: List[str],
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Trim training support to the first completed answer block.

        Sudoku reward depends on the structured `<answer>...</answer>` content,
        but the model can continue generating many irrelevant tail tokens after
        the answer is already complete. Training on those tails injects noise
        into PPO and can produce large gradient spikes. When a closing answer
        tag exists, keep only tokens up to that point; otherwise keep the
        original EOS-based mask.
        """
        if completion_mask.numel() == 0:
            return completion_mask

        trimmed_mask = completion_mask.clone()
        max_len = completion_mask.shape[1]

        for i, text in enumerate(completions_text):
            spans = self._find_answer_token_spans(text, max_len)
            if spans is None:
                continue

            _, answer_end_tok, close_end_tok = spans
            prefix_len = answer_end_tok
            if close_end_tok is not None and close_end_tok > answer_end_tok:
                prefix_len = close_end_tok
            if prefix_len <= 0:
                continue

            trimmed_mask[i].zero_()
            trimmed_mask[i, :prefix_len] = 1

        return trimmed_mask

    def _find_answer_token_spans(
        self,
        text: str,
        max_len: int,
    ) -> Optional[Tuple[int, int, Optional[int]]]:
        """Locate answer token spans aligned with the actually rewarded content.

        For Sudoku-style answers, the reward keeps only digits inside the last
        `<answer>...</answer>` block and `validate_sudoku_solution()` uses only
        the first 16 digits. We mirror that here so PPO updates focus on the
        rewarded answer rather than long tails.
        """
        open_tag = "<answer>"
        close_tag = "</answer>"

        open_idx = text.rfind(open_tag)
        if open_idx < 0:
            return None

        answer_start_char = open_idx + len(open_tag)
        close_idx = text.find(close_tag, answer_start_char)
        answer_end_char = close_idx if close_idx >= 0 else len(text)
        answer_body = text[answer_start_char:answer_end_char]

        semantic_end_char = answer_end_char
        digit_matches = list(re.finditer(r"\d", answer_body))
        compact_answer = re.sub(r"\s+", "", answer_body)
        is_sudoku_like = (
            len(digit_matches) >= 16
            and len(compact_answer) > 0
            and not re.search(r"[A-Za-z=+\-*/]", answer_body)
            and (sum(ch.isdigit() for ch in compact_answer) / max(1, len(compact_answer))) >= 0.7
        )
        if is_sudoku_like:
            semantic_end_char = answer_start_char + digit_matches[15].end()

        # If the answer block never closes, it is structurally invalid under
        # the reward definition. Do not fabricate a partial answer span.
        # Keep only the pre-answer prefix and give the malformed answer tail
        # no privileged supervision.
        if close_idx < 0:
            prefix_ids = self.processing_class(
                text=text[:answer_start_char],
                add_special_tokens=False,
                return_attention_mask=False,
            )["input_ids"]
            start_tok_approx = min(len(prefix_ids), max_len)
            return start_tok_approx, start_tok_approx, None

        start_tok = min(
            len(
                self.processing_class(
                    text=text[:answer_start_char],
                    add_special_tokens=False,
                    return_attention_mask=False,
                )["input_ids"]
            ),
            max_len,
        )
        semantic_end_tok = min(
            len(
                self.processing_class(
                    text=text[:semantic_end_char],
                    add_special_tokens=False,
                    return_attention_mask=False,
                )["input_ids"]
            ),
            max_len,
        )

        close_end_tok = None
        if close_idx >= 0:
            close_end_tok = min(
                len(
                    self.processing_class(
                        text=text[: close_idx + len(close_tag)],
                        add_special_tokens=False,
                        return_attention_mask=False,
                    )["input_ids"]
                ),
                max_len,
            )

        return start_tok, semantic_end_tok, close_end_tok

    def _build_completion_token_weights(
        self,
        completions_text: List[str],
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample token weights over the valid completion span.

        When ``args.answer_region_mass`` is 0 (default), uses uniform weights
        over the trimmed support — credit assignment is left to the TD value
        head and scalar GRPO advantages.

        When ``args.answer_region_mass`` is in (0, 1] and an
        ``<answer>...</answer>`` block is detected, allocates
        ``answer_region_mass`` of the per-sample mass to tokens inside the
        answer span (which is what the reward actually scores) and the
        remaining ``1 - answer_region_mass`` to the non-answer support
        tokens.  This matters on tasks like Sudoku where the rewarded
        answer is a small fraction of a long completion and the TD blend
        empirically collapses to near zero, leaving the uniform-weighting
        assumption unsupported.

        Each sample is normalised to total mass 1 so long completions do
        not dominate the batch loss.
        """
        weights = completion_mask.float()
        max_len = completion_mask.shape[1]
        answer_mass = float(getattr(self.args, "answer_region_mass", 0.0))

        # Phase-in: ramp answer_mass linearly from 0 (uniform) to its configured
        # value as solve_rate_ema climbs from 0 to answer_region_mass_warmup_until.
        # Concentrating gradient on the 16-cell answer span before the model can
        # produce a reliable answer block accelerates cold-start drift, since
        # MoE routing jitter then lands on a tiny token budget without an
        # active anchor for restoring force.
        if answer_mass > 0.0:
            warmup_until = float(
                getattr(self.args, "answer_region_mass_warmup_until", 0.10)
            )
            if warmup_until > 1e-6:
                ramp = max(0.0, min(1.0, self._solve_rate_ema / warmup_until))
            else:
                ramp = 1.0
            answer_mass = answer_mass * ramp

        if answer_mass > 0.0 and answer_mass <= 1.0:
            for i, text in enumerate(completions_text):
                row_mask = weights[i]
                if row_mask.sum().item() <= 0:
                    continue
                spans = self._find_answer_token_spans(text, max_len)
                if spans is None:
                    continue  # no answer tags → fall back to uniform for this sample

                start_tok, semantic_end_tok, close_end_tok = spans
                answer_end = (
                    close_end_tok
                    if (close_end_tok is not None and close_end_tok > semantic_end_tok)
                    else semantic_end_tok
                )
                if answer_end <= start_tok:
                    continue

                answer_region = torch.zeros_like(row_mask)
                answer_region[start_tok:answer_end] = 1.0
                answer_region = answer_region * row_mask  # respect existing support
                answer_count = answer_region.sum().item()
                if answer_count <= 0:
                    continue

                non_answer = row_mask - answer_region
                non_answer_count = non_answer.sum().item()

                new_w = torch.zeros_like(row_mask)
                new_w = new_w + (answer_mass / answer_count) * answer_region
                if non_answer_count > 0:
                    new_w = new_w + (
                        (1.0 - answer_mass) / non_answer_count
                    ) * non_answer
                weights[i] = new_w

        per_sample_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        weights = weights / per_sample_sum
        return weights

    def _is_fresh_generation_step(self) -> bool:
        """Whether the current PPO update uses a freshly generated rollout batch."""
        return bool(getattr(self, "_last_generation_was_fresh", False))

    def _maybe_update_value_head(self, inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Update the Value Head outside the policy loss backward pass.

        COLLECTIVE-SAFETY CONTRACT
        ---------------------------
        Every rank MUST execute the same sequence of NCCL collectives in this
        function regardless of input.  Any divergent skip (e.g. an early-return
        before an all_reduce on one rank) produces an off-by-N seqnum mismatch
        that surfaces hundreds/thousands of steps later as a cryptic
        `WorkNCCL(NumelIn=1) vs WorkNCCL(NumelIn=499M)` ALLREDUCE timeout
        (one rank's small readiness allreduce lining up against the others'
        gradient bucket allreduce).

        Therefore:
          * No early return BEFORE the readiness allreduce.
          * The "do we have emb features" decision is also globally synced,
            so the gather on `current_embs` is uniform across ranks.
          * After global_ready is decided, all ranks return None together.
        """

        # ---- Defensive local readiness probe (works even if inputs is None) ----
        inputs_is_dict = isinstance(inputs, dict)
        has_block_feats = bool(
            inputs_is_dict and inputs.get("td_block_features") is not None
        )
        has_emb_feats = bool(
            inputs_is_dict and inputs.get("td_block_emb_features") is not None
        )
        has_vtargets = bool(
            inputs_is_dict and inputs.get("td_value_targets") is not None
        )

        local_ready = bool(
            self.args.use_td_advantage
            and self.td_value_head is not None
            and self.td_value_optimizer is not None
            and has_block_feats
            and has_vtargets
            and self._is_fresh_generation_step()
        )

        # All ranks must agree on (a) whether to run, AND (b) whether
        # embedding features are present.  We pack both flags into a single
        # 2-element tensor and run TWO allreduces (MIN + MAX) — exactly the
        # same collective count that every rank executes unconditionally.
        if torch.distributed.is_initialized():
            flags = torch.tensor(
                [1 if local_ready else 0, 1 if has_emb_feats else 0],
                device=self.accelerator.device,
                dtype=torch.long,
            )
            flags_min = flags.clone()
            flags_max = flags.clone()
            torch.distributed.all_reduce(flags_min, op=torch.distributed.ReduceOp.MIN)
            torch.distributed.all_reduce(flags_max, op=torch.distributed.ReduceOp.MAX)
            # Require ALL ranks to be ready (MIN==1) AND ready flag uniform (MIN==MAX).
            all_ready = bool(flags_min[0].item() == 1 and flags_max[0].item() == 1)
            # Require has_emb_feats to be uniform across ranks; otherwise
            # the gather on emb features would be rank-divergent.
            emb_uniform = bool(flags_min[1].item() == flags_max[1].item())
            global_ready = all_ready and emb_uniform
            global_has_emb = bool(flags_min[1].item() == 1)
        else:
            global_ready = local_ready
            global_has_emb = has_emb_feats

        if not global_ready:
            return None

        current_feats = inputs["td_block_features"].detach()
        current_embs = (
            inputs["td_block_emb_features"].detach() if global_has_emb else None
        )
        vtargets = inputs["td_value_targets"].detach()

        # ---- Value target clipping ----
        # When the target network is miscalibrated (e.g., calibrated for
        # reward≈1.0 but a low-reward batch arrives), raw λ-return targets
        # can swing wildly.  Clip targets to a reasonable range based on
        # the value head's recent prediction range to prevent catastrophic
        # overreaction.
        with torch.no_grad():
            pred_for_clip = self.td_value_head(current_feats, emb_features=current_embs)
            pred_mean = pred_for_clip.mean()
            pred_std = pred_for_clip.std().clamp_min(0.05)
            vtargets = vtargets.clamp(
                min=pred_mean - 4.0 * pred_std,
                max=pred_mean + 4.0 * pred_std,
            )

        if torch.distributed.is_initialized() and getattr(self.args, "td_update_main_process_only", True):
            current_feats = gather(current_feats)
            vtargets = gather(vtargets)
            # Use synchronised flag (NOT per-rank `current_embs is not None`).
            # If one rank's emb were None and others' were not, this gather
            # would be rank-divergent and trigger the same NCCL deadlock we
            # are fixing.  global_has_emb is identical on all ranks.
            if global_has_emb:
                current_embs = gather(current_embs)

        pred_values = self.td_value_head(current_feats, emb_features=current_embs)
        td_value_loss_current = F.huber_loss(pred_values, vtargets, delta=0.1)

        replay_entry = (
            current_feats.detach().cpu(),
            vtargets.detach().cpu(),
            current_embs.detach().cpu() if current_embs is not None else None,
        )
        self._vh_replay_buffer.append(replay_entry)
        if len(self._vh_replay_buffer) > self._vh_replay_max_size:
            self._vh_replay_buffer.pop(0)

        replay_loss = torch.tensor(0.0, device=current_feats.device)
        if len(self._vh_replay_buffer) > 1:
            import random as _rnd

            replay_idx = _rnd.randint(0, len(self._vh_replay_buffer) - 2)
            r_feats, r_targets, r_embs = self._vh_replay_buffer[replay_idx]
            r_feats = r_feats.to(current_feats.device)
            r_targets = r_targets.to(current_feats.device)
            r_embs = r_embs.to(current_feats.device) if r_embs is not None else None
            r_pred = self.td_value_head(r_feats, emb_features=r_embs)
            replay_loss = F.mse_loss(r_pred, r_targets)

        td_value_loss = 0.7 * td_value_loss_current + 0.3 * replay_loss

        td_loss_to_return = td_value_loss.detach()
        update_on_this_rank = (not torch.distributed.is_initialized()) or (not getattr(self.args, "td_update_main_process_only", True)) or self.accelerator.is_main_process

        if update_on_this_rank:
            self.td_value_optimizer.zero_grad()
            td_value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.td_value_head.parameters(), 1.0)
            self.td_value_optimizer.step()
            self.td_value_optimizer.zero_grad()

        # ---- Adaptive VH learning rate ----
        # When td_value_loss spikes, reduce VH LR to prevent overreaction.
        # When loss is healthy, restore to base LR.  This prevents the VH
        # from taking large gradient steps on out-of-distribution batches
        # that it has never been calibrated for.
        td_loss_val = td_value_loss.item()
        self._td_loss_history.append(td_loss_val)

        # Update running baseline (exponential moving minimum — tracks
        # the best calibration the VH has achieved, not just recent avg).
        if td_loss_val < self._td_loss_baseline:
            self._td_loss_baseline = td_loss_val
        else:
            # Slowly relax baseline upward so it adapts to non-stationarity
            self._td_loss_baseline = (
                0.999 * self._td_loss_baseline + 0.001 * td_loss_val
            )

        # LR reduction: when loss > 3× baseline, scale LR down proportionally
        loss_ratio = td_loss_val / max(self._td_loss_baseline, 1e-6)
        if loss_ratio > 3.0:
            lr_scale = min(1.0, 3.0 / loss_ratio)  # e.g. 5× baseline → 0.6× LR
            new_lr = self._vh_base_lr * max(lr_scale, 0.1)  # floor at 10%
        else:
            new_lr = self._vh_base_lr
        for pg in self.td_value_optimizer.param_groups:
            pg['lr'] = new_lr

        if update_on_this_rank and self.td_target_head is not None:
            # Adaptive Polyak tau: slow down target updates when VH is unstable
            base_tau = self._td_target_tau
            tau = base_tau * min(1.0, 3.0 / max(loss_ratio, 1.0))
            with torch.no_grad():
                for tp, op in zip(
                    self.td_target_head.parameters(),
                    self.td_value_head.parameters(),
                ):
                    tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

        # Broadcast online and target value-head weights so every rank uses the
        # same auxiliary model on the next batch without introducing custom
        # gradient collectives that can race with DeepSpeed.
        if torch.distributed.is_initialized() and getattr(self.args, "td_update_main_process_only", True):
            with torch.no_grad():
                for param in self.td_value_head.parameters():
                    torch.distributed.broadcast(param.data, src=0)
                for buffer in self.td_value_head.buffers():
                    torch.distributed.broadcast(buffer.data, src=0)
                if self.td_target_head is not None:
                    for param in self.td_target_head.parameters():
                        torch.distributed.broadcast(param.data, src=0)
                    for buffer in self.td_target_head.buffers():
                        torch.distributed.broadcast(buffer.data, src=0)

        return td_loss_to_return

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)

        prepared_inputs = inputs if isinstance(inputs, dict) else getattr(
            self, "_last_prepared_inputs", None
        )

        td_value_loss = self._maybe_update_value_head(prepared_inputs)
        if td_value_loss is not None:
            mode = "eval" if self.control.should_evaluate else "train"
            self._metrics[mode]["td_value_loss"].append(
                self.accelerator.gather_for_metrics(td_value_loss).mean().item()
            )
            # Log the adaptive TD blend for monitoring
            td_blend = getattr(self, '_last_td_blend', None)
            if td_blend is not None:
                self._metrics[mode]["td_blend"].append(td_blend)

        self._last_generation_was_fresh = False

        return loss

    # ================================================================
    #  Diffusion TD:  GAE advantage computation
    # ================================================================

    def _compute_td_advantages(
        self,
        td_block_data: Dict[str, torch.Tensor],
        rewards: torch.Tensor,
        B: int,
        N: int,
        grpo_advantages: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute per-token advantages via Generalised Advantage Estimation
        (GAE) over diffusion blocks.

        KEY MODEL-SIDE FIX:  Uses the **Target Value Network** (Polyak-averaged)
        for computing GAE advantages.  The online VH is only used for training.
        This prevents batch-to-batch VH oscillation from corrupting advantages.

        Also injects **difficulty conditioning** — per-prompt reward statistics
        are appended to VH features so the VH can learn separate value baselines
        for easy vs hard puzzles.

        Args:
            td_block_data: dict with ``block_features`` [B*N, T, 4],
                ``block_unmask_mask`` [B*N, T, gen_len], and optionally
                ``block_emb_features`` [B*N, T, model_dim].
            rewards:  terminal rewards [B*N].
            B:  number of unique prompts.
            N:  rollouts per prompt.
            grpo_advantages:  scalar GRPO advantages [B*N].

        Returns:
            per_token_advantages  [B*N, gen_len]
            block_features_6d     [B*N, T, 6]  (for value loss — includes difficulty)
            value_targets         [B*N, T]      (for value loss)
            block_emb_features    [B*N, T, D] or None  (for value loss)
        """
        device = rewards.device
        block_features_4d = td_block_data["block_features"]    # [B*N, T, 4]
        block_unmask = td_block_data["block_unmask_mask"]       # [B*N, T, gen_len]
        block_emb_features = td_block_data.get("block_emb_features")  # [B*N, T, D] or None
        T = block_features_4d.shape[1]                          # num blocks
        gen_length = block_unmask.shape[2]
        gamma = self.args.td_gamma
        lam = self.args.td_lambda
        BN = rewards.shape[0]

        # ---- Difficulty conditioning: append per-prompt reward stats ----
        # Each rollout gets the mean and std of its prompt group's rewards.
        # This tells the VH "this is a hard puzzle (low mean) / easy puzzle
        # (high mean)" so it can predict appropriate value baselines.
        grouped_rewards = rewards.view(B, N)
        prompt_reward_mean = grouped_rewards.mean(dim=1)       # [B]
        prompt_reward_std = grouped_rewards.std(dim=1)         # [B]
        # Expand to [B*N, T, 2]
        difficulty_feats = torch.stack([
            prompt_reward_mean.repeat_interleave(N),
            prompt_reward_std.repeat_interleave(N),
        ], dim=-1).unsqueeze(1).expand(-1, T, -1)             # [BN, T, 2]
        # Concatenate: [BN, T, 4] + [BN, T, 2] → [BN, T, 6]
        block_features = torch.cat([block_features_4d, difficulty_feats], dim=-1)

        # ---- Value estimates via TARGET network (stable, slow-moving) ----
        target_vh = self.td_target_head if self.td_target_head is not None else self.td_value_head
        with torch.no_grad():
            # Inject small noise to prevent Value Head from collapsing to constant.
            feat_noise = 0.01 * block_features.std() * torch.randn_like(block_features)
            noisy_emb = None
            if block_emb_features is not None:
                emb_noise = 0.01 * block_emb_features.std() * torch.randn_like(block_emb_features)
                noisy_emb = block_emb_features + emb_noise
            values = target_vh(
                block_features + feat_noise, emb_features=noisy_emb
            )  # [BN, T]

        # ---- Intermediate block rewards: terminal reward at last block
        #      + proportional shaping bonus at every block.  The shaping
        #      bonus gives dense per-block supervision; the terminal reward
        #      keeps the long-horizon bootstrap signal strong.  ----
        tokens_per_block = block_unmask.float().sum(dim=-1)     # [BN, T]
        total_unmasked = tokens_per_block.sum(dim=-1, keepdim=True).clamp_min(1.0)
        shaping_scale = 0.2  # 20% of reward goes to proportional shaping
        block_rewards = shaping_scale * rewards.unsqueeze(-1) * (tokens_per_block / total_unmasked)
        block_rewards[:, -1] = block_rewards[:, -1] + (1.0 - shaping_scale) * rewards  # terminal
        values_next = F.pad(values[:, 1:], (0, 1), value=0.0)  # V_{T+1}=0
        deltas = block_rewards + gamma * values_next - values

        # ---- GAE:  Â_t = Σ_{l≥0} (γλ)^l · δ_{t+l}  ----
        gae_advantages = torch.zeros_like(deltas)
        gae = torch.zeros(BN, device=device)
        for t in reversed(range(T)):
            gae = deltas[:, t] + gamma * lam * gae
            gae_advantages[:, t] = gae

        # ---- Value targets (λ-returns):  V*_t = Â_t + V_t  ----
        value_targets = gae_advantages + values

        # ---- Map block advantages → per-token CREDIT ATTRIBUTION ----
        attribution_temp = 1.0
        gae_shifted = gae_advantages - gae_advantages.max(dim=1, keepdim=True).values
        block_weights = F.softmax(gae_shifted / attribution_temp, dim=1)  # [BN, T]
        block_weights = block_weights * T  # mean = 1

        per_token_weights = (
            block_unmask.float() * block_weights.unsqueeze(-1)
        ).sum(dim=1)                                            # [BN, gen_len]
        per_token_weights = per_token_weights.clamp_min(1.0 / T)

        # Blend between TD-modulated GRPO and pure GRPO
        # ADAPTIVE BLEND: gate by VH calibration quality (self-correcting).
        # When td_value_loss is high → VH is miscalibrated → reduce blend
        # to avoid corrupting policy with wrong per-token credit.
        configured_blend = self.args.td_advantage_blend
        warmup_steps = 500
        step = getattr(self, '_step', 0) if hasattr(self, '_step') else 0
        global_step = getattr(self.state, 'global_step', step)
        warmup_progress = min(1.0, global_step / max(1, warmup_steps))
        scheduled_blend = 0.1 + (configured_blend - 0.1) * warmup_progress

        td_loss_hist = getattr(self, '_td_loss_history', [])
        if len(td_loss_hist) >= 10:
            # Adaptive quality gate: compare recent VH loss to running baseline.
            # baseline = exponential moving min of losses (tracks best achieved calibration)
            baseline = getattr(self, '_td_loss_baseline', 0.03)
            recent_loss = sum(td_loss_hist[-10:]) / 10.0
            # quality ∈ [0, 1]: 1.0 when loss ≈ baseline, → 0 when loss >> baseline
            # Uses soft ratio: quality = baseline² / (baseline² + recent²)
            # This gives smooth degradation and self-recovery.
            td_quality = baseline ** 2 / (baseline ** 2 + recent_loss ** 2 + 1e-10)
            blend = scheduled_blend * td_quality
        else:
            # Not enough calibration data yet — conservative blend
            blend = scheduled_blend * 0.3

        # Store for logging
        self._last_td_blend = blend

        grpo_expanded = grpo_advantages.unsqueeze(1).expand(-1, gen_length)
        effective_weights = (1.0 - blend) + blend * per_token_weights
        # Credit conservation: TD should redistribute GRPO credit across tokens,
        # not amplify the total rollout-level signal.  Without this, a batch with
        # highly concentrated block weights can inflate per-token advantages and
        # cause very large policy gradients even when KL is still modest.
        effective_weights = effective_weights / effective_weights.mean(
            dim=1, keepdim=True
        ).clamp_min(1e-6)
        
        raw_per_token_advantages = grpo_expanded * effective_weights
        
        # Re-center per-prompt (preserve zero-mean within each prompt group)
        _reshaped_adv = raw_per_token_advantages.view(B, N, gen_length)
        _mean_adv_per_prompt = _reshaped_adv.mean(dim=1, keepdim=True)
        _centered_adv = _reshaped_adv - _mean_adv_per_prompt
        # Match the RMS of TD-redistributed advantages to the RMS of the base
        # prompt-centered GRPO signal.  This keeps TD as a credit-assignment
        # mechanism rather than a hidden gain control.
        _base_token_adv = grpo_expanded.view(B, N, gen_length)
        _base_centered = _base_token_adv - _base_token_adv.mean(dim=1, keepdim=True)
        _target_rms = _base_centered.pow(2).mean(dim=(1, 2), keepdim=True).add(1e-6).sqrt()
        _current_rms = _centered_adv.pow(2).mean(dim=(1, 2), keepdim=True).add(1e-6).sqrt()
        _centered_adv = _centered_adv * (_target_rms / _current_rms)
        
        per_token_advantages = _centered_adv.view(B * N, gen_length)

        return per_token_advantages, block_features, value_targets, block_emb_features

    # NOTE: We intentionally reuse the base forward_process and
    # _get_per_token_logps implementations. The base trainer decides which
    # completion tokens are active for the current policy-evaluation mask, while
    # CAPR supplies task-side completion_token_weights that trim training support
    # to the answer-bearing portion of each rollout.

    # ================================================================
    #  _generate_and_score_completions  (overrides base)
    # ================================================================

    @profiling_decorator
    def _generate_and_score_completions(
        self, inputs: Union[Dict[str, Any], list[Dict[str, Any]]]
    ) -> Dict[str, torch.Tensor]:
        """
        CAPR generation + scoring pipeline:
          1. Tokenise B prompts.
          2. Generate N completions per prompt (CAPR denoising).
          3. Compute rewards.
          4. Compute GRPO advantages (mean-subtracted per prompt group).
          5. Compute old / ref log-probs for PPO.
          6. Return dict consumed by ``compute_loss``.
        """
        device = self.accelerator.device
        mode = "eval" if self.control.should_evaluate else "train"
        is_training = mode == "train"

        # Capture the competence anchor from the loaded checkpoint at the
        # very first training generation, before any policy update has been
        # applied. This makes the anchor available for drift defense
        # throughout dense warmup, instead of only after the model first
        # exceeds warmup_solve_rate.
        if (
            is_training
            and not self._competence_anchor_ready
            and getattr(self.args, "capture_anchor_at_start", True)
        ):
            self._capture_competence_anchor()
            if self.accelerator.is_main_process:
                print(
                    f"[CAPR] Captured competence anchor at training start "
                    f"(step={self.state.global_step})"
                )

        # ---- Explode inputs ----
        if isinstance(inputs, dict):
            first_val = next(iter(inputs.values()))
            if isinstance(first_val, (list, tuple)):
                inputs_list = [
                    {k: v[i] for k, v in inputs.items()}
                    for i in range(len(first_val))
                ]
            else:
                inputs_list = [inputs]
        elif isinstance(inputs, list):
            inputs_list = inputs
        else:
            inputs_list = [inputs]

        # ---- De-duplicate prompts ----
        # The GRPOTrainer dataloader repeats each unique prompt
        # num_generations times.  We only need unique prompts because
        # CAPR internally generates num_capr_rollouts per unique prompt.
        inputs_unique = inputs_list[:: self.num_generations]

        prompts = [x["prompt"] for x in inputs_unique]
        prompts_text = [
            maybe_apply_chat_template(ex, self.processing_class)["prompt"]
            for ex in inputs_unique
        ]
        prompt_inputs = self.processing_class(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_inputs = Trainer._prepare_inputs(self, prompt_inputs)
        prompt_ids = prompt_inputs["input_ids"]
        prompt_mask = prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        B = prompt_ids.shape[0]
        prompt_length = prompt_ids.shape[1]

        # ============================================================
        #  1.  CAPR Generation
        # ============================================================
        with unwrap_model_for_generation(
            self.model_wrapped, self.accelerator
        ) as unwrapped_model:
            all_x, N_total, td_block_data = self._capr_generate_all(
                model=unwrapped_model,
                prompt_ids=prompt_ids,
                is_training=is_training,
            )

        prompt_ids_exp = all_x[:, :prompt_length]
        completion_ids = all_x[:, prompt_length:]

        # Completion mask (up to first EOS)
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full(
            (is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device
        )
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[
            is_eos.any(dim=1)
        ]
        seq_indices = torch.arange(is_eos.size(1), device=device).expand(
            is_eos.size(0), -1
        )
        completion_mask = (seq_indices <= eos_idx.unsqueeze(1)).int()

        # ============================================================
        #  2.  Rewards
        # ============================================================
        completions_text = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )
        completion_mask = self._trim_completion_mask_to_answer(
            completions_text, completion_mask
        )
        completion_token_weights = self._build_completion_token_weights(
            completions_text, completion_mask
        )

        expanded_inputs: List[Dict] = []
        expanded_prompts: List = []
        for b in range(B):
            for _ in range(N_total):
                expanded_inputs.append(inputs_unique[b])
                expanded_prompts.append(prompts[b])

        if is_conversational(inputs_unique[0]):
            completions: Any = []
            for prompt, comp_text in zip(expanded_prompts, completions_text):
                bootstrap = (
                    prompt[-1]["content"]
                    if prompt[-1]["role"] == "assistant"
                    else ""
                )
                completions.append(
                    [{"role": "assistant", "content": bootstrap + comp_text}]
                )
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(
            B * N_total, len(self.reward_funcs), device=device
        )
        for i, (reward_func, _) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                rname = f"reward {reward_func.config._name_or_path.split('/')[-1]}"
            else:
                rname = reward_func.__name__

            with profiling_context(self, rname):
                keys = [
                    k for k in expanded_inputs[0]
                    if k not in ("prompt", "completion")
                ]
                reward_kwargs = {
                    k: [ex[k] for ex in expanded_inputs] for k in keys
                }
                out = reward_func(
                    prompts=expanded_prompts,
                    completions=completions,
                    step=self._step,
                    run_name=self.args.output_dir,
                    **reward_kwargs,
                )
                out = [r if r is not None else torch.nan for r in out]
                rewards_per_func[:, i] = torch.tensor(
                    out, dtype=torch.float32, device=device
                )

        # Gather across processes.
        # HTS can leave each rank with a different local N_total. Pad to the
        # maximum local size before gather, then unpad using the per-rank sizes.
        local_size = B * N_total
        local_size_t = torch.tensor([local_size], device=device, dtype=torch.long)
        if self.accelerator.num_processes > 1:
            all_sizes = gather(local_size_t)
            max_local = int(all_sizes.max().item())
        else:
            all_sizes = local_size_t
            max_local = local_size

        if local_size < max_local:
            pad_rows = max_local - local_size
            pad = torch.full(
                (pad_rows, rewards_per_func.shape[1]),
                float("nan"),
                device=device,
                dtype=rewards_per_func.dtype,
            )
            rewards_per_func_padded = torch.cat([rewards_per_func, pad], dim=0)
        else:
            rewards_per_func_padded = rewards_per_func

        rewards_per_func_g_padded = gather(rewards_per_func_padded)
        real_slices = []
        for p in range(self.accelerator.num_processes):
            start = p * max_local
            end = start + int(all_sizes[p].item())
            real_slices.append(rewards_per_func_g_padded[start:end])
        rewards_per_func_g = torch.cat(real_slices, dim=0)
        rewards_g = (
            rewards_per_func_g * self.reward_weights.to(device).unsqueeze(0)
        ).nansum(dim=1)

        my_rank = self.accelerator.process_index
        my_offset = int(all_sizes[:my_rank].sum().item()) if my_rank > 0 else 0
        local_rewards = rewards_g[my_offset : my_offset + local_size]

        # ============================================================
        #  3.  GRPO Advantages  (one-way dense warmup -> binary)
        # ============================================================
        prompt_mask_exp = prompt_mask.repeat_interleave(N_total, dim=0)

        # Keep dense grouped rewards for logging and TD advantages
        grouped = local_rewards.view(B, N_total)
        mean_grouped = grouped.mean(dim=1)
        std_grouped = grouped.std(dim=1)

        binary_threshold = getattr(self.args, 'binary_reward_threshold', 0.99)
        grouped_binary = (grouped >= binary_threshold).float()  # [B, N_total]
        mean_binary = grouped_binary.mean(dim=1)
        std_binary = grouped_binary.std(dim=1)

        # Dense pairwise advantages are also used as a binary-phase fallback
        # on prompt groups where binarization produces zero variance.
        pairwise_diff = grouped.unsqueeze(2) - grouped.unsqueeze(1)
        margin_temp = std_grouped.unsqueeze(1).unsqueeze(2).clamp_min(0.05)
        pairwise_pref = torch.tanh(pairwise_diff / margin_temp)
        dense_pairwise_advantages = pairwise_pref.mean(dim=2)
        dense_pairwise_advantages = (
            dense_pairwise_advantages
            - dense_pairwise_advantages.mean(dim=1, keepdim=True)
        )

        current_solve_rate = grouped_binary.mean().item()
        solve_ema_alpha = getattr(self.args, "solve_rate_ema_alpha", 0.02)
        self._solve_rate_ema = (
            solve_ema_alpha * current_solve_rate
            + (1.0 - solve_ema_alpha) * self._solve_rate_ema
        )
        self._peak_solve_rate = max(self._peak_solve_rate, self._solve_rate_ema)

        warmup_solve_rate = getattr(self.args, "warmup_solve_rate", 0.1)
        in_binary_phase = self._peak_solve_rate >= warmup_solve_rate
        in_dense_warmup = not in_binary_phase
        training_phase = "binary" if in_binary_phase else "dense_warmup"
        binary_dense_fallback_ratio = 0.0

        if in_binary_phase:
            base_advantages = grouped_binary - mean_binary.unsqueeze(1)
            dense_residual = getattr(self.args, "binary_dense_advantage_residual", 0.0)
            if dense_residual > 0.0:
                base_advantages = (
                    (1.0 - dense_residual) * base_advantages
                    + dense_residual * dense_pairwise_advantages
                )
            if getattr(self.args, "binary_zero_std_dense_fallback", True):
                zero_std_groups = (std_binary < 1e-6).unsqueeze(1)
                base_advantages = torch.where(
                    zero_std_groups,
                    dense_pairwise_advantages,
                    base_advantages,
                )
                binary_dense_fallback_ratio = zero_std_groups.float().mean().item()
            zero_frac_source = std_binary
        else:
            # Pairwise-bounded dense warmup is more data-agnostic than using raw
            # reward deltas directly. It gives cold-start gradient without letting
            # dataset-specific reward scale dominate the policy step.
            base_advantages = dense_pairwise_advantages
            zero_frac_source = std_grouped

        advantages = base_advantages.view(B * N_total)

        # ============================================================
        #  3b.  Diffusion TD Advantages  (per-block → per-token)
        # ============================================================
        td_per_token_advantages = None
        td_block_features = None
        td_value_targets = None
        td_block_emb_features = None

        if (
            self.args.use_td_advantage
            and td_block_data is not None
            and self.td_value_head is not None
        ):
            td_per_token_advantages, td_block_features, td_value_targets, td_block_emb_features = (
                self._compute_td_advantages(
                    td_block_data=td_block_data,
                    rewards=local_rewards,
                    B=B,
                    N=N_total,
                    grpo_advantages=advantages,
                )
            )

        # ============================================================
        #  4.  Old / Ref Log-Probs for PPO
        # ============================================================
        logits_to_keep = completion_ids.size(1)
        prompt_completion_ids = torch.cat(
            [prompt_ids_exp, completion_ids], dim=1
        )

        if self.args.random_masking:
            # Use one diffusion mask per prepared PPO batch and reuse it across
            # all PPO iterations. Reusing a rollout batch while changing the
            # perturbation seed each iteration creates a different objective on
            # the same advantages, which is the main source of CAPR's second-
            # iteration gradient spike.
            shared_mask_seed = int(
                torch.randint(0, 2**12, (1,), device=device).item()
            )
            mask_seeds = [shared_mask_seed] * self.num_iterations
        else:
            mask_seeds = [42] * self.num_iterations

        with torch.no_grad():
            pci_exp = prompt_completion_ids.unsqueeze(0).expand(
                self.num_iterations, -1, -1
            )
            if self.num_iterations > 1:
                old_per_token_logps = self._get_per_token_logps(
                    self.model, pci_exp, logits_to_keep, mask_seeds
                )
            else:
                old_per_token_logps = None

            if self.beta == 0.0:
                ref_per_token_logps = None
            else:
                with self.accelerator.unwrap_model(
                    self.model
                ).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, pci_exp, logits_to_keep, mask_seeds
                    )

            if is_training and self._competence_anchor_ready and (
                self._peak_solve_rate >= warmup_solve_rate
                or getattr(self.args, "anchor_active_in_dense_warmup", True)
            ):
                anchor_per_token_logps = self._get_competence_anchor_per_token_logps(
                    pci_exp,
                    logits_to_keep,
                    mask_seeds,
                )
            else:
                anchor_per_token_logps = None

        # ============================================================
        #  5.  Logging
        # ============================================================
        # Track how many prompt groups have near-zero reward variance
        # (indicates advantage collapse — rank-based advantages mitigate this)
        # zero_std on BINARY rewards = fraction of groups with no useful PPO signal
        # (either all correct or all wrong)
        zero_std_count = (std_binary < 1e-6).sum().item()
        zero_std_ratio = (
            zero_std_count / std_binary.numel() if std_binary.numel() > 0 else 0.0
        )
        # toxic = fraction of groups where NO rollout solved the puzzle
        toxic_batch_ratio = (mean_binary < 1e-6).float().mean().item()
        comp_len = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1))
            .float().mean().item()
        )
        self._metrics[mode]["completion_length"].append(comp_len)
        self._metrics[mode]["zero_std_ratio"].append(zero_std_ratio)
        self._metrics[mode]["toxic_batch_ratio"].append(toxic_batch_ratio)
        self._metrics[mode]["collapse_recovery"].append(
            float(self._consecutive_zero_reward_batches)
        )
        self._metrics[mode]["adaptive/solve_rate_ema"].append(float(self._solve_rate_ema))
        self._metrics[mode]["adaptive/peak_solve_rate"].append(float(self._peak_solve_rate))
        self._metrics[mode]["adaptive/training_phase"].append(1.0 if in_binary_phase else 0.0)
        self._metrics[mode]["adaptive/binary_dense_fallback_ratio"].append(
            float(binary_dense_fallback_ratio)
        )

        for i, rf in enumerate(self.reward_funcs):
            if isinstance(rf, nn.Module):
                rname = rf.config._name_or_path.split("/")[-1]
            else:
                rname = rf.__name__
            self._metrics[mode][f"rewards/{rname}"].append(
                torch.nanmean(rewards_per_func_g[:, i]).item()
            )
        self._metrics[mode]["reward"].append(rewards_g.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped.mean().item())

        # ---- Self-Distillation: log correct rollout statistics ----
        if is_training and getattr(self.args, 'self_distillation_weight', 0) > 0:
            sd_threshold = getattr(self.args, 'self_distillation_min_best_reward', 0.99)
            n_correct_rollouts = (local_rewards >= sd_threshold).sum().item()
            self._metrics[mode]["self_distill/n_correct"].append(float(n_correct_rollouts))
            self._metrics[mode]["self_distill/best_of_n_reward"].append(
                grouped.max(dim=1).values.mean().item()
            )
            self._metrics[mode]["self_distill/worst_of_n_reward"].append(
                grouped.min(dim=1).values.mean().item()
            )

        # ---- CAPR state tracking for checkpoint persistence ----
        self._capr_state["reward_history"].append(
            (int(self.state.global_step), float(rewards_g.mean().item()))
        )
        self._capr_state["total_episodes"] += int(B * N_total)

        if is_training:
            reward_history = self._capr_state["reward_history"]
            if reward_history:
                window = reward_history[-50:]
                rolling_avg_reward = sum(r for _, r in window) / len(window)
                should_update_anchor = False
                update_reason = ""

                # Condition 1: rolling reward exceeds all-time best
                # NOTE: best-checkpoint tracking is UNCONDITIONAL — it must
                # NOT be gated on warmup_solve_rate. When warmup_solve_rate
                # is set to an impossible value (e.g. 999.0 to force dense
                # mode), gating here would leave best_reward at -inf forever
                # and the best checkpoint would never update.
                if rolling_avg_reward > self._capr_state["best_reward"] + 1e-6:
                    self._capr_state["best_reward"] = rolling_avg_reward
                    self._capr_state["best_step"] = self.state.global_step
                    should_update_anchor = True
                    update_reason = f"new best reward={rolling_avg_reward:.4f}"

                # Condition 2: solve_rate_ema reached a new peak.
                # This ensures the anchor advances when the model improves
                # even if rolling reward hasn't exceeded a historical peak
                # from a previous run's checkpoint.
                if (
                    self._solve_rate_ema >= self._peak_solve_rate - 1e-6
                    and self._peak_solve_rate > 0
                    and self._competence_anchor_ready
                ):
                    should_update_anchor = True
                    update_reason = f"solve_rate_ema={self._solve_rate_ema:.4f} matched peak"

                if should_update_anchor:
                    self._capture_competence_anchor()
                    if self.accelerator.is_main_process:
                        print(
                            f"[CAPR] Updated competence anchor at step {self.state.global_step} "
                            f"({update_reason}, solve_rate_ema={self._solve_rate_ema:.4f})"
                        )

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
        ):
            p_log = gather_object(prompts_text)
            c_log = gather_object(
                [completions_text[b * N_total] for b in range(B)]
            )
            r_log = rewards_g[: len(p_log)].tolist()
            if self.accelerator.is_main_process:
                if is_rich_available():
                    print_prompt_completions_sample(
                        p_log, c_log, r_log, self.state.global_step
                    )
                if (
                    self.args.report_to
                    and "wandb" in self.args.report_to
                    and wandb.run is not None
                ):
                    import pandas as pd
                    df = pd.DataFrame({
                        "step": [str(self.state.global_step)] * len(r_log),
                        "prompt": p_log,
                        "completion": c_log,
                        "reward": r_log,
                    })
                    wandb.log({"completions": wandb.Table(dataframe=df)})

        # ============================================================
        #  6.  Return
        # ============================================================
        return {
            "prompt_ids": prompt_ids_exp,
            "prompt_mask": prompt_mask_exp,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "completion_token_weights": completion_token_weights,
            "old_per_token_logps": (
                old_per_token_logps if old_per_token_logps is not None else []
            ),
            "ref_per_token_logps": (
                ref_per_token_logps if ref_per_token_logps is not None else []
            ),
            "anchor_per_token_logps": (
                anchor_per_token_logps if anchor_per_token_logps is not None else []
            ),
            "advantages": advantages,
            "local_rewards": local_rewards,
            "B": B,
            "N_total": N_total,
            "in_dense_warmup": in_dense_warmup,
            "mask_seeds": mask_seeds,
            # Diffusion TD fields (None when TD is disabled)
            "td_per_token_advantages": td_per_token_advantages,
            "td_block_features": td_block_features,
            "td_value_targets": td_value_targets,
            "td_block_emb_features": td_block_emb_features,
        }

    # ================================================================
    #  Loss  (PPO clipped  +  KL  +  DiffCon χ² f-divergence)
    # ================================================================

    @profiling_decorator
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        if return_outputs:
            raise ValueError("CAPRTrainer does not support return_outputs")

        prompt_ids = inputs["prompt_ids"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        completion_token_weights = inputs.get(
            "completion_token_weights", completion_mask.float()
        )
        mask_seeds = inputs["mask_seeds"]

        suppress_regularization = False
        collapse_recovery_mode = False
        zero_signal_frac = 0.0
        in_dense_warmup = bool(inputs.get("in_dense_warmup", False))
        warmup_solve_rate = getattr(self.args, "warmup_solve_rate", 0.1)

        # ---- Generic collapse detector (cold-start drift defense) ----
        # Track cumulative running counts of (a) very short completions,
        # (b) length-cap pinning, and (c) zero reward variance. Trigger only
        # after `collapse_detector_consecutive_steps` consecutive batches.
        # The detector fires regardless of training phase, since cold-start
        # collapses (both length-cap and short-output) happen during dense
        # warmup before binary-phase defenses can engage.
        generic_collapse_active = False
        max_completion_length = float(
            getattr(self.args, "max_completion_length", 256)
        )
        cd_min_len = float(
            getattr(self.args, "collapse_detector_min_completion_length", 40.0)
        )
        cd_max_ratio = float(
            getattr(self.args, "collapse_detector_max_completion_length_ratio", 0.98)
        )
        cd_min_std = float(
            getattr(self.args, "collapse_detector_min_reward_std", 0.005)
        )
        cd_consec = int(
            getattr(self.args, "collapse_detector_consecutive_steps", 4)
        )
        cd_brake = str(
            getattr(self.args, "collapse_detector_brake", "zero_ppo_strong_anchor")
        ).lower()

        # Per-batch summary stats for the detector. completion_token_weights
        # is normalised to total mass 1 per sample; multiply by completion_mask
        # tokens via the inputs to get a length proxy. We use completion_mask
        # if present, otherwise fall back to a constant.
        cm = inputs.get("completion_mask")
        if cm is not None and cm.numel() > 0:
            mean_completion_len = cm.float().sum(dim=1).mean().item()
        else:
            mean_completion_len = float(max_completion_length)

        batch_reward_std = 0.0
        if "local_rewards" in inputs and "B" in inputs:
            _br = inputs["local_rewards"]
            _Bp = inputs["B"]
            _Np = inputs["N_total"]
            _gr = _br.view(_Bp, _Np)
            batch_reward_std = _gr.std(dim=1).mean().item()

        if cd_min_len > 0 and mean_completion_len < cd_min_len:
            self._consec_short_completion_batches += 1
        else:
            self._consec_short_completion_batches = 0

        if (
            cd_max_ratio < 1.0
            and mean_completion_len >= cd_max_ratio * max_completion_length
        ):
            self._consec_capped_completion_batches += 1
        else:
            self._consec_capped_completion_batches = 0

        if cd_min_std > 0 and batch_reward_std < cd_min_std:
            self._consec_low_std_batches += 1
        else:
            self._consec_low_std_batches = 0

        if (
            self._consec_short_completion_batches >= cd_consec
            or self._consec_capped_completion_batches >= cd_consec
            or self._consec_low_std_batches >= cd_consec
        ):
            generic_collapse_active = True
        # Length-based triggers without low reward std are usually false
        # positives (productive long reasoning, or naturally short answers
        # before the model learns to fill the answer block). Require the
        # variance trigger to coincide with the length triggers; the
        # variance trigger alone still fires (true zero-signal collapse).
        if generic_collapse_active and self._consec_low_std_batches < cd_consec:
            length_only_trigger = (
                self._consec_short_completion_batches >= cd_consec
                or self._consec_capped_completion_batches >= cd_consec
            )
            if length_only_trigger:
                generic_collapse_active = False
        self._generic_collapse_active = generic_collapse_active

        # ---- Single-iteration dense warmup ----
        # During dense warmup, advantages from the first PPO iteration are
        # noisy and biased; running additional iterations on the same batch
        # multiplies the drift per generation. Mark the second-and-later
        # iterations to be neutralised below (PPO term zeroed, KL/anchor
        # still able to run). We do this by zeroing the per-token loss
        # contribution rather than early-returning, to keep the loss graph
        # connected for DeepSpeed/Accelerate backward.
        this_itr_idx_pre = (self._step - 1) % self.args.num_iterations
        skip_dense_warmup_iter = bool(
            in_dense_warmup
            and this_itr_idx_pre > 0
            and getattr(self.args, "dense_warmup_single_iteration", True)
        )
        if "local_rewards" in inputs and "B" in inputs:
            batch_rewards = inputs["local_rewards"]
            B_p = inputs["B"]
            N_p = inputs["N_total"]
            grouped_r = batch_rewards.view(B_p, N_p)
            binary_threshold = getattr(self.args, "binary_reward_threshold", 0.99)
            grouped_binary = (grouped_r >= binary_threshold).float()

            if in_dense_warmup:
                group_stds = grouped_r.std(dim=1)
                zero_signal_frac = (group_stds < 1e-6).float().mean().item()
                self._consecutive_zero_reward_batches = 0
                if zero_signal_frac > 0.99:
                    suppress_regularization = True
            else:
                group_stds = grouped_binary.std(dim=1)
                zero_signal_frac = (group_stds < 1e-6).float().mean().item()

                batch_mean_binary = grouped_binary.mean().item()
                if batch_mean_binary < 0.01 and zero_signal_frac > 0.99:
                    self._consecutive_zero_reward_batches += 1
                else:
                    self._consecutive_zero_reward_batches = 0

                if zero_signal_frac > 0.99:
                    if batch_mean_binary < 0.01:
                        min_consecutive = getattr(self.args, "collapse_recovery_min_consecutive_batches", 3)
                        # Gate on peak > 5%: collapse recovery is for models
                        # that WERE competent and collapsed. With peak ~0.5%,
                        # the model was never good — false-positive collapse
                        # recovery blasts it with massive KL toward the base
                        # model (which can't solve sudoku), undoing any learning.
                        collapse_recovery_threshold = max(warmup_solve_rate, 0.05)
                        if (
                            self._consecutive_zero_reward_batches >= min_consecutive
                            and self._peak_solve_rate > collapse_recovery_threshold
                        ):
                            collapse_recovery_mode = True
                    else:
                        suppress_regularization = True

        if completion_token_weights.sum() < 1e-6:
            suppress_regularization = True

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        logits_to_keep = completion_ids.size(1)

        this_itr_idx = (self._step - 1) % self.args.num_iterations
        this_itr_mask_seed = mask_seeds[this_itr_idx]
        input_ids = input_ids.unsqueeze(0)

        per_token_logps, policy_mask = self._get_per_token_logps(
            model, input_ids, logits_to_keep, [this_itr_mask_seed], return_mask=True
        )
        per_token_logps = per_token_logps.squeeze(0)
        policy_mask = policy_mask.squeeze(0)
        effective_token_weights = completion_token_weights * policy_mask
        policy_mass_per_seq = effective_token_weights.sum(dim=1)
        zero_policy_seq_ratio = (policy_mass_per_seq < 1e-6).float().mean()
        nonzero_policy_seq_ratio = 1.0 - zero_policy_seq_ratio

        # ---- PPO clipped surrogate ----
        td_active = (
            self.args.use_td_advantage
            and inputs.get("td_per_token_advantages") is not None
        )
        old_per_token_logps = (
            inputs["old_per_token_logps"][this_itr_idx].squeeze(0)
            if self.num_iterations > 1
            else per_token_logps.detach()
        )

        ratio = torch.exp(per_token_logps - old_per_token_logps)

        reference_kl_est = 0.0
        solve_rate_ratio = 1.0
        trust_region_scale = 1.0
        drift_severity = 0.0
        if self.beta != 0.0 and len(inputs["ref_per_token_logps"]) > 0:
            ref_logps_for_metrics = inputs["ref_per_token_logps"][this_itr_idx].squeeze(0)
            ref_log_ratio = ref_logps_for_metrics - per_token_logps
            ref_safe_log_ratio = torch.clamp(ref_log_ratio, min=-2.0, max=2.0)
            ref_kl_proxy = torch.exp(ref_safe_log_ratio) - ref_safe_log_ratio - 1.0
            reference_kl_est = ref_kl_proxy.mean().item()

        if self._peak_solve_rate > 1e-6:
            solve_rate_ratio = min(1.0, self._solve_rate_ema / max(self._peak_solve_rate, 1e-6))

        # ---- Adaptive clip range: tighten when KL is already high ----
        # High KL means the policy has drifted far from the reference.
        # Allowing large ratio swings on top of that causes the wild
        # oscillations that precede collapse.  Shrink epsilon when KL
        # is above a safe threshold to prevent over-correction.
        effective_epsilon = self.epsilon
        if "local_rewards" in inputs:
            # Use per_token_kl from prev iteration if available, otherwise
            # estimate from old logps.  Simple proxy: use the mean KL from
            # the last logged value.
            mean_kl_est = (per_token_logps - old_per_token_logps).abs().mean().item()
            kl_threshold = 0.5
            if mean_kl_est > kl_threshold:
                # Shrink epsilon proportionally: kl=0.5→eps, kl=1.5→eps/3
                shrink = kl_threshold / max(mean_kl_est, kl_threshold)
                effective_epsilon = self.epsilon * max(shrink, 0.3)

        # Drift detection: only meaningful when the model has a real peak
        # solve rate (>5%). At 0.5%, the solve_rate_ratio fluctuates wildly
        # due to noise, creating phantom "drift" signals that tighten
        # epsilon and inflate reg_scale on every step.
        drift_detection_threshold = max(warmup_solve_rate, 0.05)
        if not in_dense_warmup and self._peak_solve_rate > drift_detection_threshold:
            drift_signal = max(0.0, 1.0 - solve_rate_ratio)
            ref_kl_signal = max(0.0, min(1.0, (reference_kl_est - 0.25) / 0.5))
            drift_severity = max(drift_signal, ref_kl_signal)
            trust_region_scale = max(0.35, 1.0 - 0.6 * drift_severity)
            effective_epsilon = effective_epsilon * trust_region_scale

        clipped = torch.clamp(ratio, 1 - effective_epsilon, 1 + effective_epsilon)

        if td_active:
            advantages = inputs["td_per_token_advantages"]  # [B*N, gen_len]
            surr1 = ratio * advantages
            surr2 = clipped * advantages
            adv_positive = (advantages > 0).float()
        else:
            advantages = inputs["advantages"]                # [B*N] scalar
            surr1 = ratio * advantages.unsqueeze(1)
            surr2 = clipped * advantages.unsqueeze(1)
            adv_positive = (advantages > 0).float().unsqueeze(1)

        # ---- Symmetric PPO (root-cause fix for gradient explosions) ----
        # Standard min(surr1, surr2) only clips positive-advantage tokens.
        # For NEGATIVE advantages with large ratio, min() selects the
        # unclipped value → loss=855 → grad_norm=1.3M → weight corruption.
        # Fix: use max() for negative advantages → both directions are
        # properly trust-region bounded.  Per-token loss is now naturally
        # limited to ±(1+ε)·|A_max| ≈ ±1.2 — no clamps needed.
        per_token_loss = -(
            adv_positive * torch.min(surr1, surr2) +
            (1 - adv_positive) * torch.max(surr1, surr2)
        )
        ppo_per_token_loss = per_token_loss
        # trust_region_scale is applied to EPSILON only (clip range), not loss
        # magnitude. Scaling both double-suppresses PPO during drift, leaving
        # no RL learning signal at all.

        # Generic collapse brake: when the detector has fired and the brake
        # is set to zero PPO + strong anchor, the policy gradient term is
        # set to zero so the only learning signal is KL toward reference and
        # the (boosted) competence anchor. PPO with collapsed rollouts is
        # actively harmful — every rollout has identical reward, so any
        # advantage is noise that further confirms the collapsed mode.
        if generic_collapse_active and cd_brake == "zero_ppo_strong_anchor":
            per_token_loss = per_token_loss * 0.0
        # Same neutralisation for skipped second-iteration dense-warmup
        # batches: keep the graph connected but contribute zero policy
        # gradient. KL and anchor terms still apply downstream.
        if skip_dense_warmup_iter:
            per_token_loss = per_token_loss * 0.0

        # ---- Regularization scaling ----
        # Two regimes:
        # 1) Normal training: small reward-proportional KL tether.
        # 2) Collapse recovery: STRONG KL to pull model back to reference.
        #    The reference (synced periodically) produces coherent text;
        #    the collapsed model produces garbage.  KL toward the reference
        #    is the ONLY way to restore coherent generation.
        if collapse_recovery_mode:
            n_consec = min(self._consecutive_zero_reward_batches, 20)
            reg_min = getattr(self.args, "collapse_recovery_scale_min", 3.0)
            reg_max = getattr(self.args, "collapse_recovery_scale_max", 10.0)
            reg_scale = reg_min + (reg_max - reg_min) * (n_consec / 20.0)
        elif suppress_regularization:
            reg_scale = 0.0
        else:
            batch_mean_success = 0.0
            if "local_rewards" in inputs:
                binary_threshold = getattr(self.args, "binary_reward_threshold", 0.99)
                batch_mean_success = (
                    inputs["local_rewards"] >= binary_threshold
                ).float().mean().item()
            reg_scale = 0.01 + 0.09 * max(0.0, min(1.0, batch_mean_success))
            reg_scale = reg_scale * max(0.0, 1.0 - zero_signal_frac)
            if not in_dense_warmup and self._peak_solve_rate > drift_detection_threshold:
                drift_boost = 1.0 + max(0.0, 1.0 - solve_rate_ratio) + max(0.0, reference_kl_est - 0.25)
                reg_scale = reg_scale * min(drift_boost, 3.0)
                # Floor: when batch success is low, the base reg_scale is ~0.01,
                # giving beta_eff ~0.0001 — negligible even at KL=1.2. Enforce a
                # minimum so KL regularization can still exert real gradient.
                if drift_severity > 0.3:
                    reg_scale = max(reg_scale, 0.3 * drift_severity)
            if in_dense_warmup:
                # Dense-warmup KL floor: cold-start drift collapses happen
                # before any binary-phase defense exists. Without a floor,
                # `reg_scale ~ 0.01 * (1 - zero_signal_frac) ~ 0` and the
                # KL tether to the reference is effectively off, allowing
                # train/kl to grow from 0.007 to >1.0 in <50 steps.
                dense_warmup_floor = float(
                    getattr(self.args, "dense_warmup_reg_floor", 0.5)
                )
                if dense_warmup_floor > 0.0:
                    reg_scale = max(reg_scale, dense_warmup_floor)

            # Generic collapse detector brake: when cold-start drift drives
            # the policy into a degenerate attractor (length-cap pinning or
            # output collapse), apply a strong KL pull toward the reference
            # regardless of phase. This complements the binary-phase
            # collapse_recovery_mode for failures that occur in dense warmup.
            if generic_collapse_active and cd_brake == "zero_ppo_strong_anchor":
                reg_scale = max(reg_scale, 3.0)

        # ---- Full-sequence KL regularization ----
        # KL is measured against the pretrained base model (LoRA disabled).
        #
        # CRITICAL INSIGHT:  The pretrained base cannot solve sudoku.
        # As the LoRA learns sudoku, KL against the base MONOTONICALLY
        # INCREASES.  With constant β, this creates an ever-growing
        # force pulling the model BACK toward the pretrained weights —
        # actively un-learning sudoku.  On zero-signal batches (30%),
        # KL is the ONLY gradient, creating pure backward drag.
        #
        # FIX: Keep KL as a small tether that fades on low-reward batches,
        # where the reference policy is actively unhelpful for task recovery.
        per_token_kl = None
        ref_per_token_logps = None
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"][
                this_itr_idx
            ].squeeze(0)

            beta_effective = self.beta * reg_scale

            log_ratio = ref_per_token_logps - per_token_logps
            safe_log_ratio = torch.clamp(log_ratio, min=-2.0, max=2.0)
            per_token_kl = torch.exp(safe_log_ratio) - safe_log_ratio - 1.0

            per_token_loss = per_token_loss + beta_effective * per_token_kl

        # ---- DiffCon: χ² f-divergence ----
        # Same reward-aware scaling as KL: don't penalize policy change
        # when the policy is already producing high-reward completions.
        per_token_chi_sq = None
        if (
            self.args.use_diffcon
            and self.args.diffcon_weight > 0.0
            and ref_per_token_logps is not None
        ):
            logp_diff = per_token_logps - ref_per_token_logps

            active_mass = effective_token_weights / effective_token_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1e-8)
            diff_mean = (logp_diff * active_mass).sum(dim=1, keepdim=True)
            diff_centered = logp_diff - diff_mean
            diff_rms = (
                (diff_centered.pow(2) * active_mass).sum(dim=1, keepdim=True)
                .add(1e-6)
                .sqrt()
            )
            diff_normalized = diff_centered / diff_rms.clamp_min(1.0)

            excess_push = F.relu(diff_normalized - 1.0)
            per_token_chi_sq = excess_push.pow(2)

            # Apply same reward-aware scaling as KL
            diffcon_effective = self.args.diffcon_weight * reg_scale
            per_token_loss = (
                per_token_loss + diffcon_effective * per_token_chi_sq
            )

        weight_sum = effective_token_weights.sum().clamp_min(1e-8)
        policy_support_sum = completion_token_weights.sum().clamp_min(1e-8)
        if weight_sum.item() < 1e-6:
            suppress_regularization = True
        loss = (per_token_loss * effective_token_weights).sum() / weight_sum

        competence_anchor_scale = 0.0
        competence_anchor_signal = 0.0
        competence_anchor_loss = torch.tensor(0.0, device=loss.device, dtype=torch.float32)
        anchor_active_in_dense = bool(
            getattr(self.args, "anchor_active_in_dense_warmup", True)
        )
        anchor_phase_ok = (
            (not in_dense_warmup and self._peak_solve_rate > warmup_solve_rate)
            or (in_dense_warmup and anchor_active_in_dense)
        )
        if (
            anchor_phase_ok
            and self._competence_anchor_ready
            and len(inputs.get("anchor_per_token_logps", [])) > 0
        ):
            anchor_activation_ratio = getattr(self.args, "competence_anchor_activation_ratio", 0.85)
            anchor_kl_threshold = getattr(self.args, "competence_anchor_kl_threshold", 0.25)
            solve_drop_scale = max(1.0 - anchor_activation_ratio, 1e-6)
            # solve_rate_ratio is meaningful only once the model has accumulated
            # a real peak. In cold start with peak_solve_rate ~ 1e-3, a single
            # noisy batch swings the ratio by 30%+ and saturates the anchor
            # signal at 1.0, freezing the policy at the captured base snapshot
            # (which cannot solve Sudoku). Require peak >= half of warmup
            # threshold before this signal can fire.
            solve_anchor_min_peak = max(
                0.5 * float(getattr(self.args, "warmup_solve_rate", 0.1)),
                0.05,
            )
            if self._peak_solve_rate >= solve_anchor_min_peak:
                solve_anchor_signal = min(1.0, max(0.0, 1.0 - solve_rate_ratio) / solve_drop_scale)
            else:
                solve_anchor_signal = 0.0
            kl_anchor_signal = min(1.0, max(0.0, reference_kl_est) / max(anchor_kl_threshold, 1e-6))
            competence_anchor_signal = max(solve_anchor_signal, kl_anchor_signal)
            # When the generic collapse detector has fired, the policy is in
            # a degenerate attractor and may even have low ref-KL (because
            # the attractor coincides with high-probability ref tokens).
            # Force a meaningful anchor signal so the captured snapshot can
            # exert restoring force regardless of phase.
            if generic_collapse_active:
                competence_anchor_signal = max(competence_anchor_signal, 0.5)
            if competence_anchor_signal > 0.0:
                anchor_per_token_logps = inputs["anchor_per_token_logps"][this_itr_idx].squeeze(0)
                # ONE-SIDED RATCHET: only penalize tokens where the model
                # DEGRADED relative to the anchor (anchor_logp > current_logp).
                # Tokens where the model IMPROVED (current_logp > anchor_logp)
                # contribute zero penalty.  This lets the model improve past
                # the anchor while preventing backsliding.
                #
                # Penalty kind: 'linear' (default) is gentler on small per-token
                # logp drops caused by MoE expert rerouting; 'quadratic' is the
                # legacy form that over-penalised those drops on Sudoku and
                # froze the policy at the anchor.
                anchor_gap = torch.clamp(
                    anchor_per_token_logps - per_token_logps, min=0.0, max=2.0
                )
                penalty_kind = str(
                    getattr(self.args, "competence_anchor_penalty_kind", "linear")
                ).lower()
                if penalty_kind == "quadratic":
                    anchor_per_token_penalty = anchor_gap.pow(2)
                else:
                    anchor_per_token_penalty = anchor_gap
                competence_anchor_loss = (
                    (anchor_per_token_penalty * effective_token_weights).sum() / weight_sum
                ).float()
                toxic_anchor_multiplier = 1.0
                if collapse_recovery_mode:
                    toxic_anchor_multiplier = 1.0 + getattr(self.args, "toxic_anchor_boost", 2.0)
                if generic_collapse_active:
                    # Same multiplier strategy as toxic-batch boost: when the
                    # generic collapse detector has fired, force a strong
                    # restoring force toward the captured anchor.
                    toxic_anchor_multiplier = max(
                        toxic_anchor_multiplier,
                        1.0 + getattr(self.args, "toxic_anchor_boost", 2.0),
                    )
                competence_anchor_scale = (
                    getattr(self.args, "competence_anchor_weight", 1.0)
                    * competence_anchor_signal
                    * toxic_anchor_multiplier
                )
                per_token_loss = per_token_loss + competence_anchor_scale * anchor_per_token_penalty
                loss = (per_token_loss * effective_token_weights).sum() / weight_sum

        # NaN/Inf guard: if weights are already corrupted, skip this step.
        if not torch.isfinite(loss):
            loss = torch.tensor(0.0, device=loss.device, requires_grad=True)

        # ---- Metrics ----
        mode = "eval" if self.control.should_evaluate else "train"

        mask_sum = weight_sum
        policy_mass_ratio = weight_sum / policy_support_sum

        ppo_contribution = (ppo_per_token_loss * effective_token_weights).sum() / mask_sum
        abs_ppo_contribution = (ppo_per_token_loss.abs() * effective_token_weights).sum() / mask_sum
        self._metrics[mode]["loss_terms/ppo"].append(
            self.accelerator.gather_for_metrics(ppo_contribution.detach()).mean().item()
        )
        self._metrics[mode]["loss_terms/abs_ppo"].append(
            self.accelerator.gather_for_metrics(abs_ppo_contribution.detach()).mean().item()
        )
        self._metrics[mode]["policy_mass_ratio"].append(
            self.accelerator.gather_for_metrics(policy_mass_ratio.detach()).mean().item()
        )
        self._metrics[mode]["zero_policy_seq_ratio"].append(
            self.accelerator.gather_for_metrics(zero_policy_seq_ratio.detach()).mean().item()
        )
        self._metrics[mode]["nonzero_policy_seq_ratio"].append(
            self.accelerator.gather_for_metrics(nonzero_policy_seq_ratio.detach()).mean().item()
        )
        self._metrics[mode]["adaptive/reference_kl_est"].append(float(reference_kl_est))
        self._metrics[mode]["adaptive/solve_rate_ratio"].append(float(solve_rate_ratio))
        self._metrics[mode]["adaptive/drift_severity"].append(float(drift_severity))
        self._metrics[mode]["adaptive/trust_region_scale"].append(float(trust_region_scale))
        self._metrics[mode]["adaptive/effective_epsilon"].append(float(effective_epsilon))
        self._metrics[mode]["adaptive/competence_anchor_signal"].append(float(competence_anchor_signal))
        self._metrics[mode]["adaptive/competence_anchor_scale"].append(float(competence_anchor_scale))
        self._metrics[mode]["adaptive/competence_anchor_loss"].append(
            self.accelerator.gather_for_metrics(competence_anchor_loss.detach().float()).mean().item()
        )
        self._metrics[mode]["adaptive/generic_collapse_active"].append(
            float(generic_collapse_active)
        )
        self._metrics[mode]["adaptive/consec_short_completion"].append(
            float(self._consec_short_completion_batches)
        )
        self._metrics[mode]["adaptive/consec_capped_completion"].append(
            float(self._consec_capped_completion_batches)
        )
        self._metrics[mode]["adaptive/consec_low_std"].append(
            float(self._consec_low_std_batches)
        )
        self._metrics[mode]["adaptive/dense_warmup_skipped_iter"].append(
            1.0 if skip_dense_warmup_iter else 0.0
        )

        if per_token_kl is not None:
            mean_kl = (
                (per_token_kl * effective_token_weights).sum() / mask_sum
            )
            self._metrics[mode]["kl"].append(
                self.accelerator.gather_for_metrics(mean_kl).mean().item()
            )
            kl_contribution = self.beta * reg_scale * mean_kl
            self._metrics[mode]["loss_terms/kl"].append(
                self.accelerator.gather_for_metrics(kl_contribution.detach()).mean().item()
            )
        else:
            self._metrics[mode]["loss_terms/kl"].append(0.0)

        if per_token_chi_sq is not None:
            mean_chi = (
                (per_token_chi_sq * effective_token_weights).sum()
                / mask_sum
            )
            self._metrics[mode]["diffcon_chi_sq"].append(
                self.accelerator.gather_for_metrics(mean_chi).mean().item()
            )
            diffcon_contribution = self.args.diffcon_weight * reg_scale * mean_chi
            self._metrics[mode]["loss_terms/diffcon"].append(
                self.accelerator.gather_for_metrics(diffcon_contribution.detach()).mean().item()
            )
        else:
            self._metrics[mode]["loss_terms/diffcon"].append(0.0)

        is_clipped = (surr1 < surr2).float()
        clip_ratio = (
            (is_clipped * effective_token_weights).sum() / mask_sum
        )
        self._metrics[mode]["clip_ratio"].append(
            self.accelerator.gather_for_metrics(clip_ratio).mean().item()
        )

        # ---- Self-Distillation: NLL on correct (reward≈1) rollouts ----
        # Instead of DPO (best vs worst), directly maximize log-probability
        # of rollouts that achieved perfect reward.  This is pure supervised
        # learning on the model's own correct outputs.
        #
        # Smooth gate: NLL is only trusted when the batch has meaningful
        # contrast. All-correct batches over-sharpen the policy, while sparse
        # lucky solves are too noisy to dominate the gradient.
        sd_weight = getattr(self.args, 'self_distillation_weight', 0.05)
        reward_threshold = getattr(self.args, "self_distillation_min_best_reward", 0.99)
        sd_ratio_power = getattr(self.args, "self_distillation_correct_ratio_power", 2.0)
        sd_weight_cap = getattr(self.args, "self_distillation_max_effective_weight", 0.02)
        nll_cap = getattr(self.args, "self_distillation_nll_cap", 3.0)
        if (
            sd_weight > 0
            and "local_rewards" in inputs
            and "B" in inputs
        ):
            local_rewards = inputs["local_rewards"]
            B_prompts = inputs["B"]
            N_per_prompt = inputs["N_total"]
            total_rollouts = B_prompts * N_per_prompt

            # Find rollouts with perfect (or near-perfect) reward
            correct_mask = (local_rewards >= reward_threshold)  # [B*N]
            n_correct = correct_mask.sum().item()
            mixed_batch_factor = 0.0
            drift_sd_scale = 0.0

            if n_correct > 0:
                # NLL on correct rollouts: maximize their log-probability only
                # when the batch remains informative.
                correct_logps = per_token_logps[correct_mask]       # [n_correct, gen_len]
                correct_weights = effective_token_weights[correct_mask]  # [n_correct, gen_len]
                correct_weight_sum = correct_weights.sum().clamp_min(1e-8)

                # Negative log-likelihood (we want to MINIMIZE this, i.e. MAXIMIZE logps)
                nll_loss = -(correct_logps * correct_weights).sum() / correct_weight_sum
                nll_loss = torch.clamp(nll_loss, max=nll_cap)

                correct_ratio = n_correct / max(1, total_rollouts)
                # Saturating mixed-batch factor (was 4*r*(1-r)).
                # The original parabolic factor peaked at r=0.5 (4 of 8
                # correct) and crushed sparse supervision: 1/8 -> 0.44.
                # On cold-start runs where correct rollouts ARE the rare
                # event, this structurally limits the only signal that
                # works. We replace it with a saturating ramp so any
                # batch with at least one correct rollout receives full
                # mixed-batch weight; the per-step over-sharpening risk
                # is already covered by `self_distillation_max_effective_weight`.
                mixed_batch_factor = min(1.0, 8.0 * correct_ratio)
                # The anchor prevents drift; self-distill provides recovery.
                # correct_ratio**power + mixed_batch_factor + weight_cap already
                # prevent over-sharpening on sparse lucky solves, so we keep
                # self-distill alive during drift with a floor of 0.2.
                drift_sd_scale = 1.0 if in_dense_warmup else max(
                    0.2, min(1.0, solve_rate_ratio)
                )
                effective_sd_weight = (
                    sd_weight
                    * (correct_ratio ** sd_ratio_power)
                    * mixed_batch_factor
                    * drift_sd_scale
                )
                effective_sd_weight = min(effective_sd_weight, sd_weight_cap)

                loss = loss + effective_sd_weight * nll_loss
                sd_contribution = effective_sd_weight * nll_loss
            else:
                # No correct rollouts in this batch — nothing to distill.
                nll_loss = torch.tensor(0.0, device=loss.device)
                sd_contribution = torch.tensor(0.0, device=loss.device)
                correct_ratio = 0.0
                effective_sd_weight = 0.0

            nll_gated = float(mixed_batch_factor < 1e-6)

            # Logging (always executed on all ranks — no NCCL deadlock)
            self._metrics[mode]["self_distill/nll_loss"].append(
                self.accelerator.gather_for_metrics(nll_loss.detach()).mean().item()
            )
            self._metrics[mode]["loss_terms/self_distill"].append(
                self.accelerator.gather_for_metrics(sd_contribution.detach()).mean().item()
            )
            self._metrics[mode]["self_distill/correct_ratio"].append(
                correct_ratio
            )
            self._metrics[mode]["self_distill/effective_weight"].append(
                float(effective_sd_weight)
            )
            self._metrics[mode]["self_distill/mixed_batch_factor"].append(
                float(mixed_batch_factor)
            )
            self._metrics[mode]["self_distill/drift_gate"].append(
                float(drift_sd_scale)
            )
            self._metrics[mode]["self_distill/convergence_gated"].append(
                nll_gated
            )
        else:
            self._metrics[mode]["loss_terms/self_distill"].append(0.0)
            self._metrics[mode]["self_distill/correct_ratio"].append(0.0)
            self._metrics[mode]["self_distill/effective_weight"].append(0.0)
            self._metrics[mode]["self_distill/mixed_batch_factor"].append(0.0)
            self._metrics[mode]["self_distill/drift_gate"].append(0.0)
            self._metrics[mode]["self_distill/convergence_gated"].append(0.0)

        return loss