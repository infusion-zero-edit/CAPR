"""
CAPR (Cached-Amortized Path Refinement) Configuration.

Combines four breakthrough techniques for superior dLLM reasoning:
  1. DiffCon  – LS-MDP optimal-control f-divergence regularization
  2. AR-Constrained Training – Force L→R unmasking during training (JustGRPO)
  3. MetaState – GRU-structured cross-step working memory (Mixer→Updater→Injector)
  4. HTS + DiSPO – Mid-generation geometric Prism pruning + logit-cache branching
"""

from dataclasses import dataclass, field
from typing import Optional
from diffu_grpo_config import DiffuGRPOConfig


@dataclass
class CAPRConfig(DiffuGRPOConfig):
    """
    Configuration class for the CAPRTrainer.

    Inherits all base diffusion-GRPO parameters and adds CAPR-specific knobs.
    """

    _name: str = "CAPRConfig"

    def __post_init__(self):
        # Sync num_generations with the TOTAL rollouts per prompt so the
        # base GRPOTrainer batch-size validation passes.  CAPR overrides
        # _generate_and_score_completions, so the base never uses
        # num_generations for actual generation — this just keeps
        # the dataloader providing the right number of unique prompts.
        self.num_generations = self.num_capr_rollouts
        super().__post_init__()

        # Diffusion TD requires MetaState hidden states as value-head input
        if self.use_td_advantage and not self.use_metastate:
            raise ValueError(
                "Diffusion TD advantage requires MetaState "
                "(set use_metastate=True when using use_td_advantage=True)"
            )


    # ==================================================================
    #  AR-Constrained Training  (JustGRPO)
    # ==================================================================
    use_ar_training: bool = field(
        default=True,
        metadata={
            "help": "Force left-to-right unmasking order during training generation. "
            "Switches to confidence-based during evaluation."
        },
    )
    ar_blend_ratio: float = field(
        default=0.7,
        metadata={
            "help": "Blend between position priority (AR) and model confidence during "
            "training generation.  1.0 = pure L→R, 0.0 = pure confidence."
        },
    )

    # ==================================================================
    #  MetaState  (GRU-structured cross-step memory: Mixer→Updater→Injector)
    # ==================================================================
    use_metastate: bool = field(
        default=True,
        metadata={
            "help": "Enable GRU-structured cross-step working memory. "
            "Mixer fuses entropy + stability + confidence; Updater is a "
            "GRU with analytic gates; Injector biases confidence scores."
        },
    )
    metastate_gate_entropy_scale: float = field(
        default=2.0,
        metadata={
            "help": "Reset-gate scale: higher → high-entropy positions reset "
            "hidden state more aggressively (forget accumulated memory)."
        },
    )
    metastate_gate_stability_scale: float = field(
        default=3.0,
        metadata={
            "help": "Update-gate scale: higher → stable token positions "
            "retain their hidden state more strongly."
        },
    )
    metastate_inject_scale: float = field(
        default=0.15,
        metadata={
            "help": "Injector strength: scale applied to hidden state "
            "when boosting per-position confidence scores."
        },
    )

    # ==================================================================
    #  HTS  (Geometric Prism – mid-generation trajectory pruning)
    # ==================================================================
    use_hts: bool = field(
        default=False,
        metadata={
            "help": "Enable Geometric Prism: mid-generation progressive "
            "pruning of weak trajectories to save compute."
        },
    )
    hts_oversample_ratio: float = field(
        default=2.0,
        metadata={
            "help": "Start with this × N_trunk trajectories, prune "
            "geometrically toward N_trunk during denoising."
        },
    )
    hts_prune_frac_1: float = field(
        default=0.33,
        metadata={
            "help": "First Prism prune at this fraction of generation blocks."
        },
    )
    hts_prune_frac_2: float = field(
        default=0.67,
        metadata={
            "help": "Second Prism prune at this fraction of generation blocks."
        },
    )
    hts_keep_ratio: float = field(
        default=0.7,
        metadata={
            "help": "Fraction of trajectories to keep at each Prism prune point."
        },
    )

    # ==================================================================
    #  DiSPO  (Divergence-Sensitive Path Optimization)
    # ==================================================================
    use_dispo: bool = field(
        default=True,
        metadata={
            "help": "Enable logit-cache trunk-and-branch generation. "
            "A fraction of rollouts branch from a cached trunk state, "
            "sharing early computation for diversity."
        },
    )
    dispo_branch_fraction: float = field(
        default=0.25,
        metadata={
            "help": "Fraction of rollouts that are DiSPO branches from trunk."
        },
    )
    dispo_branch_step_frac: float = field(
        default=0.5,
        metadata={
            "help": "Branch from trunk at this fraction of total denoising progress."
        },
    )

    # ==================================================================
    #  DiffCon  (f-divergence optimal-control regularization)
    # ==================================================================
    use_diffcon: bool = field(
        default=True,
        metadata={
            "help": "Add chi-squared f-divergence regularization in the loss. "
            "Penalises large deviations from the reference policy more "
            "aggressively than vanilla KL."
        },
    )
    diffcon_weight: float = field(
        default=0.01,
        metadata={
            "help": "Weight λ_f for the chi-squared f-divergence loss term."
        },
    )
    diffcon_controller_scale: float = field(
        default=1.0,
        metadata={
            "help": "λ for the LS-MDP optimal controller during generation. "
            "Larger = weaker control, Smaller = stronger steering toward "
            "tokens stably predicted by MetaState."
        },
    )

    # ==================================================================
    #  CAPR Rollout Generation
    # ==================================================================
    num_capr_rollouts: int = field(
        default=4,
        metadata={
            "help": "Number of flat rollouts per prompt (N). "
            "GRPO advantages are normalised within each group of N."
        },
    )
    capr_generation_batch_size: int = field(
        default=4,
        metadata={
            "help": "Mini-batch size for CAPR model-forward passes during generation. "
            "Lower values save GPU memory; higher values are faster."
        },
    )

    # ==================================================================
    #  Curriculum / Dataset
    # ==================================================================
    max_empty_cells: int = field(
        default=16,
        metadata={
            "help": "Maximum number of empty cells allowed in sudoku puzzles. "
            "For difficulty curriculum: start with 8, raise to 10, then 16. "
            "Set to 16 to use the full dataset (no filtering)."
        },
    )

    # ==================================================================
    #  Diffusion TD  (Temporal-Difference Advantage via Value Head)
    # ==================================================================
    use_td_advantage: bool = field(
        default=False,
        metadata={
            "help": "Enable Diffusion Temporal Difference learning.  Adds a "
            "lightweight value head on MetaState hidden to compute per-block "
            "advantages via GAE, replacing the global GRPO scalar advantage "
            "with local per-block credit assignment."
        },
    )
    td_gamma: float = field(
        default=0.99,
        metadata={
            "help": "Discount factor γ for TD advantage computation."
        },
    )
    td_lambda: float = field(
        default=0.95,
        metadata={
            "help": "Lambda λ for Generalised Advantage Estimation (GAE)."
        },
    )
    td_value_hidden_dim: int = field(
        default=128,
        metadata={
            "help": "Hidden dimension for the Diffusion Value Head MLP."
        },
    )
    td_value_coeff: float = field(
        default=0.5,
        metadata={
            "help": "Weight for the value-function MSE loss term."
        },
    )
    td_advantage_blend: float = field(
        default=1.0,
        metadata={
            "help": "Blend between TD per-block advantages (1.0) and global "
            "GRPO advantages (0.0).  Values in between mix both signals."
        },
    )
    td_target_tau: float = field(
        default=0.005,
        metadata={
            "help": "Polyak averaging coefficient for the Target Value Network. "
            "target ← τ·online + (1-τ)·target after each online VH update. "
            "Smaller = more stable advantages (less zigzag), slower adaptation. "
            "Larger = faster adaptation but more batch-to-batch noise."
        },
    )
    td_replay_buffer_size: int = field(
        default=32,
        metadata={
            "help": "Number of recent (features, targets) batches kept for VH "
            "replay training.  Prevents VH from catastrophically forgetting "
            "hard/easy puzzle patterns when the current batch is different."
        },
    )
    td_update_main_process_only: bool = field(
        default=True,
        metadata={
            "help": "Update the auxiliary TD value head on the main process only, then broadcast "
            "weights to all ranks. This avoids rank-divergent collectives interfering with "
            "DeepSpeed optimizer communication."
        },
    )

    # ==================================================================
    #  Binary Reward Binarization for GRPO
    # ==================================================================
    warmup_solve_rate: float = field(
        default=0.1,
        metadata={
            "help": "Use dense warmup advantages until the EMA solve rate reaches this value, "
            "then switch to binary GRPO permanently for the rest of training. "
            "This is the cold-start bridge for training from scratch."
        },
    )
    binary_reward_threshold: float = field(
        default=0.99,
        metadata={
            "help": "Threshold for binarizing rewards in GRPO advantage computation. "
            "Rewards >= this value are treated as 1.0, below as 0.0.  This prevents "
            "PPO from reinforcing partial-credit wrong answers in combinatorial tasks "
            "like Sudoku.  Dense rewards are still logged for monitoring."
        },
    )
    binary_zero_std_dense_fallback: bool = field(
        default=True,
        metadata={
            "help": "In binary phase, fall back to dense pairwise advantages for prompt groups "
            "whose binarized rewards have zero variance. This preserves PPO learning signal on "
            "all-wrong or all-correct groups instead of leaving those prompts entirely to anchor "
            "and self-distillation dynamics."
        },
    )
    binary_dense_advantage_residual: float = field(
        default=0.15,
        metadata={
            "help": "In binary phase, blend in this small fraction of dense pairwise advantages "
            "for every prompt group. This preserves within-failure ranking signal on tasks like "
            "countdown where non-solved responses can still differ meaningfully before reaching a "
            "full solve. Set to 0 to disable."
        },
    )

    # ==================================================================
    #  Self-Distillation NLL  (PRIMARY learning signal)
    # ==================================================================
    self_distillation_weight: float = field(
        default=0.05,
        metadata={
            "help": "Weight for the self-distillation NLL loss.  When > 0, "
            "rollouts with reward >= self_distillation_min_best_reward are "
            "used as supervised targets: their log-probability is directly "
            "maximized.  This reinforces the model's own correct outputs "
            "without any preference-pair instability.  Set to 0 to disable."
        },
    )
    self_distillation_min_best_reward: float = field(
        default=0.99,
        metadata={
            "help": "Reward threshold for self-distillation.  Only rollouts "
            "with reward >= this value are used as supervised targets.  "
            "Set to 0.99+ to only learn from perfect solutions.  Lower "
            "values include near-correct rollouts but risk reinforcing errors."
        },
    )
    self_distillation_correct_ratio_power: float = field(
        default=2.0,
        metadata={
            "help": "Exponent applied to correct_ratio before scaling self-distillation. "
            "Values > 1 strongly suppress sparse lucky solves while keeping dense easy-batch "
            "supervision available."
        },
    )
    self_distillation_max_effective_weight: float = field(
        default=0.02,
        metadata={
            "help": "Upper bound on the effective self-distillation weight after all scaling. "
            "Prevents NLL from dominating PPO on easy or lucky batches."
        },
    )
    self_distillation_nll_cap: float = field(
        default=3.0,
        metadata={
            "help": "Clamp for self-distillation NLL loss. Lower values reduce catastrophic "
            "distribution shifts after sparse-correct batches."
        },
    )
    competence_anchor_weight: float = field(
        default=1.0,
        metadata={
            "help": "Strength of the policy-space KL anchor toward the last best competent policy. "
            "When the solve rate falls below its prior peak or reference KL rises too high, the model "
            "is pulled back toward the last best policy's log-probs on the current batch. "
            "Values around 1.0 are appropriate for policy-space KL (much larger signal than "
            "the previous parameter-space L2 anchor which needed weight=20)."
        },
    )
    competence_anchor_activation_ratio: float = field(
        default=0.85,
        metadata={
            "help": "Activate the competence anchor when solve-rate EMA falls below this fraction of the "
            "best solve-rate EMA seen so far."
        },
    )
    competence_anchor_kl_threshold: float = field(
        default=0.25,
        metadata={
            "help": "Also activate the competence anchor when the estimated reference KL exceeds this threshold."
        },
    )
    toxic_anchor_boost: float = field(
        default=2.0,
        metadata={
            "help": "Additional multiplier on competence anchor scale during repeated toxic zero-signal "
            "batches. This strengthens rollback toward the last competent policy when PPO and "
            "self-distillation provide no usable signal."
        },
    )
    competence_anchor_penalty_kind: str = field(
        default="linear",
        metadata={
            "help": "Functional form of the one-sided ratchet penalty: 'linear' uses |gap|, "
            "'quadratic' uses gap^2. Linear is gentler on noisy chain-of-thought tokens whose "
            "logp drops slightly when MoE routing changes, while still penalizing real "
            "degradation. Quadratic is the legacy behaviour."
        },
    )

    # ==================================================================
    #  Per-token loss weighting (answer-region focus)
    # ==================================================================
    answer_region_mass: float = field(
        default=0.0,
        metadata={
            "help": "When > 0 and a sample contains an `<answer>...</answer>` block, allocate "
            "this fraction of the per-sample token-weight mass to tokens inside the answer span "
            "and the remaining (1 - answer_region_mass) to non-answer tokens. With 0.0 the loss "
            "uses uniform per-token weighting over the trimmed completion (legacy behaviour). "
            "On Sudoku, where the rewarded content is a 16-cell grid inside a 256-token "
            "completion, values around 0.6 concentrate gradient on the tokens that actually "
            "determine the reward. Samples without an answer block fall back to uniform."
        },
    )
    answer_region_mass_warmup_until: float = field(
        default=0.10,
        metadata={
            "help": "Phase-in target for answer_region_mass: the effective answer-region mass "
            "ramps linearly from 0 at solve_rate_ema=0 to the configured answer_region_mass "
            "at solve_rate_ema=this value. Concentrating gradient on the 16-cell answer span "
            "before the model can produce a reliable answer block accelerates cold-start drift, "
            "so during early dense warmup we prefer uniform weighting and only gradually focus "
            "as solves appear. Set equal to or below warmup_solve_rate."
        },
    )

    # ==================================================================
    #  Cold-start drift defenses (active during dense warmup)
    # ==================================================================
    capture_anchor_at_start: bool = field(
        default=True,
        metadata={
            "help": "Capture the competence anchor from the loaded checkpoint at the first "
            "training step, before any policy update. This makes the anchor available for "
            "drift defense throughout dense warmup, instead of only after the model first "
            "exceeds warmup_solve_rate. Without this, runs that drift into a degenerate "
            "attractor before reaching the binary phase have no restoring force."
        },
    )
    anchor_active_in_dense_warmup: bool = field(
        default=True,
        metadata={
            "help": "When True, the competence anchor activation signal is evaluated even "
            "during dense warmup. The activation strength still depends on reference KL or "
            "solve-rate drop, so the anchor is silent on healthy batches but engages when "
            "the policy starts drifting away from the captured snapshot."
        },
    )
    dense_warmup_reg_floor: float = field(
        default=0.5,
        metadata={
            "help": "Minimum value of reg_scale during dense warmup. The default reg_scale "
            "formula multiplies by batch success rate, which is ~0 in cold start and yields "
            "near-zero KL penalty. This floor ensures the KL tether to the reference policy "
            "remains active during the period most prone to drift collapse. Set to 0 to "
            "disable."
        },
    )
    dense_warmup_single_iteration: bool = field(
        default=True,
        metadata={
            "help": "During dense warmup, only run the first PPO iteration per generated "
            "batch (subsequent iterations return zero loss). With cold-start advantages that "
            "are noisy and biased, doing a second PPO update on the same batch doubles the "
            "drift per generation without adding signal."
        },
    )

    # ==================================================================
    #  Generic collapse detector
    # ==================================================================
    collapse_detector_min_completion_length: float = field(
        default=40.0,
        metadata={
            "help": "If the running mean completion length falls below this value for "
            "`collapse_detector_consecutive_steps` consecutive steps, the generic collapse "
            "detector triggers. Set to 0 to disable the length-based trigger."
        },
    )
    collapse_detector_max_completion_length_ratio: float = field(
        default=0.98,
        metadata={
            "help": "If the running mean completion length is at least this fraction of "
            "max_completion_length for `collapse_detector_consecutive_steps` consecutive steps, "
            "the generic collapse detector triggers (length-cap pinning). Set to 1.0 or above "
            "to disable the cap-based trigger."
        },
    )
    collapse_detector_min_reward_std: float = field(
        default=0.005,
        metadata={
            "help": "If batch reward_std stays below this value for "
            "`collapse_detector_consecutive_steps` consecutive steps, the generic collapse "
            "detector triggers. Set to 0 to disable the variance-based trigger."
        },
    )
    collapse_detector_consecutive_steps: int = field(
        default=4,
        metadata={
            "help": "Number of consecutive triggering batches required before the generic "
            "collapse detector applies its brake."
        },
    )
    collapse_detector_brake: str = field(
        default="zero_ppo_strong_anchor",
        metadata={
            "help": "Action when the generic collapse detector fires: "
            "'zero_ppo_strong_anchor' zeroes PPO contribution and forces a strong anchor / KL "
            "pull toward the reference; 'zero_loss' returns zero loss for the step (skip "
            "update); 'off' disables the brake (detector still logs)."
        },
    )
    # ==================================================================
    #  Contrastive Distillation  (DEPRECATED — replaced by self-distillation)
    # ==================================================================
    use_contrastive_distillation: bool = field(
        default=False,
        metadata={
            "help": "Generate a mix of teacher (CAPR-guided) and student (raw "
            "diffusion) rollouts.  The reward gap between them creates a strong "
            "contrastive GRPO signal that distills search-time advantages into "
            "the LoRA weights.  Without this, GRPO only sees search-augmented "
            "rollouts ranked against each other (small advantage differences)."
        },
    )
    num_student_rollouts: int = field(
        default=4,
        metadata={
            "help": "Number of student (raw, no-CAPR) rollouts per prompt.  "
            "These are generated using plain diffusion without MetaState, "
            "DiffCon, HTS, DiSPO, or AR constraints.  Recommended: equal "
            "to num_capr_rollouts for maximum contrastive signal."
        },
    )

    # ==================================================================
    #  Anti-Collapse Safeguards
    # ==================================================================
    solve_rate_ema_alpha: float = field(
        default=0.02,
        metadata={
            "help": "EMA smoothing factor for the binary solve-rate tracker. "
            "Lower values produce a smoother signal that is less sensitive to "
            "individual batch variance."
        },
    )
    collapse_recovery_min_consecutive_batches: int = field(
        default=3,
        metadata={
            "help": "Minimum number of consecutive toxic all-wrong batches before collapse "
            "recovery activates. Prevents recovery KL from firing on ordinary batch variance."
        },
    )
    collapse_recovery_scale_min: float = field(
        default=3.0,
        metadata={
            "help": "Initial regularization multiplier used during collapse recovery."
        },
    )
    collapse_recovery_scale_max: float = field(
        default=10.0,
        metadata={
            "help": "Maximum regularization multiplier used during collapse recovery."
        },
    )