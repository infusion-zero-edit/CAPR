"""
Training entrypoint for CAPR (Cached-Amortized Path Refinement).

Usage:
    cd capr
    accelerate launch --config_file ../configs/accelerate_zero2.yaml \
        capr_train.py --config ../configs/capr_gsm8k.yaml

Resume from the **latest** checkpoint automatically:
    Set ``resume_from_checkpoint: true`` in the YAML (or pass --resume_from_checkpoint true).
    The script scans ``output_dir`` for ``checkpoint-*`` folders and picks the highest step.

Resume from a **specific** checkpoint:
    Set ``resume_from_checkpoint: /path/to/checkpoint-1200`` in the YAML.
"""

import os
import sys
import re
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from trl import TrlParser, ModelConfig
from peft import LoraConfig, PeftConfig, PeftModel

from capr_trainer import CAPRTrainer
from capr_config import CAPRConfig
from reward_func import (
    xmlcount_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    int_reward_func,
    correctness_reward_func,
    countdown_reward_func,
    correctness_reward_func_math,
    sudoku_reward_func,
    sudoku_reasoning_reward_func,
    sudoku_reasoning_reward_func_v2,
    boxed_and_answer_tags_format_reward,
    reward_len,
)
from data_utils import (
    get_gsm8k_questions,
    get_countdown_questions,
    get_sudoku_questions,
    set_random_seed,
    get_math_questions,
)


# ---------------------------------------------------------------
#  Checkpoint utilities
# ---------------------------------------------------------------

def _log(msg: str) -> None:
    """Flush-safe logging so CAPR messages always appear in cluster logs."""
    print(msg, flush=True)


def get_last_checkpoint(output_dir: str):
    """Return the path to the highest-step ``checkpoint-*`` dir, or None."""
    if not os.path.isdir(output_dir):
        return None
    checkpoints = []
    for name in os.listdir(output_dir):
        m = re.match(r"^checkpoint-(\d+)$", name)
        if m and os.path.isdir(os.path.join(output_dir, name)):
            checkpoints.append((int(m.group(1)), os.path.join(output_dir, name)))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints[-1][1]


def resolve_resume_path(flag, output_dir: str):
    """
    Interpret the ``resume_from_checkpoint`` config value.

    * ``False`` / ``None`` / ``""``  → ``None`` (train from scratch)
    * ``True`` / ``"true"``          → auto-detect latest checkpoint
    * ``"/explicit/path"``           → use that path directly
    """
    if flag is None or flag is False or (isinstance(flag, str) and flag.lower() in ("false", "")):
        return None

    if flag is True or (isinstance(flag, str) and flag.lower() == "true"):
        last = get_last_checkpoint(output_dir)
        if last:
            _log(f"[CAPR] Auto-detected latest checkpoint: {last}")
        else:
            _log(f"[CAPR] No checkpoint found in {output_dir} — training from scratch.")
        return last

    # Explicit path
    if isinstance(flag, str):
        if not os.path.isdir(flag):
            raise FileNotFoundError(f"[CAPR] Checkpoint directory not found: {flag}")
        _log(f"[CAPR] Resuming from explicit checkpoint: {flag}")
        return flag

    return None


def _is_peft_checkpoint_dir(path: str) -> bool:
    """Check whether *path* is a PEFT adapter checkpoint directory."""
    if not path or not os.path.isdir(path):
        return False
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def _load_base_and_adapter(model_path: str, bnb_config):
    """Load base model + PEFT adapter from a saved checkpoint directory.

    1. Read ``adapter_config.json`` to find ``base_model_name_or_path``.
    2. Load the base model (quantised with *bnb_config*).
    3. Attach the saved adapter weights as trainable.

    Returns ``(model, base_model_path)``.
    """
    peft_cfg = PeftConfig.from_pretrained(model_path)
    base_model_path = peft_cfg.base_model_name_or_path
    if not base_model_path:
        raise ValueError(
            f"[CAPR] adapter_config.json in {model_path} has no "
            "base_model_name_or_path — cannot determine base model."
        )
    _log(f"[CAPR] Detected PEFT checkpoint at: {model_path}")
    _log(f"[CAPR]   adapter_config.json → base model: {base_model_path}")

    # List checkpoint contents for diagnostics
    contents = os.listdir(model_path)
    _log(f"[CAPR]   checkpoint contents: {sorted(contents)}")

    model = AutoModel.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config,
    )
    _log(f"[CAPR] Base model loaded. Attaching adapter from: {model_path}")
    model = PeftModel.from_pretrained(
        model,
        model_path,
        is_trainable=True,
    )
    _log(f"[CAPR] ✓ Adapter weights restored (trainable). Model class: {type(model).__name__}")
    return model, base_model_path


def _checkpoint_has_capr_state(checkpoint_path: str) -> bool:
    """Whether a directory contains CAPR-specific warm-start artifacts."""
    if not checkpoint_path or not os.path.isdir(checkpoint_path):
        return False
    has_state = os.path.isfile(os.path.join(checkpoint_path, "capr_state.json"))
    has_vh = os.path.isfile(os.path.join(checkpoint_path, "td_value_head.pt"))
    _log(f"[CAPR] Checking {checkpoint_path} for CAPR state: "
         f"capr_state.json={'✓' if has_state else '✗'}  "
         f"td_value_head.pt={'✓' if has_vh else '✗'}")
    return has_state or has_vh


def main(grpo_config: CAPRConfig, model_config: ModelConfig):
    set_random_seed(grpo_config.seed)

    # ---- Dataset ----
    if grpo_config.dataset == "gsm8k":
        dataset = get_gsm8k_questions("train")
        reward_functions = [correctness_reward_func]
    elif grpo_config.dataset == "countdown":
        dataset = get_countdown_questions("train")
        reward_functions = [countdown_reward_func]
    elif grpo_config.dataset == "sudoku":
        max_empty = getattr(grpo_config, 'max_empty_cells', 8)
        dataset = get_sudoku_questions(max_empty_cells=max_empty)
        # Always use v2 constraint-satisfaction reward for diffusion models
        # (v1 is a lexical heuristic that produces ~0.5 on garbage reasoning)
        reward_functions = [sudoku_reward_func, sudoku_reasoning_reward_func_v2]
    elif grpo_config.dataset == "math":
        dataset = get_math_questions("train")
        reward_functions = [correctness_reward_func_math]
    else:
        raise ValueError(f"Unknown dataset: {grpo_config.dataset}")

    # ---- Reward weights: normalize to the actual dataset reward count ----
    # This keeps the config data-agnostic. Single-reward datasets such as
    # Countdown should not require a Sudoku-style 2-element reward_weights list.
    n_rewards = len(reward_functions)
    cfg_reward_weights = grpo_config.reward_weights
    if cfg_reward_weights is None:
        grpo_config.reward_weights = [1.0] * n_rewards
    elif len(cfg_reward_weights) == n_rewards:
        grpo_config.reward_weights = list(cfg_reward_weights)
    elif len(cfg_reward_weights) == 1:
        grpo_config.reward_weights = [float(cfg_reward_weights[0])] * n_rewards
        _log(
            f"[CAPR] Broadcast scalar reward weight {cfg_reward_weights[0]} to {n_rewards} rewards."
        )
    elif n_rewards == 1:
        grpo_config.reward_weights = [float(cfg_reward_weights[0])]
        _log(
            f"[CAPR] Using the first reward weight {cfg_reward_weights[0]} for single-reward dataset {grpo_config.dataset}."
        )
    else:
        raise ValueError(
            f"reward_weights length {len(cfg_reward_weights)} does not match number of reward functions {n_rewards}"
        )

    total_reward_weight = sum(float(w) for w in grpo_config.reward_weights)
    if total_reward_weight <= 0:
        raise ValueError("reward_weights must sum to a positive value")
    grpo_config.reward_weights = [float(w) / total_reward_weight for w in grpo_config.reward_weights]
    _log(f"[CAPR] reward_weights = {grpo_config.reward_weights}")

    dataset = dataset.shuffle(seed=grpo_config.seed)

    if grpo_config.dataset in ("countdown", "sudoku"):
        train_set = dataset.select(range(0, len(dataset) - 500))
    else:
        train_set = dataset

    # ---- Model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    _log(f"[CAPR] model_path = {grpo_config.model_path}")
    _log(f"[CAPR]   is dir?  {os.path.isdir(grpo_config.model_path)}")

    # ---- Decide: PEFT warm-start vs fresh model ----
    adapter_loaded = False

    if _is_peft_checkpoint_dir(grpo_config.model_path):
        # model_path is a saved adapter checkpoint (e.g. best_checkpoint)
        model, base_model_path = _load_base_and_adapter(
            grpo_config.model_path, bnb_config
        )
        adapter_loaded = True
    else:
        # model_path is a base / merged model — load directly
        _log(f"[CAPR] Loading base model from: {grpo_config.model_path}")
        base_model_path = grpo_config.model_path
        model = AutoModel.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
        )

        # Guard: HF AutoModel can auto-detect adapters and return a PeftModel.
        # If that happened, the adapter is already loaded — don't apply fresh LoRA.
        if isinstance(model, PeftModel):
            _log("[CAPR] ⚠ AutoModel auto-loaded adapter (PeftModelForCausalLM). "
                 "Marking as adapter warm-start.")
            adapter_loaded = True

    # ---- Tokenizer ----
    # Prefer tokenizer from model_path dir if files exist, else base model
    tok_path = grpo_config.model_path
    tok_markers = ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json")
    if not (os.path.isdir(tok_path) and any(
        os.path.isfile(os.path.join(tok_path, m)) for m in tok_markers
    )):
        tok_path = base_model_path
    _log(f"[CAPR] Loading tokenizer from: {tok_path}")

    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False
    model = model.to(device)

    # ---- LoRA (only for fresh model — skip if adapter already loaded) ----
    if adapter_loaded:
        peft_config = None
        _log("[CAPR] Skipping fresh LoRA — using restored adapter weights.")
    else:
        peft_config = LoraConfig(
            r=model_config.lora_r,
            lora_alpha=model_config.lora_alpha,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "up_proj", "down_proj", "gate_proj",
            ],
            task_type="CAUSAL_LM",
            lora_dropout=model_config.lora_dropout,
        )
        _log("[CAPR] Will apply fresh LoRA (no adapter checkpoint detected).")

    # ---- Trainer ----
    trainer = CAPRTrainer(
        args=grpo_config,
        model=model,
        peft_config=peft_config,
        reward_funcs=reward_functions,
        train_dataset=train_set,
    )

    # ---- CAPR state / value-head warm-start from model_path ----
    # Always attempt when model_path contains CAPR artifacts (capr_state.json
    # and/or td_value_head.pt), regardless of resume_from_checkpoint.
    if _checkpoint_has_capr_state(grpo_config.model_path):
        _log(
            "[CAPR] ★ Warm-starting CAPR state + value head from model_path: "
            f"{grpo_config.model_path}"
        )
        trainer._load_capr_state(grpo_config.model_path)

    # ---- Resume from checkpoint (trainer state: optimizer, scheduler, step) ----
    resume_path = resolve_resume_path(
        grpo_config.resume_from_checkpoint, grpo_config.output_dir
    )
    if resume_path is None:
        _log("[CAPR] Starting new training run (no trainer-state resume).")
    else:
        _log(f"[CAPR] Will resume trainer state from: {resume_path}")

    trainer.train(resume_from_checkpoint=resume_path)


if __name__ == "__main__":
    parser = TrlParser((CAPRConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    main(grpo_config=grpo_config, model_config=model_config)
