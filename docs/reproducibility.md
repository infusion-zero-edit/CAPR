# Reproducibility and implementation guide

## Evaluation protocols

The paper results use the released task adapters with **standard single-path
diffusion decoding**:

| Setting | Value |
|---|---|
| Evaluator | `eval/evaluate_dtreerpo.py` |
| Generation length | 256 or 512 |
| Denoising steps | Generation length divided by two |
| Block length | 32 |
| Temperature | 0 |
| Remasking | `low_confidence` |
| Seed | 42 |
| Dense / MoE mask token | 126336 / 156895 |

The historical evaluator filename is retained because it implements the
shared baseline-aligned protocol. It does not mean the CAPR adapter was trained
with d-TreeRPO.

Use `scripts/run_eval.py` to select the correct base, adapter, mask token,
working directory, and paper decoding settings. Its `--dry-run` option prints
the exact command without importing model dependencies.

### Distributed evaluation

The inherited evaluator uses Accelerate's distributed data loader. When example
counts do not divide evenly across processes/batches, distributed padding may
repeat examples. The portable launcher defaults to **one process and batch
size one** to avoid that ambiguity. Before reporting multi-GPU results, verify
the output count, sample identities, and duplicate handling against the exact
benchmark manifest. Do not silently score padded duplicates.

### Scoring

`eval/parse_and_get_acc.py` dispatches by the task name in the generation JSON
filename. It accepts directories or individual JSON files.

For Sudoku, cell accuracy and whole-puzzle exact match are different metrics;
the scorer displays both. Retain the original prompts and parser conventions
for direct comparisons. Token counts are optional and require tiktoken.

### Optional search evaluator

`eval/evaluate_capr.py` implements additional inference-time steering,
oversampling, branching, pruning, and model-side selection. This is separate
from the paper's standard decoding protocol:

```bash
cd eval
accelerate launch --num_processes 1 evaluate_capr.py \
  --model_path GSAI-ML/LLaDA-8B-Instruct \
  --checkpoint_path /path/to/downloaded/adapter \
  --dataset gsm8k --output_dir ../results/search/gsm8k \
  --gen_length 256 --diffusion_steps 128 --block_length 32 \
  --temperature 1.0 --mask_id 126336 \
  --selection_mode model --num_rollouts 8
```

Use a downloaded adapter directory when auxiliary files are needed. The
`oracle` selection option uses ground truth and is an analysis upper bound,
not deployable inference or single-path pass@1.

## Implementation names

The public method name is **Cached-Amortized Path Refinement**. Internal names
are retained for compatibility with research configurations and saved state:

| Paper concept | Implementation names |
|---|---|
| Cache and Steer | `use_metastate`, `use_diffcon` |
| Branch and Prune | `use_dispo`, `use_hts` |
| Block Critic | `use_td_advantage`, `DiffusionValueHead` |
| Self-distillation | `self_distillation_*` |

## Training configuration and saved artifacts

The release includes the research implementation and a portable GSM8K
configuration. It is not a complete archive of every historical run.

- The saved adapters record **rank 128, alpha 64**; the manuscript describes
  **rank 64**. Loading must follow the actual adapter configuration.
- The original adapter configs do not pin the base-model training revision.
  Record a reviewed base revision in any new experiment.
- The training entrypoint currently uses four-bit base loading with bf16
  compute. Do not infer a different precision solely from paper prose.
- The MATH training loader requests `ankner/math-500` with split `train`.
  Verify the intended training corpus and availability of that split before
  launching a MATH run; do not silently use the test split.
- Sudoku/Countdown training reserves a shuffled tail of 500 examples.
  Independently verify train/evaluation disjointness for the local data.
- The mutable local experiment configuration was not copied verbatim: machine
  paths, stale task labels, automatic resume, and experiment-specific output
  directories were replaced by a clearly labeled portable example.

Policy optimizer partitions, scheduler/RNG state, and competence-anchor
snapshots are omitted from the inference releases. `capr_state.json` and
`td_value_head.pt` are auxiliary warm-start assets, not a promise of an exact
full-state resume. Only load trusted PyTorch checkpoint files.

## Local release validation

The preparation workflow validates adapter file checksums and tensor structure,
tokenizer/config JSON, auxiliary archive integrity, model-card fields, and
remote file hashes. Source syntax and the launcher's command construction are
checked separately. GPU training/inference requires the documented CUDA
environment; static checks are not a substitute for a hardware run.
