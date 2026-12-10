"""Launch the paper's single-path diffusion evaluation from any working directory."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BACKBONES = {
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", 126336),
    "llada_moe": ("inclusionAI/LLaDA-MoE-7B-A1B-Instruct", 156895),
}


def build_command(args):
    base, mask_id = BACKBONES[args.backbone]
    adapter = args.adapter or f"anantk/{args.backbone}_{args.task}_adapter_capr"
    if args.adapter and Path(args.adapter).exists():
        adapter = str(Path(args.adapter).resolve())
    output = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else ROOT / "results" / args.backbone / args.task / f"gen{args.length}"
    )
    command = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", str(args.num_processes),
        "--num_machines", "1",
        "--mixed_precision", "bf16",
        "--dynamo_backend", "no",
    ]
    if args.num_processes > 1:
        command.append("--multi_gpu")
    command.extend([
        "evaluate_dtreerpo.py",
        "--model_path", base,
        "--checkpoint_path", adapter,
        "--dataset", args.task,
        "--gen_length", str(args.length),
        "--diffusion_steps", str(args.length // 2),
        "--block_length", "32",
        "--temperature", "0.0",
        "--mask_id", str(mask_id),
        "--seed", str(args.seed),
        "--batch_size", str(args.batch_size),
        "--limit", str(args.limit),
        "--output_dir", str(output),
        "--output_file", f"{args.task}_{args.backbone}_gen{args.length}_seed{args.seed}.json",
    ])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--task", choices=("sudoku", "countdown", "gsm8k", "math"), required=True)
    parser.add_argument("--length", type=int, choices=(256, 512), default=256)
    parser.add_argument("--adapter", help="Hub adapter ID or local adapter directory.")
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_processes < 1:
        parser.error("--batch-size and --num-processes must be positive")
    if args.limit == 0 or args.limit < -1:
        parser.error("--limit must be -1 (all examples) or a positive integer")
    if not args.dry_run and args.task in ("sudoku", "countdown"):
        filename = "4x4_test_sudoku.csv" if args.task == "sudoku" else "countdown_cd3_test.jsonl"
        if not (ROOT / "dataset" / filename).is_file():
            parser.error(f"Missing dataset/{filename}; see dataset/README.md")
    command = build_command(args)
    print(f"Working directory: {ROOT / 'eval'}", flush=True)
    formatted = subprocess.list2cmdline(command) if sys.platform == "win32" else shlex.join(command)
    print(formatted, flush=True)
    if not args.dry_run:
        return subprocess.call(command, cwd=ROOT / "eval")
    return 0


if __name__ == "__main__":
    sys.exit(main())
