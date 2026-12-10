# Benchmark data

This repository does not redistribute benchmark datasets. Preserve the exact
benchmark version, split, and ordering when reproducing the paper.

## Automatically loaded datasets

| Task | Training loader | Standard evaluation loader |
|---|---|---|
| GSM8K | `openai/gsm8k`, configuration `main`, `train` | Same dataset/configuration, `test` |
| Countdown | `Jiayi-Pan/Countdown-Tasks-3to4`, three-number examples from `train` | Local benchmark JSONL below |
| MATH | `ankner/math-500`, requested split `train` | `HuggingFaceH4/MATH-500`, `test` |

The MATH training loader is retained from the research source. Confirm the
intended training corpus and its split before using it: this repository does
not silently substitute a dataset or treat evaluation examples as training data.
See [reproducibility notes](../docs/reproducibility.md).

## Locally supplied benchmark files

Place the original experiment files in this directory:

- `4x4_sudoku_unique_puzzles.csv`: Sudoku training data, with string-valued
  `Puzzle` and `Solution` columns. Both are 16-character row-major grids;
  empty puzzle cells are `0`.
- `4x4_test_sudoku.csv`: the original Sudoku evaluation split, with the same
  columns. Preserve leading zeros.
- `countdown_cd3_test.jsonl`: one object per line, with `input` containing
  comma-separated integers (or an integer list) and `output` the target.
  Evaluation uses examples with exactly three numbers.

These are descriptions of the expected schema, not replacement datasets.
Check the source dataset's license before redistribution. Do not generate a
different test set and present it as the paper benchmark.

The training entrypoint shuffles with the configured seed and reserves the final
500 records for Sudoku/Countdown. This does not by itself establish disjointness
from the separately supplied evaluation files; verify that separately.
