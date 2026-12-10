import json
import re
import os
import sys
import glob
from collections import defaultdict

# tiktoken is optional — only used for token counting
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except ImportError:
    tiktoken = None
    _ENC = None

# Resolve import of parser_helper regardless of cwd
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from parser_helper import is_equiv, remove_boxed, last_boxed_only_string, is_num_equiv


def count_effective_tokens(text):
    if not text or _ENC is None:
        return 0
    text = text.replace("<|endoftext|>", "")
    tokens = _ENC.encode(text)
    return len(tokens)

def parse_answer_from_generation_gsm(raw_generation):
    parsed_answer = None
    answer_match = re.search(r"<answer>(.*?)</answer>", raw_generation, re.DOTALL)
    if answer_match:
        answer_content = answer_match.group(1).strip()
        try:
            boxed_in_answer = last_boxed_only_string(answer_content)
            if boxed_in_answer:
                parsed_answer = remove_boxed(boxed_in_answer)
        except:
            pass 
        
        if parsed_answer is None:
            parsed_answer = answer_content
    
    if parsed_answer is None:
        try:
            parsed_answer = remove_boxed(last_boxed_only_string(raw_generation))
        except:
            parsed_answer = None
    
    if parsed_answer is not None:
        cleaned_answer = re.sub(r'\\text(?:normal)?\{.*?\}', '', str(parsed_answer))
        cleaned_answer = cleaned_answer.replace(',', '').strip()
        match = re.search(r"[-+]?\d*\.?\d+", cleaned_answer)
        
        if match:
            parsed_answer = match.group(0)
        else:
            parsed_answer = None   
    
    return parsed_answer

def parse_answer_from_generation_math(raw_generation):
    parsed_answer = None

    # Step 1: Look for the <answer> tag
    answer_match = re.search(r"<answer>(.*?)</answer>", raw_generation, re.DOTALL)
    if answer_match:
        answer_content = answer_match.group(1).strip()
        # Step 1a: Search for the last \boxed{...} inside the <answer> tag
        boxed_in_answer = last_boxed_only_string(answer_content)
        if boxed_in_answer:
            parsed_answer = remove_boxed(boxed_in_answer)

    # Step 2: If no <answer> or no valid boxed content, search the entire text for the last \boxed{...}
    if parsed_answer is None:
        boxed_in_raw = last_boxed_only_string(raw_generation)
        if boxed_in_raw:
            parsed_answer = remove_boxed(boxed_in_raw)

    return parsed_answer

def parse_gsm_answers(json_path=None, json_data=None):
    if json_path:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    else:
        data = json_data

    total_correct = 0
    total_processed = 0
    total_effective_tokens = 0
    processed_items = []

    for item in data:
        total_processed += 1
        ground_truth = item.get("ground_truth")
        raw_generation = item.get("generated_answer", "")
        question = item.get("question", "")

        # Count effective tokens
        effective_tokens = count_effective_tokens(raw_generation)
        total_effective_tokens += effective_tokens

        parsed_answer = parse_answer_from_generation_gsm(raw_generation)     

        is_correct = parsed_answer is not None and is_num_equiv(parsed_answer, ground_truth) 
        if is_correct:
            total_correct += 1

        processed_items.append(
            {
                "question": question,
                "raw_generation": raw_generation,
                "extracted_answer": parsed_answer,
                "ground_truth": ground_truth,
                "is_correct": is_correct,
                "effective_tokens": effective_tokens,
            }
        )

    return (
        total_correct,
        total_processed,
        processed_items,
        total_effective_tokens,
    )

def parse_math_answers(json_path=None, json_data=None):
    if json_path:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    else:
        data = json_data if isinstance(json_data, list) else [json_data]

    total_correct = 0
    total_processed = 0
    total_effective_tokens = 0
    processed_items = []

    for item in data:
        total_processed += 1
        question = item.get("question", "")
        ground_truth = item.get("ground_truth", "")
        raw_generation = item.get("generated_answer", "")

        effective_tokens = count_effective_tokens(raw_generation)
        total_effective_tokens += effective_tokens

        parsed_answer = parse_answer_from_generation_math(raw_generation)

        is_correct = False
        if parsed_answer is not None:
            is_correct = is_equiv(parsed_answer, ground_truth)

        if is_correct:
            total_correct += 1

        processed_items.append(
            {
                "question": question,
                "raw_generation": raw_generation,
                "extracted_answer": parsed_answer,
                "ground_truth": ground_truth,
                "is_correct": is_correct,
                "effective_tokens": effective_tokens,
            }
        )

    return (
        total_correct,
        total_processed,
        processed_items,
        total_effective_tokens,
    )

def parse_countdown_answers(json_path=None, json_data=None):
    if json_path:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    else:
        data = json_data
    
    total_correct = 0
    total_processed = 0
    total_effective_tokens = 0
    processed_items = []

    def numbers_in_expression(expr):
        return [int(n) for n in re.findall(r"\d+", expr)]

    def uses_exact_numbers_once(expr, available_numbers):
        try:
            nums_expr = sorted(numbers_in_expression(expr))
            nums_avail = sorted(available_numbers)
            return nums_expr == nums_avail
        except Exception:
            return False

    def safe_eval(expr):
        # Evaluate arithmetic expression safely using AST
        import ast
        import operator as op

        allowed_ops = {
            ast.Add: op.add,
            ast.Sub: op.sub,
            ast.Mult: op.mul,
            ast.Div: op.truediv,
            ast.USub: op.neg,
            ast.UAdd: op.pos,
            ast.FloorDiv: op.floordiv,
        }

        def _eval(node):
            if isinstance(node, ast.Num): 
                return node.n
            if isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)):
                    return node.value
                raise ValueError("Invalid constant")
            if isinstance(node, ast.BinOp):
                if type(node.op) not in allowed_ops:
                    raise ValueError("Invalid operator")
                return allowed_ops[type(node.op)](_eval(node.left), _eval(node.right))
            if isinstance(node, ast.UnaryOp):
                if type(node.op) not in allowed_ops:
                    raise ValueError("Invalid unary operator")
                return allowed_ops[type(node.op)](_eval(node.operand))
            if isinstance(node, ast.Expr):
                return _eval(node.value)
            raise ValueError("Invalid expression node")

        tree = ast.parse(expr, mode="eval")
        return _eval(tree.body)

    for item in data:
        total_processed += 1
        question = item.get("question", "")
        ground_truth = item.get("ground_truth", [])
        generated_text = item.get("generated_answer", "")

        # Tokens
        effective_tokens = count_effective_tokens(generated_text)
        total_effective_tokens += effective_tokens

        # Extract numbers & target
        numbers = []
        target = None
        if isinstance(ground_truth, list) and len(ground_truth) == 2:
            numbers = ground_truth[0]
            target = ground_truth[1]
        else:
            numbers_match = re.search(r"Numbers:\s*\[(.*?)\]", question, re.IGNORECASE)
            if numbers_match:
                numbers = [int(num.strip()) for num in numbers_match.group(1).split(",") if num.strip()]

            target_match = re.search(r"Target:\s*(\d+)", question, re.IGNORECASE)
            if target_match:
                target = int(target_match.group(1))

        equation = None
        answer_match = re.search(r"<answer>(.*?)</answer>", generated_text, re.DOTALL)
        if answer_match:
            equation = answer_match.group(1)
        else:
            try:
                equation = remove_boxed(last_boxed_only_string(generated_text))
            except Exception:
                equation = generated_text

        equation = (equation or "").strip()

        fence = re.search(r"```(.*?)```", equation, re.DOTALL)
        if fence and fence.group(1).strip():
            equation = fence.group(1).strip()

        candidate_line = None
        for line in equation.splitlines():
            line = line.strip()
            if re.search(r"[+\-*/]", line) and re.fullmatch(r"[0-9+\-*/().=\s]+", line):
                candidate_line = line
                break
        if candidate_line:
            equation = candidate_line

        equation = equation.replace(r"\div", "/").replace(r"\times", "*").replace(r"\cdot", "*")

        if "=" in equation:
            parts = [p.strip() for p in equation.split("=")]
            parts = [p for p in parts if p and re.fullmatch(r"[0-9+\-*/().\s]+", p)]
            chosen = None
            if numbers:
                for p in parts:
                    if uses_exact_numbers_once(p, numbers):
                        chosen = p
                        break
            if chosen is None:
                chosen = parts[0] if parts else ""
            equation = chosen

        if not re.fullmatch(r"[0-9+\-*/().\s]+", equation or ""):
            equation = ""

        is_correct = False
        result = None

        if equation and numbers:
            if uses_exact_numbers_once(equation, numbers):
                try:
                    result = safe_eval(equation)
                    # print(f"Evaluation Result: {result}")
                except Exception:
                    result = float("Inf")
                if target is not None and isinstance(result, (int, float)) and abs(result - target) < 1e-5:
                    is_correct = True
                    total_correct += 1
    

        processed_items.append(
            {
                "question": question,
                "extracted_answer": equation,
                "evaluation_result": result,
                "ground_truth": ground_truth,
                "is_correct": is_correct,
                "effective_tokens": effective_tokens,
            }
        )

    return (
        total_correct,
        total_processed,
        processed_items,
        total_effective_tokens,
    )

def parse_sudoku_answers(json_path=None, json_data=None):
    if json_path:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    else:
        data = json_data

    total_correct_cells = total_empty_cells = total_processed = 0
    total_effective_tokens = 0
    processed_items = []

    for item in data:
        total_processed += 1
        question = item.get("question", "")
        ground_truth = item.get("ground_truth", "")
        raw_generation = item.get("generated_answer", "")

        # Count effective tokens
        effective_tokens = count_effective_tokens(raw_generation)
        total_effective_tokens += effective_tokens

        # Extract puzzle
        puzzle_str = ""
        if len(question) >= 16 and all(c.isdigit() or c == "0" for c in question[:16]):
            puzzle_str = question[:16]
        else:
            match = re.search(r"Sudoku puzzle: ([0-9]{16})", question)
            if match:
                puzzle_str = match.group(1)
        if len(puzzle_str) != 16:
            # Skip malformed puzzle — count as 0 correct
            processed_items.append({
                "question": question, "raw_generation": raw_generation,
                "extracted_answer": "", "ground_truth": ground_truth,
                "empty_cells": 0, "correct_cells": 0, "accuracy": 0.0,
                "effective_tokens": effective_tokens,
            })
            total_effective_tokens += effective_tokens
            continue

        empty_indices = [i for i in range(16) if puzzle_str[i] == "0"]
        empty_cells = len(empty_indices)

        # Extract solution using regex patterns
        solution_str = ""

        # Strategy 1: Extract from <answer> block
        answer_match = re.search(
            r"<answer>(.*?)(?:</answer>|<\|eot_id\|>|<\|endoftext\|>|$)",
            raw_generation, re.DOTALL,
        )
        if answer_match:
            answer_content = answer_match.group(1).strip()
            # 1a: Strip all non-digits → check for 16+
            digits_only = re.sub(r'[^0-9]', '', answer_content)
            if len(digits_only) >= 16:
                solution_str = digits_only[:16]
            else:
                # 1b: Concatenate digit-only content from each line (grid rows)
                grid_digits = ''
                for line in answer_content.strip().split('\n'):
                    line_d = re.sub(r'[^0-9]', '', line.strip())
                    if line_d:
                        grid_digits += line_d
                if len(grid_digits) >= 16:
                    solution_str = grid_digits[:16]

        # Strategy 2: Look for 16-digit string anywhere
        if not solution_str:
            m16 = re.search(r'(\d{16})', raw_generation)
            if m16:
                solution_str = m16.group(1)

        # Strategy 3: Find 4 consecutive lines of 4 digits (grid rows) — search in reverse
        if not solution_str:
            lines = raw_generation.split('\n')
            for start in range(len(lines) - 3, -1, -1):
                grid = []
                for j in range(4):
                    line_digits = re.sub(r'[^0-9]', '', lines[start + j])
                    if len(line_digits) == 4:
                        grid.append(line_digits)
                    else:
                        break
                if len(grid) == 4:
                    solution_str = ''.join(grid)
                    break

        # Strategy 4: Fallback — grab all digits from the whole generation
        if not solution_str:
            all_digits = re.sub(r'[^0-9]', '', raw_generation)
            # Only use if it looks like a plausible answer (not too many digits)
            if 16 <= len(all_digits) <= 64:
                solution_str = all_digits[-16:]  # take last 16 digits

        solution_str = re.sub(r"\s", "", solution_str)

        # Handle solution length
        if not solution_str:
            correct_cells = 0
        else:
            if len(solution_str) < 16:
                solution_str = solution_str + "0" * (16 - len(solution_str))
            elif len(solution_str) > 16:
                solution_str = solution_str[:16]
            correct_cells = sum(1 for i in empty_indices if solution_str[i] == ground_truth[i])

        accuracy = correct_cells / empty_cells if empty_cells > 0 else 0.0
        total_correct_cells += correct_cells
        total_empty_cells += empty_cells

        processed_items.append(
            {
                "question": question,
                "raw_generation": raw_generation,
                "extracted_answer": solution_str,
                "ground_truth": ground_truth,
                "empty_cells": empty_cells,
                "correct_cells": correct_cells,
                "accuracy": accuracy,
                "effective_tokens": effective_tokens,
            }
        )
    return (
        total_correct_cells,
        total_empty_cells,
        processed_items,
        total_effective_tokens,
    )


def _process_single_file(json_file):
    """Route a single JSON file to the right parser. Returns (task, correct, processed, items, tokens) or None."""
    filename = os.path.basename(json_file).lower()
    try:
        if "gsm" in filename:
            correct, processed, items, tokens = parse_gsm_answers(json_path=json_file)
            return "gsm", correct, processed, items, tokens
        elif "math" in filename:
            correct, processed, items, tokens = parse_math_answers(json_path=json_file)
            return "math", correct, processed, items, tokens
        elif "countdown" in filename:
            correct, processed, items, tokens = parse_countdown_answers(json_path=json_file)
            return "countdown", correct, processed, items, tokens
        elif "sudoku" in filename:
            correct, processed, items, tokens = parse_sudoku_answers(json_path=json_file)
            return "sudoku", correct, processed, items, tokens
        else:
            print(f"  [SKIP] Unrecognized task in filename: {os.path.basename(json_file)}")
            return None
    except Exception as e:
        print(f"  [ERROR] Failed to parse {os.path.basename(json_file)}: {e}")
        return None


def aggregate_results(directory="."):
    """Aggregate results from all JSON files and save detailed results."""
    # Find all JSON files matching the pattern
    json_files = sorted(glob.glob(os.path.join(directory, "*.json")))

    if not json_files:
        print(f"  [WARNING] No JSON files found in '{directory}'")
        return

    # Dictionary to store aggregated results by setup
    setups = defaultdict(
        lambda: {
            "task": "",
            "correct": 0,
            "processed": 0,
            "accuracy": 0.0,
            "questions": [],
            "total_effective_tokens": 0,
        }
    )

    for json_file in json_files:
        result = _process_single_file(json_file)
        if result is None:
            continue
        task, correct, processed, detailed_results, total_effective_tokens = result
        fname = os.path.basename(json_file)
        setups[fname]["task"] = task
        setups[fname]["correct"] += correct
        setups[fname]["processed"] += processed
        setups[fname]["total_effective_tokens"] += total_effective_tokens
        setups[fname]["questions"].extend(detailed_results)

    _print_results(setups)


def _print_results(setups):
    """Pretty-print the results table."""
    if not setups:
        return

    # Calculate final accuracy
    for setup, r in setups.items():
        if r["task"] == "sudoku":
            # For sudoku correct/processed are cells, compute cell-level %
            r["accuracy"] = r["correct"] / r["processed"] * 100 if r["processed"] > 0 else 0
        else:
            r["accuracy"] = r["correct"] / r["processed"] * 100 if r["processed"] > 0 else 0
        n = len(r["questions"])
        r["avg_effective_tokens"] = r["total_effective_tokens"] / n if n > 0 else 0

    # Header
    print(f"{'File':<55} {'Accuracy':>10}  {'Exact Match':>15}  {'Avg Tokens':>12}")
    print("-" * 98)

    for setup, r in sorted(setups.items()):
        n = len(r["questions"])
        if r["task"] == "sudoku":
            exact = sum(1 for q in r["questions"] if q.get("accuracy", 0) == 1.0)
            cell_pct = r["accuracy"]
            exact_pct = exact / n * 100 if n > 0 else 0
            print(f"{setup:<55} {cell_pct:>9.2f}%  {exact:>5d}/{n:<5d} ({exact_pct:>5.1f}%)  {r['avg_effective_tokens']:>12.1f}")
        else:
            correct = r["correct"]
            pct = r["accuracy"]
            print(f"{setup:<55} {pct:>9.2f}%  {correct:>5d}/{n:<5d} ({pct:>5.1f}%)  {r['avg_effective_tokens']:>12.1f}")

    print("=" * 98)


if __name__ == "__main__":
    # Accept directories or individual .json files
    paths = sys.argv[1:] if len(sys.argv) > 1 else ["."]
    for p in paths:
        if os.path.isfile(p) and p.endswith(".json"):
            print(f"\n=== Processing file: {p} ===")
            result = _process_single_file(p)
            if result is not None:
                task, correct, processed, items, tokens = result
                setups = defaultdict(lambda: {"task": "", "correct": 0, "processed": 0,
                                              "accuracy": 0.0, "questions": [], "total_effective_tokens": 0})
                fname = os.path.basename(p)
                setups[fname]["task"] = task
                setups[fname]["correct"] = correct
                setups[fname]["processed"] = processed
                setups[fname]["total_effective_tokens"] = tokens
                setups[fname]["questions"] = items
                _print_results(setups)
        elif os.path.isdir(p):
            print(f"\n=== Processing directory: {p} ===")
            aggregate_results(directory=p)
        else:
            print(f"\n[ERROR] '{p}' is not a valid directory or .json file")
