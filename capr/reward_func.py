import numpy as np
import re
from math500_utils import remove_boxed, last_boxed_only_string, is_equiv, boxed_in_answer


def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()


def extract_hash_answer(text: str) -> str | None:
    if "####" not in text:
        return None
    return text.split("####")[1].strip()


def correctness_reward_func(prompts, completions, answer, step=None, run_name=None, **kwargs) -> list[float]:
    responses = [completion[0]["content"] for completion in completions]
    q = prompts[0][-1]["content"]
    extracted_responses = [extract_xml_answer(r) for r in responses]

    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    RESET = "\033[0m"

    print(
        "-" * 20,
        f"\n{RED}Prompt:{RESET}\n{q}\n",
        "-" * 20,
        f"\n{GREEN}Ground Truth:{RESET}\n{answer[0]}\n",
        "-" * 20,
        f"\n{BLUE}Response:{RESET}\n{responses[0]}\n",
        "-" * 20,
        f"\n{YELLOW}Extracted:{RESET}\n{extracted_responses[0]}\n",
    )
    return [1.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]


def int_reward_func(completions, **kwargs) -> list[float]:
    responses = [completion[0]["content"] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r.isdigit() else 0.0 for r in extracted_responses]


def strict_format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]


def soft_format_reward_func(completions, **kwargs) -> list[float]:
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]


def count_xml(text) -> float:
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</answer>\n")[-1]) * 0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        count -= (len(text.split("\n</answer>")[-1]) - 1) * 0.001
    return count


def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]


def reward_len(completions, **kwargs):
    # run this reward function for sanity check
    # return [abs(5 - len(completion[0]["content"])) for completion in completions]
    return [-len(completion[0]["content"]) for completion in completions]


def extract_solution(solution_str):
    answer_pattern = r"<answer>(.*?)</answer>"
    matches = re.findall(answer_pattern, solution_str, re.DOTALL)
    return matches[-1].strip() if matches else None


def validate_equation(equation_str, available_numbers):
    """Validate that equation only uses available numbers and each number once."""
    try:
        numbers_in_eq = [int(n) for n in re.findall(r"\d+", equation_str)]
        return sorted(numbers_in_eq) == sorted(available_numbers)
    except:
        return False


def evaluate_equation(equation_str):
    try:
        allowed_pattern = r"^[\d+\-*/().\s]+$"
        if not re.match(allowed_pattern, equation_str):
            raise ValueError("Invalid characters in equation.")
        return eval(equation_str, {"__builtins__": None}, {})
    except:
        return None


def compute_score(solution_str, ground_truth, method="strict", format_score=0.1, score=1.0):
    target = ground_truth["target"]
    numbers = ground_truth["numbers"]

    equation = extract_solution(solution_str)
    do_print = np.random.rand() < 0.4

    if do_print:
        print(f"--------------------------------")
        print(f"Target: {target} | Numbers: {numbers}")
        print(f"Extracted equation: {equation}")
        print(f"Solution string: {solution_str}")

    if equation is None:
        if do_print:
            print(f"No equation found")
        return 0

    if not validate_equation(equation, numbers):
        if do_print:
            print(f"Invalid equation")
        return format_score

    try:
        result = evaluate_equation(equation)
        if result is None:
            if do_print:
                print(f"Could not evaluate equation")
            return format_score

        if abs(result - target) < 1e-5:
            if do_print:
                print(f"Correct equation: {equation} = {result}")
            return score
        else:
            if do_print:
                print(f"Wrong result: equation = {result}, target = {target}")
            return format_score
    except:
        if do_print:
            print(f"Error evaluating equation")
        return format_score


def countdown_reward_func(prompts, completions, run_name, step=None, rank=None, **kwargs) -> list[float]:
    if (
        isinstance(completions[0], list)
        and isinstance(completions[0][0], dict)
        and "content" in completions[0][0]
    ):
        responses = [completion[0]["content"] for completion in completions]
    else:
        responses = completions

    scores = []
    for i, response in enumerate(responses):
        ground_truth = {"target": kwargs["target"][i], "numbers": kwargs["numbers"][i]}
        scores.append(compute_score(response, ground_truth))

    return scores


def extract_answer_sudoku(solution_str):
    answer_pattern = r"<answer>(.*?)</answer>"
    matches = re.findall(answer_pattern, solution_str, re.DOTALL)
    if matches:
        return "".join(char for char in matches[-1].strip() if char.isdigit())
    return None


# =====================================================================
#  Structured Reward Helpers for 4×4 Sudoku
# =====================================================================

def _valid_digits_score(solution_str):
    """Check that all 16 characters are valid digits 1-4.
    Returns fraction of valid digits."""
    if not solution_str or len(solution_str) < 16:
        return 0.0
    valid = sum(1 for c in solution_str[:16] if c in '1234')
    return valid / 16.0


def _given_preservation_score(solution_str, puzzle):
    """Check that the model preserved all given (non-zero) clue cells.
    Returns fraction of given clues that are preserved."""
    if not solution_str or len(solution_str) < 16:
        return 0.0
    given_indices = [i for i in range(16) if puzzle[i] != '0']
    if not given_indices:
        return 1.0
    preserved = sum(1 for i in given_indices if solution_str[i] == puzzle[i])
    return preserved / len(given_indices)


def _candidate_aware_cell_score(solution_str, ground_truth, puzzle):
    """Cell accuracy with partial credit for valid candidates.

    For each empty cell:
      - Correct digit:  1.0
      - Valid candidate (doesn't violate constraints from GIVEN cells): 0.25
      - Invalid digit:  0.0

    This provides gradient for 'understands constraints' vs 'random guess'.
    Returns normalised score in [0, 1].
    """
    if not solution_str or len(solution_str) < 16:
        return 0.0

    empty_indices = [i for i in range(16) if puzzle[i] == '0']
    if not empty_indices:
        return 1.0

    # Pre-compute the set of given digits for each row, col, box
    given_in_row = [set() for _ in range(4)]
    given_in_col = [set() for _ in range(4)]
    given_in_box = [set() for _ in range(4)]  # box index: (r//2)*2 + c//2
    for i in range(16):
        if puzzle[i] != '0':
            d = puzzle[i]
            r, c = divmod(i, 4)
            given_in_row[r].add(d)
            given_in_col[c].add(d)
            given_in_box[(r // 2) * 2 + c // 2].add(d)

    total = 0.0
    for i in empty_indices:
        pred = solution_str[i]
        if pred == ground_truth[i]:
            total += 1.0
        elif pred in '1234':
            # Check if pred is at least a valid candidate for this cell
            r, c = divmod(i, 4)
            box_idx = (r // 2) * 2 + c // 2
            if (pred not in given_in_row[r] and
                pred not in given_in_col[c] and
                pred not in given_in_box[box_idx]):
                total += 0.25  # valid candidate but wrong
            # else: 0.0 — violates a known constraint

    return total / len(empty_indices)


def _constraint_satisfaction_score_4x4(solution_str):
    """Fine-grained constraint satisfaction for 4x4 sudoku.

    For each of the 12 units (4 rows, 4 cols, 4 boxes):
      - Fully satisfied ({1,2,3,4} exactly): 1.0
      - 3 unique valid digits: 0.5
      - 2 unique valid digits: 0.2
      - Less: 0.0

    Returns normalised score in [0, 1].
    """
    target = {1, 2, 3, 4}
    try:
        grid = [int(c) for c in solution_str[:16]]
    except (ValueError, TypeError):
        return 0.0

    if len(grid) < 16:
        return 0.0

    def _unit_score(vals):
        s = set(vals) & target
        if s == target:
            return 1.0
        elif len(s) >= 3:
            return 0.5
        elif len(s) >= 2:
            return 0.2
        return 0.0

    total = 0.0
    # 4 rows
    for r in range(4):
        total += _unit_score(grid[r * 4:(r + 1) * 4])
    # 4 columns
    for c in range(4):
        total += _unit_score(grid[c::4])
    # 4  2×2 boxes
    for br in (0, 2):
        for bc in (0, 2):
            box = [grid[r * 4 + c] for r in range(br, br + 2) for c in range(bc, bc + 2)]
            total += _unit_score(box)
    return total / 12.0   # [0, 1]


def _degeneracy_penalty_4x4(solution_str):
    """Combined degeneracy penalty — blocks both frequency-skewed AND
    structurally-repetitive degenerate solutions.

    Two independent components (max of the two):

    1. **Digit-frequency skew**: A valid 4×4 sudoku has exactly 4 of each
       digit {1,2,3,4}.  "1111111111111111" has deviation 24/24 = 1.0.
       Catches: all-same-digit, two-digit-only, heavily skewed outputs.

    2. **Structural repetition**: Measures how many rows are duplicates of
       other rows.  "1234123412341234" has 4 identical rows → penalty 1.0.
       Also checks columns.  Catches: repeating-row/col patterns that have
       perfect digit balance but zero sudoku validity.

    Returns penalty in [0, 1]:
        0.0 = no degeneracy detected (diverse, potentially correct)
        1.0 = maximally degenerate
    """
    try:
        grid = [int(c) for c in solution_str[:16]]
    except (ValueError, TypeError):
        return 1.0  # unparseable → max penalty

    # ---- Component 1: digit frequency skew ----
    counts = [0] * 5  # counts[d] for d in 1..4
    for d in grid:
        if 1 <= d <= 4:
            counts[d] += 1
    # L1 deviation from expected frequency of 4 per digit.
    # Max deviation: all 16 cells = same digit → |16-4| + 3×|0-4| = 24
    freq_deviation = sum(abs(counts[d] - 4) for d in range(1, 5))
    freq_penalty = freq_deviation / 24.0

    # ---- Component 2: structural repetition ----
    # Count unique rows and columns.  A valid sudoku has 4 distinct rows
    # and 4 distinct columns.  Repeating patterns collapse these.
    rows = [tuple(grid[r * 4:(r + 1) * 4]) for r in range(4)]
    cols = [tuple(grid[c::4]) for c in range(4)]
    # unique_rows/cols in [1, 4].  Map: 4 unique → 0, 1 unique → 1
    row_repeat = 1.0 - (len(set(rows)) - 1) / 3.0   # 4→0, 3→0.33, 2→0.67, 1→1
    col_repeat = 1.0 - (len(set(cols)) - 1) / 3.0
    struct_penalty = max(row_repeat, col_repeat)

    return max(freq_penalty, struct_penalty)


# =====================================================================
#  Reward Component Weights
#
#  The 5 components are designed so that:
#    - Each provides an independent axis of learning signal
#    - Constraint satisfaction is a FIRST-CLASS component (not a tiebreaker)
#    - Candidate-aware partial credit bridges "random guess" → "right answer"
#    - Total max = 1.0
#
#  Weight rationale:
#    W_FMT   (0.05): Easy to satisfy, early training reward floor
#    W_GIVEN (0.10): Teaches the model not to overwrite clues
#    W_CSTR  (0.20): Structural signal — row/col/box validity
#    W_CELL  (0.55): Primary correctness signal with candidate partial credit
#    W_UNIT  (0.10): Bonus for fully-solved rows/cols/boxes (chain bonus)
# =====================================================================
_W_FMT   = 0.05
_W_GIVEN = 0.10
_W_CSTR  = 0.20
_W_CELL  = 0.55
_W_UNIT  = 0.10  # complete-unit bonus


def validate_sudoku_solution(solution_str, ground_truth, puzzle):
    """Multi-component structured reward for 4×4 sudoku.

    Components (sum → max 1.0):
      1. FORMAT     (0.05): valid 16-char string of digits 1-4
      2. GIVEN PRES (0.10): given clue cells preserved
      3. CONSTRAINT (0.20): row/col/box satisfaction (penalised for degeneracy)
      4. CELL ACC   (0.55): correct cells + 0.25 partial for valid candidates
      5. UNIT BONUS (0.10): fully-solved rows/cols/boxes reward chain reasoning

    Provides ~200+ distinct reward levels (vs ~13 in the old cell-only scheme),
    massively improving advantage variance across rollouts.
    """
    if solution_str is None or len(solution_str) == 0:
        return 0.0

    n_digits = len(solution_str)

    if len(solution_str) < 16:
        solution_str = solution_str + "0" * (16 - len(solution_str))
    elif len(solution_str) > 16:
        solution_str = solution_str[:16]

    # ---- 1. Format ----
    fmt_score = _valid_digits_score(solution_str)

    # ---- 2. Given-cell preservation ----
    given_score = _given_preservation_score(solution_str, puzzle)

    # ---- 3. Constraint satisfaction (with degeneracy penalty) ----
    constraint_raw = _constraint_satisfaction_score_4x4(solution_str)
    degeneracy = _degeneracy_penalty_4x4(solution_str)
    # Degenerate solutions (penalty ~1.0) lose most of their constraint score
    constraint_score = max(0.0, constraint_raw - 0.6 * degeneracy)

    # ---- 4. Cell accuracy with candidate-aware partial credit ----
    cell_score = _candidate_aware_cell_score(solution_str, ground_truth, puzzle)

    # ---- 5. Complete-unit bonus ----
    # Count how many of the 12 units are fully correct ({1,2,3,4} exactly)
    target = {1, 2, 3, 4}
    try:
        grid = [int(c) for c in solution_str[:16]]
    except (ValueError, TypeError):
        grid = [0] * 16
    complete_units = 0
    for r in range(4):
        if set(grid[r * 4:(r + 1) * 4]) == target:
            complete_units += 1
    for c in range(4):
        if set(grid[c::4]) == target:
            complete_units += 1
    for br in (0, 2):
        for bc in (0, 2):
            box = {grid[r * 4 + c] for r in range(br, br + 2) for c in range(bc, bc + 2)}
            if box == target:
                complete_units += 1
    unit_bonus = complete_units / 12.0

    total = (
        _W_FMT   * fmt_score
        + _W_GIVEN * given_score
        + _W_CSTR  * constraint_score
        + _W_CELL  * cell_score
        + _W_UNIT  * unit_bonus
    )

    # Length-fitness penalty.
    # Instead of hard-zeroing long answers (which destroys the PPO gradient),
    # we evaluate the first 16 digits for structural correctness, but apply a
    # continuous exponential decay for the extra digits. This provides a strong
    # gradient to shorten the sequence while preserving partial credit.
    length_fit = 1.0
    if n_digits > 16:
        deviation = n_digits - 16
        length_fit = max(0.05, 0.8 ** (deviation / 2.0))

    return total * length_fit


def sudoku_reasoning_reward_func(prompts, completions, run_name, step=None, rank=None, **kwargs) -> list[float]:
    """Soft reward for reasoning quality — checks structural indicators
    that the model is doing constraint-based reasoning, not just guessing.

    Returns 0.0 – 1.0 based on:
      - Presence of <reasoning> tags (0.2)
      - Mentions specific cells/positions (0.2)
      - Mentions constraints: row/col/box (0.3)
      - Mentions elimination or candidates (0.15)
      - Reasoning length is reasonable (0.15)
    """
    if (
        isinstance(completions[0], list)
        and isinstance(completions[0][0], dict)
        and "content" in completions[0][0]
    ):
        responses = [completion[0]["content"] for completion in completions]
    else:
        responses = completions

    scores = []
    for response in responses:
        s = 0.0
        text = response.lower()

        # Has reasoning tags
        if '<reasoning>' in text and '</reasoning>' in text:
            s += 0.2
        elif '<reasoning>' in text:
            s += 0.1

        # Mentions specific positions (row 1, column 2, R1C3, cell, position, etc.)
        pos_patterns = [r'row\s*[1-4]', r'col(?:umn)?\s*[1-4]', r'r[1-4]c[1-4]',
                        r'position\s*\d', r'cell\s*\d', r'box\s*[1-4]']
        pos_count = sum(1 for p in pos_patterns if re.search(p, text))
        s += min(0.2, pos_count * 0.05)

        # Mentions constraint reasoning
        constraint_words = ['row', 'column', 'col ', 'box', 'block',
                           'already has', 'already contains', 'must be',
                           'cannot be', 'only option', 'only choice',
                           'eliminat', 'unique', 'constraint']
        cw_count = sum(1 for w in constraint_words if w in text)
        s += min(0.3, cw_count * 0.05)

        # Mentions candidate reasoning
        cand_words = ['candidate', 'possible', 'remaining', 'left',
                      'deduc', 'therefore', 'since', 'because']
        cd_count = sum(1 for w in cand_words if w in text)
        s += min(0.15, cd_count * 0.05)

        # Reasoning length (reward moderate length, penalise very short)
        reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', text, re.DOTALL)
        if reasoning_match:
            rlen = len(reasoning_match.group(1).split())
            if rlen >= 30:
                s += 0.15
            elif rlen >= 15:
                s += 0.10
            elif rlen >= 5:
                s += 0.05

        scores.append(min(1.0, s))
    return scores


def sudoku_reasoning_reward_func_v2(prompts, completions, run_name, step=None, rank=None, **kwargs) -> list[float]:
    """Answer-quality reasoning reward for 4x4 Sudoku (diffusion model).

    Diffusion LMs fill all tokens simultaneously — they do NOT produce
    structured chain-of-thought with cell assignments.  Instead of parsing
    non-existent reasoning steps, this function measures whether the answer
    itself demonstrates constraint understanding:

      1. Format (has tags, answer parseable):           0.10
      2. Given-cell preservation (didn't overwrite clues): 0.15
      3. Row constraint satisfaction:                   0.20
      4. Column constraint satisfaction:                0.20
      5. Box constraint satisfaction:                   0.20
      6. Full correctness bonus:                        0.15

    Max = 1.0.  Can exceed 0.5 only when the answer satisfies most
    constraints — provides a richer gradient than binary correct/wrong.
    The structured sudoku_reward_func covers cell-accuracy; this reward
    covers constraint-satisfaction, so the two are complementary.
    """
    if (
        isinstance(completions[0], list)
        and isinstance(completions[0][0], dict)
        and "content" in completions[0][0]
    ):
        responses = [completion[0]["content"] for completion in completions]
    else:
        responses = completions

    scores = []
    for i, response in enumerate(responses):
        puzzle = kwargs["puzzle"][i]
        ground_truth = kwargs["solution"][i]

        s = 0.0

        # ---- 1. Format: has answer tags and parseable solution ----
        solution = extract_answer_sudoku(response)
        has_reasoning = '<reasoning>' in response.lower()
        has_answer = '<answer>' in response.lower()

        # Length-fitness factor.
        # The structured `sudoku_reward_func` hard-zeros >16-digit answers,
        # which removes any gradient telling the model to shorten its
        # answer block. This soft channel must keep a smooth climbing
        # gradient. We scale the entire v2 score by a fitness factor that
        # is 1.0 at exactly 16 digits and decays exponentially as the
        # answer length deviates. Empirically:
        #   16 digits ->  1.00
        #   20 digits ->  0.71
        #   24 digits ->  0.50
        #   32 digits ->  0.25
        #   48 digits ->  0.06
        # Lower-bounded at 0.05 so the gradient never fully vanishes,
        # capped at 1.0 at the perfect length.
        n_digits = len(solution) if solution else 0
        if n_digits == 0:
            length_fit = 0.0
        elif n_digits > 16:
            deviation = n_digits - 16
            length_fit = max(0.05, 0.8 ** (deviation / 2.0))
        else:
            length_fit = 1.0

        if has_reasoning and has_answer and solution and n_digits >= 16:
            s += 0.10
        elif has_answer and solution and n_digits >= 16:
            s += 0.07
        elif solution and n_digits >= 16:
            s += 0.03

        if not solution or len(solution) < 16:
            scores.append(s)
            continue

        # Pad/trim to 16
        sol = solution[:16] if len(solution) > 16 else solution + '0' * (16 - len(solution))

        # ---- 2. Given-cell preservation ----
        given_indices = [j for j in range(16) if puzzle[j] != '0']
        if given_indices:
            preserved = sum(1 for j in given_indices if sol[j] == puzzle[j])
            s += 0.15 * (preserved / len(given_indices))

        # ---- 3-5. Constraint satisfaction (rows, cols, boxes) ----
        target = {'1', '2', '3', '4'}
        try:
            grid = list(sol)
        except (ValueError, TypeError):
            scores.append(s)
            continue

        # Rows
        row_score = 0.0
        for r in range(4):
            row_digits = set(grid[r*4:(r+1)*4])
            if row_digits == target:
                row_score += 1.0
            elif len(row_digits & target) >= 3:
                row_score += 0.5
            elif len(row_digits & target) >= 2:
                row_score += 0.2
        s += 0.20 * (row_score / 4.0)

        # Columns
        col_score = 0.0
        for c in range(4):
            col_digits = {grid[c + r*4] for r in range(4)}
            if col_digits == target:
                col_score += 1.0
            elif len(col_digits & target) >= 3:
                col_score += 0.5
            elif len(col_digits & target) >= 2:
                col_score += 0.2
        s += 0.20 * (col_score / 4.0)

        # 2x2 Boxes
        box_score = 0.0
        for br in (0, 2):
            for bc in (0, 2):
                box_digits = {grid[r*4+c] for r in range(br, br+2) for c in range(bc, bc+2)}
                if box_digits == target:
                    box_score += 1.0
                elif len(box_digits & target) >= 3:
                    box_score += 0.5
                elif len(box_digits & target) >= 2:
                    box_score += 0.2
        s += 0.20 * (box_score / 4.0)

        # ---- 6. Full correctness bonus ----
        if sol == ground_truth[:16]:
            s += 0.15

        # Apply length-fitness multiplier so wrong-length answers can never
        # reach a top-tier v2 score. This is the gradient that pulls the
        # policy toward emitting exactly 16-digit answer blocks.
        scores.append(min(1.0, s) * length_fit)
    return scores


def sudoku_reward_func(prompts, completions, run_name, step=None, rank=None, **kwargs) -> list[float]:
    if (
        isinstance(completions[0], list)
        and isinstance(completions[0][0], dict)
        and "content" in completions[0][0]
    ):
        responses = [completion[0]["content"] for completion in completions]
    else:
        responses = completions

    scores = []
    for i, response in enumerate(responses):
        do_print = np.random.rand() < 0.1  # reduce spam — 10% print rate
        puzzle = kwargs["puzzle"][i]
        ground_truth = kwargs["solution"][i]
        solution = extract_answer_sudoku(response)

        score = 0.0 if solution is None else validate_sudoku_solution(solution, ground_truth, puzzle)
        scores.append(score)

        if do_print:
            print(f"--------------------------------")
            print(f"Puzzle: {puzzle} (length: {len(puzzle)})")
            print(f"Extracted solution: {solution}  (length: {len(solution) if solution else 0})")
            print(f"Ground_truth: {ground_truth}")
            print(f"Score: {score:.4f}")

    return scores

def correctness_reward_func_math(
    prompts, completions, answer, step=None, run_name=None, **kwargs
) -> list[float]:
    responses = [completion[0]["content"] for completion in completions]
    q = prompts[0][-1]["content"]
    extracted_responses = []
    answer = [remove_boxed(last_boxed_only_string(a)) for a in answer]
    for r in responses:
        try:
            r = extract_xml_answer(r)
            r = remove_boxed(last_boxed_only_string(r))
        except:
            pass
        extracted_responses.append(r)
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    RESET = "\033[0m"

    print(
        "-" * 20,
        f"\n{RED}Question:{RESET}\n{q}",
        "-" * 20,
        f"\n{GREEN}Ground Truth:{RESET}\n{answer[0]}",
        "-" * 20,
        f"\n{BLUE}Response:{RESET}\n{responses[0]}",
        "-" * 20,
        f"\n{YELLOW}Extracted:{RESET}\n{extracted_responses[0]}",
    )
    print("✅" if is_equiv(extracted_responses[0], answer[0]) else "❌")

    return [1.0 if is_equiv(r, a) else 0.0 for r, a in zip(extracted_responses, answer)]


def boxed_and_answer_tags_format_reward(
    prompts, completions, answer, step=None, run_name=None, **kwargs
) -> list[float]:
    boxed_in_answer_rewards = boxed_in_answer(prompts, completions, answer, step=step)
    rewards = [b * 0.5 for b in boxed_in_answer_rewards]
    return rewards