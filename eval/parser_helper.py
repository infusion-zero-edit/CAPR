import json
import re
import os
import glob
from collections import defaultdict

def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return string  

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    
    while i < len(string): 
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return string[idx:].strip()  
    else:
        return string[idx : right_brace_idx + 1]  


def remove_boxed(s):
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    try:
        assert s[: len(left)] == left
        assert s[-1] == "}"

        return s[len(left) : -1]
    except:
        return s


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


_UNIT_WORDS_RE = re.compile(
    r"\\(?:mbox|text)\{\s*"
    r"(?:inch(?:es)?|cm|mm|m|ft|feet|in|degrees?|sec(?:onds?)?|"
    r"min(?:utes?)?|hours?|days?|kg|g|lb|pounds?)"
    r"\s*\}(\^[\d{}]*)?"
)


def strip_string(string):
    # linebreaks
    string = string.replace("\n", "")

    # remove inverse spaces
    string = string.replace("\\!", "")

    # replace \\ with \
    string = string.replace("\\\\", "\\")

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")
    string = string.replace("$", "")

    # remove thousands separators inside numbers (e.g., 10,080 or 58,500).
    # Only strip a comma when it's followed by exactly 3 digits — this avoids
    # corrupting ordered pairs / intervals like (-1,6) or (2,4).
    string = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", string)

    # remove units written via \mbox{...}^? or \text{...}^? where content is a unit
    string = _UNIT_WORDS_RE.sub("", string)

    # remove units (on the right)
    string = remove_right_units(string)

    # \text{(X)} -> X and \text{X} -> X (after units stripping above)
    string = re.sub(r"\\text\{\(([^}]*)\)\}", r"\1", string)
    string = re.sub(r"\\text\{([^}]*)\}", r"\1", string)
    string = re.sub(r"\\mbox\{([^}]*)\}", r"\1", string)

    # strip leading "x \in " prefix from set/interval answers
    string = re.sub(r"^\s*[a-zA-Z]\s*\\in\s*", "", string)

    # remove percentage
    string = string.replace("\\%", "")
    string = string.replace("\%", "")  # noqa: W605

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    string = fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    string = fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = fix_a_slash_b(string)

    # strip trailing zeros in decimal numbers (e.g., 36.00 -> 36)
    if re.fullmatch(r"-?\d+\.\d+", string):
        string = string.rstrip("0").rstrip(".")

    return string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except AssertionError:
        return string


def _mixed_or_frac_value(s):
    """Try to parse a (possibly mixed) latex fraction into a numeric value."""
    s = str(s).replace(" ", "")
    # whole + \frac{a}{b}
    m = re.match(r"^(-?\d+)\\frac\{(-?\d+)\}\{(-?\d+)\}$", s)
    if m:
        whole, n, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if d == 0:
            return None
        sign = -1 if whole < 0 else 1
        return whole + sign * n / d
    # signed \frac{a}{b}
    m = re.match(r"^(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}$", s)
    if m:
        n, d = int(m.group(2)), int(m.group(3))
        if d == 0:
            return None
        return (-1 if m.group(1) == "-" else 1) * n / d
    # plain number
    try:
        return float(s)
    except Exception:
        return None


def _complex_value(s):
    """Try to parse 'a+bi' / 'bi+a' / etc. as a python complex number."""
    s = str(s).replace(" ", "").replace("\\,", "")
    if "i" not in s:
        return None
    s = s.replace("i", "j").lstrip("+")
    try:
        return complex(s)
    except Exception:
        return None


def is_equiv(str1, str2, verbose=False):
    if type(str1) == float or type(str2) == float:
        try:
            return abs(float(str1) - float(str2)) < 1e-6
        except:
            return False
    if str1 is None and str2 is None:
        print("WARNING: Both None")
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        if verbose:
            print(ss1, ss2)
        if ss1 == ss2:
            return True
    except Exception:
        if str1 == str2:
            return True

    # Fallback: mixed-number / fraction numeric equivalence
    v1 = _mixed_or_frac_value(str1)
    v2 = _mixed_or_frac_value(str2)
    if v1 is not None and v2 is not None and abs(v1 - v2) < 1e-9:
        return True

    # Fallback: complex number equivalence (handles commutative reorderings like 7i-2 vs -2+7i)
    c1 = _complex_value(str1)
    c2 = _complex_value(str2)
    if c1 is not None and c2 is not None and abs(c1 - c2) < 1e-9:
        return True

    # Fallback: sympy latex parsing for symbolic equivalence
    try:
        from sympy import simplify
        from sympy.parsing.latex import parse_latex
        e1 = parse_latex(str(str1))
        e2 = parse_latex(str(str2))
        if e1 is not None and e2 is not None and simplify(e1 - e2) == 0:
            return True
    except Exception:
        pass

    return False

def is_num_equiv(str1, str2):
    try:
        num1 = float(str1.replace(",", ""))
        num2 = float(str2.replace(",", ""))
        return abs(num1 - num2) < 1e-6
    except ValueError:
        return False