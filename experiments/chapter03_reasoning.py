"""Prompting and sampling experiments for Chapter 3."""

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.agent import TinyAgent
from src.llm import LLM


MODEL = "qwen2.5:7b"
BASE_URL = "http://localhost:11434/v1"
N = 5

PENGUIN_QUERY = (
    "I saw 9 penguins. 2 slid in the water and disappeared from sight whilst "
    "4 waddled up from the shore. How many can I see?"
)

SEATING_QUERY = """Six friends (Maarten, Ilse, Sarah, Jor, Irene, and Chris) are sitting in a row.

- Sarah is in seat 3.
- Chris is sitting at one of the ends of the row.
- Jor is sitting immediately to the right of Chris.
- Ilse is sitting exactly in the middle of Sarah and Maarten.
- Irene is not sitting next to Sarah.
- Maarten is sitting somewhere to the left of Irene.

In which seat is Maarten sitting?
Let's think step by step and give your answer only after "Answer:".
"""

INVALID_ROMAN_NUMERALS = ("", "IIII", "VV", "IC", "ABC", "MMMM")

ROMAN_VALUES = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "dict": dict,
    "enumerate": enumerate,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "ord": ord,
    "range": range,
    "reversed": reversed,
    "set": set,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

SAFE_METHODS = {
    "append",
    "count",
    "endswith",
    "find",
    "get",
    "index",
    "isalpha",
    "isdigit",
    "join",
    "replace",
    "split",
    "startswith",
    "strip",
    "upper",
}

ALLOWED_AST_NODES = (
    ast.Add,
    ast.And,
    ast.AnnAssign,
    ast.arg,
    ast.arguments,
    ast.Assign,
    ast.AugAssign,
    ast.Attribute,
    ast.BinOp,
    ast.BoolOp,
    ast.Call,
    ast.Compare,
    ast.Constant,
    ast.Dict,
    ast.Eq,
    ast.Expr,
    ast.For,
    ast.FunctionDef,
    ast.Gt,
    ast.GtE,
    ast.If,
    ast.IfExp,
    ast.In,
    ast.Is,
    ast.IsNot,
    ast.keyword,
    ast.List,
    ast.Load,
    ast.Lt,
    ast.LtE,
    ast.Module,
    ast.Mod,
    ast.Name,
    ast.Not,
    ast.NotEq,
    ast.NotIn,
    ast.Or,
    ast.Pass,
    ast.Return,
    ast.Store,
    ast.Sub,
    ast.Subscript,
    ast.Tuple,
    ast.UAdd,
    ast.USub,
    ast.UnaryOp,
)


class CandidateValidationError(ValueError):
    """Raised when generated candidate code is outside the supported subset."""


class _CandidateValidator(ast.NodeVisitor):
    def __init__(self) -> None:
        self.loop_count = 0

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, ALLOWED_AST_NODES):
            raise CandidateValidationError(
                f"unsupported Python construct: {type(node).__name__}"
            )
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__"):
            raise CandidateValidationError("double-underscore names are not allowed")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr not in SAFE_METHODS:
            raise CandidateValidationError(
                f"unsupported attribute access: {node.attr}"
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id not in SAFE_BUILTINS:
                raise CandidateValidationError(
                    f"unsupported function call: {node.func.id}"
                )
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr not in SAFE_METHODS:
                raise CandidateValidationError(
                    f"unsupported method call: {node.func.attr}"
                )
        else:
            raise CandidateValidationError("unsupported call target")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.loop_count += 1
        if self.loop_count > 3:
            raise CandidateValidationError("candidate has too many loops")
        if not _is_bounded_iterator(node.iter):
            raise CandidateValidationError(
                "loops must iterate over the input string or a range bounded by it"
            )
        self.generic_visit(node)


def _is_bounded_range_bound(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return (
            isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and abs(node.value) <= 32
        )
    if isinstance(node, ast.Call):
        return (
            isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "s"
            and not node.keywords
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_bounded_range_bound(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _is_bounded_range_bound(node.left) and _is_bounded_range_bound(
            node.right
        )
    return False


def _is_bounded_iterator(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "s"
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and len(node.value) <= 32
    if not isinstance(node, ast.Call) or node.keywords:
        return False
    if isinstance(node.func, ast.Name) and node.func.id == "range":
        return (
            1 <= len(node.args) <= 3
            and all(_is_bounded_range_bound(arg) for arg in node.args)
        )
    if (
        isinstance(node.func, ast.Name)
        and node.func.id in {"enumerate", "reversed"}
        and 1 <= len(node.args) <= 2
        and _is_bounded_iterator(node.args[0])
    ):
        return node.func.id != "enumerate" or len(node.args) == 1 or (
            isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
        )
    return False


def _extract_code(response: str) -> str:
    match = re.search(
        r"```(?:python)?\s*(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else response.strip()


def _load_roman_to_int(source: str) -> Any:
    try:
        module = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise CandidateValidationError(f"invalid Python syntax: {exc.msg}") from exc

    if (
        len(module.body) != 1
        or not isinstance(module.body[0], ast.FunctionDef)
        or module.body[0].name != "roman_to_int"
    ):
        raise CandidateValidationError(
            "provide only one function named roman_to_int"
        )

    function = module.body[0]
    if (
        function.decorator_list
        or len(function.args.args) != 1
        or function.args.args[0].arg != "s"
        or function.args.posonlyargs
        or function.args.kwonlyargs
        or function.args.vararg
        or function.args.kwarg
        or function.args.defaults
        or function.args.kw_defaults
    ):
        raise CandidateValidationError("expected the signature roman_to_int(s)")

    validator = _CandidateValidator()
    validator.visit(module)
    namespace = {"__builtins__": SAFE_BUILTINS}
    exec(compile(module, "<roman_to_int_candidate>", "exec"), namespace)
    return namespace["roman_to_int"]


def _to_roman(number: int) -> str:
    numeral = []
    for value, symbol in ROMAN_VALUES:
        count, number = divmod(number, value)
        numeral.append(symbol * count)
    return "".join(numeral)


def _extract_answer(response: str) -> str | None:
    match = re.search(r"\bAnswer\s*:\s*([^\r\n]+)", response, flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def run_few_shot_cot() -> None:
    llm = LLM(model=MODEL, base_url=BASE_URL)
    example_question = (
        "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. "
        "How many can I see?"
    )
    examples = (
        ("3", "Direct answer"),
        (
            "6 - 2 = 4. Then 1 hid, so 4 - 1 = 3.",
            "Chain-of-thought example",
        ),
    )

    for prompt_answer, label in examples:
        print(f"\n--- {label} ---")
        response = llm.generate(
            [
                {"role": "user", "content": example_question},
                {"role": "assistant", "content": prompt_answer},
                {"role": "user", "content": PENGUIN_QUERY},
            ]
        )
        print(response.content)


def run_zero_shot_cot() -> None:
    agent = TinyAgent(llm=LLM(model=MODEL, base_url=BASE_URL))
    response = agent.run(PENGUIN_QUERY + " Let's think step by step.")
    print("Response:")
    print(response)
    print("\nRecorded trajectory step:")
    print(agent.trajectory.runs[-1]["steps"][-1])


def run_self_consistency() -> None:
    llm = LLM(model=MODEL, base_url=BASE_URL, temperature=1)
    votes: list[str] = []

    for sample_number in range(1, N + 1):
        response = llm.generate([{"role": "user", "content": SEATING_QUERY}])
        answer = _extract_answer(response.content)
        if answer is None:
            print(f"Sample {sample_number}: no answer found after 'Answer:'; skipped.")
            continue
        votes.append(answer)
        print(f"Sample {sample_number}: {answer}")

    print("\nVote counts:")
    print(Counter(votes))


def run_best_of_n() -> None:
    llm = LLM(model=MODEL, base_url=BASE_URL, temperature=1)
    test_cases = [
        (_to_roman(number), number) for number in range(1, 4000)
    ] + [(numeral, 0) for numeral in INVALID_ROMAN_NUMERALS]
    prompt = f"""Write a Python function named roman_to_int(s).
Return the integer for a canonical Roman numeral from 1 to 3999.
Return 0 for an empty, malformed, or out-of-range numeral.
Use only the standard Roman numeral symbols I, V, X, L, C, D, and M.
In particular, return 0 for "", "IIII", "VV", "IC", "ABC", and "MMMM".
Return only the Python function, optionally inside a python code block.
"""

    candidates: list[tuple[str, float, str | None]] = []
    print(f"Scoring {N} candidates against {len(test_cases)} test cases.")
    for index in range(1, N + 1):
        response = llm.generate([{"role": "user", "content": prompt}])
        source = _extract_code(response.content)
        try:
            candidate = _load_roman_to_int(source)
        except CandidateValidationError as exc:
            candidates.append((source, 0.0, str(exc)))
            print(f"Candidate {index}: 0/{len(test_cases)} (rejected: {exc})")
            continue

        passed = 0
        first_error: str | None = None
        for numeral, expected in test_cases:
            try:
                result = candidate(numeral)
            except Exception as exc:
                if first_error is None:
                    first_error = f"{type(exc).__name__}: {exc}"
                continue
            if type(result) is int and result == expected:
                passed += 1

        score = passed / len(test_cases)
        candidates.append((source, score, first_error))
        print(
            f"Candidate {index}: {passed}/{len(test_cases)} "
            f"({score:.1%} passed)"
        )
        if first_error is not None:
            print(f"  First candidate error: {first_error}")

    best_source, best_score, _ = max(candidates, key=lambda item: item[1])
    print(f"\nBest score: {best_score:.1%}")
    print("Best implementation:")
    print(best_source)


EXPERIMENTS = {
    "few-shot": run_few_shot_cot,
    "zero-shot": run_zero_shot_cot,
    "self-consistency": run_self_consistency,
    "best-of-n": run_best_of_n,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Chapter 3 reasoning experiment with local Ollama."
    )
    parser.add_argument(
        "experiment",
        nargs="?",
        choices=("menu", "all", *EXPERIMENTS),
        default="menu",
        help="experiment to run; 'menu' prompts for a choice (default)",
    )
    selected = parser.parse_args().experiment

    if selected == "menu":
        options = list(EXPERIMENTS)
        print("Chapter 3 experiments:")
        for number, name in enumerate(options, start=1):
            print(f"  {number}. {name}")
        print(f"  {len(options) + 1}. all")
        choice = input("Choose an experiment: ").strip()
        if choice == str(len(options) + 1):
            selected = "all"
        elif choice.isdigit() and 1 <= int(choice) <= len(options):
            selected = options[int(choice) - 1]
        else:
            parser.error("choose one of the displayed experiment numbers")

    if selected == "all":
        for experiment in EXPERIMENTS.values():
            experiment()
    else:
        EXPERIMENTS[selected]()


if __name__ == "__main__":
    main()
