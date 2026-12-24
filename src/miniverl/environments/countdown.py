"""Deterministic Countdown arithmetic-reasoning environment (TinyZero-style RLVR).

Given 3 or 4 integers and a target integer, the model must form a valid
arithmetic expression (``+``, ``-``, ``*``, ``/``) using each given number at
most once (and exactly once on standard rules) that evaluates to the target.
An optional ``check_expr`` tool lets multi-turn agents test candidate
expressions before committing ``<final>``.
"""

from __future__ import annotations

import ast
import operator
import random
from typing import Any

from miniverl.environments.base import (
    FailureCategory,
    Observation,
    OracleAction,
    OracleActionKind,
    StepResult,
    Task,
    ToolCall,
    ToolEnvironment,
    ToolSpec,
    VerificationResult,
)
from miniverl.environments.registry import register

__all__ = ["CountdownEnvironment", "evaluate_countdown_expression", "register_countdown"]

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def evaluate_countdown_expression(
    expr: str,
    allowed_numbers: list[int],
    *,
    require_all_numbers: bool = True,
) -> tuple[bool, float | None, str]:
    """Safely parse and evaluate a Countdown expression via Python's AST."""
    cleaned = expr.strip()
    if not cleaned:
        return False, None, "empty expression"
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return False, None, "syntax error"

    used: list[int] = []

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool) or int(node.value) != node.value:
                raise ValueError("non-integer literal")
            val = int(node.value)
            used.append(val)
            return float(val)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return float(_OPS[type(node.op)](left, right))
        raise ValueError(f"unsupported AST node {type(node).__name__}")

    try:
        value = _eval(tree.body)
    except (ValueError, ZeroDivisionError) as exc:
        return False, None, str(exc)

    remaining = list(allowed_numbers)
    for num in used:
        if num not in remaining:
            return False, value, f"number {num} not available in {allowed_numbers}"
        remaining.remove(num)
    if require_all_numbers and remaining:
        return False, value, f"unused numbers: {remaining}"
    return True, value, "ok"


class CountdownEnvironment(ToolEnvironment):
    """Deterministic multi-turn Countdown RLVR environment."""

    name = "countdown"

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._task: Task | None = None
        self._step = 0

    def generate_task(self, index: int, seed: int, *, difficulty: str, split: str) -> Task:
        split_offset = {"train": 0, "eval": 100_000, "test": 200_000}.get(split, 300_000)
        rng = random.Random(seed * 1_000_003 + split_offset + index)
        n_nums = 3 if difficulty == "easy" else 4
        hi = 15 if difficulty == "easy" else (30 if difficulty == "medium" else 60)
        nums = [rng.randint(2, hi) for _ in range(n_nums)]
        ops = ["+", "-", "*"]
        expr = str(nums[0])
        val = nums[0]
        for nxt in nums[1:]:
            op = rng.choice(ops)
            if op == "-" and val - nxt <= 0:
                op = "+"
            if op == "*" and abs(val * nxt) > 500:
                op = "+"
            expr = f"({expr} {op} {nxt})"
            val = int(eval(expr, {"__builtins__": {}}, {}))
        prompt = (
            f"Using the numbers {nums} each exactly once with +, -, *, /, "
            f"write an arithmetic expression that equals {val}."
        )
        return Task(
            task_id=f"countdown-{split}-{index}",
            prompt=prompt,
            answer=expr,
            difficulty=difficulty,
            split=split,
            metadata={"numbers": nums, "target": val, "solution": expr},
        )

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="check_expr",
                description="Evaluate a candidate arithmetic expression against the allowed numbers.",
                parameters={"expression": "Arithmetic expression using +, -, *, / and parentheses"},
                required=("expression",),
                example={"expression": "(6 + 4) * 3"},
            )
        ]

    def reset(self, task: Task) -> Observation:
        self._task = task
        self._step = 0
        return Observation(text=task.prompt, state_id="s0")

    def step(self, call: ToolCall) -> StepResult:
        self._step += 1
        if self._task is None:
            raise RuntimeError("step() called before reset()")
        if call.name != "check_expr":
            return StepResult(
                ok=False,
                error=f"unknown tool {call.name!r}",
                state_id=f"s{self._step}",
                failure_category=FailureCategory.UNKNOWN_TOOL,
            )
        expr = str(call.arguments.get("expression", ""))
        nums = list(self._task.metadata["numbers"])
        target = int(self._task.metadata["target"])
        ok, val, detail = evaluate_countdown_expression(expr, nums, require_all_numbers=False)
        if not ok or val is None:
            return StepResult(
                ok=False,
                error=f"invalid expression: {detail}",
                state_id=f"s{self._step}",
                failure_category=FailureCategory.TOOL_ERROR,
            )
        diff = val - target
        return StepResult(
            ok=True,
            result=f"value={val:g}, target={target}, diff={diff:g}",
            state_id=f"s{self._step}",
        )

    def verify(self, answer: str) -> VerificationResult:
        if self._task is None:
            raise RuntimeError("verify() called before reset()")
        nums = list(self._task.metadata["numbers"])
        target = int(self._task.metadata["target"])
        ok, val, detail = evaluate_countdown_expression(answer, nums, require_all_numbers=True)
        solved = bool(ok and val is not None and abs(val - target) < 1e-6)
        return VerificationResult(
            solved=solved,
            reward=1.0 if solved else 0.0,
            expected=str(target),
            predicted=answer.strip(),
            failure_category=FailureCategory.SOLVED if solved else FailureCategory.WRONG_ANSWER,
            detail=detail if not solved else f"matched target {target}",
        )

    def oracle_actions(self, task: Task) -> list[OracleAction]:
        expr = str(task.metadata["solution"])
        return [
            OracleAction(
                kind=OracleActionKind.TOOL_CALL,
                tool_name="check_expr",
                arguments={"expression": expr},
            ),
            OracleAction(kind=OracleActionKind.FINAL, answer=expr),
        ]

    def final_answer_example(self) -> str:
        return "(6 + 4) * 3"


def register_countdown() -> type[CountdownEnvironment]:
    """Explicitly register ``countdown`` in miniVERL's environment registry."""
    register(CountdownEnvironment)
    return CountdownEnvironment
