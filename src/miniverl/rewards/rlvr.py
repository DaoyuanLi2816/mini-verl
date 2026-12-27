"""verl-compatible RLVR reward verifiers (GSM8K and Countdown).

Functions expose upstream verl's standard signature:
``compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float``
so the exact same verifier script runs on single-GPU miniVERL and scales
unchanged to a multi-GPU ``verl`` cluster via ``custom_reward_function.path``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from miniverl.environments.countdown import evaluate_countdown_expression

__all__ = [
    "extract_gsm8k_answer",
    "extract_boxed_or_tag_answer",
    "gsm8k_compute_score",
    "countdown_compute_score",
    "compute_score",
]

_HASH_PATTERN = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
_ANSWER_TAG_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"-?[\d,]+(?:\.\d+)?")


def _normalize_number(raw: str) -> str | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if val.is_integer():
        return str(int(val))
    return f"{val:g}"


def extract_gsm8k_answer(solution_str: str, *, strict: bool = False) -> str | None:
    """Extract the final numeric answer from a GSM8K response.

    Checks ``#### <num>`` first, then ``\\boxed{<num>}``, then ``<answer>...</answer>``,
    and (when ``strict=False``) falls back to the last standalone number.
    """
    match = _HASH_PATTERN.findall(solution_str)
    if match:
        return _normalize_number(match[-1])
    boxed = _BOXED_PATTERN.findall(solution_str)
    if boxed:
        nums = _NUMBER_PATTERN.findall(boxed[-1])
        if nums:
            return _normalize_number(nums[-1])
    tagged = _ANSWER_TAG_PATTERN.findall(solution_str)
    if tagged:
        nums = _NUMBER_PATTERN.findall(tagged[-1])
        if nums:
            return _normalize_number(nums[-1])
    if strict:
        return None
    nums = _NUMBER_PATTERN.findall(solution_str)
    return _normalize_number(nums[-1]) if nums else None


def extract_boxed_or_tag_answer(solution_str: str) -> str | None:
    """Extract an expression from ``<answer>...</answer>`` or ``\\boxed{...}``."""
    tagged = _ANSWER_TAG_PATTERN.findall(solution_str)
    if tagged:
        return str(tagged[-1]).strip()
    boxed = _BOXED_PATTERN.findall(solution_str)
    if boxed:
        return str(boxed[-1]).strip()
    return None


def gsm8k_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    *,
    format_score: float = 0.1,
    strict_extraction: bool = False,
) -> float:
    """Score a GSM8K math solution (1.0 exact match, ``format_score`` for valid format, else 0.0)."""
    del data_source, extra_info
    gt = _normalize_number(str(ground_truth))
    if gt is None:
        return 0.0
    strict_pred = extract_gsm8k_answer(solution_str, strict=True)
    if strict_pred is not None:
        return 1.0 if strict_pred == gt else format_score
    if strict_extraction:
        return 0.0
    fallback_pred = extract_gsm8k_answer(solution_str, strict=False)
    return 1.0 if fallback_pred == gt else 0.0


def countdown_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    *,
    format_score: float = 0.1,
) -> float:
    """Score a Countdown reasoning solution using AST validation."""
    del data_source
    target: int | None = None
    numbers: list[int] | None = None
    parsed_gt = ground_truth
    if isinstance(parsed_gt, str) and parsed_gt.lstrip().startswith("{"):
        try:
            parsed_gt = json.loads(parsed_gt)
        except json.JSONDecodeError:
            parsed_gt = ground_truth
    if isinstance(parsed_gt, dict) and "target" in parsed_gt and "numbers" in parsed_gt:
        target = int(parsed_gt["target"])
        numbers = [int(x) for x in parsed_gt["numbers"]]
    elif isinstance(extra_info, dict) and "numbers" in extra_info:
        target = int(extra_info.get("target", ground_truth))
        numbers = [int(x) for x in extra_info["numbers"]]
    if target is None or not numbers:
        return 0.0
    expr = extract_boxed_or_tag_answer(solution_str)
    if expr is None:
        return 0.0
    ok, val, _ = evaluate_countdown_expression(expr, numbers, require_all_numbers=True)
    if ok and val is not None and abs(val - target) < 1e-6:
        return 1.0
    return format_score


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Unified verl-compatible dispatcher for GSM8K and Countdown tasks."""
    key = (data_source or "").lower()
    if "countdown" in key:
        return countdown_compute_score(data_source, solution_str, ground_truth, extra_info)
    return gsm8k_compute_score(data_source, solution_str, ground_truth, extra_info)
