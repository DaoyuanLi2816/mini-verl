"""Optional PairJudge pairwise-reward adapter for GRPO / RLOO / DAPO groups.

Strictly lazy-imports ``pairjudge`` only when instantiated without a custom
callable, so miniVERL's core remains 100% dependency-free. Converts swap-debiased
pairwise judgments over each prompt group into scalar rewards in ``[0.0, 1.0]``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from miniverl.errors import MissingDependencyError
from miniverl.rewards.models import (
    RewardComponent,
    RewardProviderIdentity,
    RewardRequest,
    RewardResult,
    RewardStatus,
)

__all__ = ["PairJudgeRewardProvider"]

PairwiseScorer = Callable[[str, str, str], float]


def _digest(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class PairJudgeRewardProvider:
    """Group-wise pairwise reward provider backed by ``pairjudge`` or a custom callable.

    For each prompt group of size ``G >= 2``, compares every distinct pair
    ``(i, j)`` (with automatic A/B swap debiasing when ``swap_average=True``)
    and assigns completion ``i`` its mean pairwise win probability in ``[0, 1]``.
    """

    def __init__(
        self,
        *,
        judge: Any | None = None,
        scorer: PairwiseScorer | None = None,
        model_id: str | None = None,
        swap_average: bool = True,
        name: str = "pairjudge",
    ) -> None:
        if judge is None and scorer is None:
            if model_id is None:
                raise ValueError("provide one of judge=, scorer=, or model_id=")
            try:
                import pairjudge
            except ImportError as exc:
                raise MissingDependencyError(
                    "pairjudge",
                    "pairjudge",
                    "Pairwise RLHF reward scoring (`pip install pairjudge`)",
                ) from exc
            judge = pairjudge.load_judge(model_id)
        self._judge = judge
        self._scorer = scorer
        self._swap_average = bool(swap_average)
        self._identity = RewardProviderIdentity(
            name=name,
            version="pairjudge-group-v1",
            config_digest=_digest(
                {
                    "name": name,
                    "model_id": model_id,
                    "swap_average": self._swap_average,
                }
            ),
            package_name="pairjudge",
            deterministic=True,
        )

    @property
    def identity(self) -> RewardProviderIdentity:
        return self._identity

    def _compare_pair(self, prompt: str, response_a: str, response_b: str) -> float:
        """Return calibrated P(response_a > response_b) in [0.0, 1.0]."""
        if self._scorer is not None:
            p_ab = float(self._scorer(prompt, response_a, response_b))
            if not self._swap_average:
                return max(0.0, min(1.0, p_ab))
            p_ba = float(self._scorer(prompt, response_b, response_a))
            return max(0.0, min(1.0, 0.5 * (p_ab + (1.0 - p_ba))))

        assert self._judge is not None
        result = self._judge.compare(prompt, response_a, response_b)
        prob = getattr(result, "prob_a_wins", None)
        if prob is None and isinstance(result, dict):
            prob = result.get("prob_a_wins", result.get("score", 0.5))
        return max(0.0, min(1.0, float(0.5 if prob is None else prob)))

    def score(self, request: RewardRequest) -> RewardResult:
        return self.score_batch([request])[0]

    def score_batch(self, requests: Sequence[RewardRequest]) -> list[RewardResult]:
        started = time.perf_counter()
        grouped: dict[str, list[int]] = defaultdict(list)
        for idx, req in enumerate(requests):
            grouped[req.prompt_group_id].append(idx)

        scores = [0.5] * len(requests)
        comparisons = [0] * len(requests)
        for indices in grouped.values():
            n = len(indices)
            if n < 2:
                continue
            win_sum = [0.0] * n
            for i in range(n):
                for j in range(i + 1, n):
                    req_i = requests[indices[i]]
                    req_j = requests[indices[j]]
                    prompt = req_i.prompt_text or ""
                    p_ij = self._compare_pair(prompt, req_i.response_text, req_j.response_text)
                    win_sum[i] += p_ij
                    win_sum[j] += 1.0 - p_ij
            for local_idx, global_idx in enumerate(indices):
                scores[global_idx] = win_sum[local_idx] / float(n - 1)
                comparisons[global_idx] = n - 1

        elapsed_ms = max(time.perf_counter() - started, 0.0) * 1000.0
        per_item_ms = elapsed_ms / max(len(requests), 1)
        results: list[RewardResult] = []
        for idx, req in enumerate(requests):
            val = float(scores[idx])
            results.append(
                RewardResult(
                    trajectory_id=req.trajectory_id,
                    prompt_group_id=req.prompt_group_id,
                    sample_index=req.sample_index,
                    samples_per_prompt=req.samples_per_prompt,
                    input_digest=req.input_digest,
                    provider=self.identity,
                    status=RewardStatus.OK,
                    raw_reward=val,
                    components=[
                        RewardComponent(
                            name="pairwise_win_rate",
                            value=val,
                            detail=f"mean win prob across {comparisons[idx]} peers",
                        )
                    ],
                    detail=f"pairwise_win_rate={val:.4f}",
                    duration_ms=per_item_ms,
                    deterministic=True,
                )
            )
        return results
