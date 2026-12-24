"""Chunked selected-position objective.

Why this module exists
----------------------
A naive distillation step computes ``[batch, seq_len, vocab]`` logits.  For a
152k-vocabulary model at sequence length 768 that is 116 M floats per sequence
*before* the backward pass -- far beyond a 16 GB card.  miniVERL never builds
that tensor.  Instead:

1. The backbone runs once and produces hidden states.
2. Only the **selected prediction positions** are gathered: ``[N, H]``.
3. Those are projected through the LM head in chunks of ``chunk_size``, so the
   largest vocabulary-sized tensor alive at any moment is ``[chunk_size, V]``.

Getting the gradient right
--------------------------
Backpropagating each chunk straight through the backbone would re-run the
backbone once per chunk.  Instead the selected hidden states are *detached*
into a leaf ``work`` tensor, each chunk's loss is backpropagated into
``work.grad`` (freeing its ``[chunk, V]`` intermediates immediately), and a
single ``hidden_states.backward(gradient=work.grad)`` at the end pushes the
accumulated gradient through the backbone exactly once.

Because every chunk divides by the *global* weight sum, the sum of the chunk
losses equals the unchunked loss, and ``work.grad`` equals the unchunked
gradient.  ``tests/unit/test_chunked_equivalence.py`` asserts both.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from miniverl.algorithms.kl import KLPenalty
from miniverl.losses.bucketed import (
    bucketed_divergence,
    bucketed_teacher_entropy,
)
from miniverl.losses.exact import exact_divergence, exact_teacher_entropy
from miniverl.losses.reduction import MIN_TOTAL_WEIGHT

__all__ = [
    "ChunkTargetProvider",
    "ExactTargetProvider",
    "BucketedTargetProvider",
    "VerlTopKTargetProvider",
    "VerlTopKTailTargetProvider",
    "VerlPGK1TargetProvider",
    "VerlRLTargetProvider",
    "LossOutput",
    "chunked_selected_position_loss",
]


class ChunkTargetProvider(Protocol):
    """Supplies teacher supervision for a slice of selected positions."""

    @property
    def kind(self) -> str:
        """Stable target representation name."""
        ...

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        """Per-position divergence ``[end - start]`` for this chunk."""
        ...

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        """Per-position teacher entropy in nats ``[end - start]`` (no grad)."""
        ...


@dataclass
class ExactTargetProvider:
    """Full-vocabulary teacher supervision, computed lazily per chunk.

    ``teacher_logits_fn(start, end)`` returns ``[end - start, V]`` teacher
    logits.  Passing a callable rather than a materialized tensor is what keeps
    the teacher side to one chunk of vocabulary-sized memory at a time.
    """

    teacher_logits_fn: Callable[[int, int], torch.Tensor]
    divergence_name: str = "reverse_kl"
    temperature: float = 1.0
    scale_by_temperature_squared: bool = True
    jsd_beta: float = 0.5
    kind: str = "exact"

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        teacher_logits = self.teacher_logits_fn(start, end)
        return exact_divergence(
            teacher_logits,
            student_logits,
            divergence=self.divergence_name,
            temperature=self.temperature,
            scale_by_temperature_squared=self.scale_by_temperature_squared,
            jsd_beta=self.jsd_beta,
        )

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        with torch.no_grad():
            return exact_teacher_entropy(
                self.teacher_logits_fn(start, end), temperature=self.temperature
            )


@dataclass
class BucketedTargetProvider:
    """``top-k + tail`` teacher supervision from live scoring or the cache."""

    topk_indices: torch.Tensor
    topk_log_probs: torch.Tensor
    tail_log_prob: torch.Tensor
    divergence_name: str = "reverse_kl"
    temperature: float = 1.0
    scale_by_temperature_squared: bool = True
    jsd_beta: float = 0.5
    tail_epsilon: float = 1e-9
    kind: str = "bucketed"

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        return bucketed_divergence(
            teacher_topk_log_probs=self.topk_log_probs[start:end],
            teacher_tail_log_prob=self.tail_log_prob[start:end],
            topk_indices=self.topk_indices[start:end],
            student_logits=student_logits,
            divergence=self.divergence_name,
            temperature=self.temperature,
            scale_by_temperature_squared=self.scale_by_temperature_squared,
            jsd_beta=self.jsd_beta,
            tail_epsilon=self.tail_epsilon,
        )

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        with torch.no_grad():
            return bucketed_teacher_entropy(
                self.topk_log_probs[start:end],
                self.tail_log_prob[start:end],
                tail_epsilon=self.tail_epsilon,
            )


@dataclass
class VerlTopKTargetProvider:
    """Official verl v0.8 top-k-only teacher supervision."""

    topk_indices: torch.Tensor
    topk_log_probs: torch.Tensor
    log_prob_min_clamp: float | None = None
    loss_max_clamp: float | None = None
    kind: str = "verl_forward_kl_topk"
    diagnostics: list[dict[str, torch.Tensor]] = field(default_factory=list)

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        from miniverl.losses.verl_topk import verl_forward_kl_topk

        output = verl_forward_kl_topk(
            student_logits,
            self.topk_log_probs[start:end],
            self.topk_indices[start:end],
            log_prob_min_clamp=self.log_prob_min_clamp,
            loss_max_clamp=self.loss_max_clamp,
        )
        self.diagnostics.append(
            {
                "student_mass": output.student_mass.detach().to("cpu"),
                "teacher_mass": output.teacher_mass.detach().to("cpu"),
                "overlap_count": output.overlap_count.detach().to("cpu"),
                "overlap_token_advantage": output.overlap_token_advantage.detach().to("cpu"),
            }
        )
        return output.loss

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        """Entropy is undefined without the omitted tail distribution."""
        return torch.full((end - start,), float("nan"), dtype=torch.float32)


@dataclass
class VerlTopKTailTargetProvider:
    """verl v0.10.0 tail-aware (K+1)-category top-k forward KL provider."""

    topk_indices: torch.Tensor
    topk_log_probs: torch.Tensor
    tail_epsilon: float = 1e-8
    log_prob_min_clamp: float | None = None
    loss_max_clamp: float | None = None
    kind: str = "verl_forward_kl_topk_tail"
    diagnostics: list[dict[str, torch.Tensor]] = field(default_factory=list)

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        from miniverl.losses.verl_topk import verl_forward_kl_topk_tail

        output = verl_forward_kl_topk_tail(
            student_logits,
            self.topk_log_probs[start:end],
            self.topk_indices[start:end],
            tail_epsilon=self.tail_epsilon,
            log_prob_min_clamp=self.log_prob_min_clamp,
            loss_max_clamp=self.loss_max_clamp,
        )
        self.diagnostics.append(
            {
                "student_mass": output.student_mass.detach().to("cpu"),
                "teacher_mass": output.teacher_mass.detach().to("cpu"),
                "overlap_count": output.overlap_count.detach().to("cpu"),
                "overlap_token_advantage": output.overlap_token_advantage.detach().to("cpu"),
            }
        )
        return output.loss

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        """Approximate entropy is omitted on the top-k tail-bucket surface."""
        return torch.full((end - start,), float("nan"), dtype=torch.float32)


@dataclass
class VerlPGK1TargetProvider:
    """Sampled-token teacher and rollout-policy targets for pinned PG-k1."""

    target_token_ids: torch.Tensor
    old_actor_log_probs: torch.Tensor
    teacher_sampled_token_log_probs: torch.Tensor
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    loss_max_clamp: float | None = None
    rewarded: bool = False
    task_advantage: float = 0.0
    distillation_coef: float = 1.0
    task_reward_coef: float = 0.0
    kind: str = "verl_pg_k1"
    diagnostics: list[dict[str, torch.Tensor | float]] = field(default_factory=list)

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        from miniverl.losses.verl_pg import rewarded_pg_k1_loss, verl_pg_k1_loss

        targets = self.target_token_ids[start:end].to(student_logits.device)
        current = (
            torch.log_softmax(student_logits.to(torch.float32), dim=-1)
            .gather(-1, targets.unsqueeze(-1))
            .squeeze(-1)
        )
        old = self.old_actor_log_probs[start:end].to(student_logits.device)
        teacher = self.teacher_sampled_token_log_probs[start:end].to(student_logits.device)
        weights = torch.ones(end - start, device=student_logits.device)
        output: Any
        if self.rewarded:
            output = rewarded_pg_k1_loss(
                current_log_probs=current,
                old_log_probs=old,
                teacher_log_probs=teacher,
                weights=weights,
                task_advantage=self.task_advantage,
                distillation_coef=self.distillation_coef,
                task_reward_coef=self.task_reward_coef,
                clip_ratio=self.clip_ratio,
                clip_ratio_low=self.clip_ratio_low,
                clip_ratio_high=self.clip_ratio_high,
                clip_ratio_c=self.clip_ratio_c,
                loss_max_clamp=self.loss_max_clamp,
            )
            rewarded_output = output
            extra = {
                "distillation_advantages": rewarded_output.distillation_advantages.detach().cpu(),
                "task_advantages": rewarded_output.task_advantages.detach().cpu(),
            }
        else:
            output = verl_pg_k1_loss(
                current_log_probs=current,
                old_log_probs=old,
                teacher_log_probs=teacher,
                weights=weights,
                clip_ratio=self.clip_ratio,
                clip_ratio_low=self.clip_ratio_low,
                clip_ratio_high=self.clip_ratio_high,
                clip_ratio_c=self.clip_ratio_c,
                loss_max_clamp=self.loss_max_clamp,
            )
            extra = {}
        self.diagnostics.append(
            {
                "estimator": output.estimator.detach().cpu(),
                "advantages": output.advantages.detach().cpu(),
                "ratio": output.ratio.detach().cpu(),
                **extra,
                **output.metrics,
            }
        )
        return output.per_token_loss

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        """Entropy is not available from one sampled-token log-probability."""
        return torch.full((end - start,), float("nan"), dtype=torch.float32)


@dataclass
class VerlRLTargetProvider:
    """Reward-derived token advantages and behavior-policy anchors for local RL."""

    target_token_ids: torch.Tensor
    old_actor_log_probs: torch.Tensor
    advantages: torch.Tensor
    temperature: float = 1.0
    policy_loss_mode: str = "vanilla"
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    algorithm: str = "grpo"
    reward_kl_mean: float = 0.0
    reward_kl_coef: float = 0.0
    reference_log_probs: torch.Tensor | None = None
    actor_kl_coef: float = 0.0
    actor_kl_penalty: KLPenalty = "kl"
    entropy_coeff: float = 0.0
    kind: str = "verl_rl_policy"
    diagnostics: list[dict[str, torch.Tensor | float | str]] = field(default_factory=list)
    _prepared_seq_log_ratio: torch.Tensor | None = field(default=None, init=False, repr=False)

    def prepare_for_hidden(
        self,
        hidden_states: torch.Tensor,
        lm_head: Callable[[torch.Tensor], torch.Tensor],
        chunk_size: int,
    ) -> None:
        """Precompute detached sequence-mean log-ratio for chunked GSPO in O(chunk * V)."""
        if self.policy_loss_mode != "gspo":
            self._prepared_seq_log_ratio = None
            return
        n = int(hidden_states.shape[0])
        if n == 0:
            self._prepared_seq_log_ratio = None
            return
        import torch.nn.functional as _f

        device = hidden_states.device
        total_log_ratio = 0.0
        with torch.no_grad():
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                logits = lm_head(hidden_states[start:end]).to(torch.float32) / self.temperature
                targets = self.target_token_ids[start:end].to(device)
                cur_lp = -_f.cross_entropy(logits, targets, reduction="none")
                old_lp = self.old_actor_log_probs[start:end].to(device)
                total_log_ratio += float((cur_lp - old_lp).sum().item())
        mean_ratio = total_log_ratio / float(n)
        self._prepared_seq_log_ratio = torch.full((n,), mean_ratio, dtype=torch.float32)

    def divergence(self, start: int, end: int, student_logits: torch.Tensor) -> torch.Tensor:
        from typing import cast

        from miniverl.algorithms.policy import PolicyLossMode, compute_policy_loss

        targets = self.target_token_ids[start:end].to(student_logits.device)
        log_probs = torch.log_softmax(student_logits.to(torch.float32) / self.temperature, dim=-1)
        current = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        actor_entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        old = self.old_actor_log_probs[start:end].to(student_logits.device)
        advantages = self.advantages[start:end].to(student_logits.device)
        response_mask = torch.ones(end - start, device=student_logits.device)
        precomputed_seq = (
            self._prepared_seq_log_ratio[start:end].to(student_logits.device)
            if self._prepared_seq_log_ratio is not None
            else None
        )
        output = compute_policy_loss(
            mode=cast(PolicyLossMode, self.policy_loss_mode),
            current_log_probs=current,
            old_log_probs=old,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio=self.clip_ratio,
            clip_ratio_low=self.clip_ratio_low,
            clip_ratio_high=self.clip_ratio_high,
            clip_ratio_c=self.clip_ratio_c,
            precomputed_seq_log_ratio=precomputed_seq,
        )
        per_token_loss = output.per_token_loss - self.entropy_coeff * actor_entropy
        actor_kl = torch.zeros_like(current)
        if self.actor_kl_coef > 0.0:
            if self.reference_log_probs is None:
                raise ValueError("actor KL requires reference log-probabilities")
            from miniverl.algorithms.kl import reference_kl_penalty

            actor_kl = reference_kl_penalty(
                current,
                self.reference_log_probs[start:end].to(student_logits.device),
                penalty=self.actor_kl_penalty,
            )
            per_token_loss = per_token_loss + self.actor_kl_coef * actor_kl
        self.diagnostics.append(
            {
                "algorithm": self.algorithm,
                "reward_kl_mean": self.reward_kl_mean,
                "reward_kl_coef": self.reward_kl_coef,
                "advantages": advantages.detach().cpu(),
                "ratio": output.ratio.detach().cpu(),
                "actor_entropy": float(actor_entropy.mean().detach()),
                "entropy_coeff": self.entropy_coeff,
                "actor_kl_mean": float(actor_kl.mean().detach()),
                "actor_kl_coef": self.actor_kl_coef,
                "metric_weight": float(end - start),
                **output.metrics,
            }
        )
        return per_token_loss

    def teacher_entropy(self, start: int, end: int) -> torch.Tensor:
        """Teacher entropy is not applicable to teacher-free RL."""
        return torch.full((end - start,), float("nan"), dtype=torch.float32)


@dataclass
class LossOutput:
    """Result of one chunked objective evaluation."""

    loss: float
    num_positions: int
    total_weight: float
    per_token_objective: torch.Tensor
    per_token_divergence: torch.Tensor | None = None
    per_token_ce: torch.Tensor | None = None
    teacher_entropy: torch.Tensor | None = None
    grad_hidden: torch.Tensor | None = None
    num_chunks: int = 0
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def per_token(self) -> torch.Tensor:
        """Backward-compatible divergence view; use explicit component fields."""
        if self.per_token_divergence is not None:
            return self.per_token_divergence
        return torch.zeros_like(self.per_token_objective)


def _cross_entropy(student_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-position next-token cross-entropy in nats, float32."""
    log_probs = torch.log_softmax(student_logits.to(torch.float32), dim=-1)
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def chunked_selected_position_loss(
    *,
    hidden_states: torch.Tensor,
    lm_head: Callable[[torch.Tensor], torch.Tensor],
    weights: torch.Tensor,
    provider: ChunkTargetProvider | None = None,
    target_token_ids: torch.Tensor | None = None,
    ce_weight: float = 0.0,
    chunk_size: int = 256,
    backward: bool = False,
    loss_scale: float = 1.0,
    weight_normalizer: float | None = None,
    collect_teacher_entropy: bool = False,
) -> LossOutput:
    """Evaluate (and optionally backpropagate) the objective in vocabulary chunks.

    Parameters
    ----------
    hidden_states:
        ``[N, H]`` student hidden states at the **selected prediction
        positions** only.
    lm_head:
        Callable mapping ``[c, H] -> [c, V]``.
    weights:
        ``[N]`` non-negative token weights.  A zero weight contributes exactly
        zero to both the loss and the gradient.
    provider:
        Teacher supervision.  ``None`` means pure cross-entropy (SFT).
    target_token_ids:
        ``[N]`` target ids; required when ``ce_weight > 0`` or ``provider`` is
        ``None``.
    ce_weight:
        Convex mixing weight of the cross-entropy term:
        ``loss = (1 - ce_weight) * divergence + ce_weight * ce``.
    chunk_size:
        Selected positions projected through the LM head at once.  Purely a
        memory knob; it does not change the mathematical objective.
    backward:
        When true, gradients are accumulated as the chunks are processed and a
        single backward through the backbone is issued at the end.
    loss_scale:
        Multiplier applied before ``backward`` (gradient accumulation).  The
        returned ``loss`` is the *unscaled* value.
    weight_normalizer:
        Optional explicit denominator. Padded trajectory batching passes the
        number of trajectories after normalizing each row independently, which
        preserves the sequential per-trajectory objective exactly.
    """
    if provider is None and ce_weight <= 0.0:
        raise ValueError("either a teacher target provider or ce_weight > 0 is required")
    if (ce_weight > 0.0 or provider is None) and target_token_ids is None:
        raise ValueError("target_token_ids are required for the cross-entropy term")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    n = int(hidden_states.shape[0])
    device = hidden_states.device
    if n == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return LossOutput(
            loss=0.0,
            num_positions=0,
            total_weight=0.0,
            per_token_objective=torch.zeros(0, dtype=torch.float32, device=device),
            per_token_divergence=(
                torch.zeros(0, dtype=torch.float32, device=device) if provider is not None else None
            ),
            per_token_ce=(
                torch.zeros(0, dtype=torch.float32, device=device)
                if provider is None or ce_weight > 0.0
                else None
            ),
            teacher_entropy=torch.zeros(0, dtype=torch.float32, device=device)
            if collect_teacher_entropy
            else None,
            grad_hidden=None,
            num_chunks=0,
            metrics={"empty_batch": 1.0, "loss_value": float(zero)},
        )

    w = weights.to(torch.float32).to(device)
    if w.shape[0] != n:
        raise ValueError(f"weights has length {w.shape[0]} but hidden_states has {n} rows")
    total = w.sum()
    if weight_normalizer is not None:
        if weight_normalizer <= 0.0:
            raise ValueError(f"weight_normalizer must be > 0, got {weight_normalizer}")
        denom = torch.tensor(float(weight_normalizer), dtype=torch.float32, device=device)
    else:
        # Only an exactly-zero weight sum uses the floor; see losses/reduction.py.
        denom = torch.where(total > 0, total, torch.full_like(total, MIN_TOTAL_WEIGHT))

    use_two_stage = backward and hidden_states.requires_grad
    work = hidden_states.detach().requires_grad_(True) if use_two_stage else hidden_states

    if provider is not None:
        prepare = getattr(provider, "prepare_for_hidden", None)
        if callable(prepare):
            prepare(work, lm_head, chunk_size)

    loss_value = 0.0
    objective_parts: list[torch.Tensor] = []
    divergence_parts: list[torch.Tensor] = []
    ce_parts: list[torch.Tensor] = []
    entropy_parts: list[torch.Tensor] = []
    num_chunks = 0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        num_chunks += 1
        chunk_hidden = work[start:end]
        student_logits = lm_head(chunk_hidden)

        if provider is not None:
            divergence = provider.divergence(start, end, student_logits)
        else:
            divergence = torch.zeros(end - start, dtype=torch.float32, device=device)

        if ce_weight > 0.0 or provider is None:
            assert target_token_ids is not None  # narrowed by the guard above
            ce = _cross_entropy(student_logits, target_token_ids[start:end].to(device))
        else:
            ce = torch.zeros(end - start, dtype=torch.float32, device=device)

        if provider is None:
            combined = ce
        elif ce_weight > 0.0:
            combined = (1.0 - ce_weight) * divergence + ce_weight * ce
        else:
            combined = divergence

        chunk_loss = (combined * w[start:end]).sum() / denom
        if backward:
            (chunk_loss * loss_scale).backward()
        loss_value += float(chunk_loss.detach())

        objective_parts.append(combined.detach())
        if provider is not None:
            divergence_parts.append(divergence.detach())
        if provider is None or ce_weight > 0.0:
            ce_parts.append(ce.detach())
        if collect_teacher_entropy and provider is not None:
            entropy_parts.append(provider.teacher_entropy(start, end).detach())

        del student_logits, divergence, ce, combined, chunk_loss

    grad_hidden: torch.Tensor | None = None
    if use_two_stage:
        grad_hidden = work.grad
        if grad_hidden is None:
            grad_hidden = torch.zeros_like(work)
        hidden_states.backward(gradient=grad_hidden)

    return LossOutput(
        loss=loss_value,
        num_positions=n,
        total_weight=float(w.sum()),
        per_token_objective=(torch.cat(objective_parts) if objective_parts else torch.zeros(0)),
        per_token_divergence=(torch.cat(divergence_parts) if divergence_parts else None),
        per_token_ce=torch.cat(ce_parts) if ce_parts else None,
        teacher_entropy=torch.cat(entropy_parts) if entropy_parts else None,
        grad_hidden=grad_hidden,
        num_chunks=num_chunks,
        metrics={
            "loss_value": loss_value,
            "num_positions": float(n),
            "total_weight": float(w.sum()),
            "num_chunks": float(num_chunks),
        },
    )
