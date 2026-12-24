"""Clipped policy objectives matching verl v0.9/v0.10 (vanilla, GSPO, CISPO)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

PolicyLossMode = Literal["vanilla", "gspo", "cispo"]

__all__ = [
    "PolicyLossMode",
    "PolicyLossOutput",
    "clipped_policy_loss",
    "gspo_policy_loss",
    "cispo_policy_loss",
    "compute_policy_loss",
]


@dataclass(frozen=True)
class PolicyLossOutput:
    loss: torch.Tensor
    per_token_loss: torch.Tensor
    ratio: torch.Tensor
    metrics: dict[str, float]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.bool(), values, 0.0).sum() / (mask.sum() + 1e-8)


def _validate_policy_inputs(
    *,
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float,
    clip_ratio_low: float | None,
    clip_ratio_high: float | None,
    clip_ratio_c: float,
) -> tuple[float, float]:
    shape = current_log_probs.shape
    if any(value.shape != shape for value in (old_log_probs, advantages, response_mask)):
        raise ValueError("policy tensors must have identical shape")
    if not all(
        torch.isfinite(value).all() for value in (current_log_probs, old_log_probs, advantages)
    ):
        raise ValueError("policy log-probabilities and advantages must be finite")
    if not bool(response_mask.sum() > 0):
        raise ValueError("response_mask must select at least one token")
    if clip_ratio_c <= 1:
        raise ValueError("clip_ratio_c must be greater than one")
    low = clip_ratio if clip_ratio_low is None else clip_ratio_low
    high = clip_ratio if clip_ratio_high is None else clip_ratio_high
    if low < 0 or high < 0:
        raise ValueError("clip ratios must be non-negative")
    return low, high


def clipped_policy_loss(
    *,
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    clip_ratio_low: float | None = None,
    clip_ratio_high: float | None = None,
    clip_ratio_c: float = 3.0,
) -> PolicyLossOutput:
    """Return token-mean dual-clipped PPO/GRPO/DAPO policy loss."""
    low, high = _validate_policy_inputs(
        current_log_probs=current_log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        clip_ratio=clip_ratio,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        clip_ratio_c=clip_ratio_c,
    )
    negative_approx_kl = (current_log_probs - old_log_probs).clamp(-20.0, 20.0)
    ratio = torch.exp(negative_approx_kl)
    losses1 = -advantages * ratio
    losses2 = -advantages * ratio.clamp(1 - low, 1 + high)
    clipped = torch.maximum(losses1, losses2)
    dual = torch.minimum(-advantages * clip_ratio_c, clipped)
    per_token = torch.where(advantages < 0, dual, clipped)
    loss = _masked_mean(per_token, response_mask)
    metrics = {
        "pg_clipfrac": float(_masked_mean((losses2 > losses1).float(), response_mask).detach()),
        "ppo_kl": float(_masked_mean(-negative_approx_kl, response_mask).detach()),
        "pg_clipfrac_lower": float(
            _masked_mean(
                ((clipped > -advantages * clip_ratio_c) & (advantages < 0)).float(), response_mask
            ).detach()
        ),
        "ratio_mean": float(_masked_mean(ratio, response_mask).detach()),
    }
    return PolicyLossOutput(loss=loss, per_token_loss=per_token, ratio=ratio, metrics=metrics)


def gspo_policy_loss(
    *,
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    clip_ratio_low: float | None = None,
    clip_ratio_high: float | None = None,
    clip_ratio_c: float = 3.0,
    precomputed_seq_log_ratio: torch.Tensor | None = None,
) -> PolicyLossOutput:
    """Group Sequence Policy Optimization (GSPO, Qwen3 / verl v0.10).

    Uses sequence-level geometric-mean importance ratio
    ``s_i = exp(mean_t(log pi_cur(y_{i,t}) - log pi_old(y_{i,t})))`` with the
    exact straight-through token surrogate
    ``s_{i,t} = exp(sg(log s_i) + log pi_cur(y_{i,t}) - sg(log pi_cur(y_{i,t})))``.
    Passing ``precomputed_seq_log_ratio`` preserves exact equivalence under
    chunked LM-head projection with O(chunk_size * V) VRAM.
    """
    low, high = _validate_policy_inputs(
        current_log_probs=current_log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        clip_ratio=clip_ratio,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        clip_ratio_c=clip_ratio_c,
    )
    token_log_ratio = current_log_probs - old_log_probs
    if precomputed_seq_log_ratio is not None:
        seq_log_ratio = precomputed_seq_log_ratio.to(
            device=current_log_probs.device, dtype=current_log_probs.dtype
        )
    else:
        seq_lengths = response_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        seq_log_ratio = (token_log_ratio * response_mask).sum(dim=-1, keepdim=True) / seq_lengths
        seq_log_ratio = seq_log_ratio.expand_as(current_log_probs)
    log_seq_is = (current_log_probs - current_log_probs.detach()) + seq_log_ratio.detach()
    log_seq_is_clamped = log_seq_is.clamp(-20.0, 20.0)
    seq_ratio = torch.exp(log_seq_is_clamped)
    losses1 = -advantages * seq_ratio
    losses2 = -advantages * seq_ratio.clamp(1.0 - low, 1.0 + high)
    clipped = torch.maximum(losses1, losses2)
    dual = torch.minimum(-advantages * clip_ratio_c, clipped)
    per_token = torch.where(advantages < 0, dual, clipped)
    loss = _masked_mean(per_token, response_mask)
    metrics = {
        "pg_clipfrac": float(_masked_mean((losses2 > losses1).float(), response_mask).detach()),
        "ppo_kl": float(_masked_mean(-seq_log_ratio.clamp(-20.0, 20.0), response_mask).detach()),
        "pg_clipfrac_lower": float(
            _masked_mean(
                ((clipped > -advantages * clip_ratio_c) & (advantages < 0)).float(), response_mask
            ).detach()
        ),
        "ratio_mean": float(_masked_mean(seq_ratio, response_mask).detach()),
    }
    return PolicyLossOutput(loss=loss, per_token_loss=per_token, ratio=seq_ratio, metrics=metrics)


def cispo_policy_loss(
    *,
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    clip_ratio_low: float | None = None,
    clip_ratio_high: float | None = None,
    clip_ratio_c: float = 3.0,
) -> PolicyLossOutput:
    """Clipped Importance Sampling Policy Optimization (CISPO, MiniMax / verl).

    Detaches the clamped importance-sampling weight so gradients continue to
    flow through ``current_log_probs`` even for clipped tokens:
    ``L_t = -sg(clip(r_t, 1 - eps_low, 1 + eps_high)) * A_t * log pi_cur(y_t)``.
    """
    low, high = _validate_policy_inputs(
        current_log_probs=current_log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        clip_ratio=clip_ratio,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        clip_ratio_c=clip_ratio_c,
    )
    negative_approx_kl = (current_log_probs - old_log_probs).clamp(-20.0, 20.0)
    ratio = torch.exp(negative_approx_kl)
    lower_bound = max(0.0, 1.0 - low)
    upper_bound = 1.0 + high
    clipped_weight = ratio.clamp(lower_bound, upper_bound).detach()
    per_token = -clipped_weight * advantages * current_log_probs
    loss = _masked_mean(per_token, response_mask)
    clipped_lower = (ratio < lower_bound).float()
    clipped_any = ((ratio < lower_bound) | (ratio > upper_bound)).float()
    metrics = {
        "pg_clipfrac": float(_masked_mean(clipped_any, response_mask).detach()),
        "ppo_kl": float(_masked_mean(-negative_approx_kl, response_mask).detach()),
        "pg_clipfrac_lower": float(_masked_mean(clipped_lower, response_mask).detach()),
        "ratio_mean": float(_masked_mean(ratio, response_mask).detach()),
    }
    return PolicyLossOutput(loss=loss, per_token_loss=per_token, ratio=ratio, metrics=metrics)


def compute_policy_loss(
    *,
    mode: PolicyLossMode = "vanilla",
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    clip_ratio_low: float | None = None,
    clip_ratio_high: float | None = None,
    clip_ratio_c: float = 3.0,
    precomputed_seq_log_ratio: torch.Tensor | None = None,
) -> PolicyLossOutput:
    """Dispatch vanilla / GSPO / CISPO policy loss."""
    if mode == "vanilla":
        return clipped_policy_loss(
            current_log_probs=current_log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio=clip_ratio,
            clip_ratio_low=clip_ratio_low,
            clip_ratio_high=clip_ratio_high,
            clip_ratio_c=clip_ratio_c,
        )
    if mode == "gspo":
        return gspo_policy_loss(
            current_log_probs=current_log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio=clip_ratio,
            clip_ratio_low=clip_ratio_low,
            clip_ratio_high=clip_ratio_high,
            clip_ratio_c=clip_ratio_c,
            precomputed_seq_log_ratio=precomputed_seq_log_ratio,
        )
    if mode == "cispo":
        return cispo_policy_loss(
            current_log_probs=current_log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio=clip_ratio,
            clip_ratio_low=clip_ratio_low,
            clip_ratio_high=clip_ratio_high,
            clip_ratio_c=clip_ratio_c,
        )
    raise ValueError(f"unsupported policy_loss_mode {mode!r}")
