"""Deterministic sampling and the shared generation loop.

Both backends share this loop so stop-string handling, seeding and token
accounting are implemented -- and tested -- exactly once.  A backend only has
to supply a ``step`` callable that advances its own KV cache.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from miniverl.models.base import GenerationOutput

__all__ = [
    "sample_from_logits",
    "run_generation",
    "run_greedy_padded_generation",
    "run_cached_padded_generation",
    "StepFn",
]

#: ``step(new_token_ids, state) -> (next_token_logits [V], new_state)``
StepFn = Callable[[list[int], Any], "tuple[torch.Tensor, Any]"]


def _sample_batch_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generators: Sequence[torch.Generator | None],
    active: Sequence[bool] | None = None,
    record_logprobs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Batched deterministic sampling over ``[B, V]`` logits on the logits device.

    Uses one uniform scalar draw per active row from that row's CPU generator
    and performs filtering, CDF construction, and inverse-CDF selection in
    vectorized tensor ops on the logits device.  This avoids per-row GPU->CPU
    vocab copies and keeps sampling identical between batch=1 and batch=B as
    well as across CPU and GPU devices.
    """
    logits_f32 = logits.detach().to(torch.float32)
    batch_size, vocab_size = logits_f32.shape
    if temperature <= 0.0:
        tokens = torch.argmax(logits_f32, dim=-1)
        selected_lp: torch.Tensor | None = None
        if record_logprobs:
            log_probs = torch.log_softmax(logits_f32, dim=-1)
            selected_lp = log_probs.gather(1, tokens.unsqueeze(1)).squeeze(1)
        return tokens, selected_lp

    scaled = logits_f32 / temperature
    behavior_log_probs = torch.log_softmax(scaled, dim=-1) if record_logprobs else None

    work = scaled
    idx_map: torch.Tensor | None = None
    if top_k and 0 < top_k < vocab_size:
        work, idx_map = torch.topk(work, top_k, dim=-1, sorted=True)
    if 0.0 < top_p < 1.0:
        if idx_map is None:
            sorted_logits, idx_map = torch.sort(work, dim=-1, descending=True, stable=True)
        else:
            sorted_logits = work
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        keep = (cumulative - probs) < top_p
        keep[:, 0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
    else:
        probs = torch.softmax(work, dim=-1)

    cdf = torch.cumsum(probs, dim=-1)
    total = cdf[:, -1:]
    active_mask = active if active is not None else (True,) * batch_size
    u_vals = [
        float(torch.rand((), dtype=torch.float32, generator=gen).item()) if is_act else 0.0
        for gen, is_act in zip(generators, active_mask, strict=True)
    ]
    u_raw = torch.tensor(u_vals, dtype=torch.float32, device=logits_f32.device).unsqueeze(1)
    upper = torch.nextafter(total, torch.zeros_like(total))
    u = torch.minimum(u_raw * total, upper)
    picked = torch.searchsorted(cdf, u, right=True).clamp(max=cdf.shape[-1] - 1)
    tokens = idx_map.gather(1, picked).squeeze(1) if idx_map is not None else picked.squeeze(1)
    selected_lp = (
        behavior_log_probs.gather(1, tokens.unsqueeze(1)).squeeze(1)
        if behavior_log_probs is not None
        else None
    )
    return tokens, selected_lp


def sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token id from ``[V]`` logits.

    ``temperature == 0`` is exact greedy decoding (argmax), which is what the
    evaluator uses so that a run is reproducible token for token.
    """
    flat = logits.detach().to(torch.float32).flatten().unsqueeze(0)
    tokens, _ = _sample_batch_from_logits(
        flat,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        generators=(generator,),
        record_logprobs=False,
    )
    return int(tokens[0].item())


def run_generation(
    *,
    step: StepFn,
    prefix_token_ids: Sequence[int],
    decode: Callable[[Sequence[int]], str],
    eos_token_id: int,
    max_new_tokens: int,
    stop_sequences: Sequence[str] = (),
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
    record_logprobs: bool = False,
) -> GenerationOutput:
    """Autoregressive loop with stop strings and a hard token budget.

    Every generated token is kept, including one that overshoots a stop string
    (a single token may decode to ``"</tool_call>\\n"``).  Nothing is silently
    dropped; the parser works on characters and the extra characters simply
    belong to the same model span.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    state: Any = None
    pending: list[int] = list(prefix_token_ids)
    generated: list[int] = []
    logprobs: list[float] = []
    stop_reason = "max_new_tokens"
    matched_stop: str | None = None

    for _ in range(max_new_tokens):
        logits, state = step(pending, state)
        token = sample_from_logits(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            generator=generator,
        )
        if record_logprobs:
            behavior_logits = logits.detach().to(torch.float32).flatten()
            if temperature > 0.0:
                behavior_logits = behavior_logits / temperature
            log_probs = torch.log_softmax(behavior_logits, dim=-1)
            logprobs.append(float(log_probs[token].item()))
        generated.append(token)
        pending = [token]

        if token == eos_token_id:
            stop_reason = "eos"
            break

        text_so_far = decode(generated)
        hit = next((s for s in stop_sequences if s and s in text_so_far), None)
        if hit is not None:
            stop_reason = "stop_sequence"
            matched_stop = hit
            break

    text = decode(generated) if generated else ""
    return GenerationOutput(
        token_ids=generated,
        text=text,
        stop_reason=stop_reason,
        matched_stop=matched_stop,
        logprobs=logprobs,
    )


def run_greedy_padded_generation(
    *,
    step: Callable[[list[list[int]]], torch.Tensor],
    prefix_token_ids: Sequence[Sequence[int]],
    decode: Callable[[Sequence[int]], str],
    eos_token_id: int,
    max_new_tokens: int,
    stop_sequences: Sequence[str] = (),
    record_logprobs: bool = False,
) -> list[GenerationOutput]:
    """Greedy decode a real padded batch while retaining per-row stop state.

    ``step`` receives compact unpadded rows and performs the one padded model
    forward.  Re-padding on every step keeps each row's next-token state at its
    true sequence end; padding can never become context or a selected token.
    """
    if not prefix_token_ids:
        return []
    if any(not row for row in prefix_token_ids):
        raise ValueError("padded generation cannot contain an empty prompt")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    sequences = [list(row) for row in prefix_token_ids]
    generated: list[list[int]] = [[] for _ in sequences]
    reasons = ["max_new_tokens"] * len(sequences)
    matched: list[str | None] = [None] * len(sequences)
    logprobs: list[list[float]] = [[] for _ in sequences]
    active = [True] * len(sequences)
    for _ in range(max_new_tokens):
        logits = step(sequences)
        if tuple(logits.shape[:1]) != (len(sequences),):
            raise ValueError(
                f"padded generation step returned {tuple(logits.shape)}, expected [batch, vocab]"
            )
        for index in range(len(sequences)):
            if not active[index]:
                continue
            token = int(torch.argmax(logits[index].detach().to(torch.float32)).item())
            if record_logprobs:
                row_log_probs = torch.log_softmax(logits[index].detach().to(torch.float32), dim=-1)
                logprobs[index].append(float(row_log_probs[token].item()))
            generated[index].append(token)
            sequences[index].append(token)
            if token == eos_token_id:
                reasons[index] = "eos"
                active[index] = False
                continue
            text = decode(generated[index])
            hit = next((value for value in stop_sequences if value and value in text), None)
            if hit is not None:
                reasons[index] = "stop_sequence"
                matched[index] = hit
                active[index] = False
        if not any(active):
            break
    return [
        GenerationOutput(
            token_ids=row,
            text=decode(row),
            stop_reason=reasons[index],
            matched_stop=matched[index],
            logprobs=logprobs[index],
        )
        for index, row in enumerate(generated)
    ]


def run_cached_padded_generation(
    *,
    prefill: Callable[[list[list[int]]], tuple[torch.Tensor, Any]],
    decode_step: Callable[
        [Sequence[int] | torch.Tensor, list[bool], Any], tuple[torch.Tensor, Any]
    ],
    prefix_token_ids: Sequence[Sequence[int]],
    decode: Callable[[Sequence[int]], str],
    eos_token_id: int,
    max_new_tokens: int,
    stop_sequences: Sequence[str] = (),
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generators: Sequence[torch.Generator] | None = None,
    record_logprobs: bool = False,
) -> list[GenerationOutput]:
    """Run one prefill and cache-aware incremental decode for a padded batch.

    Randomness belongs to logical rows, not the physical batch. A caller can
    therefore bisect or repartition a batch without changing sampled tokens.
    ``decode_step`` advances only rows marked active; inactive rows remain as
    masked placeholders so a standard batched KV cache can retain its shape.
    """

    if not prefix_token_ids:
        return []
    if any(not row for row in prefix_token_ids):
        raise ValueError("cached generation cannot contain an empty prompt")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    row_generators = list(generators or [torch.Generator(device="cpu") for _ in prefix_token_ids])
    if len(row_generators) != len(prefix_token_ids):
        raise ValueError("cached generation needs exactly one generator per prompt")

    rows = [list(row) for row in prefix_token_ids]
    logits, state = prefill(rows)
    if tuple(logits.shape[:1]) != (len(rows),):
        raise ValueError(f"cached prefill returned {tuple(logits.shape)}, expected [batch, vocab]")
    generated: list[list[int]] = [[] for _ in rows]
    logprobs: list[list[float]] = [[] for _ in rows]
    reasons = ["max_new_tokens"] * len(rows)
    matched: list[str | None] = [None] * len(rows)
    active = [True] * len(rows)

    has_stop_sequences = any(bool(s) for s in stop_sequences)
    for step_index in range(max_new_tokens):
        device_tokens, device_logprobs = _sample_batch_from_logits(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            generators=row_generators,
            active=active,
            record_logprobs=record_logprobs,
        )
        step_tokens = [int(value) for value in device_tokens.cpu().tolist()]
        step_logprobs = (
            [float(value) for value in device_logprobs.cpu().tolist()]
            if device_logprobs is not None
            else None
        )
        for index, is_active in enumerate(active):
            if not is_active:
                continue
            token = step_tokens[index]
            if step_logprobs is not None:
                logprobs[index].append(step_logprobs[index])
            generated[index].append(token)
            if token == eos_token_id:
                reasons[index] = "eos"
                active[index] = False
                continue
            if has_stop_sequences:
                text = decode(generated[index])
                hit = next((value for value in stop_sequences if value and value in text), None)
                if hit is not None:
                    reasons[index] = "stop_sequence"
                    matched[index] = hit
                    active[index] = False

        if not any(active) or step_index + 1 == max_new_tokens:
            break
        logits, state = decode_step(
            device_tokens,
            active,
            state,
        )
        if tuple(logits.shape[:1]) != (len(rows),):
            raise ValueError(
                f"cached decode returned {tuple(logits.shape)}, expected [batch, vocab]"
            )

    return [
        GenerationOutput(
            token_ids=row,
            text=decode(row),
            stop_reason=reasons[index],
            matched_stop=matched[index],
            logprobs=logprobs[index],
        )
        for index, row in enumerate(generated)
    ]
