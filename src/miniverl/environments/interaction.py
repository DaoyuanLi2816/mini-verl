"""Minimal multi-turn agent / interaction plugin API for researchers.

Subclass :class:`SimpleInteraction` (or wrap callbacks with
:class:`InteractionEnvironment`) to build a custom multi-turn tool, sandbox,
code-interpreter, or interactive-feedback RL/OPD environment in ~20 lines of
Python while automatically inheriting miniVERL's token-level observation loss
masking (``SpanType.TOOL_RESULT`` tokens are excluded from RL/OPD gradients).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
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

__all__ = [
    "InteractionReply",
    "SimpleInteraction",
    "InteractionEnvironment",
    "register_interaction",
]


@dataclass(frozen=True)
class InteractionReply:
    """Observation returned by one custom interaction turn."""

    observation: str
    ok: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SimpleInteraction(ABC):
    """Minimal researcher-facing multi-turn interaction contract.

    Override three small methods:
    1. :meth:`generate_task` — deterministic task for ``(index, seed, difficulty, split)``.
    2. :meth:`tool_specs` — one or more tools exposed to the policy.
    3. :meth:`on_tool_call` — execute a tool call on ``state`` and return an :class:`InteractionReply`.
    4. :meth:`score_answer` — return ``(solved, reward, detail)`` for the final answer.
    """

    name: str = "custom_interaction"

    @abstractmethod
    def generate_task(self, index: int, seed: int, *, difficulty: str, split: str) -> Task: ...

    @abstractmethod
    def tool_specs(self) -> list[ToolSpec]: ...

    def initial_state(self, task: Task) -> dict[str, Any]:
        """Mutable per-episode state dict passed to :meth:`on_tool_call` and :meth:`score_answer`."""
        return {"task": task, "turns": 0}

    @abstractmethod
    def on_tool_call(self, state: dict[str, Any], call: ToolCall) -> InteractionReply: ...

    @abstractmethod
    def score_answer(
        self, state: dict[str, Any], answer: str
    ) -> tuple[bool, float, str | None]: ...

    def oracle_actions(self, task: Task) -> list[OracleAction]:
        """Optional reference trace for SFT warmup / offline KD."""
        return [OracleAction(kind=OracleActionKind.FINAL, answer=task.answer)]


class InteractionEnvironment(ToolEnvironment):
    """Adapts a :class:`SimpleInteraction` into a first-class :class:`ToolEnvironment`.

    Tool replies are emitted through miniVERL's standard ``ToolEnvironment.step``
    hook, so :class:`~miniverl.agent.loop.RolloutRunner` automatically marks
    every observation token as ``SpanType.TOOL_RESULT`` (``model_generated_mask=False``),
    guaranteeing zero policy gradient on environment observations.
    """

    interaction_cls: type[SimpleInteraction] | None = None

    def __init__(
        self,
        interaction: SimpleInteraction | None = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        if interaction is not None:
            self._interaction = interaction
        elif self.interaction_cls is not None:
            self._interaction = self.interaction_cls()
        else:
            raise ValueError("InteractionEnvironment requires an interaction instance or subclass")
        self._task: Task | None = None
        self._state: dict[str, Any] = {}
        self._turn = 0

    def generate_task(self, index: int, seed: int, *, difficulty: str, split: str) -> Task:
        return self._interaction.generate_task(index, seed, difficulty=difficulty, split=split)

    def tool_specs(self) -> list[ToolSpec]:
        return self._interaction.tool_specs()

    def reset(self, task: Task) -> Observation:
        self._task = task
        self._state = self._interaction.initial_state(task)
        self._turn = 0
        return Observation(text=task.prompt, state_id="s0")

    def step(self, call: ToolCall) -> StepResult:
        self._turn += 1
        self._state["turns"] = self._turn
        reply = self._interaction.on_tool_call(self._state, call)
        return StepResult(
            ok=reply.ok,
            result=reply.observation if reply.ok else "",
            error=reply.error if not reply.ok else None,
            state_id=f"s{self._turn}",
            failure_category=None if reply.ok else FailureCategory.TOOL_ERROR,
            tool_result_metadata=dict(reply.metadata),
        )

    def verify(self, answer: str) -> VerificationResult:
        if self._task is None:
            raise RuntimeError("verify() called before reset()")
        solved, reward, detail = self._interaction.score_answer(self._state, answer)
        return VerificationResult(
            solved=bool(solved),
            reward=float(reward),
            expected=self._task.answer,
            predicted=answer.strip(),
            failure_category=(FailureCategory.SOLVED if solved else FailureCategory.WRONG_ANSWER),
            detail=detail,
        )

    def oracle_actions(self, task: Task) -> list[OracleAction]:
        return self._interaction.oracle_actions(task)


def register_interaction(
    name: str,
) -> Callable[[type[SimpleInteraction]], type[SimpleInteraction]]:
    """Decorator registering a :class:`SimpleInteraction` as a miniVERL environment."""

    def _decorator(cls: type[SimpleInteraction]) -> type[SimpleInteraction]:
        cls.name = name
        env_cls = type(
            f"{cls.__name__}Environment",
            (InteractionEnvironment,),
            {"name": name, "interaction_cls": cls},
        )
        register(env_cls)
        return cls

    return _decorator
