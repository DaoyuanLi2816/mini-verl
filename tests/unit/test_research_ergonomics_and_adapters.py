"""Unit tests for trackers, multi-arch adapters, Interaction API, Countdown, RLVR, PairJudge."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from miniverl.agent.loop import RolloutRunner
from miniverl.config.models import RolloutConfig
from miniverl.environments.base import Task, ToolCall, ToolSpec
from miniverl.environments.countdown import CountdownEnvironment, evaluate_countdown_expression
from miniverl.environments.interaction import (
    InteractionEnvironment,
    InteractionReply,
    SimpleInteraction,
)
from miniverl.errors import MissingDependencyError
from miniverl.models.adapters import TESTED_ARCHITECTURES, ArchitectureAdapter
from miniverl.models.tokenizers import ToyTokenizer
from miniverl.reporting.trackers import (
    CompositeTracker,
    TensorBoardTracker,
    WandbTracker,
    flatten_numeric_metrics,
)
from miniverl.rewards.models import RewardRequest, RewardStatus
from miniverl.rewards.pairjudge import PairJudgeRewardProvider
from miniverl.rewards.rlvr import (
    compute_score,
    countdown_compute_score,
    extract_gsm8k_answer,
    gsm8k_compute_score,
)
from miniverl.schemas.trajectory import SpanType
from miniverl.utils.vram_advisor import estimate_single_gpu_fit
from tests.conftest import requires_torch, requires_transformers


def test_flatten_numeric_metrics_and_trackers(tmp_path: Path) -> None:
    flat = flatten_numeric_metrics(
        {
            "loss": 0.42,
            "flag": True,
            "nan_val": float("nan"),
            "label": "ignored",
            "nested": {"kl": 0.01, "step_tokens": 128},
            "ts": "2026-01-01T00:00:00Z",
        }
    )
    assert flat == {"loss": 0.42, "nested/kl": 0.01, "nested/step_tokens": 128.0}

    # Missing wandb raises MissingDependencyError cleanly
    with patch.dict(sys.modules, {"wandb": None}), pytest.raises(MissingDependencyError):
        WandbTracker(project="demo")

    # Mocked wandb logs flattened metrics
    fake_run = MagicMock()
    fake_wandb = ModuleType("wandb")
    fake_wandb.init = MagicMock(return_value=fake_run)  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"wandb": fake_wandb}):
        wb = WandbTracker(project="demo", name="run-1", mode="offline")
        wb.log({"loss": 0.5, "nested": {"acc": 0.8}}, step=3)
        wb.close()
    fake_run.log.assert_called_once_with({"loss": 0.5, "nested/acc": 0.8}, step=3)
    fake_run.finish.assert_called_once()

    # Mocked TensorBoard SummaryWriter
    fake_writer = MagicMock()
    fake_tb = ModuleType("torch.utils.tensorboard")
    fake_tb.SummaryWriter = MagicMock(return_value=fake_writer)  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"torch.utils.tensorboard": fake_tb}):
        tb = TensorBoardTracker(tmp_path / "tb")
        comp = CompositeTracker([tb])
        assert comp.enabled is True
        comp.log({"reward": 1.0}, step=5)
        comp.close()
    fake_writer.add_scalar.assert_called_once_with("reward", 1.0, global_step=5)
    fake_writer.close.assert_called_once()


@requires_transformers
def test_architecture_adapter_supports_llama_mistral_gemma_qwen_and_moe() -> None:
    import torch

    transformers = pytest.importorskip("transformers")

    # Dense architectures via tiny random configs
    specs = [
        (
            "LlamaConfig",
            "LlamaForCausalLM",
            {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            },
        ),
        (
            "MistralConfig",
            "MistralForCausalLM",
            {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            },
        ),
        (
            "Gemma2Config",
            "Gemma2ForCausalLM",
            {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
            },
        ),
    ]
    for cfg_name, cls_name, kwargs in specs:
        cfg_cls = getattr(transformers, cfg_name, None)
        model_cls = getattr(transformers, cls_name, None)
        if cfg_cls is None or model_cls is None:
            continue
        model = model_cls(cfg_cls(**kwargs))
        adapter = ArchitectureAdapter.resolve(model)
        assert adapter.architecture == cls_name
        assert adapter.is_tested_architecture is True
        assert adapter.hidden_size == 32
        assert adapter.vocab_size == 64
        assert adapter.is_moe is False
        out = adapter.backbone(input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long))
        logits = adapter.lm_head(out.last_hidden_state[:, -1, :])
        assert logits.shape == (1, 64)

    # Nested multimodal wrapper (Gemma3ForConditionalGeneration) + MoE detection
    inner_backbone = torch.nn.Linear(32, 32)
    inner_head = torch.nn.Linear(32, 96, bias=False)
    fake_lm = SimpleNamespace(
        model=inner_backbone,
        lm_head=inner_head,
        get_decoder=lambda: inner_backbone,
        get_output_embeddings=lambda: inner_head,
    )
    fake_gemma3 = SimpleNamespace(
        language_model=fake_lm,
        config=SimpleNamespace(
            architectures=["Gemma3ForConditionalGeneration"],
            text_config=SimpleNamespace(hidden_size=32, vocab_size=96, tie_word_embeddings=True),
        ),
    )
    g3_adapter = ArchitectureAdapter.resolve(fake_gemma3)
    assert g3_adapter.architecture == "Gemma3ForConditionalGeneration"
    assert g3_adapter.is_tested_architecture is True
    assert g3_adapter.hidden_size == 32
    assert g3_adapter.vocab_size == 96
    assert g3_adapter.backbone is inner_backbone
    assert g3_adapter.lm_head is inner_head

    fake_moe = SimpleNamespace(
        model=inner_backbone,
        lm_head=inner_head,
        config=SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"],
            hidden_size=32,
            vocab_size=96,
            num_experts=8,
            tie_word_embeddings=False,
        ),
    )
    moe_adapter = ArchitectureAdapter.resolve(fake_moe)
    assert moe_adapter.architecture in TESTED_ARCHITECTURES
    assert moe_adapter.is_moe is True


class _GuessNumberInteraction(SimpleInteraction):
    name = "guess_number"

    def generate_task(self, index: int, seed: int, *, difficulty: str, split: str) -> Task:
        secret = (index + seed) % 10 + 1
        return Task(
            task_id=f"guess-{split}-{index}",
            prompt="Guess the secret integer between 1 and 10 using the probe tool.",
            answer=str(secret),
            difficulty=difficulty,
            split=split,
            metadata={"secret": secret},
        )

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="probe",
                description="Check if a guess is lower, higher, or equal to the secret.",
                parameters={"value": "Integer guess"},
                required=("value",),
                example={"value": 5},
            )
        ]

    def on_tool_call(self, state: dict[str, object], call: ToolCall) -> InteractionReply:
        task = state["task"]
        assert isinstance(task, Task)
        secret = int(task.metadata["secret"])
        guess = int(call.arguments.get("value", 0))
        if guess < secret:
            return InteractionReply(observation="higher")
        if guess > secret:
            return InteractionReply(observation="lower")
        return InteractionReply(observation="exact")

    def score_answer(self, state: dict[str, object], answer: str) -> tuple[bool, float, str | None]:
        task = state["task"]
        assert isinstance(task, Task)
        ok = answer.strip() == task.answer
        return ok, 1.0 if ok else 0.0, None


@requires_torch
def test_interaction_environment_masks_tool_observations_and_verifies() -> None:
    from miniverl.models.toy import ToyBackend

    env = InteractionEnvironment(_GuessNumberInteraction(), prompt_style="compact")
    task = env.generate_task(0, seed=4, difficulty="easy", split="train")
    obs = env.reset(task)
    assert obs.state_id == "s0"
    res = env.step(ToolCall(name="probe", arguments={"value": int(task.answer)}))
    assert res.ok and res.result == "exact"
    assert env.verify(task.answer).solved is True
    assert env.verify("999").solved is False

    # Oracle rollout through RolloutRunner confirms observation tokens stay masked
    tok = ToyTokenizer()
    backend = ToyBackend(tokenizer=tok, model_id="toy-test", seed=1, device="cpu")
    runner = RolloutRunner(
        environment=env,
        backend=backend,
        config=RolloutConfig(max_turns=2, max_new_tokens_per_turn=16, max_total_tokens=768),
    )
    traj = runner.rollout(task, policy_version=0, seed=0)
    for span in traj.spans:
        if span.span_type is SpanType.TOOL_RESULT:
            assert not any(traj.model_generated_mask[span.start : span.end])


def test_countdown_environment_and_rlvr_verifiers() -> None:
    env = CountdownEnvironment(prompt_style="compact")
    task = env.generate_task(3, seed=42, difficulty="easy", split="train")
    env.reset(task)
    solution = str(task.metadata["solution"])
    step_res = env.step(ToolCall(name="check_expr", arguments={"expression": solution}))
    assert step_res.ok and "diff=0" in step_res.result
    assert env.verify(solution).solved is True

    # AST safety: refuses arbitrary Python / unused numbers / division by zero
    ok, _, _ = evaluate_countdown_expression("__import__('os').system('echo hi')", [2, 3, 4])
    assert ok is False
    ok, _, _ = evaluate_countdown_expression("2 + 3", [2, 3, 4], require_all_numbers=True)
    assert ok is False
    ok, _, _ = evaluate_countdown_expression("4 / (2 - 2)", [4, 2, 2])
    assert ok is False

    # GSM8K & Countdown verl-compatible compute_score
    assert extract_gsm8k_answer("Step 1... #### 1,234") == "1234"
    assert extract_gsm8k_answer(r"Therefore \boxed{-42.5}") == "-42.5"
    assert gsm8k_compute_score("openai/gsm8k", "Reasoning\n#### 42", "42") == 1.0
    assert gsm8k_compute_score("openai/gsm8k", "Reasoning\n#### 41", "42") == 0.1
    assert gsm8k_compute_score("openai/gsm8k", "no answer", "42") == 0.0
    assert (
        countdown_compute_score(
            "countdown",
            f"<think>try</think><answer>{solution}</answer>",
            {"numbers": task.metadata["numbers"], "target": task.metadata["target"]},
        )
        == 1.0
    )
    assert (
        countdown_compute_score(
            "countdown",
            f"<think>try</think><answer>{solution}</answer>",
            json.dumps({"numbers": task.metadata["numbers"], "target": task.metadata["target"]}),
        )
        == 1.0
    )
    assert compute_score("openai/gsm8k", r"\boxed{7}", "7") == 1.0


def test_pairjudge_reward_provider_and_vram_advisor() -> None:
    # Deterministic pairwise preference: longer response wins, with intentional position bias
    def biased_scorer(_prompt: str, a: str, b: str) -> float:
        base = 0.9 if len(a) > len(b) else (0.1 if len(a) < len(b) else 0.5)
        return min(1.0, base + 0.08)  # slight A-position bias

    provider = PairJudgeRewardProvider(scorer=biased_scorer, swap_average=True)
    reqs = [
        RewardRequest.create(
            trajectory_id=f"traj-{i}",
            prompt_group_id="grp-1",
            sample_index=i,
            samples_per_prompt=3,
            row_digest="a" * 64,
            response_text=text,
            prompt_text="Explain GRPO.",
            reward_model=None,
            ground_truth=None,
            data_source="custom",
        )
        for i, text in enumerate(["short", "medium reply", "a much more thorough explanation"])
    ]
    results = provider.score_batch(reqs)
    assert all(r.status is RewardStatus.OK for r in results)
    rewards = [float(r.raw_reward or 0.0) for r in results]
    # Strict monotonic ordering and swap-debiased exact values: [0.1, 0.5, 0.9]
    assert rewards[0] == pytest.approx(0.1, abs=1e-6)
    assert rewards[1] == pytest.approx(0.5, abs=1e-6)
    assert rewards[2] == pytest.approx(0.9, abs=1e-6)

    fit = estimate_single_gpu_fit(
        "Qwen/Qwen2.5-3B-Instruct",
        gpu_vram_gib=15.0,
        parameter_count=3_000_000_000,
        quantization="nf4",
        lora_enabled=True,
        seq_len=1024,
    )
    assert fit["fits"] is True
    assert fit["estimated_peak_gib"] < 15.0
