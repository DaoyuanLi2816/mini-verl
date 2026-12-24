"""Unit tests for chunked RL selected-token log-probs and vLLM RL rollout support."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from miniverl.config.models import RolloutConfig, RolloutEngineConfig, RunConfig
from miniverl.models.tokenizers import ToyTokenizer
from miniverl.runtime.backends.vllm import (
    VLLMGenerationBackend,
    _supports_logprobs_mode_flag,
    build_vllm_server_command,
)
from miniverl.runtime.generation import (
    BackendLifecycleState,
    GenerationRequest,
    PolicySnapshot,
    RolloutBackendKind,
    RolloutGroupIdentity,
    RolloutPolicyIdentity,
    SamplingParameters,
)
from tests.conftest import requires_torch


def _identity(version: int = 1) -> RolloutPolicyIdentity:
    return RolloutPolicyIdentity(
        parameter_version=version,
        base_model_id="org/model",
        base_model_revision="revision",
        tokenizer_structural_identity="1" * 64,
        student_adapter_manifest_digest="2" * 64,
        adapter_tensor_digest=f"{version:x}" * 64,
        quantization="none",
        dtype="bfloat16",
        generation_backend=RolloutBackendKind.VLLM,
        backend_version=VLLMGenerationBackend.backend_version,
        profile_identity="4" * 64,
        execution_plan_digest="5" * 64,
    )


class _SleepyFakeManager:
    def __init__(self) -> None:
        self.started = 0
        self.closed = 0
        self.slept: list[int] = []
        self.loaded: list[tuple[str, Path]] = []
        self.unloaded: list[str] = []
        self.requests: list[dict[str, object]] = []

    def start(self) -> None:
        self.started += 1

    def sleep(self, level: int = 1) -> None:
        self.slept.append(level)

    def load_adapter(self, name: str, path: Path) -> None:
        self.loaded.append((name, path))

    def unload_adapter(self, name: str) -> None:
        self.unloaded.append(name)

    def complete(self, payload: dict[str, object]) -> dict[str, object]:
        self.requests.append(payload)
        return {
            "id": f"cmpl-{len(self.requests)}",
            "choices": [
                {
                    "finish_reason": "stop",
                    "stop_reason": None,
                    "text": "42",
                    "logprobs": {
                        "tokens": ["token_id:11", "token_id:13", "token_id:15"],
                        "token_logprobs": [-0.15, -0.35, -0.85],
                    },
                }
            ],
        }

    def close(self) -> None:
        self.closed += 1


class _FakeModelBackend:
    model_id = "org/model"
    model_revision = "revision"
    capabilities = SimpleNamespace(device="cuda", name="org/model")

    def export_rollout_adapter(self, target: Path) -> None:
        target.mkdir(parents=True)
        (target / "adapter_config.json").write_text("{}", encoding="utf-8")
        (target / "adapter_model.safetensors").write_bytes(b"weights")


@requires_torch
@pytest.mark.parametrize("chunk_size", [1, 2, 5, 32])
@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.4])
def test_selected_token_log_probs_matches_unchunked_logits(
    chunk_size: int, temperature: float
) -> None:
    import torch

    from miniverl.models.toy import ToyBackend

    tok = ToyTokenizer()
    backend = ToyBackend(tokenizer=tok, model_id="toy-test", seed=17, device="cpu")
    token_ids = [1, 5, 9, 12, 18, 22, 30, 35, 40, 44, 50]
    target_positions = list(range(3, len(token_ids)))
    prediction_positions = [p - 1 for p in target_positions]
    target_ids = [token_ids[p] for p in target_positions]

    # Reference unchunked computation
    full_logits = backend.logits_at(token_ids, prediction_positions, chunk_size=256)
    expected_scaled = (
        torch.log_softmax(full_logits / temperature, dim=-1)
        .gather(-1, torch.tensor(target_ids, dtype=torch.long).unsqueeze(-1))
        .squeeze(-1)
    )
    expected_raw = (
        torch.log_softmax(full_logits, dim=-1)
        .gather(-1, torch.tensor(target_ids, dtype=torch.long).unsqueeze(-1))
        .squeeze(-1)
    )

    observed_chunks: list[int] = []
    original_project = backend.project

    def _spy_project(hidden: torch.Tensor) -> torch.Tensor:
        observed_chunks.append(int(hidden.shape[0]))
        return original_project(hidden)

    with patch.object(backend, "project", side_effect=_spy_project):
        scaled, raw = backend.selected_token_log_probs_with_raw(
            token_ids,
            prediction_positions,
            target_ids,
            temperature=temperature,
            chunk_size=chunk_size,
        )

    assert all(c <= chunk_size for c in observed_chunks)
    assert sum(observed_chunks) == len(prediction_positions)
    assert torch.allclose(scaled, expected_scaled, atol=1e-5, rtol=1e-5)
    assert torch.allclose(raw, expected_raw, atol=1e-5, rtol=1e-5)
    direct = backend.selected_token_log_probs(
        token_ids,
        prediction_positions,
        target_ids,
        temperature=temperature,
        chunk_size=chunk_size,
    )
    assert torch.allclose(direct, expected_scaled, atol=1e-5, rtol=1e-5)


@requires_torch
def test_selected_token_log_probs_empty_and_validation() -> None:
    from miniverl.models.toy import ToyBackend

    tok = ToyTokenizer()
    backend = ToyBackend(tokenizer=tok, model_id="toy-test", seed=3, device="cpu")
    scaled, raw = backend.selected_token_log_probs_with_raw([1, 2], [], [])
    assert scaled.shape == (0,)
    assert raw.shape == (0,)

    with pytest.raises(ValueError, match="equal length"):
        backend.selected_token_log_probs([1, 2, 3], [0, 1], [2])
    with pytest.raises(ValueError, match="temperature"):
        backend.selected_token_log_probs([1, 2], [0], [2], temperature=0.0)


def test_vllm_rl_rollout_config_validation() -> None:
    rollout = RolloutConfig.model_validate(
        {
            "backend": "vllm",
            "record_logprobs": True,
            "temperature": 0.8,
            "samples_per_prompt": 4,
            "engine": {
                "managed": True,
                "host": "127.0.0.1",
                "logprob_source": "hf_recompute",
                "dtype": "auto",
                "sleep_mode": True,
                "allow_unpinned_version": True,
            },
        }
    )
    assert rollout.engine.logprob_source == "hf_recompute"
    assert rollout.engine.sleep_mode is True

    # logprob_source='hf_recompute' rejected for non-vllm backends
    with pytest.raises(ValidationError, match=r"rollout\.backend=vllm"):
        RolloutConfig.model_validate(
            {
                "backend": "hf_cached",
                "record_logprobs": True,
                "engine": {"logprob_source": "hf_recompute"},
            }
        )

    # Rejected outside run.mode=rl (e.g. PG-k1 OPD stays fail-closed)
    with pytest.raises(ValidationError, match=r"run\.mode=rl"):
        RunConfig.model_validate(
            {
                "run": {"mode": "opd"},
                "models": {
                    "student": {"model_id": "toy-student"},
                    "teacher": {"model_id": "toy-teacher"},
                },
                "source": {"kind": "verl_parquet", "train_files": ["train.parquet"]},
                "rollout": {
                    "backend": "vllm",
                    "record_logprobs": True,
                    "engine": {"logprob_source": "hf_recompute"},
                },
            }
        )


def test_vllm_command_options_and_auto_dtype() -> None:
    with patch("miniverl.utils.gpu.native_bf16_supported", return_value=False):
        cmd, env = build_vllm_server_command(
            python_executable="/usr/bin/python",
            model_path="/models/qwen",
            host="127.0.0.1",
            port=8123,
            memory_fraction=0.6,
            max_model_len=4096,
            wsl_compatibility=False,
            dtype="auto",
            max_lora_rank=32,
            enable_sleep_mode=True,
            enforce_eager=True,
            offline=False,
            include_logprobs_mode=False,
        )
    assert cmd[cmd.index("--model") + 1] == "/models/qwen"
    assert cmd[cmd.index("--dtype") + 1] == "float16"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "32"
    assert "--enable-sleep-mode" in cmd
    assert "--enforce-eager" in cmd
    assert "--logprobs-mode" not in cmd
    assert env["VLLM_SERVER_DEV_MODE"] == "1"
    assert "TRANSFORMERS_OFFLINE" not in env
    assert _supports_logprobs_mode_flag("0.10.2") is True
    assert _supports_logprobs_mode_flag("0.8.5") is False


def test_vllm_rl_hf_recompute_returns_sampler_logprobs_and_sleep_mode(tmp_path: Path) -> None:
    manager = _SleepyFakeManager()
    engine = RolloutEngineConfig(logprob_source="hf_recompute", sleep_mode=True)
    backend = VLLMGenerationBackend(
        _FakeModelBackend(),
        engine_config=engine,
        max_model_len=2048,
        workspace=tmp_path,
        manager=manager,
    )
    assert backend.inspect().supports_sampled_token_logprobs is True
    ident = _identity(1)
    req = GenerationRequest(
        request_id="rl-req-0",
        group=RolloutGroupIdentity(
            prompt_group_id="g0",
            prompt_digest="a" * 64,
            sample_index=0,
            samples_per_prompt=2,
        ),
        deterministic_sample_seed=42,
        prompt_token_ids=(1, 2, 3),
        max_new_tokens=3,
        sampling=SamplingParameters(temperature=0.8, top_p=0.95, top_k=0),
        need_sampled_token_logprobs=True,
        expected_policy_identity=ident,
    )
    backend.synchronize(PolicySnapshot(ident))
    batch = backend.generate([req])
    assert batch.results[0].output_token_ids == (11, 13, 15)
    assert batch.results[0].sampled_token_logprobs == (-0.15, -0.35, -0.85)

    backend.quiesce()
    backend.release_generation_memory()
    assert manager.slept == [1]
    assert manager.closed == 0
    assert backend.state is BackendLifecycleState.QUIESCED
    assert backend.lifecycle_metrics()["sleep_mode_active"] is True

    backend.close()
    assert manager.closed == 1
    assert backend.state is BackendLifecycleState.CLOSED
