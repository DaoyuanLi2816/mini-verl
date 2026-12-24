"""Unit and CLI tests for cluster scale-out generation and safe merged HF export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from miniverl.algorithms.contract import ADVANTAGE_IMPLEMENTATION_VERSION
from miniverl.bridge.scaleout import generate_scaleout_bundle
from miniverl.cli import app
from miniverl.config.models import RunConfig
from miniverl.errors import BackendError, ConfigError
from miniverl.models.adapter_io import merge_peft_model_safe
from tests.conftest import requires_peft

runner = CliRunner()


def _rl_config(
    tmp_path: Path, *, algorithm: str = "dapo", policy_loss_mode: str = "gspo"
) -> RunConfig:
    return RunConfig.model_validate(
        {
            "run": {
                "name": "single-gpu-rehearsal",
                "mode": "rl",
                "seed": 7,
                "output_dir": str(tmp_path),
            },
            "models": {
                "backend": "hf",
                "student": {
                    "model_id": "Qwen/Qwen2.5-3B-Instruct",
                    "lora": {"enabled": True, "r": 16, "alpha": 32},
                },
            },
            "source": {
                "kind": "verl_parquet",
                "train_files": ["/data/gsm8k_train.parquet"],
                "val_files": ["/data/gsm8k_test.parquet"],
                "use_task_rewards": True,
                "max_prompt_length": 512,
                "max_response_length": 1024,
            },
            "rollout": {
                "backend": "vllm",
                "max_turns": 1,
                "max_new_tokens_per_turn": 1024,
                "max_total_tokens": 2048,
                "temperature": 0.9,
                "top_p": 0.95,
                "record_logprobs": True,
                "samples_per_prompt": 8,
                "engine": {"logprob_source": "hf_recompute"},
            },
            "selection": {"selector": "all_model_tokens"},
            "loss": {
                "mode": "verl_rl_policy",
                "aggregation": "token-mean",
                "policy_loss_mode": policy_loss_mode,
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.28,
            },
            "reward": {"enabled": True, "provider": "exact_answer"},
            "algorithm": {
                "name": algorithm,
                "implementation_version": ADVANTAGE_IMPLEMENTATION_VERSION,
                "overlong_buffer_len": 128,
                "overlong_penalty_factor": 1.0,
            },
            "train": {
                "cycles": 100,
                "rollouts_per_cycle": 16,
                "gradient_accumulation_steps": 128,
                "learning_rate": 1e-6,
            },
        }
    )


def test_scaleout_generates_cluster_script_and_preserves_semantics(tmp_path: Path) -> None:
    cfg = _rl_config(tmp_path)
    cfg_file = tmp_path / "recipe.yaml"
    cfg.write_yaml(cfg_file)
    out_dir = tmp_path / "cluster_bundle"

    report = generate_scaleout_bundle(
        out=out_dir,
        config_path=cfg_file,
        gpus_per_node=8,
        nodes=2,
        tensor_parallel=2,
        strategy="fsdp2",
        rollout_engine="vllm",
        target_verl="v0.10.0",
        custom_reward_path="/shared/rewards/gsm8k.py",
        custom_reward_name="compute_score",
        scale_batch_with_gpus=True,
    )

    assert report["distributed_execution_verified"] is False
    assert report["cluster_target"]["total_gpus"] == 16
    assert report["cluster_target"]["logical_prompt_batch"] == 16 * 16
    assert report["preserved_semantics"]["actor_rollout_ref.actor.policy_loss.loss_mode"] == "gspo"
    assert report["preserved_semantics"]["actor_rollout_ref.actor.clip_ratio_high"] == 0.28
    assert report["preserved_semantics"]["+reward_model.overlong_buffer.len"] == 128
    assert report["cluster_controls"]["custom_reward_function.path"] == "/shared/rewards/gsm8k.py"

    script = (out_dir / "run_verl_cluster.sh").read_text(encoding="utf-8")
    assert "python3 -m verl.trainer.main_ppo" in script
    assert "trainer.n_gpus_per_node=8" in script
    assert "trainer.nnodes=2" in script
    assert "actor_rollout_ref.actor.policy_loss.loss_mode=gspo" in script
    assert "custom_reward_function.path=/shared/rewards/gsm8k.py" in script
    assert (out_dir / "cluster_overrides.yaml").is_file()
    assert (out_dir / "single_gpu_vs_cluster.json").is_file()
    assert (out_dir / "README.md").is_file()


def test_scaleout_cli_and_invalid_tp_rejection(tmp_path: Path) -> None:
    cfg = _rl_config(tmp_path, algorithm="dr_grpo", policy_loss_mode="cispo")
    run_dir = tmp_path / "fake_run"
    run_dir.mkdir()
    cfg.write_yaml(run_dir / "config.resolved.yaml")
    out_dir = tmp_path / "cli_bundle"

    result = runner.invoke(
        app,
        [
            "scale-out",
            "--run",
            str(run_dir),
            "--out",
            str(out_dir),
            "--gpus",
            "4",
            "--nodes",
            "1",
            "--tp",
            "2",
            "--strategy",
            "fsdp2",
            "--model-path",
            "/checkpoints/merged-hf",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["preserved_semantics"]["algorithm.norm_adv_by_std_in_grpo"] is False
    assert (
        payload["preserved_semantics"]["actor_rollout_ref.actor.policy_loss.loss_mode"] == "cispo"
    )
    assert payload["cluster_target"]["model_path"] == "/checkpoints/merged-hf"

    with pytest.raises(ConfigError, match="divide"):
        generate_scaleout_bundle(
            out=tmp_path / "bad_tp",
            run=run_dir,
            gpus_per_node=4,
            tensor_parallel=3,
        )


@requires_peft
def test_merge_peft_model_safe_verifies_logits_and_refuses_quantized(tmp_path: Path) -> None:
    import torch

    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")

    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(config)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = peft.get_peft_model(base, lora_cfg)
    # Put non-zero weights in lora_B so merge actually changes weights
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)

    probe = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    peft_model.eval()
    with torch.no_grad():
        pre_logits = peft_model(input_ids=probe).logits.clone()

    merged, info = merge_peft_model_safe(
        peft_model,
        output_dtype="float32",
        verify_input_ids=probe,
    )
    assert info["verification_passed"] is True
    assert info["fp32_max_abs_logit_diff"] < 1e-5
    assert info["output_max_abs_logit_diff"] < 1e-5

    # Save and reload without PEFT
    save_dir = tmp_path / "merged_llama"
    merged.save_pretrained(save_dir, safe_serialization=True)
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(save_dir)
    reloaded.eval()
    with torch.no_grad():
        reloaded_logits = reloaded(input_ids=probe).logits
    assert torch.allclose(reloaded_logits, pre_logits, atol=1e-5)

    # Quantized model must fail closed
    class _FakeQuantized:
        is_loaded_in_4bit = True

        def merge_and_unload(self, **_kwargs: object) -> object:
            return self

    with pytest.raises(BackendError, match="quantized"):
        merge_peft_model_safe(_FakeQuantized())
