"""Single-GPU miniVERL -> multi-GPU / multi-node verl cluster scale-out generator.

This module is strictly torch-free. It translates a validated single-GPU
miniVERL run (or YAML recipe) into a ready-to-adapt upstream ``verl`` cluster
launch bundle:

- ``run_verl_cluster.sh``: executable ``python3 -m verl.trainer.main_ppo`` command
- ``cluster_overrides.yaml``: structured mirror of all translated Hydra overrides
- ``single_gpu_vs_cluster.json``: explicit diff separating preserved experiment
  semantics from scaled physical cluster controls
- ``README.md``: concise scale-out and checkpoint-continuation instructions
"""

from __future__ import annotations

import hashlib
import os
import shlex
import stat
from pathlib import Path
from typing import Any, Literal

import yaml

from miniverl import __version__
from miniverl.config.models import (
    RLAlgorithm,
    RunConfig,
    TrainingMode,
    VerlParquetSourceConfig,
)
from miniverl.errors import ConfigError
from miniverl.utils.runs import canonical_json, read_json, write_json, write_text

__all__ = ["generate_scaleout_bundle"]


def _adv_estimator_for_verl(algorithm: RLAlgorithm) -> str:
    mapping = {
        RLAlgorithm.GRPO: "grpo",
        RLAlgorithm.DR_GRPO: "grpo",
        RLAlgorithm.DAPO: "grpo",
        RLAlgorithm.RLOO: "rloo",
        RLAlgorithm.REINFORCE_PLUS_PLUS: "reinforce_plus_plus",
        RLAlgorithm.PPO: "gae",
    }
    if algorithm not in mapping:
        raise ConfigError(f"cannot scale out unsupported RL algorithm {algorithm.value!r}")
    return mapping[algorithm]


def _format_hydra_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        inner = ",".join(_format_hydra_value(item) for item in value)
        return f"[{inner}]"
    text = str(value)
    if any(ch in text for ch in (" ", "\t", ",", "[", "]", "{", "}", "=", "'", '"', "$")):
        return f"'{text.replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
    return text


def _discover_custom_reward(run_dir: Path | None) -> tuple[str | None, str | None]:
    if run_dir is None:
        return None, None
    report_path = run_dir / "verl-direct-report.json"
    if not report_path.is_file():
        return None, None
    report = read_json(report_path)
    if not isinstance(report, dict):
        return None, None
    for row in report.get("runtime_bindings", []):
        if isinstance(row, dict) and row.get("binding") == "reward.function":
            bound = str(row.get("bound") or "")
            if ":" in bound:
                file_path, fn_name = bound.rsplit(":", 1)
                return file_path, fn_name
            if bound:
                return bound, "compute_score"
    return None, None


def generate_scaleout_bundle(
    *,
    out: str | Path,
    run: str | Path | None = None,
    config_path: str | Path | None = None,
    gpus_per_node: int = 8,
    nodes: int = 1,
    tensor_parallel: int | None = None,
    strategy: Literal["fsdp2", "fsdp", "megatron"] = "fsdp2",
    rollout_engine: Literal["vllm", "sglang"] = "vllm",
    target_verl: str = "v0.10.0",
    model_path: str | None = None,
    custom_reward_path: str | None = None,
    custom_reward_name: str = "compute_score",
    scale_batch_with_gpus: bool = False,
) -> dict[str, Any]:
    """Generate a cluster scale-out handoff bundle from a single-GPU run or recipe."""
    if (run is None) == (config_path is None):
        raise ConfigError("pass exactly one of --run or --config to `miniverl scale-out`")
    if gpus_per_node < 1 or nodes < 1:
        raise ConfigError("--gpus and --nodes must both be >= 1")
    total_gpus = gpus_per_node * nodes
    tp = (
        tensor_parallel
        if tensor_parallel is not None
        else min(gpus_per_node, 2 if gpus_per_node >= 2 else 1)
    )
    if tp < 1 or tp > gpus_per_node or gpus_per_node % tp != 0:
        raise ConfigError(f"--tp ({tp}) must divide --gpus ({gpus_per_node}) evenly")

    run_dir: Path | None = None
    if run is not None:
        run_dir = Path(run).resolve()
        resolved_cfg_path = run_dir / "config.resolved.yaml"
        if not resolved_cfg_path.is_file():
            raise ConfigError(
                f"run directory {run_dir} has no config.resolved.yaml",
                hint="pass a completed miniVERL run directory or use --config <recipe.yaml>",
            )
        config = RunConfig.from_yaml(resolved_cfg_path)
    else:
        assert config_path is not None
        config = RunConfig.from_yaml(config_path)

    if config.run.mode is not TrainingMode.RL:
        raise ConfigError(
            f"`miniverl scale-out` currently targets RL runs (run.mode=rl), got {config.run.mode.value!r}",
            hint="for OPD runs, use `miniverl export-verl` and `miniverl bridge materialize`",
        )

    out_dir = Path(out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ConfigError(
            f"output directory {out_dir} already exists and is not empty",
            hint="choose a new directory for the cluster scale-out bundle",
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered_path, discovered_name = _discover_custom_reward(run_dir)
    reward_path = custom_reward_path or discovered_path
    reward_name = (
        custom_reward_name if custom_reward_path else (discovered_name or custom_reward_name)
    )

    resolved_model = model_path or config.models.student.model_id
    base_train_batch = config.train.rollouts_per_cycle
    cluster_train_batch = (
        base_train_batch * total_gpus if scale_batch_with_gpus else base_train_batch
    )
    mini_batch = max(
        1,
        (config.train.gradient_accumulation_steps // max(config.rollout.samples_per_prompt, 1))
        * (total_gpus if scale_batch_with_gpus else 1),
    )
    mini_batch = min(mini_batch, cluster_train_batch)

    if isinstance(config.source, VerlParquetSourceConfig):
        train_files = list(config.source.train_files)
        val_files = list(config.source.val_files)
        max_prompt_len = config.source.max_prompt_length
        max_resp_len = min(
            config.rollout.max_new_tokens_per_turn,
            config.source.max_response_length,
        )
    else:
        train_files = ["/path/to/train.parquet"]
        val_files = ["/path/to/val.parquet"]
        max_prompt_len = max(
            128, config.rollout.max_total_tokens - config.rollout.max_new_tokens_per_turn
        )
        max_resp_len = config.rollout.max_new_tokens_per_turn

    adv_estimator = _adv_estimator_for_verl(config.algorithm.name)
    norm_adv_by_std = config.algorithm.name is not RLAlgorithm.DR_GRPO

    preserved_semantics: dict[str, Any] = {
        "algorithm.adv_estimator": adv_estimator,
        "algorithm.norm_adv_by_std_in_grpo": norm_adv_by_std,
        "algorithm.gamma": config.algorithm.gamma,
        "algorithm.lam": config.algorithm.lam,
        "algorithm.kl_ctrl.kl_coef": config.algorithm.kl_coef,
        "algorithm.kl_penalty": config.algorithm.kl_penalty,
        "actor_rollout_ref.actor.use_kl_loss": config.algorithm.actor_kl_coef > 0.0,
        "actor_rollout_ref.actor.kl_loss_coef": config.algorithm.actor_kl_coef,
        "actor_rollout_ref.actor.kl_loss_type": config.algorithm.actor_kl_penalty,
        "actor_rollout_ref.actor.entropy_coeff": config.algorithm.entropy_coeff,
        "actor_rollout_ref.actor.ppo_epochs": config.algorithm.actor_ppo_epochs,
        "actor_rollout_ref.actor.policy_loss.loss_mode": config.loss.policy_loss_mode,
        "actor_rollout_ref.actor.clip_ratio": config.loss.clip_ratio,
        "actor_rollout_ref.actor.clip_ratio_low": config.loss.clip_ratio_low,
        "actor_rollout_ref.actor.clip_ratio_high": config.loss.clip_ratio_high,
        "actor_rollout_ref.actor.clip_ratio_c": config.loss.clip_ratio_c,
        "actor_rollout_ref.actor.loss_agg_mode": config.loss.aggregation.value,
        "actor_rollout_ref.actor.optim.lr": config.train.learning_rate,
        "actor_rollout_ref.actor.optim.weight_decay": config.train.weight_decay,
        "actor_rollout_ref.actor.grad_clip": config.train.max_grad_norm,
        "actor_rollout_ref.rollout.n": config.rollout.samples_per_prompt,
        "actor_rollout_ref.rollout.temperature": config.rollout.temperature,
        "actor_rollout_ref.rollout.top_p": config.rollout.top_p,
        "actor_rollout_ref.rollout.top_k": config.rollout.top_k if config.rollout.top_k > 0 else -1,
        "data.max_prompt_length": max_prompt_len,
        "data.max_response_length": max_resp_len,
    }
    if config.algorithm.overlong_buffer_len > 0:
        preserved_semantics["+reward_model.overlong_buffer.enable"] = True
        preserved_semantics["+reward_model.overlong_buffer.len"] = (
            config.algorithm.overlong_buffer_len
        )
        preserved_semantics["+reward_model.overlong_buffer.penalty_factor"] = (
            config.algorithm.overlong_penalty_factor
        )
    if config.algorithm.name is RLAlgorithm.PPO:
        preserved_semantics["critic.optim.lr"] = config.critic.learning_rate
        preserved_semantics["critic.ppo_epochs"] = config.critic.ppo_epochs
        preserved_semantics["critic.cliprange_value"] = config.algorithm.cliprange_value
        if config.critic.model is not None:
            preserved_semantics["critic.model.path"] = config.critic.model.model_id

    cluster_controls: dict[str, Any] = {
        "data.train_files": train_files,
        "data.val_files": val_files,
        "data.train_batch_size": cluster_train_batch,
        "actor_rollout_ref.model.path": resolved_model,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.strategy": strategy,
        "actor_rollout_ref.actor.ppo_mini_batch_size": mini_batch,
        "actor_rollout_ref.actor.use_dynamic_bsz": True,
        "actor_rollout_ref.actor.use_fused_kernels": True,
        "actor_rollout_ref.rollout.name": rollout_engine,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": tp,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.6,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": True,
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz": True,
        "trainer.n_gpus_per_node": gpus_per_node,
        "trainer.nnodes": nodes,
        "trainer.total_training_steps": max(config.train.cycles, 1),
        "trainer.project_name": config.run.name,
        "trainer.experiment_name": f"{config.run.name}-{total_gpus}gpu",
        "trainer.logger": ["console", "wandb"],
    }
    if config.models.student.lora.enabled and model_path is None:
        cluster_controls["actor_rollout_ref.model.lora_rank"] = config.models.student.lora.r
        cluster_controls["actor_rollout_ref.model.lora_alpha"] = config.models.student.lora.alpha
    if reward_path is not None:
        cluster_controls["custom_reward_function.path"] = reward_path
        cluster_controls["custom_reward_function.name"] = reward_name

    all_overrides: dict[str, Any] = {**preserved_semantics, **cluster_controls}

    override_lines = [
        f"  {key}={_format_hydra_value(value)}" for key, value in all_overrides.items()
    ]
    script_lines = [
        "#!/usr/bin/env bash",
        "# Generated by miniVERL scale-out (single-GPU -> verl cluster handoff)",
        f"# miniVERL version : {__version__}",
        f"# Target verl      : {target_verl}",
        f"# Cluster topology : {nodes} node(s) x {gpus_per_node} GPU(s) = {total_gpus} GPUs (TP={tp}, strategy={strategy})",
        "# Note: Verify data paths, model snapshot path, and Ray/NCCL env before launching.",
        "set -euo pipefail",
        "",
        'MODEL_PATH="${MODEL_PATH:-' + shlex.quote(resolved_model) + '}"',
        "",
        "python3 -m verl.trainer.main_ppo \\",
    ]
    for idx, line in enumerate(override_lines):
        key = line.strip().split("=", 1)[0]
        if key == "actor_rollout_ref.model.path":
            line = '  actor_rollout_ref.model.path="${MODEL_PATH}"'
        suffix = " \\" if idx < len(override_lines) - 1 else ' "$@"'
        script_lines.append(f"{line}{suffix}")
    script_lines.append("")

    script_path = out_dir / "run_verl_cluster.sh"
    write_text(script_path, "\n".join(script_lines))
    if os.name != "nt":
        script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    overrides_path = out_dir / "cluster_overrides.yaml"
    write_text(
        overrides_path,
        yaml.safe_dump(
            {
                "target_verl": target_verl,
                "cluster": {
                    "nodes": nodes,
                    "gpus_per_node": gpus_per_node,
                    "total_gpus": total_gpus,
                    "tensor_parallel_size": tp,
                    "strategy": strategy,
                    "rollout_engine": rollout_engine,
                },
                "preserved_semantics": preserved_semantics,
                "cluster_controls": cluster_controls,
            },
            sort_keys=False,
            allow_unicode=True,
            width=100,
        ),
    )

    source_digest = hashlib.sha256(
        canonical_json(config.model_dump(mode="json")).encode("utf-8")
    ).hexdigest()
    diff_report: dict[str, Any] = {
        "schema_version": 1,
        "miniverl_version": __version__,
        "target_verl": target_verl,
        "source_run": str(run_dir) if run_dir is not None else None,
        "source_config_digest": source_digest,
        "distributed_execution_verified": False,
        "single_gpu_provenance": {
            "algorithm": config.algorithm.name.value,
            "policy_loss_mode": config.loss.policy_loss_mode,
            "rollout_backend": config.rollout.backend.value,
            "lora_enabled": config.models.student.lora.enabled,
            "quantization": config.models.student.quantization.value,
            "logical_prompt_batch": base_train_batch,
            "samples_per_prompt": config.rollout.samples_per_prompt,
        },
        "cluster_target": {
            "nodes": nodes,
            "gpus_per_node": gpus_per_node,
            "total_gpus": total_gpus,
            "tensor_parallel_size": tp,
            "strategy": strategy,
            "rollout_engine": rollout_engine,
            "logical_prompt_batch": cluster_train_batch,
            "scale_batch_with_gpus": scale_batch_with_gpus,
            "model_path": resolved_model,
            "custom_reward_function": (
                f"{reward_path}:{reward_name}" if reward_path is not None else None
            ),
        },
        "preserved_semantics": preserved_semantics,
        "cluster_controls": cluster_controls,
        "recommended_checkpoint_handoff": (
            "Run `miniverl export-merged --run <run_dir> --out ./merged-hf --dtype bfloat16` "
            "and pass `MODEL_PATH=./merged-hf bash run_verl_cluster.sh` to continue from your "
            "single-GPU warm-start checkpoint on FSDP2/Megatron/vLLM."
            if config.models.student.lora.enabled
            else "Pass your saved HF checkpoint path via `MODEL_PATH=... bash run_verl_cluster.sh`."
        ),
        "artifacts": {
            "launch_script": "run_verl_cluster.sh",
            "overrides_yaml": "cluster_overrides.yaml",
            "diff_json": "single_gpu_vs_cluster.json",
            "readme": "README.md",
        },
    }
    write_json(out_dir / "single_gpu_vs_cluster.json", diff_report)

    readme = f"""# miniVERL -> verl Cluster Scale-Out Bundle

- **Generated by**: `miniverl {__version__}`
- **Target upstream `verl`**: `{target_verl}`
- **Cluster topology**: `{nodes}` node(s) x `{gpus_per_node}` GPU(s) = `{total_gpus}` GPUs (`strategy={strategy}`, `rollout={rollout_engine}`, `TP={tp}`)
- **Algorithm / Loss**: `{config.algorithm.name.value}` (`policy_loss={config.loss.policy_loss_mode}`, `loss_agg_mode={config.loss.aggregation.value}`)
- **Distributed execution tested locally**: `false` (generated on single-GPU host; validate on target cluster)

## Quick Start on Your Cluster

1. Ensure your Parquet datasets (`data.train_files`, `data.val_files`) and any `custom_reward_function` script exist on shared storage accessible by all workers.
2. If you want to continue from a single-GPU QLoRA/LoRA checkpoint, export a verified merged HF model first:
   ```bash
   miniverl export-merged --run <run_dir> --out ./merged-hf --dtype bfloat16
   MODEL_PATH=./merged-hf bash run_verl_cluster.sh
   ```
3. Or launch directly from the base model with all validated single-GPU hyperparameters preserved:
   ```bash
   bash run_verl_cluster.sh
   ```

See `single_gpu_vs_cluster.json` for the complete diff between preserved experiment semantics and scaled physical cluster controls.
"""
    write_text(out_dir / "README.md", readme)
    return diff_report
