"""Transactional miniVERL-defined Level-3 artifact-bundle export."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shlex
import shutil
import uuid
from pathlib import Path
from typing import Any

import yaml

from miniverl import __version__
from miniverl.algorithms.contract import UPSTREAM_VERL_COMMIT, UPSTREAM_VERL_TAG
from miniverl.bridge.contract import (
    BRIDGE_PROFILE,
    COMPATIBILITY_LEVELS,
    VERL_COMMIT,
    VERL_REPOSITORY,
    VERL_TAG,
    required_verl_text,
    validate_target_verl,
)
from miniverl.bridge.opd_pg_v08 import (
    VERL_OPD_PG_K1_REWARDED_V08_PROFILE,
    VERL_OPD_PG_K1_V08_PROFILE,
)
from miniverl.bridge.opd_v08 import VERL_OPD_V08_PROFILE
from miniverl.bridge.profiles import (
    VERL_OPD_GROUPED_V08_PROFILE,
    VERL_OPD_PG_K1_GROUPED_V08_PROFILE,
)
from miniverl.errors import ConfigError
from miniverl.utils.privacy import portable_payload
from miniverl.utils.runs import read_json, write_json, write_text

__all__ = ["export_verl_bundle"]

_MODEL_REQUIRED = ("adapter_config.json", "adapter_model.safetensors")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)
_UNSUPPORTED = (
    "optimizer state",
    "distributed RNG state",
    "FSDP native checkpoint",
    "Megatron native checkpoint",
    "Ray runtime state",
    "teacher cache as PPO reference cache",
    "PPO advantage or clipping semantics",
    "GRPO group semantics",
)
_REVISION = re.compile(r"^[0-9a-f]{40}$")


def _validate_rl_v09_target(value: str) -> None:
    if value.strip() not in {UPSTREAM_VERL_TAG, UPSTREAM_VERL_COMMIT}:
        raise ConfigError(
            f"unsupported verl RL target {value!r}; expected {UPSTREAM_VERL_TAG!r} "
            f"or commit {UPSTREAM_VERL_COMMIT}"
        )


def _required_verl_rl_v09_text(profile: str = "verl-rl-v0.9-single-gpu-v2") -> str:
    return (
        f"VERL_REPOSITORY={VERL_REPOSITORY}\n"
        f"VERL_TAG={UPSTREAM_VERL_TAG}\n"
        f"VERL_COMMIT={UPSTREAM_VERL_COMMIT}\n"
        f"PROFILE={profile}\n"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_source(run: Path) -> Path:
    candidates = (
        run / "final-peft-adapter",
        run / "model",
        run / "exported-adapter",
        run / "adapter",
    )
    for candidate in candidates:
        if all((candidate / name).is_file() for name in _MODEL_REQUIRED):
            return candidate
    raise ConfigError(
        "run has no standard PEFT adapter",
        hint=(
            "place adapter_config.json and adapter_model.safetensors under <run>/model; "
            "export a miniVERL checkpoint with `miniverl export-adapter` first"
        ),
    )


def _copy_model(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True)
    for name in _MODEL_REQUIRED:
        shutil.copy2(source / name, destination / name)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
            shutil.copy2(path, destination / path.name)
    copied_tokenizer = False
    for name in _TOKENIZER_FILES:
        path = source / name
        if path.is_file():
            shutil.copy2(path, destination / name)
            copied_tokenizer = True
    if not copied_tokenizer:
        raise ConfigError(
            f"standard adapter directory {source} has no tokenizer metadata",
            hint="copy tokenizer_config.json and the tokenizer vocabulary/snapshot metadata",
        )


def _copy_adapter_payload(source: Path, destination: Path) -> None:
    """Copy only the standard adapter payload needed for an explicit merge."""
    if not source.is_dir() or not all((source / name).is_file() for name in _MODEL_REQUIRED):
        raise ConfigError(f"teacher adapter directory is incomplete: {source}")
    destination.mkdir(parents=True)
    for name in _MODEL_REQUIRED:
        shutil.copy2(source / name, destination / name)


def _adapter_contract(source: Path) -> dict[str, Any]:
    try:
        payload = json.loads((source / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read standard PEFT adapter config: {exc}") from exc
    if not isinstance(payload, dict) or str(payload.get("peft_type", "")).upper() != "LORA":
        raise ConfigError("verl bridge export requires a standard LoRA PEFT adapter")
    base_model = payload.get("base_model_name_or_path")
    revision = payload.get("revision")
    rank = payload.get("r")
    alpha = payload.get("lora_alpha")
    target_modules = payload.get("target_modules")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ConfigError("adapter_config.json has no portable base_model_name_or_path")
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ConfigError(
            "adapter_config.json has no immutable 40-character base revision",
            hint="re-export the adapter from a run whose base model revision is pinned",
        )
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ConfigError("adapter_config.json has no positive LoRA rank")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ConfigError("adapter_config.json has no positive LoRA alpha")
    if isinstance(target_modules, str):
        targets = [target_modules]
    elif (
        isinstance(target_modules, list)
        and target_modules
        and all(isinstance(item, str) and item for item in target_modules)
    ):
        targets = target_modules
    else:
        raise ConfigError("adapter_config.json has no explicit LoRA target_modules")
    return {
        "base_model": base_model,
        "revision": revision,
        "rank": rank,
        "alpha": alpha,
        "target_modules": targets,
    }


def _get(payload: dict[str, Any], path: str) -> Any:
    current: Any = payload
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _source_config(run: Path) -> tuple[dict[str, Any], str | None]:
    for name in ("config.resolved.yaml", "config.original.yaml"):
        path = run / name
        if not path.is_file():
            continue
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot read source-run {name}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"source-run {name} must contain a YAML mapping")
        return payload, name
    return {}, None


def _source_run_values(config: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "run.name",
        "run.seed",
        "environment.name",
        "rollout.max_total_tokens",
        "rollout.max_new_tokens_per_turn",
        "train.learning_rate",
        "train.cycles",
        "train.save_every_cycles",
        "train.eval_every_cycles",
    )
    return {
        field: portable_payload(value)
        for field in fields
        if (value := _get(config, field)) is not None
    }


def _positive_source_number(config: dict[str, Any], path: str) -> float | None:
    value = _get(config, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _positive_source_integer(config: dict[str, Any], path: str) -> int | None:
    value = _get(config, path)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _verl_overrides(
    adapter: dict[str, Any], source_config: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    response_length = _positive_source_integer(source_config, "rollout.max_new_tokens_per_turn")
    learning_rate = _positive_source_number(source_config, "train.learning_rate")
    seed = _get(source_config, "run.seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        seed = None
    run_name = _get(source_config, "run.name")
    if not isinstance(run_name, str) or not run_name.strip():
        run_name = None
    placeholders: list[dict[str, Any]] = [
        {
            "field": "data.max_prompt_length",
            "value": 512,
            "reason": (
                "miniVERL records max_total_tokens, not an equivalent standalone prompt limit"
            ),
            "source_run_intent": False,
        },
        {
            "field": "trainer.total_epochs",
            "value": 1,
            "reason": "miniVERL continuation cycles are not proven equivalent to verl epochs",
            "source_run_intent": False,
        },
        {
            "field": "trainer.save_freq",
            "value": 1,
            "reason": "miniVERL cycle frequency units are not proven equivalent",
            "source_run_intent": False,
        },
        {
            "field": "trainer.test_freq",
            "value": 1,
            "reason": "miniVERL cycle frequency units are not proven equivalent",
            "source_run_intent": False,
        },
    ]
    if response_length is None:
        response_length = 128
        placeholders.append(
            {
                "field": "data.max_response_length",
                "value": response_length,
                "reason": "no validated source-run response bound was available",
                "source_run_intent": False,
            }
        )
    if learning_rate is None:
        learning_rate = 1e-5
        placeholders.append(
            {
                "field": "actor_rollout_ref.actor.optim.lr",
                "value": learning_rate,
                "reason": "no validated source-run learning rate was available",
                "source_run_intent": False,
            }
        )
    if seed is None:
        seed = 1234
        placeholders.append(
            {
                "field": "data.seed",
                "value": seed,
                "reason": "no validated source-run seed was available",
                "source_run_intent": False,
            }
        )
    if run_name is None:
        run_name = "exported-profile"
        placeholders.append(
            {
                "field": "trainer.experiment_name",
                "value": run_name,
                "reason": "no validated source-run name was available",
                "source_run_intent": False,
            }
        )

    overrides: dict[str, Any] = {
        "data": {
            "train_files": ["data/train.parquet"],
            "val_files": ["data/val.parquet"],
            "prompt_key": "prompt",
            "max_prompt_length": 512,
            "max_response_length": response_length,
            "seed": seed,
        },
        "actor_rollout_ref": {
            "model": {
                "path": "model/base",
                "enable_gradient_checkpointing": True,
                "lora_rank": adapter["rank"],
                "lora_alpha": adapter["alpha"],
                "target_modules": adapter["target_modules"],
                "lora_adapter_path": "model",
            },
            "actor": {"optim": {"lr": learning_rate}},
        },
        "custom_reward_function": {
            "path": "reward/reward_or_verifier_scaffold.py",
            "name": "compute_score",
        },
        "trainer": {
            "save_freq": 1,
            "test_freq": 1,
            "project_name": "miniverl-bridge",
            "experiment_name": run_name,
            "total_epochs": 1,
        },
    }
    return overrides, placeholders


def _launch_script(adapter: dict[str, Any], overrides: dict[str, Any]) -> str:
    base_model = shlex.quote(adapter["base_model"])
    revision = shlex.quote(adapter["revision"])
    targets = shlex.quote(json.dumps(adapter["target_modules"], separators=(",", ":")))
    data = overrides["data"]
    trainer = overrides["trainer"]
    learning_rate = overrides["actor_rollout_ref"]["actor"]["optim"]["lr"]
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Generated for {VERL_REPOSITORY}@{VERL_COMMIT} ({VERL_TAG}).
# Review the reward scaffold before launching domain-specific work.
BUNDLE_ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
if [[ ! -f "$BUNDLE_ROOT/model/base/config.json" ]]; then
  echo "materialize the exact base snapshot before launch:" >&2
  echo "  hf download {base_model} --revision {revision} --local-dir \"$BUNDLE_ROOT/model/base\"" >&2
  exit 2
fi
if grep -q "complete and test reward_or_verifier_scaffold" "$BUNDLE_ROOT/reward/reward_or_verifier_scaffold.py"; then
  echo "complete and test the fail-closed reward scaffold before launch" >&2
  exit 2
fi
python -m verl.trainer.main_ppo \\
  data.train_files="['$BUNDLE_ROOT/data/train.parquet']" \\
  data.val_files="['$BUNDLE_ROOT/data/val.parquet']" \\
  data.prompt_key=prompt \\
  data.max_prompt_length={data["max_prompt_length"]} \\
  data.max_response_length={data["max_response_length"]} \\
  actor_rollout_ref.model.path="$BUNDLE_ROOT/model/base" \\
  actor_rollout_ref.model.enable_gradient_checkpointing=true \\
  actor_rollout_ref.model.lora_rank={adapter["rank"]} \\
  actor_rollout_ref.model.lora_alpha={adapter["alpha"]} \\
  actor_rollout_ref.model.target_modules={targets} \\
  actor_rollout_ref.model.lora_adapter_path="$BUNDLE_ROOT/model" \\
  actor_rollout_ref.actor.optim.lr={learning_rate} \\
  custom_reward_function.path="$BUNDLE_ROOT/reward/reward_or_verifier_scaffold.py" \\
  custom_reward_function.name=compute_score \\
  trainer.total_epochs={trainer["total_epochs"]} \\
  trainer.save_freq={trainer["save_freq"]} trainer.test_freq={trainer["test_freq"]}
"""


def _reward_scaffold() -> str:
    return '''"""Fail-closed reward scaffold generated by miniVERL.

Replace the body only after implementing and testing domain-specific scoring.
Importing this module is side-effect free.
"""

from __future__ import annotations

from typing import Any


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Return a domain reward after the maintainer supplies verified logic."""
    del data_source, solution_str, ground_truth, extra_info
    raise RuntimeError(
        "complete and test reward_or_verifier_scaffold.compute_score before a verl launch"
    )
'''


def _bundle_readme() -> str:
    return f"""# miniVERL → verl scale-out bundle

This bundle exchanges standard Hugging Face, PEFT, safetensors and Parquet
artifacts with the documented `{BRIDGE_PROFILE}` subset of
[`verl {VERL_TAG}`]({VERL_REPOSITORY}/tree/{VERL_TAG}), pinned to
`{VERL_COMMIT}`.

Run `miniverl bridge doctor . --require-verl` after installing the exact pin.
By default the doctor inspects portable metadata only: it reports
`dataset_content_privacy: not_inspected` and `model_weight_privacy:
not_inspected`, neither of which means `passed`. Add `--scan-dataset-text` for
a bounded heuristic scan of string-like Parquet fields, and
`--require-tokenizer-load` to demand a real local tokenizer load and identity
check instead of accepting `metadata_only`.

The generated reward scaffold fails closed until domain logic is supplied and
tested. Materialize `model/base` from the exact identity in
`model/base-model.json` before launch; the adapter directory alone is not a
base-model checkpoint. `recipe/launch.template.sh` is not launch-ready. This is
a PPO/reward scaffold, not an executable continuation of miniVERL OPD
semantics. The bundle has **not** executed a distributed job. It does not convert
optimizer state, distributed RNG, FSDP/Megatron checkpoints, Ray state, or a
miniVERL teacher cache into PPO reference log-probabilities.
"""


def _write_hashes(root: Path) -> None:
    lines = []
    checksum = root / "provenance" / "SHA256SUMS"
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != checksum):
        lines.append(f"{_sha256(path)}  {path.relative_to(root).as_posix()}")
    write_text(checksum, "\n".join(lines) + "\n")


def _rl_reward_source(provider: str) -> tuple[str, bool, list[str]]:
    """Return a safe upstream reward implementation or an explicit boundary."""
    if provider == "exact_answer":
        source = '''"""Generated deterministic exact-answer reward."""

from __future__ import annotations

from typing import Any


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    del data_source, extra_info
    return 1.0 if solution_str.strip() == str(ground_truth).strip() else 0.0
'''
        return source, True, []
    return (
        _reward_scaffold(),
        False,
        [f"reward provider {provider!r} requires an upstream implementation review"],
    )


def _rl_source_files(
    run: Path, config: dict[str, Any]
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    destination: dict[str, list[str]] = {"train": [], "val": []}
    evidence: dict[str, Any] = {}
    source = _get(config, "source")
    if not isinstance(source, dict) or source.get("kind") != "verl_parquet":
        raise ConfigError("RL export requires source.kind=verl_parquet")
    for split, field in (("train", "train_files"), ("val", "val_files")):
        values = source.get(field, [])
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ConfigError(f"source.{field} must be a list of Parquet paths")
        if split == "train" and not values:
            raise ConfigError("RL export requires at least one training Parquet file")
        rows: list[dict[str, Any]] = []
        for index, raw in enumerate(values):
            path = _resolve_source_file(run, raw)
            name = f"{split}.parquet" if len(values) == 1 else f"{split}-{index:03d}.parquet"
            bundle_path = f"data/{name}"
            destination[split].append(bundle_path)
            rows.append({"bundle_path": bundle_path, "path": path})
        evidence[split] = rows
    return destination, evidence


def _latest_critic_state(run: Path) -> tuple[Path, Path | None]:
    checkpoints = run / "checkpoints"
    candidates = (
        []
        if not checkpoints.is_dir()
        else [path for path in checkpoints.iterdir() if path.is_dir()]
    )
    candidates.sort(key=lambda path: (path.name == "final", path.name), reverse=True)
    for checkpoint in candidates:
        critic = checkpoint / "critic.safetensors"
        if critic.is_file():
            state = checkpoint / "state.json"
            return critic, state if state.is_file() else None
    raise ConfigError("PPO export requires a complete checkpoint containing critic.safetensors")


def _rl_v09_overrides(
    config: dict[str, Any],
    adapter: dict[str, Any],
    data_paths: dict[str, list[str]],
) -> dict[str, Any]:
    """Preserve supported RL experiment semantics in a pinned v0.9 override."""
    algorithm = _get(config, "algorithm") or {}
    train = _get(config, "train") or {}
    rollout = _get(config, "rollout") or {}
    source = _get(config, "source") or {}
    loss = _get(config, "loss") or {}
    critic = _get(config, "critic") or {}
    name = str(algorithm.get("name"))
    estimator = {
        "ppo": "gae",
        "grpo": "grpo",
        "dr_grpo": "grpo",
        "rloo": "rloo",
        "reinforce_plus_plus": "reinforce_plus_plus",
    }.get(name)
    if estimator is None:
        raise ConfigError(f"RL export does not support algorithm.name={name!r}")
    samples = int(rollout.get("samples_per_prompt", 1))
    prompts = int(train.get("rollouts_per_cycle", 1))
    mini_batch = int(train.get("gradient_accumulation_steps", prompts * samples))
    from miniverl.bridge.direct_v5 import PROFILE as HYDRA_PROFILE
    from miniverl.bridge.direct_v5 import SamplingSemantics

    profile_name = _get(config, "run.profile_identity.profile_name")
    direct = profile_name in {"verl-rl-v0.9-single-gpu-v4", HYDRA_PROFILE}
    if direct or _get(config, "run.profile_identity.profile_name") == "verl-rl-v0.9-single-gpu-v3":
        if mini_batch % samples:
            raise ConfigError(
                "logical trajectory minibatch must divide by rollout.n for upstream handoff"
            )
        mini_batch //= samples
    overrides: dict[str, Any] = {
        "data": {
            "train_files": data_paths["train"],
            "val_files": data_paths["val"],
            "prompt_key": str(source.get("prompt_key", "prompt")),
            "train_batch_size": prompts,
            "max_prompt_length": int(source.get("max_prompt_length", 512)),
            "max_response_length": int(source.get("max_response_length", 128)),
            "shuffle": bool(source.get("shuffle", True)),
            "seed": int(source.get("seed", _get(config, "run.seed") or 0)),
        },
        "actor_rollout_ref": {
            "model": {
                "path": "model/base",
                "lora_adapter_path": "model",
                "lora_rank": adapter["rank"],
                "lora_alpha": adapter["alpha"],
                "target_modules": adapter["target_modules"],
            },
            "actor": {
                "optim": {
                    "lr": float(train.get("learning_rate", 1e-5)),
                    "weight_decay": float(train.get("weight_decay", 0.0)),
                    "lr_warmup_steps": int(train.get("warmup_steps", 0)),
                },
                "ppo_mini_batch_size": mini_batch,
                "ppo_epochs": int(algorithm.get("actor_ppo_epochs", 1)),
                "loss_agg_mode": "token-mean",
                "clip_ratio": float(loss.get("clip_ratio", 0.2)),
                "clip_ratio_low": float(loss.get("clip_ratio_low", 0.2)),
                "clip_ratio_high": float(loss.get("clip_ratio_high", 0.2)),
                "clip_ratio_c": float(loss.get("clip_ratio_c", 3.0)),
                "use_kl_loss": float(algorithm.get("actor_kl_coef", 0.0)) > 0.0,
                "kl_loss_coef": float(algorithm.get("actor_kl_coef", 0.0)),
                "kl_loss_type": str(algorithm.get("actor_kl_penalty", "kl")),
                "entropy_coeff": float(algorithm.get("entropy_coeff", 0.0)),
            },
            "rollout": {
                "n": samples,
                "temperature": float(rollout.get("temperature", 1.0)),
                "top_p": float(rollout.get("top_p", 1.0)),
                "top_k": int(rollout.get("top_k", 0)),
            },
        },
        "algorithm": {
            "adv_estimator": estimator,
            "norm_adv_by_std_in_grpo": name != "dr_grpo",
            "gamma": float(algorithm.get("gamma", 1.0)),
            "lam": float(algorithm.get("lam", 1.0)),
            "use_kl_in_reward": float(algorithm.get("kl_coef", 0.0)) > 0.0,
            "kl_penalty": str(algorithm.get("kl_penalty", "kl")),
            "kl_ctrl": {"type": "fixed", "kl_coef": float(algorithm.get("kl_coef", 0.0))},
        },
        "trainer": {
            "total_training_steps": int(train.get("cycles", 1)),
            "save_freq": int(train.get("save_every_cycles", 0)) or -1,
            "test_freq": int(train.get("eval_every_cycles", 0)) or -1,
            "experiment_name": str(_get(config, "run.name") or "miniverl-rl-export"),
        },
        "custom_reward_function": {
            "path": "reward/reward_or_verifier.py",
            "name": "compute_score",
        },
    }
    if name == "ppo":
        overrides["critic"] = {
            "enable": True,
            "model": {"path": "model/base"},
            "optim": {
                "lr": float(critic.get("learning_rate", 1e-5)),
                "weight_decay": float(critic.get("weight_decay", 0.0)),
                "lr_warmup_steps": int(critic.get("warmup_steps", 0)),
            },
            "ppo_mini_batch_size": mini_batch,
            "ppo_epochs": int(critic.get("ppo_epochs", 1)),
            "cliprange_value": float(algorithm.get("cliprange_value", 0.5)),
        }
    if direct:
        overrides["data"].update(
            filter_overlong_prompts=source.get("filter_overlong_prompts", False),
            validation_shuffle=source.get("validation_shuffle", False),
            truncation=source.get("truncation", "error"),
        )
        actor = overrides["actor_rollout_ref"]["actor"]
        actor["loss_agg_mode"] = loss["aggregation"]
        actor["loss_scale_factor"] = loss.get("loss_scale_factor")
        evaluation = config.get("eval", {})
        overrides["actor_rollout_ref"]["rollout"]["val_kwargs"] = {
            "n": evaluation.get("samples_per_prompt", 1),
            "do_sample": evaluation.get("temperature", 0.0) > 0,
            "temperature": evaluation.get("temperature", 0.0),
            "top_p": evaluation.get("top_p", 1.0),
            "top_k": evaluation.get("top_k", 0),
        }
        overrides["trainer"]["val_before_train"] = evaluation.get("baseline_enabled", False)
        for role, local in ((actor, train), (overrides.get("critic"), critic)):
            if role is not None:
                role["optim"].update(
                    betas=[local.get("adam_beta1", 0.9), local.get("adam_beta2", 0.999)],
                    lr_scheduler_type=local.get("lr_schedule", "constant"),
                )
                role["grad_clip"] = local.get("max_grad_norm", 1.0)
        if name == "ppo":
            critic_model = critic.get("model") or config["models"]["student"]
            overrides["critic"]["model"]["path"] = "critic/base"
            overrides["critic"]["model"].update(
                lora_rank=critic_model["lora"]["r"] if critic_model["lora"]["enabled"] else 0,
                lora_alpha=critic_model["lora"]["alpha"],
                target_modules=critic_model["lora"]["target_modules"],
            )
            overrides["critic"]["ppo_mini_batch_size"] = (
                int(critic.get("gradient_accumulation_steps") or mini_batch * samples) // samples
            )
    if profile_name == HYDRA_PROFILE:
        sampling = SamplingSemantics.model_validate(
            _get(config, "run.profile_identity.v5_sampling") or {}
        )
        overrides["actor_rollout_ref"]["actor"].update(
            shuffle=sampling.actor_shuffle, data_loader_seed=sampling.actor_seed
        )
        if name == "ppo":
            overrides["critic"].update(
                shuffle=sampling.critic_shuffle, data_loader_seed=sampling.critic_seed
            )
        overrides["algorithm"]["filter_groups"] = {
            "enable": sampling.filter_metric is not None,
            "metric": sampling.filter_metric,
            "max_inflight_gen_batches": sampling.max_inflight_gen_batches,
        }
        overrides["trainer"]["v1"] = {
            "sampler": {"sync_refill_failed_groups": sampling.refill_failed_groups}
        }
    return overrides


_PG_PROFILES = frozenset(
    {
        VERL_OPD_PG_K1_V08_PROFILE,
        VERL_OPD_PG_K1_GROUPED_V08_PROFILE,
        VERL_OPD_PG_K1_REWARDED_V08_PROFILE,
    }
)
_OPD_PROFILES = frozenset(
    {
        VERL_OPD_V08_PROFILE,
        VERL_OPD_PG_K1_V08_PROFILE,
        VERL_OPD_GROUPED_V08_PROFILE,
        VERL_OPD_PG_K1_GROUPED_V08_PROFILE,
        VERL_OPD_PG_K1_REWARDED_V08_PROFILE,
    }
)


def _opd_run_contract(run: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return the executable OPD source/profile pair, or select the legacy exporter."""
    report_path = run / "verl-compatibility-report.json"
    if not report_path.is_file():
        return None
    try:
        report = read_json(report_path)
        source_path = run / "verl-source-config.json"
        source = read_json(source_path) if source_path.is_file() else report.get("source")
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read source-run OPD compatibility artifacts: {exc}") from exc
    profile = report.get("profile")
    if profile not in _OPD_PROFILES:
        return None
    if report.get("executable") is not True or not isinstance(source, dict):
        raise ConfigError("source run does not carry an executable verl OPD compatibility plan")
    required: dict[str, Any] = {
        "distillation.distillation_loss.use_task_rewards": (
            profile == VERL_OPD_PG_K1_REWARDED_V08_PROFILE
        ),
        "actor_rollout_ref.actor.use_kl_loss": False,
        "algorithm.use_kl_in_reward": False,
    }
    required.update(
        {
            "distillation.distillation_loss.loss_mode": "k1",
            "distillation.distillation_loss.use_policy_gradient": True,
            "distillation.distillation_loss.policy_loss_mode": "vanilla",
        }
        if profile in _PG_PROFILES
        else {
            "distillation.distillation_loss.loss_mode": "forward_kl_topk",
            "distillation.distillation_loss.use_policy_gradient": False,
        }
    )
    for field, expected in required.items():
        if _get(source, field) != expected:
            raise ConfigError(
                f"OPD export refuses unsupported source semantic {field}={_get(source, field)!r}"
            )
    return source, report


def _resolve_source_file(run: Path, raw: str) -> Path:
    candidate = Path(raw)
    for path in (candidate, run / candidate, run.parent / candidate):
        if path.is_file():
            return path
    raise ConfigError(f"source-run Parquet file is unavailable: {raw}")


def _resolve_source_directory(run: Path, raw: str) -> Path | None:
    candidate = Path(raw)
    for path in (candidate, run / candidate, run.parent / candidate):
        if path.is_dir():
            return path
    return None


def _copy_opd_data(
    run: Path, source: dict[str, Any], destination: Path
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    destination.mkdir()
    exported: dict[str, list[str]] = {"train": [], "val": []}
    evidence: dict[str, Any] = {}
    for split, field in (("train", "data.train_files"), ("val", "data.val_files")):
        values = _get(source, field)
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ConfigError(f"OPD source field {field} must be a list of Parquet paths")
        if split == "train" and not values:
            raise ConfigError("OPD export requires at least one training Parquet file")
        records: list[dict[str, Any]] = []
        for index, raw in enumerate(values):
            source_path = _resolve_source_file(run, raw)
            name = f"{split}.parquet" if len(values) == 1 else f"{split}-{index:03d}.parquet"
            target = destination / name
            shutil.copy2(source_path, target)
            digest = _sha256(target)
            exported[split].append(f"data/{name}")
            records.append(
                {
                    "source_index": index,
                    "bundle_path": f"data/{name}",
                    "sha256": digest,
                    "bytes": target.stat().st_size,
                }
            )
        evidence[split] = records
    return exported, evidence


def _opd_overrides(
    source: dict[str, Any],
    adapter: dict[str, Any],
    data_paths: dict[str, list[str]],
    *,
    profile: str,
) -> dict[str, Any]:
    """Preserve the supported source profile while rebasing portable paths."""
    overrides: dict[str, Any] = {
        root: copy.deepcopy(source[root])
        for root in ("data", "actor_rollout_ref", "algorithm", "distillation", "trainer")
        if root in source
    }
    data = overrides["data"]
    data["train_files"] = data_paths["train"]
    data["val_files"] = data_paths["val"]
    model = overrides["actor_rollout_ref"]["model"]
    model["path"] = "model/base"
    model["lora_adapter_path"] = "model"
    model["lora_rank"] = adapter["rank"]
    model["lora_alpha"] = adapter["alpha"]
    model["target_modules"] = adapter["target_modules"]
    teacher = overrides["distillation"]["teacher_models"]["teacher_model"]
    teacher["model_path"] = "teacher/base"
    # The compiler accepts this resource declaration so it can reject or
    # reinterpret distributed intent, but the pinned FSDP-generated config has
    # no such teacher inference key. It therefore belongs in provenance, not
    # in an override file that promises to parse upstream.
    teacher.get("inference", {}).pop("pipeline_model_parallel_size", None)
    if profile in _PG_PROFILES:
        overrides["distillation"]["distillation_loss"].pop("topk", None)
    return overrides


def _opd_launch_script(adapter: dict[str, Any], teacher: dict[str, Any]) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Template only: no distributed verl execution was tested by miniVERL.
BUNDLE_ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
if [[ ! -f "$BUNDLE_ROOT/model/base/config.json" ]]; then
  echo "materialize student base {adapter["base_model"]}@{adapter["revision"]}" >&2
  exit 2
fi
if [[ ! -f "$BUNDLE_ROOT/teacher/base/config.json" ]]; then
  echo "materialize teacher {teacher["model_id"]}@{teacher["revision"]}" >&2
  exit 2
fi
if [[ "{str(teacher["upstream_materialization_required"]).lower()}" == "true" ]]; then
  echo "merge/materialize the recorded teacher adapter into an immutable teacher snapshot" >&2
  exit 2
fi
echo "All artifact prerequisites are present; review the pinned OPD overrides before launch." >&2
echo "No distributed launch command is emitted because distributed execution was not tested." >&2
exit 2
"""


def _opd_bundle_readme(profile: str) -> str:
    rewarded = profile == VERL_OPD_PG_K1_REWARDED_V08_PROFILE
    semantics = (
        "explicit task and sampled-k1 distillation advantages through the pinned vanilla policy loss"
        if rewarded
        else "sampled k1 teacher log-probabilities and pinned vanilla policy-gradient loss"
        if profile in _PG_PROFILES
        else "pure GKD `forward_kl_topk` targets"
    )
    return f"""# miniVERL pure-OPD scale-out bundle

This checksummed bundle preserves a local `{profile}` run as standard
PEFT, tokenizer and Parquet artifacts plus {semantics}
overrides for [`verl {VERL_TAG}`]({VERL_REPOSITORY}/tree/{VERL_TAG}) at
`{VERL_COMMIT}`. {"The rewarded profile uses a closed deterministic provider and no critic, value model or GRPO normalization." if rewarded else "Task rewards are disabled by contract."}

`recipe/launch.template.sh` remains fail-closed until the exact student and
teacher snapshots are materialized. The bundle has not run distributed verl;
it does not claim full verl compatibility or algorithmic parity beyond the
documented loss/config conformance checks.
"""


def _export_opd_bundle(
    run: Path,
    *,
    manifest_path: Path,
    model_source: Path,
    adapter: dict[str, Any],
    source: dict[str, Any],
    compatibility: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    profile = str(compatibility["profile"])
    samples_per_prompt = _get(source, "actor_rollout_ref.rollout.n")
    if not isinstance(samples_per_prompt, int) or samples_per_prompt < 1:
        raise ConfigError("compiled OPD source has no valid rollout.n identity")
    student_id = _get(source, "actor_rollout_ref.model.path")
    student_revision = _get(source, "miniverl.student_revision")
    if student_id != adapter["base_model"] or student_revision != adapter["revision"]:
        raise ConfigError("standard student adapter identity differs from the compiled OPD source")
    teacher_id = _get(source, "distillation.teacher_models.teacher_model.model_path")
    teacher_revision = _get(source, "miniverl.teacher_revision")
    if not isinstance(teacher_id, str) or not isinstance(teacher_revision, str):
        raise ConfigError("compiled OPD source has no pinned teacher identity")
    teacher_adapter_path = _get(source, "miniverl.teacher_adapter.path")
    teacher_adapter_revision = _get(source, "miniverl.teacher_adapter.revision")
    teacher_adapter_source = (
        _resolve_source_directory(run, teacher_adapter_path)
        if isinstance(teacher_adapter_path, str)
        else None
    )
    teacher = {
        "model_id": teacher_id,
        "revision": teacher_revision,
        "materialized_path": "teacher/base",
        "status": "identity only; exact snapshot is not bundled",
        "adapter": {
            "path": teacher_adapter_path,
            "revision": teacher_adapter_revision,
            "bundled_path": "teacher/adapter" if teacher_adapter_source is not None else None,
        },
        "upstream_materialization_required": teacher_adapter_path is not None,
    }
    blockers = [
        "student base snapshot is not bundled",
        "teacher base snapshot is not bundled",
        "distributed verl execution was not tested",
    ]
    rewarded = profile == VERL_OPD_PG_K1_REWARDED_V08_PROFILE
    if rewarded:
        blockers.append(
            "rewarded task-plus-distillation composition has no claimed distributed verl parity"
        )
    if teacher_adapter_path is not None:
        blockers.append(
            "teacher adapter requires an explicit merge/materialization step for upstream verl"
        )
    temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        _copy_model(model_source, temporary / "model")
        write_json(
            temporary / "model/base-model.json",
            {
                "materialized_path": "model/base",
                "model_id": adapter["base_model"],
                "revision": adapter["revision"],
                "status": "identity only; exact snapshot is not bundled",
            },
        )
        teacher_dir = temporary / "teacher"
        teacher_dir.mkdir()
        write_json(teacher_dir / "teacher-model.json", teacher)
        if teacher_adapter_path is not None and teacher_adapter_source is not None:
            _copy_adapter_payload(teacher_adapter_source, teacher_dir / "adapter")
        data_paths, data_evidence = _copy_opd_data(run, source, temporary / "data")
        overrides = _opd_overrides(source, adapter, data_paths, profile=profile)
        recipe = temporary / "recipe"
        recipe.mkdir()
        write_text(
            recipe / "verl-opd-overrides.yaml",
            yaml.safe_dump(overrides, sort_keys=False, allow_unicode=True, width=100),
        )
        write_text(recipe / "launch.template.sh", _opd_launch_script(adapter, teacher))
        write_text(recipe / "REQUIRED_VERL.txt", required_verl_text())
        provenance = temporary / "provenance"
        provenance.mkdir()
        write_json(
            provenance / "miniverl-manifest.json", portable_payload(read_json(manifest_path))
        )
        write_json(provenance / "source-config.json", portable_payload(source))
        plan_path = run / "local-execution-plan.json"
        write_json(
            provenance / "compiled-plan.json",
            portable_payload(read_json(plan_path)) if plan_path.is_file() else compatibility,
        )
        report: dict[str, Any] = {
            "schema_version": 2,
            "profile": profile,
            "profile_identity": read_json(manifest_path).get("profile_identity") or {},
            "target_verl": {
                "repository": VERL_REPOSITORY,
                "tag": VERL_TAG,
                "commit": VERL_COMMIT,
            },
            "miniverl_version": __version__,
            "target_semantics": (
                "rewarded OPD task plus sampled-k1 distillation policy gradient"
                if rewarded
                else "pure OPD sampled k1 policy gradient"
                if profile in _PG_PROFILES
                else "pure GKD forward_kl_topk OPD"
            ),
            "target_representation": (
                "sampled_token_log_probability" if profile in _PG_PROFILES else "topk_distribution"
            ),
            "grouped_rollout_semantics": {
                "samples_per_prompt": samples_per_prompt,
                "trajectory_schema_version": 3,
                "sample_semantics": "independent_current_policy_trajectory",
                "group_baseline": (
                    _get(source, "distillation.distillation_loss.task_advantage_mode")
                    if rewarded
                    else False
                ),
                "grpo": False,
                **({"critic": False, "value_model": False} if rewarded else {}),
            },
            "artifact_complete": False,
            "artifact_bundle_complete": True,
            "config_semantics_supported": True,
            "student_artifact_loadable": False,
            "teacher_artifact_loadable": False,
            "dataset_loadable": True,
            "upstream_parse_passed": False,
            "upstream_config_parse_passed": False,
            "upstream_tiny_smoke_passed": False,
            "model_data_load_smoke_passed": False,
            "launchable": False,
            "distributed_execution_tested": False,
            "algorithm_semantic_parity": False,
            "reward_required": rewarded,
            "reward_provider": (
                _get(source, "distillation.distillation_loss.reward_provider") if rewarded else None
            ),
            "advantage_composer_version": (
                "miniverl-task-distill-advantage-v1" if rewarded else None
            ),
            "launch_blockers": blockers,
            "data_round_trip": data_evidence,
            "unsupported_semantics": [
                item
                for item in _UNSUPPORTED
                if not (profile in _PG_PROFILES and item == "PPO advantage or clipping semantics")
            ],
            "distributed_execution_status": "not tested",
        }
        write_json(provenance / "compatibility-report.json", report)
        write_text(temporary / "README.md", _opd_bundle_readme(profile))
        _write_hashes(temporary)
        temporary.replace(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report


def _export_rl_v09_bundle(
    run: Path,
    *,
    manifest_path: Path,
    model_source: Path,
    adapter: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    """Export a fail-closed but semantically explicit RL handoff bundle."""
    from miniverl.bridge.rl_v09 import VERL_RL_V09_PPO_PROFILE, VERL_RL_V09_PRODUCT_PROFILE
    from miniverl.config import RunConfig

    config_path = run / "config.resolved.yaml"
    if not config_path.is_file():
        raise ConfigError("RL export requires config.resolved.yaml")
    validated = RunConfig.from_yaml(config_path)
    from miniverl.bridge.direct import DIRECT_PROFILE
    from miniverl.bridge.direct_v5 import PROFILE as HYDRA_PROFILE
    from miniverl.bridge.direct_v6 import PROFILE as V6_PROFILE

    profile = validated.run.profile_identity.get("profile_name")
    if profile not in {VERL_RL_V09_PRODUCT_PROFILE, DIRECT_PROFILE, HYDRA_PROFILE, V6_PROFILE}:
        profile = VERL_RL_V09_PPO_PROFILE
    if validated.run.mode.value != "rl":
        raise ConfigError("verl v0.9 export requires a completed run.mode=rl run")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):  # pragma: no cover - RunConfig already guards
        raise ConfigError("resolved RL config must be a mapping")
    model = validated.models.student
    if model.model_id != adapter["base_model"] or model.revision != adapter["revision"]:
        raise ConfigError("exported actor adapter identity differs from the resolved RL run")
    data_paths, data_evidence = _rl_source_files(run, config)
    overrides = _rl_v09_overrides(config, adapter, data_paths)
    provider = validated.reward.provider.value if validated.reward.provider is not None else "none"
    reward_source, reward_complete, reward_blockers = _rl_reward_source(provider)
    critic_source: Path | None = None
    critic_state: Path | None = None
    if validated.algorithm.name.value == "ppo":
        critic_source, critic_state = _latest_critic_state(run)
    blockers = [
        "actor and critic base snapshot is recorded by identity but not bundled",
        "distributed verl execution was not tested",
        "optimizer and distributed RNG state are not portable to upstream verl",
        *reward_blockers,
    ]
    if validated.models.reference is not None:
        blockers.append(
            "the explicit miniVERL frozen reference role is recorded but needs upstream rematerialization"
        )
    temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        _copy_model(model_source, temporary / "model")
        write_json(
            temporary / "model/base-model.json",
            {
                "model_id": adapter["base_model"],
                "revision": adapter["revision"],
                "materialized_path": "model/base",
                "status": "identity only; exact snapshot is not bundled",
            },
        )
        (temporary / "data").mkdir()
        portable_evidence: dict[str, Any] = {}
        for split, rows in data_evidence.items():
            portable_evidence[split] = []
            for row in rows:
                target = temporary / row["bundle_path"]
                shutil.copy2(row["path"], target)
                portable_evidence[split].append(
                    {
                        "bundle_path": row["bundle_path"],
                        "sha256": _sha256(target),
                        "bytes": target.stat().st_size,
                    }
                )
        if critic_source is not None:
            critic_dir = temporary / "critic"
            critic_dir.mkdir()
            shutil.copy2(critic_source, critic_dir / "critic.safetensors")
            if critic_state is not None:
                shutil.copy2(critic_state, critic_dir / "checkpoint-state.json")
        recipe = temporary / "recipe"
        recipe.mkdir()
        write_text(
            recipe / "verl-rl-overrides.yaml",
            yaml.safe_dump(overrides, sort_keys=False, allow_unicode=True, width=100),
        )
        write_text(
            recipe / "launch.template.sh",
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "echo 'Template only: materialize exact roles and validate the pinned verl config.' >&2\n"
            "exit 2\n",
        )
        write_text(recipe / "REQUIRED_VERL.txt", _required_verl_rl_v09_text(profile))
        reward_dir = temporary / "reward"
        reward_dir.mkdir()
        write_text(reward_dir / "reward_or_verifier.py", reward_source)
        provenance = temporary / "provenance"
        provenance.mkdir()
        write_json(
            provenance / "miniverl-manifest.json", portable_payload(read_json(manifest_path))
        )
        write_json(provenance / "source-config.json", portable_payload(config))
        if profile == HYDRA_PROFILE:
            for name in ("verl-direct-report.json", "verl-composition.json"):
                path = run / name
                if path.is_file():
                    write_json(provenance / name, portable_payload(read_json(path)))
            blockers.append(
                "local sampling attempt guard and equal-age dispatch-order tie-break require upstream review"
            )
        report: dict[str, Any] = {
            "schema_version": 3,
            "profile": profile,
            "target_verl": {
                "repository": VERL_REPOSITORY,
                "tag": UPSTREAM_VERL_TAG,
                "commit": UPSTREAM_VERL_COMMIT,
            },
            "miniverl_version": __version__,
            "algorithm": validated.algorithm.name.value,
            "algorithm_semantic_parity": profile != HYDRA_PROFILE,
            "artifact_bundle_complete": True,
            "upstream_config_parse_passed": False,
            "model_data_load_smoke_passed": False,
            "reward_implementation_complete": reward_complete,
            "launchable": False,
            "distributed_execution_tested": False,
            "data_round_trip": portable_evidence,
            "reward_implementation_requirement": {
                "provider": provider,
                "complete": reward_complete,
            },
            "reference_configuration": portable_payload(
                validated.models.reference.model_dump(mode="json")
                if validated.models.reference is not None
                else None
            ),
            "critic_configuration": portable_payload(validated.critic.model_dump(mode="json")),
            "checkpoint_portability": {
                "actor_adapter": "bundled",
                "critic_weights": "bundled" if critic_source is not None else "not_applicable",
                "critic_optimizer": "not portable to upstream verl",
                "rng": "not portable to distributed verl",
            },
            "miniVERL_only_execution_fields": [
                "train.trajectory_batch_size",
                "memory.strategy",
            ],
            "distributed_fields_to_reselect": [
                "trainer.n_gpus_per_node",
                "trainer.nnodes",
                "actor_rollout_ref.rollout.tensor_model_parallel_size",
            ],
            "launch_blockers": blockers,
            "distributed_execution_status": "not tested",
        }
        write_json(provenance / "compatibility-report.json", report)
        write_text(
            temporary / "README.md",
            f"# miniVERL RL handoff\n\nThis bundle preserves a local "
            f"`{validated.algorithm.name.value}` experiment for pinned `{UPSTREAM_VERL_TAG}`. "
            "It contains the actor adapter, Parquet data, resolved semantics, and critic "
            "weights when applicable. Review `provenance/compatibility-report.json`; the "
            "launch template stays fail-closed until every scale-out requirement is met.\n",
        )
        _write_hashes(temporary)
        temporary.replace(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report


def export_verl_bundle(
    run: str | Path,
    *,
    target_verl: str,
    out: str | Path,
) -> dict[str, Any]:
    """Export one immutable, self-checking artifact bundle."""
    run_path = Path(run)
    manifest_path = run_path / "manifest.json"
    if not run_path.is_dir() or not manifest_path.is_file():
        raise ConfigError(f"miniVERL run is missing manifest.json: {run_path}")
    model_source = _model_source(run_path)
    adapter = _adapter_contract(model_source)
    destination = Path(out)
    if destination.exists():
        raise ConfigError(
            f"export destination already exists: {destination}",
            hint="choose a new directory so an earlier verified bundle cannot be mixed in",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if target_verl.strip() in {UPSTREAM_VERL_TAG, UPSTREAM_VERL_COMMIT}:
        _validate_rl_v09_target(target_verl)
        return _export_rl_v09_bundle(
            run_path,
            manifest_path=manifest_path,
            model_source=model_source,
            adapter=adapter,
            destination=destination,
        )
    validate_target_verl(target_verl)
    opd_contract = _opd_run_contract(run_path)
    if opd_contract is not None:
        source, compatibility = opd_contract
        return _export_opd_bundle(
            run_path,
            manifest_path=manifest_path,
            model_source=model_source,
            adapter=adapter,
            source=source,
            compatibility=compatibility,
            destination=destination,
        )
    source_config, source_config_file = _source_config(run_path)
    source_run_values = _source_run_values(source_config)
    overrides, placeholder_defaults = _verl_overrides(adapter, source_config)
    data_source = run_path / "data"
    for split in ("train.parquet", "val.parquet"):
        if not (data_source / split).is_file():
            raise ConfigError(f"run data is missing {split}: {data_source / split}")

    temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    report: dict[str, Any] = {
        "schema_version": 1,
        "compatibility_level": 3,
        "compatibility_level_name": "miniVERL-defined compatibility Level 3",
        "compatibility_levels": COMPATIBILITY_LEVELS,
        "profile": BRIDGE_PROFILE,
        "target_verl": {
            "repository": VERL_REPOSITORY,
            "tag": VERL_TAG,
            "commit": VERL_COMMIT,
        },
        "miniverl_version": __version__,
        "base_model": {
            "model_id": adapter["base_model"],
            "revision": adapter["revision"],
            "materialized_path": "model/base",
            "status": "not bundled; materialize the exact snapshot before launch",
        },
        "supported_artifacts": [
            "Hugging Face model/config/tokenizer",
            "standard PEFT adapter",
            "safetensors",
            "Parquet prompt data",
            "result/provenance manifests",
        ],
        "unsupported_semantics": list(_UNSUPPORTED),
        "source_config_file": source_config_file,
        "source_run_values": source_run_values,
        "placeholder_defaults": placeholder_defaults,
        "artifact_bundle_complete": True,
        "upstream_config_parse_passed": False,
        "model_data_load_smoke_passed": False,
        "reward_implementation_complete": False,
        "launchable": False,
        "distributed_execution_tested": False,
        "algorithm_semantic_parity": False,
        "target_semantics": "PPO/reward scaffold",
        "local_smoke_status": "generated; run bridge doctor",
        "distributed_execution_status": "not tested",
        "claim": (
            "A single-GPU runtime for a documented subset of verl-style post-training workflows."
        ),
    }
    try:
        _copy_model(model_source, temporary / "model")
        write_json(
            temporary / "model" / "base-model.json",
            {
                "materialized_path": "model/base",
                "model_id": adapter["base_model"],
                "revision": adapter["revision"],
                "status": "not bundled; materialize the exact snapshot before launch",
            },
        )
        data_destination = temporary / "data"
        data_destination.mkdir()
        shutil.copy2(data_source / "train.parquet", data_destination / "train.parquet")
        shutil.copy2(data_source / "val.parquet", data_destination / "val.parquet")

        recipe = temporary / "recipe"
        recipe.mkdir()
        write_text(
            recipe / "verl-overrides.yaml",
            yaml.safe_dump(overrides, sort_keys=False, allow_unicode=True, width=100),
        )
        write_text(recipe / "launch.template.sh", _launch_script(adapter, overrides))
        write_text(recipe / "REQUIRED_VERL.txt", required_verl_text())

        reward = temporary / "reward"
        reward.mkdir()
        write_text(reward / "reward_or_verifier_scaffold.py", _reward_scaffold())

        provenance = temporary / "provenance"
        provenance.mkdir()
        write_json(
            provenance / "miniverl-manifest.json", portable_payload(read_json(manifest_path))
        )
        result_path = run_path / "result.json"
        source_result = (
            portable_payload(read_json(result_path))
            if result_path.is_file()
            else {"status": "not present in source run"}
        )
        write_json(provenance / "source-result.json", source_result)
        write_json(provenance / "compatibility-report.json", report)
        write_text(temporary / "README.md", _bundle_readme())
        _write_hashes(temporary)
        temporary.replace(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report
