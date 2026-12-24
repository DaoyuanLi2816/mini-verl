"""Immutable verl v0.10.0 single-GPU RL profile (v6); v1-v5 stay byte-identical.

Extends v5 with:
- Policy loss modes: ``vanilla``, ``gspo`` (sequence-level geometric ratio), ``cispo``
- DAPO estimator (``algorithm.adv_estimator=dapo``) + overlong soft reward shaping
- Managed localhost vLLM rollout for RL (``rollout.backend=vllm`` with HF actor
  behavior log-prob recomputation + ``rollout_logprobs_mismatch`` diagnostics)
- verl v0.10.0 structured ``rollout.quantization`` mapping & physical kernel flags
- Automatic binding of ``custom_reward_function.{path,name}`` (still fail-closed
  behind ``--trust-reward-code SHA256`` at execution time)
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from miniverl.bridge import direct as v4
from miniverl.bridge import direct_v5 as v5
from miniverl.config.models import RunConfig
from miniverl.errors import ConfigError

PROFILE = "verl-rl-v0.10-single-gpu-v6"
UPSTREAM_VERL_V010_TAG = "v0.10.0"

__all__ = [
    "PROFILE",
    "UPSTREAM_VERL_V010_TAG",
    "V6Semantics",
    "build_native",
    "compile_direct",
    "rules_digest",
    "v6_settings",
]


class V6Semantics(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    policy_loss_mode: Literal["vanilla", "gspo", "cispo"] = "vanilla"
    algorithm_override: Literal["dapo"] | None = None
    overlong_buffer_enable: bool = False
    overlong_buffer_len: int = Field(default=0, ge=0, le=131072)
    overlong_penalty_factor: float = Field(default=1.0, ge=0.0, le=100.0)
    rollout_backend: Literal["hf_cached", "hf_reference", "vllm"] | None = None
    vllm_sleep_mode: bool = False
    vllm_allow_unpinned_version: bool = True
    custom_reward_binding: str | None = None


def _pop_nested(mapping: dict[str, Any], dotted: str) -> tuple[bool, Any]:
    parts = dotted.split(".")
    cursor: Any = mapping
    for part in parts[:-1]:
        if not isinstance(cursor, dict) or part not in cursor:
            return False, None
        cursor = cursor[part]
    if not isinstance(cursor, dict) or parts[-1] not in cursor:
        return False, None
    value = cursor.pop(parts[-1])
    return True, value


def _extract_v6_extensions(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], V6Semantics, list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract v6-only semantics and produce a v5-compatible shadow payload."""
    shadow = copy.deepcopy(payload)
    extra_fields: list[dict[str, Any]] = []
    extra_rejections: list[dict[str, Any]] = []

    # 1. Policy loss mode: vanilla | gspo | cispo
    loss_mode = v4._get(shadow, "actor_rollout_ref.actor.policy_loss.loss_mode", "vanilla")
    if loss_mode not in {"vanilla", "gspo", "cispo"}:
        extra_rejections.append(
            {
                "field": "actor_rollout_ref.actor.policy_loss.loss_mode",
                "classification": "unsupported",
                "reason": (
                    f"v6 supports policy_loss.loss_mode in {{vanilla, gspo, cispo}}, "
                    f"got {loss_mode!r}"
                ),
            }
        )
        loss_mode = "vanilla"
    elif loss_mode != "vanilla":
        v4._put(shadow, "actor_rollout_ref.actor.policy_loss.loss_mode", "vanilla")
        extra_fields.append(
            {
                "field": "actor_rollout_ref.actor.policy_loss.loss_mode",
                "classification": "exact",
                "reason": f"verl v0.10 {loss_mode} policy loss objective",
            }
        )

    # 2. DAPO estimator alias
    adv_estimator = v4._get(shadow, "algorithm.adv_estimator", None)
    algorithm_override: Literal["dapo"] | None = None
    if adv_estimator == "dapo":
        algorithm_override = "dapo"
        v4._put(shadow, "algorithm.adv_estimator", "grpo")
        extra_fields.append(
            {
                "field": "algorithm.adv_estimator",
                "classification": "exact",
                "reason": "DAPO group-normalized outcome advantage with asymmetric clip / filtering / overlong shaping",
            }
        )

    # 3. DAPO overlong buffer (reward_model.overlong_buffer or reward.overlong_buffer)
    overlong_enable = False
    overlong_len = 0
    overlong_penalty = 1.0
    for prefix in ("reward_model.overlong_buffer", "reward.overlong_buffer"):
        found, raw_buf = _pop_nested(shadow, prefix)
        if not found:
            continue
        if not isinstance(raw_buf, dict):
            extra_rejections.append(
                {
                    "field": prefix,
                    "classification": "unsupported",
                    "reason": f"{prefix} must be a mapping",
                }
            )
            continue
        overlong_enable = bool(raw_buf.get("enable", False))
        overlong_len = int(raw_buf.get("len", 0) or 0)
        overlong_penalty = float(raw_buf.get("penalty_factor", 1.0))
        extra_fields.append(
            {
                "field": prefix,
                "classification": "exact",
                "reason": "DAPO soft overlong reward shaping (Eq. 13)",
            }
        )
        # Prune now-empty reward_model dict if it wasn't originally empty
        if prefix.startswith("reward_model.") and shadow.get("reward_model") == {}:
            shadow.pop("reward_model", None)

    # 4. verl v0.10 structured rollout.quantization dict
    quant = v4._get(shadow, "actor_rollout_ref.rollout.quantization", None)
    if isinstance(quant, dict):
        active = bool(quant.get("enable", False)) or (quant.get("method") not in {None, "", "none"})
        if active:
            extra_rejections.append(
                {
                    "field": "actor_rollout_ref.rollout.quantization",
                    "classification": "unsupported",
                    "reason": "active v0.10 rollout quantization is outside the single-GPU v6 profile",
                }
            )
        else:
            v4._put(shadow, "actor_rollout_ref.rollout.quantization", None)
            extra_fields.append(
                {
                    "field": "actor_rollout_ref.rollout.quantization",
                    "classification": "informational_only",
                    "reason": "verl v0.10 structured rollout.quantization is inactive",
                }
            )

    # 5. verl v0.10 rollout logprob mismatch diagnostic toggle (always enabled for vLLM RL)
    found_mm, mm_val = _pop_nested(shadow, "actor_rollout_ref.rollout.calculate_log_probs")
    if found_mm:
        extra_fields.append(
            {
                "field": "actor_rollout_ref.rollout.calculate_log_probs",
                "classification": "exact" if mm_val else "informational_only",
                "reason": "verl v0.10 rollout logprob capture and mismatch diagnostics",
            }
        )

    # 6. Top-level or reward-scoped custom_reward_function.{path,name}
    custom_binding: str | None = None
    found_top, top_crf = _pop_nested(shadow, "custom_reward_function")
    if found_top and isinstance(top_crf, dict):
        crf_path = top_crf.get("path")
        crf_name = top_crf.get("name") or "compute_score"
        if isinstance(crf_path, str) and crf_path:
            custom_binding = f"{crf_path}:{crf_name}"
            extra_fields.append(
                {
                    "field": "custom_reward_function.path",
                    "classification": "exact",
                    "reason": "verl custom_reward_function bound for local execution (requires --trust-reward-code)",
                }
            )
    if custom_binding is None:
        r_path = v4._get(shadow, "reward.custom_reward_function.path", None)
        r_name = v4._get(shadow, "reward.custom_reward_function.name", None) or "compute_score"
        if isinstance(r_path, str) and r_path:
            custom_binding = f"{r_path}:{r_name}"

    v6_block = v4._get(shadow, "miniverl.v6", None)
    rollout_backend: Literal["hf_cached", "hf_reference", "vllm"] | None = None
    vllm_sleep_mode = False
    vllm_allow_unpinned = True
    if isinstance(v6_block, dict):
        raw_backend = v6_block.get("rollout_backend")
        if raw_backend in {"hf_cached", "hf_reference", "vllm"}:
            rollout_backend = raw_backend
        vllm_sleep_mode = bool(v6_block.get("vllm_sleep_mode", False))
        vllm_allow_unpinned = bool(v6_block.get("vllm_allow_unpinned_version", True))
        _pop_nested(shadow, "miniverl.v6")
        if shadow.get("miniverl") == {}:
            shadow.pop("miniverl", None)

    if rollout_backend is None:
        raw_mb = v4._get(shadow, "miniverl.rollout.backend", None)
        if raw_mb == "vllm":
            rollout_backend = "vllm"
            v4._put(shadow, "miniverl.rollout.backend", "hf_cached")

    sem = V6Semantics(
        policy_loss_mode=loss_mode,
        algorithm_override=algorithm_override,
        overlong_buffer_enable=overlong_enable,
        overlong_buffer_len=overlong_len,
        overlong_penalty_factor=overlong_penalty,
        rollout_backend=rollout_backend,
        vllm_sleep_mode=vllm_sleep_mode,
        vllm_allow_unpinned_version=vllm_allow_unpinned,
        custom_reward_binding=custom_binding,
    )
    return shadow, sem, extra_fields, extra_rejections


def v6_settings(source: dict[str, Any]) -> V6Semantics:
    _, sem, _, rejections = _extract_v6_extensions(source)
    if rejections:
        raise ConfigError(rejections[0]["reason"])
    return sem


def rules_digest() -> str:
    return v4._digest(
        {
            "v5_rules": v5.rules_digest(),
            "upstream_tag": UPSTREAM_VERL_V010_TAG,
            "implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "v6_schema": V6Semantics.model_json_schema(),
        }
    )


def build_native(source: dict[str, Any], *, cycles: int) -> dict[str, Any]:
    shadow, sem, _, rejections = _extract_v6_extensions(source)
    if rejections:
        raise ConfigError(rejections[0]["reason"])
    recipe = v5.build_native(shadow, cycles=cycles)
    recipe["loss"]["policy_loss_mode"] = sem.policy_loss_mode
    if sem.algorithm_override == "dapo":
        recipe["algorithm"]["name"] = "dapo"
    if sem.overlong_buffer_enable and sem.overlong_buffer_len > 0:
        recipe["algorithm"]["overlong_buffer_len"] = sem.overlong_buffer_len
        recipe["algorithm"]["overlong_penalty_factor"] = sem.overlong_penalty_factor
    if sem.rollout_backend == "vllm":
        recipe["rollout"]["backend"] = "vllm"
        recipe["rollout"]["engine"]["logprob_source"] = "hf_recompute"
        recipe["rollout"]["engine"]["dtype"] = "auto"
        recipe["rollout"]["engine"]["allow_unpinned_version"] = sem.vllm_allow_unpinned_version
        recipe["rollout"]["engine"]["sleep_mode"] = sem.vllm_sleep_mode
    elif sem.rollout_backend in {"hf_cached", "hf_reference"}:
        recipe["rollout"]["backend"] = sem.rollout_backend
    recipe["run"]["profile_identity"].update(
        {
            "profile_name": PROFILE,
            "upstream_tag": UPSTREAM_VERL_V010_TAG,
            "field_rules_sha256": rules_digest(),
            "v6_semantics": sem.model_dump(mode="json"),
        }
    )
    recipe["run"]["tags"] = [source.get("trainer", {}).get("project_name", "verl"), PROFILE]
    return RunConfig.model_validate(recipe).model_dump(mode="json")


def compile_direct(source: str | Path, *, bindings: list[str] | None = None) -> dict[str, Any]:
    path = Path(source)
    raw_bytes = path.read_bytes()
    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = yaml.load(raw_bytes, Loader=v4._UniqueLoader)
    except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
        raise ConfigError(f"cannot read resolved verl YAML: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("algorithm"), dict):
        raise ConfigError(
            "direct RL input requires a resolved verl mapping with algorithm.adv_estimator"
        )

    shadow, sem, extra_fields, extra_rejections = _extract_v6_extensions(payload)

    v5_bindings: list[str] = []
    vllm_backend_requested = False
    vllm_sleep_requested = sem.vllm_sleep_mode
    explicit_reward_bound = False
    for assignment in bindings or []:
        key, sep, val = assignment.partition("=")
        if key in {"reward.function", "reward.provider"}:
            explicit_reward_bound = True
        if key == "rollout.backend" and sep and val.strip() == "vllm":
            vllm_backend_requested = True
            v5_bindings.append("rollout.backend=hf_cached")
        elif key == "vllm.sleep_mode" and sep:
            parsed = yaml.safe_load(val)
            if type(parsed) is not bool:
                raise ConfigError("vllm.sleep_mode binding requires a boolean value")
            vllm_sleep_requested = parsed
        else:
            v5_bindings.append(assignment)

    auto_reward_derived = False
    if (
        sem.custom_reward_binding is not None
        and not explicit_reward_bound
        and not v4._get(shadow, "reward.reward_model.enable", False)
    ):
        v5_bindings.append(f"reward.function={sem.custom_reward_binding}")
        auto_reward_derived = True

    with tempfile.TemporaryDirectory(prefix="miniverl-v6-shadow-") as tmp_dir:
        shadow_path = Path(tmp_dir) / "shadow.yaml"
        shadow_path.write_text(
            yaml.safe_dump(shadow, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        report = v5.compile_direct(shadow_path, bindings=v5_bindings)

    effective = copy.deepcopy(report["effective_source"])
    effective_sem = sem.model_copy(
        update={
            "rollout_backend": ("vllm" if vllm_backend_requested else sem.rollout_backend),
            "vllm_sleep_mode": vllm_sleep_requested,
        }
    )
    if effective_sem.policy_loss_mode != "vanilla":
        v4._put(
            effective,
            "actor_rollout_ref.actor.policy_loss.loss_mode",
            effective_sem.policy_loss_mode,
        )
    if effective_sem.algorithm_override == "dapo":
        v4._put(effective, "algorithm.adv_estimator", "dapo")
    if effective_sem.overlong_buffer_enable and effective_sem.overlong_buffer_len > 0:
        v4._put(effective, "reward.overlong_buffer.enable", True)
        v4._put(effective, "reward.overlong_buffer.len", effective_sem.overlong_buffer_len)
        v4._put(
            effective,
            "reward.overlong_buffer.penalty_factor",
            effective_sem.overlong_penalty_factor,
        )
    if effective_sem.rollout_backend is not None or effective_sem.vllm_sleep_mode:
        v4._put(
            effective,
            "miniverl.v6",
            {
                "rollout_backend": effective_sem.rollout_backend,
                "vllm_sleep_mode": effective_sem.vllm_sleep_mode,
                "vllm_allow_unpinned_version": effective_sem.vllm_allow_unpinned_version,
            },
        )
    if vllm_backend_requested:
        for row in report["runtime_bindings"]:
            if row["binding"] == "rollout.backend":
                row["bound"] = "vllm"
        if vllm_sleep_requested:
            report["runtime_bindings"].append(
                {
                    "binding": "vllm.sleep_mode",
                    "bound": True,
                    "target": "rollout.engine.sleep_mode",
                    "original": False,
                }
            )
    if auto_reward_derived:
        for row in report["runtime_bindings"]:
            if row["binding"] == "reward.function":
                row["derived"] = "from custom_reward_function"

    # Merge v6 field classifications and rejections
    by_field = {row["field"]: row for row in report["fields"]}
    for item in extra_fields:
        if item["field"] in by_field:
            by_field[item["field"]].update(item)
        else:
            report["fields"].append(item)
    rejections = list(report["rejections"]) + list(extra_rejections)

    # Probe native build with full v6 semantics
    probe = copy.deepcopy(effective)
    if (
        v4._get(probe, "reward.reward_model.enable", False)
        and v4._get(probe, "miniverl.reward.revision", None) is None
    ):
        v4._put(probe, "miniverl.reward.revision", "0" * 40)
    try:
        build_native(probe, cycles=v4._get(probe, "trainer.total_training_steps", None) or 1)
        ir_ok = True
    except (ConfigError, ValueError, TypeError, KeyError) as exc:
        ir_ok = False
        rejections.append(
            {"field": "v6_experiment", "reason": str(exc), "classification": "unsupported"}
        )

    report.update(
        {
            "profile": PROFILE,
            "upstream_tag": UPSTREAM_VERL_V010_TAG,
            "source_config_sha256": source_sha,
            "source_leaf_count": len(v4.flatten(payload)),
            "field_rules_sha256": rules_digest(),
            "effective_source": effective,
            "rejections": rejections,
            "v6_semantics": effective_sem.model_dump(mode="json"),
            "ir_schema_validation_passed": ir_ok and not rejections,
            "semantic_status": "rejected" if rejections else "accepted",
            "execution_status": (
                "unsupported_semantics"
                if rejections
                else "requires_bindings"
                if report["required_bindings"]
                else "preflight_required"
            ),
        }
    )
    return report
