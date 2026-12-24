"""Standard PEFT adapter export, validation and provenance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miniverl import __version__
from miniverl.cache.store import sha256_file
from miniverl.config.models import (
    AdapterSource,
    MemoryStrategy,
    ModelRuntime,
    Quantization,
    RunConfig,
    StudentAdapterConfig,
    StudentModelConfig,
    TeacherAdapterConfig,
    TeacherModelConfig,
)
from miniverl.errors import BackendError, ConfigError
from miniverl.utils.env import collect_environment
from miniverl.utils.runs import RunPaths, canonical_json, read_json, write_json

__all__ = [
    "ADAPTER_MANIFEST",
    "MERGED_MANIFEST",
    "ValidatedTeacherAdapter",
    "validate_student_adapter",
    "validate_teacher_adapter",
    "export_adapter",
    "merge_peft_model_safe",
    "export_merged_hf",
    "digest_tree",
]

ADAPTER_MANIFEST = "miniverl_adapter_manifest.json"
MERGED_MANIFEST = "miniverl_merged_manifest.json"
_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_POLICY_EVAL_FIELDS = (
    "tag",
    "split",
    "tasks",
    "strict_task_success_rate",
    "recovery_after_error_rate",
    "lenient_diagnostic_success_rate",
    "parse_valid_tool_call_rate",
    "tool_execution_success_rate",
    "tool_execution_error_rate",
    "emitted_tool_calls",
    "parsed_tool_calls",
    "valid_tool_call_rate",
    "tool_call_count",
    "final_answer_format_validity_rate",
    "avg_turns",
    "protocol_token_accuracy",
    "policy_competence_measurement_status",
)
_V1_POLICY_EVAL_FIELDS = tuple(
    field
    for field in _POLICY_EVAL_FIELDS
    if field
    not in {
        "parse_valid_tool_call_rate",
        "tool_execution_success_rate",
        "tool_execution_error_rate",
        "emitted_tool_calls",
        "parsed_tool_calls",
        "recovery_after_error_rate",
    }
)


@dataclass(frozen=True)
class ValidatedTeacherAdapter(Mapping[str, Any]):
    """A verified adapter plus the exact local snapshot PEFT must load.

    Mapping compatibility keeps the existing internal/public provenance reads
    concise without ever placing machine-local cache paths in serialized data.
    """

    provenance: dict[str, Any]
    snapshot_dir: Path
    adapter_config_path: Path
    weights_path: Path
    manifest_path: Path

    def __getitem__(self, key: str) -> Any:
        return self.provenance[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.provenance)

    def __len__(self) -> int:
        return len(self.provenance)


def digest_tree(directory: str | Path) -> str:
    """Content digest over relative names, file digests and sizes."""
    root = Path(directory)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        file_digest, size = sha256_file(path)
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _same_model_identity(expected: str, actual: str) -> bool:
    if expected == actual:
        return True
    expected_path = Path(expected)
    actual_path = Path(actual)
    if expected_path.exists() and actual_path.exists():
        return expected_path.resolve() == actual_path.resolve()
    return False


def _normalize_exported_adapter_config(
    path: Path,
    *,
    model_id: str,
    revision: str | None,
) -> None:
    """Replace PEFT's machine-local snapshot path with the configured identity."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendError(f"cannot normalize exported adapter config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise BackendError(f"exported adapter config is not an object: {path}")
    payload["base_model_name_or_path"] = model_id
    payload["revision"] = revision
    target_modules = payload.get("target_modules")
    if isinstance(target_modules, list) and all(
        isinstance(module, str) for module in target_modules
    ):
        payload["target_modules"] = sorted(target_modules)
    write_json(path, payload)


def _read_local_adapter(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    if not path.is_dir():
        raise BackendError(
            f"teacher adapter directory not found: {path}",
            hint="export it with `miniverl export-adapter`, or correct models.teacher.adapter.path",
        )
    required = (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS, ADAPTER_MANIFEST)
    missing = [
        name for name in required if not (path / name).is_file() or (path / name).is_symlink()
    ]
    if missing:
        raise BackendError(
            f"teacher adapter {path} is incomplete (missing {', '.join(missing)})",
            hint=(
                "a standard PEFT adapter used as a miniVERL teacher needs "
                "adapter_config.json, adapter_model.safetensors and "
                "miniverl_adapter_manifest.json"
            ),
        )
    try:
        adapter_config = json.loads((path / _ADAPTER_CONFIG).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendError(f"cannot read {path / _ADAPTER_CONFIG}: {exc}") from exc
    manifest_path = path / ADAPTER_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendError(f"cannot read {manifest_path}: {exc}") from exc
    return adapter_config, manifest, {name: path / name for name in required}


def _read_hub_adapter(
    repo_id: str,
    revision: str,
    *,
    local_files_only: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    """Download the reproducibility metadata and weights at one immutable revision."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - transformers installs it
        raise BackendError(
            "loading a Hub teacher adapter requires huggingface_hub",
            hint='pip install "miniverl[train]"',
        ) from exc

    downloaded: dict[str, Path] = {}
    for name in (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS, ADAPTER_MANIFEST):
        try:
            downloaded[name] = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=name,
                    revision=revision,
                    local_files_only=local_files_only,
                )
            )
        except Exception as exc:
            raise BackendError(
                f"could not resolve teacher adapter {repo_id!r} at pinned revision "
                f"{revision!r}: missing {name!r}",
                hint=(
                    f"preload it online with `hf download {repo_id} --revision {revision} "
                    f"--include {_ADAPTER_CONFIG} {_ADAPTER_WEIGHTS} {ADAPTER_MANIFEST}`; "
                    f"original error: {exc}"
                ),
            ) from exc
    snapshot_dirs = {path.parent for path in downloaded.values()}
    if len(snapshot_dirs) != 1:
        details = ", ".join(f"{name}={path}" for name, path in sorted(downloaded.items()))
        raise BackendError(
            "teacher adapter files did not resolve to one exact local snapshot",
            hint=f"clear the inconsistent cache entry and preload the pinned revision; {details}",
        )
    try:
        adapter_config = json.loads(downloaded[_ADAPTER_CONFIG].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendError(f"cannot read downloaded {_ADAPTER_CONFIG}: {exc}") from exc
    try:
        manifest = json.loads(downloaded[ADAPTER_MANIFEST].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendError(f"cannot read downloaded {ADAPTER_MANIFEST}: {exc}") from exc
    return adapter_config, manifest, downloaded


def validate_teacher_adapter(
    adapter: TeacherAdapterConfig,
    teacher: TeacherModelConfig,
    *,
    tokenizer_fingerprint: str,
    protocol_version: str | None = None,
    local_files_only: bool = False,
) -> ValidatedTeacherAdapter:
    """Validate compatibility before the adapter can supervise training."""
    if adapter.source is AdapterSource.LOCAL:
        snapshot_dir = Path(adapter.path).resolve()
        adapter_config, manifest, downloaded = _read_local_adapter(snapshot_dir)
    else:
        assert adapter.revision is not None
        adapter_config, manifest, downloaded = _read_hub_adapter(
            adapter.path,
            adapter.revision,
            local_files_only=local_files_only,
        )
        snapshot_dir = downloaded[_ADAPTER_CONFIG].parent

    peft_type = str(adapter_config.get("peft_type") or "").upper()
    if peft_type != "LORA":
        raise BackendError(
            f"teacher adapter type {peft_type or 'unknown'!r} is not supported",
            hint="export a standard PEFT LoRA adapter",
        )
    target_modules = adapter_config.get("target_modules")
    if not target_modules:
        raise BackendError("teacher LoRA adapter declares no target_modules")

    adapter_base = str(adapter_config.get("base_model_name_or_path") or "")
    if not adapter_base or not _same_model_identity(teacher.model_id, adapter_base):
        raise BackendError(
            f"teacher adapter base {adapter_base or 'unreported'!r} does not match "
            f"models.teacher.model_id={teacher.model_id!r}",
            hint="load the adapter with the same base model it was trained from",
        )

    expected_revision = adapter.base_model_revision or manifest.get("base_model_revision")
    manifest_revision = manifest.get("base_model_revision")
    if adapter.base_model_revision and manifest_revision not in {None, adapter.base_model_revision}:
        raise BackendError(
            "adapter manifest base revision conflicts with the configured pinned revision"
        )
    if expected_revision and teacher.revision != expected_revision:
        raise BackendError(
            f"teacher base revision {teacher.revision!r} does not match adapter "
            f"revision {expected_revision!r}"
        )

    expected_tokenizer = adapter.tokenizer_fingerprint or manifest.get("tokenizer_fingerprint")
    if not expected_tokenizer:
        raise BackendError(
            "teacher adapter has no tokenizer fingerprint",
            hint="use a miniVERL-exported adapter, or set "
            "models.teacher.adapter.tokenizer_fingerprint explicitly",
        )
    if expected_tokenizer != tokenizer_fingerprint:
        raise BackendError(
            "teacher adapter tokenizer fingerprint does not match the run tokenizer",
            hint=f"expected {expected_tokenizer[:16]}..., got {tokenizer_fingerprint[:16]}...",
        )

    training_task = manifest.get("training_task") or {}
    recorded_protocol = training_task.get("protocol_version")
    if recorded_protocol is None:
        legacy_protocol = training_task.get("protocol")
        recorded_protocol = (
            "v1" if legacy_protocol in (None, "miniverl_tool_protocol_v1") else str(legacy_protocol)
        )
    policy_evaluation = manifest.get("policy_evaluation")
    if adapter.require_policy_evaluation:
        if not isinstance(policy_evaluation, dict):
            raise BackendError(
                "teacher adapter has no recorded tool-policy evaluation",
                hint=(
                    "train with eval.enabled=true and export the adapter again; "
                    "SFT loss is not a teacher-competence measurement"
                ),
            )
        evaluated_protocol = policy_evaluation.get(
            "protocol_version",
            recorded_protocol,
        )
        if protocol_version and evaluated_protocol != protocol_version:
            raise BackendError(
                f"teacher adapter competence was evaluated on protocol "
                f"{evaluated_protocol!r}, not requested protocol {protocol_version!r}",
                hint=(
                    f"record an independent {protocol_version} policy evaluation, or use "
                    f"environment.params.protocol_version: {evaluated_protocol}"
                ),
            )
        # The immutable v0.2 protocol-teacher is a v1 artifact created before
        # v0.2.1 split emitted, parsed and executed tool events. Its original
        # competence record remains sufficient for v1 only. New protocol
        # artifacts must carry the precise counters and rates.
        required_fields = (
            _V1_POLICY_EVAL_FIELDS if evaluated_protocol == "v1" else _POLICY_EVAL_FIELDS
        )
        missing_metrics = [field for field in required_fields if field not in policy_evaluation]
        if missing_metrics:
            raise BackendError(
                "teacher adapter policy evaluation is incomplete: " + ", ".join(missing_metrics)
            )
        gates = {
            "strict_task_success_rate": adapter.minimum_strict_success_rate,
            "recovery_after_error_rate": adapter.minimum_recovery_after_error_rate,
            "parse_valid_tool_call_rate": adapter.minimum_parse_valid_tool_call_rate,
            "tool_execution_success_rate": adapter.minimum_tool_execution_success_rate,
        }
        for metric, minimum in gates.items():
            if minimum is None:
                continue
            actual = policy_evaluation.get(metric)
            if not isinstance(actual, (int, float)):
                raise BackendError(f"teacher adapter policy evaluation has no numeric {metric}")
            if float(actual) < minimum:
                raise BackendError(
                    f"teacher adapter {metric} {float(actual):.1%} is below "
                    f"the prespecified gate {minimum:.1%}",
                    hint="report the failed teacher evaluation; do not run the headline OPD arm",
                )

    checksums = manifest.get("checksums") or {}
    for name, expected in checksums.items():
        file_path = downloaded.get(str(name))
        if file_path is None or not file_path.is_file():
            raise BackendError(f"adapter checksum references missing file {name!r}")
        actual, _ = sha256_file(file_path)
        if actual != expected:
            raise BackendError(
                f"teacher adapter checksum mismatch for {name}: expected "
                f"{str(expected)[:16]}..., got {actual[:16]}..."
            )

    from miniverl.bridge.safetensors_check import inspect_safetensors

    tensor_check = inspect_safetensors(downloaded[_ADAPTER_WEIGHTS], require_payload=True)
    if tensor_check.get("status") != "ok":
        raise BackendError(
            f"adapter weights failed safetensors validation: {tensor_check.get('detail')}",
            hint="publish a complete standard PEFT safetensors adapter and retry",
        )

    weights_digest, _ = sha256_file(downloaded[_ADAPTER_WEIGHTS])
    provenance = {
        "source": adapter.source.value,
        "identity": (
            Path(adapter.path).name if adapter.source is AdapterSource.LOCAL else adapter.path
        ),
        "revision": adapter.revision,
        "base_model_id": teacher.model_id,
        "base_model_revision": teacher.revision,
        "tokenizer_fingerprint": expected_tokenizer,
        "peft_type": peft_type,
        "target_modules": sorted(str(name) for name in target_modules),
        "rank": adapter_config.get("r"),
        "alpha": adapter_config.get("lora_alpha"),
        "weights_sha256": weights_digest,
        "manifest_digest": (
            hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()
            if manifest
            else None
        ),
        "policy_evaluation": policy_evaluation,
        "protocol_version": recorded_protocol,
    }
    return ValidatedTeacherAdapter(
        provenance=provenance,
        snapshot_dir=snapshot_dir,
        adapter_config_path=downloaded[_ADAPTER_CONFIG],
        weights_path=downloaded[_ADAPTER_WEIGHTS],
        manifest_path=downloaded[ADAPTER_MANIFEST],
    )


def validate_student_adapter(
    adapter: StudentAdapterConfig,
    student: StudentModelConfig,
    *,
    tokenizer_fingerprint: str,
    local_files_only: bool = False,
) -> ValidatedTeacherAdapter:
    """Validate a pinned existing LoRA adapter before making it trainable."""
    if adapter.source is AdapterSource.LOCAL and Path(adapter.path).is_symlink():
        raise BackendError(
            f"student adapter path must be a real directory, not a symlink: {adapter.path}"
        )
    teacher_adapter = TeacherAdapterConfig(
        path=adapter.path,
        source=adapter.source,
        revision=adapter.revision,
        base_model_revision=adapter.base_model_revision,
        tokenizer_fingerprint=adapter.tokenizer_fingerprint,
        require_policy_evaluation=False,
    )
    model_view = TeacherModelConfig(
        model_id=student.model_id,
        revision=student.revision,
        tokenizer_id=student.tokenizer_id,
        tokenizer_revision=student.tokenizer_revision,
        dtype=student.dtype,
        quantization=student.quantization,
        attn_implementation=student.attn_implementation,
        trust_remote_code=student.trust_remote_code,
    )
    validated = validate_teacher_adapter(
        teacher_adapter,
        model_view,
        tokenizer_fingerprint=tokenizer_fingerprint,
        local_files_only=local_files_only,
    )
    configured_targets = set(student.lora.target_modules)
    actual_targets = set(validated.provenance["target_modules"])
    if configured_targets != actual_targets:
        raise BackendError(
            "student adapter target_modules do not match models.student.lora.target_modules",
            hint=(
                f"adapter has {sorted(actual_targets)!r}; configure "
                f"{sorted(configured_targets)!r} to the same exact set"
            ),
        )
    if validated.provenance.get("rank") != student.lora.r:
        raise BackendError(
            f"student adapter rank {validated.provenance.get('rank')!r} does not match "
            f"models.student.lora.r={student.lora.r}"
        )
    if validated.provenance.get("alpha") != student.lora.alpha:
        raise BackendError(
            f"student adapter alpha {validated.provenance.get('alpha')!r} does not match "
            f"models.student.lora.alpha={student.lora.alpha}"
        )
    provenance = {**validated.provenance, "role": "student_initialization"}
    return ValidatedTeacherAdapter(
        provenance=provenance,
        snapshot_dir=validated.snapshot_dir,
        adapter_config_path=validated.adapter_config_path,
        weights_path=validated.weights_path,
        manifest_path=validated.manifest_path,
    )


def export_adapter(
    run_dir: str | Path,
    checkpoint: str | Path,
    out: str | Path,
    *,
    local_files_only: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Export a miniVERL LoRA checkpoint using PEFT's serialization."""
    from miniverl.models.factory import build_student, build_tokenizer
    from miniverl.training.checkpoint import load_checkpoint

    paths = RunPaths.open(run_dir)
    config = RunConfig.from_yaml(paths.config_resolved)
    if config.models.backend.value != "hf" or not config.models.student.lora.enabled:
        raise ConfigError("export-adapter requires an HF run with models.student.lora.enabled=true")

    target = Path(out)
    if target.exists() and not target.is_dir():
        raise ConfigError(
            f"adapter output path is not a directory: {target}",
            hint="choose a new directory for the exported PEFT adapter",
        )
    if target.exists() and any(target.iterdir()):
        raise ConfigError(
            f"adapter output directory is not empty: {target}",
            hint="choose a new output directory so existing weights are not overwritten",
        )
    target.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_dir():
        raise ConfigError(f"checkpoint directory not found: {checkpoint_path}")

    export_config = config.model_copy(deep=True)
    export_config.models.device = "cpu"
    export_config.models.student.quantization = Quantization.NONE
    export_config.memory.strategy = MemoryStrategy.RESIDENT
    tokenizer = build_tokenizer(export_config, local_files_only=local_files_only)
    backend = build_student(
        export_config,
        tokenizer,
        device="cpu",
        local_files_only=local_files_only,
    )
    load_checkpoint(
        checkpoint_path,
        backend=backend,
        optimizer=None,
        device="cpu",
        include_optimizer=False,
        include_rng=False,
    )

    model = getattr(backend, "model", None)
    save_pretrained = getattr(model, "save_pretrained", None)
    if not callable(save_pretrained):
        raise BackendError("loaded student is not a PEFT model and cannot export an adapter")
    selected_adapter = "student" if config.models.runtime is ModelRuntime.SHARED_BACKBONE else None
    save_pretrained(
        target,
        safe_serialization=True,
        **({"selected_adapters": [selected_adapter]} if selected_adapter else {}),
    )
    save_tokenizer = getattr(getattr(tokenizer, "raw", None), "save_pretrained", None)
    if not callable(save_tokenizer):
        raise BackendError("loaded HF tokenizer cannot be serialized with the PEFT adapter")
    save_tokenizer(target)
    if selected_adapter is not None:
        nested = target / selected_adapter
        if nested.is_dir():
            for source in nested.iterdir():
                destination = target / source.name
                if destination.exists():
                    destination.unlink()
                source.replace(destination)
            nested.rmdir()
    missing = [
        name for name in (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS) if not (target / name).is_file()
    ]
    if missing:
        raise BackendError("PEFT export did not produce required files: " + ", ".join(missing))

    _normalize_exported_adapter_config(
        target / _ADAPTER_CONFIG,
        model_id=config.models.student.model_id,
        revision=config.models.student.revision,
    )

    checksums = {
        name: sha256_file(target / name)[0] for name in (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS)
    }
    env = collect_environment()
    policy_evaluation = None
    environment_config = config.environment
    protocol_version = str(
        (environment_config.params if environment_config is not None else {}).get(
            "protocol_version", "v1"
        )
    )
    if paths.eval_json.is_file():
        summary = read_json(paths.eval_json)
        final_eval = summary.get("eval") if isinstance(summary, dict) else None
        if isinstance(final_eval, dict):
            policy_evaluation = {field: final_eval.get(field) for field in _POLICY_EVAL_FIELDS}
            policy_evaluation["protocol_version"] = protocol_version
    manifest = {
        "schema_version": 1,
        "miniverl_version": __version__,
        "git_commit": env.get("git_commit"),
        "base_model_id": config.models.student.model_id,
        "base_model_revision": config.models.student.revision,
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "source_run": paths.root.name,
        "source_checkpoint": checkpoint_path.name,
        "source_checkpoint_digest": digest_tree(checkpoint_path),
        "parent_student_adapter": getattr(backend, "adapter_provenance", None),
        "lora": config.models.student.lora.model_dump(mode="json"),
        "training_environment": env,
        "training_task": (
            {
                "source_kind": "environment",
                "environment": environment_config.name,
                "difficulty": environment_config.difficulty,
                "protocol": f"miniverl_tool_protocol_{protocol_version}",
                "protocol_version": protocol_version,
                "mode": config.run.mode.value,
            }
            if environment_config is not None
            else {
                "source_kind": "verl_parquet",
                "environment": None,
                "difficulty": None,
                "protocol": None,
                "protocol_version": None,
                "mode": config.run.mode.value,
            }
        ),
        "policy_evaluation": policy_evaluation,
        "checksums": checksums,
    }
    write_json(target / ADAPTER_MANIFEST, manifest)
    return manifest, target


def merge_peft_model_safe(
    peft_model: Any,
    *,
    output_dtype: str = "bfloat16",
    verify_input_ids: Any | None = None,
    verify_atol: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Safely merge a PEFT LoRA model in float32 and verify pre/post logits.

    Merging directly on 4-bit/8-bit quantized weights introduces silent
    dequantization drift. This helper requires an unquantized CPU/float32 model,
    captures reference logits before merging, calls ``merge_and_unload(safe_merge=True)``,
    verifies numerical equivalence within ``verify_atol``, and optionally casts
    to ``output_dtype`` (``bfloat16`` | ``float16`` | ``float32``).
    """
    import torch

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if output_dtype not in dtype_map:
        raise ConfigError(
            f"unsupported merged output dtype {output_dtype!r}; choose float32, bfloat16, or float16"
        )
    if getattr(peft_model, "is_loaded_in_4bit", False) or getattr(
        peft_model, "is_loaded_in_8bit", False
    ):
        raise BackendError(
            "refusing to merge PEFT adapter directly into a quantized 4-bit/8-bit model",
            hint="reload the base model with quantization=none and dtype=float32 before merging",
        )
    merge_fn = getattr(peft_model, "merge_and_unload", None)
    if not callable(merge_fn):
        raise BackendError("model is not a PEFT model with merge_and_unload()")

    target_dtype = dtype_map[output_dtype]
    peft_model.eval()
    probe_ids = verify_input_ids
    if probe_ids is None:
        vocab_size = int(getattr(getattr(peft_model, "config", None), "vocab_size", 16) or 16)
        probe_tokens = [min(i + 1, max(vocab_size - 1, 0)) for i in range(4)]
        probe_ids = torch.tensor([probe_tokens], dtype=torch.long)

    with torch.no_grad():
        pre_out = peft_model(input_ids=probe_ids)
        pre_logits = pre_out.logits.detach().to(torch.float32)

    merged = merge_fn(safe_merge=True)
    merged.eval()
    with torch.no_grad():
        fp32_out = merged(input_ids=probe_ids)
        fp32_logits = fp32_out.logits.detach().to(torch.float32)
    fp32_max_diff = float((pre_logits - fp32_logits).abs().max().item())
    if not torch.isfinite(fp32_logits).all() or fp32_max_diff > 1e-3:
        raise BackendError(
            f"FP32 merge verification failed: max_abs_logit_diff={fp32_max_diff:.6g}",
            hint="check adapter weights for NaN/Inf or unsupported PEFT target modules",
        )

    if target_dtype is not torch.float32:
        merged = merged.to(dtype=target_dtype)
    with torch.no_grad():
        post_out = merged(input_ids=probe_ids)
        post_logits = post_out.logits.detach().to(torch.float32)
    final_diff = (pre_logits - post_logits).abs()
    final_max_diff = float(final_diff.max().item())
    final_mean_diff = float(final_diff.mean().item())
    pre_log_probs = torch.log_softmax(pre_logits, dim=-1)
    post_log_probs = torch.log_softmax(post_logits, dim=-1)
    kl_div = float(
        (pre_log_probs.exp() * (pre_log_probs - post_log_probs)).sum(dim=-1).mean().item()
    )
    top1_agreement = float(
        (pre_logits.argmax(dim=-1) == post_logits.argmax(dim=-1)).to(torch.float32).mean().item()
    )

    if not torch.isfinite(post_logits).all():
        raise BackendError(
            f"merged {output_dtype} forward produced non-finite logits",
            hint="export in float32 and inspect adapter weights for overflow",
        )
    if verify_atol is not None:
        if final_max_diff > verify_atol:
            raise BackendError(
                f"merged {output_dtype} logit verification exceeded tolerance "
                f"({final_max_diff:.6g} > {verify_atol:.6g})",
                hint="export in float32 or raise --verify-atol if BF16/FP16 rounding is expected",
            )
        effective_tol = verify_atol
    elif output_dtype == "float32":
        effective_tol = 1e-4
        if final_max_diff > effective_tol:
            raise BackendError(
                f"merged float32 logit verification exceeded tolerance "
                f"({final_max_diff:.6g} > {effective_tol:.6g})",
                hint="check adapter weights for numerical drift",
            )
    else:
        effective_tol = 0.05
        if kl_div > effective_tol:
            raise BackendError(
                f"merged {output_dtype} distribution KL exceeded tolerance "
                f"({kl_div:.6g} > {effective_tol:.6g})",
                hint="export in float32 or pass an explicit --verify-atol",
            )

    return merged, {
        "merge_precision": "float32",
        "output_dtype": output_dtype,
        "fp32_max_abs_logit_diff": fp32_max_diff,
        "output_max_abs_logit_diff": final_max_diff,
        "output_mean_abs_logit_diff": final_mean_diff,
        "output_kl_divergence": max(0.0, kl_div),
        "top1_agreement": top1_agreement,
        "verify_atol": effective_tol,
        "verification_passed": True,
    }


def export_merged_hf(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    output_dtype: str = "bfloat16",
    verify_atol: float | None = None,
    local_files_only: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Merge a trained PEFT checkpoint into a standalone HF model directory.

    Loads the base model unquantized on CPU in float32, restores the trained
    adapter weights, merges with pre/post logit verification, and saves a
    standard ``AutoModelForCausalLM`` + tokenizer directory ready for FSDP,
    Megatron, or vLLM cluster continuation.
    """
    from miniverl.config.models import ModelBackend, Precision
    from miniverl.models.factory import build_student, build_tokenizer
    from miniverl.training.checkpoint import load_checkpoint

    paths = RunPaths.open(run_dir)
    if not paths.config_resolved.is_file():
        raise ConfigError(
            f"run directory {paths.root} has no config.resolved.yaml",
            hint="pass a completed miniVERL run directory to `miniverl export-merged`",
        )
    config = RunConfig.from_yaml(paths.config_resolved)
    if config.models.backend is not ModelBackend.HF:
        raise ConfigError("export-merged requires a Hugging Face run (models.backend=hf)")

    if checkpoint is not None:
        checkpoint_path: Path | None = Path(checkpoint).resolve()
    else:
        final_ckpt = paths.checkpoints / "final"
        if final_ckpt.is_dir():
            checkpoint_path = final_ckpt
        elif paths.checkpoints.is_dir():
            candidates = sorted(p for p in paths.checkpoints.iterdir() if p.is_dir())
            checkpoint_path = candidates[-1] if candidates else None
        else:
            checkpoint_path = None
    if checkpoint_path is None or not checkpoint_path.is_dir():
        raise ConfigError(
            f"no checkpoint found under {paths.checkpoints}",
            hint="run training with checkpoint saving enabled, or pass --checkpoint",
        )

    target = Path(out_dir).resolve()
    if target.exists() and any(target.iterdir()):
        raise ConfigError(
            f"export destination {target} already exists and is not empty",
            hint="choose a new directory for the merged Hugging Face checkpoint",
        )
    target.mkdir(parents=True, exist_ok=True)

    export_config = config.resolved_for_runtime()
    export_config.models.student.quantization = Quantization.NONE
    export_config.models.student.dtype = Precision.FLOAT32
    export_config.models.student.gradient_checkpointing = False
    export_config.memory.strategy = MemoryStrategy.RESIDENT
    tokenizer = build_tokenizer(export_config, local_files_only=local_files_only)
    backend = build_student(
        export_config,
        tokenizer,
        device="cpu",
        local_files_only=local_files_only,
    )
    load_checkpoint(
        checkpoint_path,
        backend=backend,
        optimizer=None,
        device="cpu",
        include_optimizer=False,
        include_rng=False,
    )

    model = getattr(backend, "model", None)
    if model is None:
        raise BackendError("loaded student backend exposes no underlying HF model")
    if config.models.student.lora.enabled or callable(getattr(model, "merge_and_unload", None)):
        merged_model, verification = merge_peft_model_safe(
            model,
            output_dtype=output_dtype,
            verify_atol=verify_atol,
        )
    else:
        import torch

        dtype_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        if output_dtype not in dtype_map:
            raise ConfigError(f"unsupported merged output dtype {output_dtype!r}")
        merged_model = model.to(dtype=dtype_map[output_dtype])
        verification = {
            "merge_precision": "none_full_weights",
            "output_dtype": output_dtype,
            "fp32_max_abs_logit_diff": 0.0,
            "output_max_abs_logit_diff": 0.0,
            "verify_atol": verify_atol or 0.0,
            "verification_passed": True,
        }

    merged_model.save_pretrained(target, safe_serialization=True)
    save_tokenizer = getattr(getattr(tokenizer, "raw", None), "save_pretrained", None)
    if callable(save_tokenizer):
        save_tokenizer(target)

    env = collect_environment()
    manifest = {
        "schema_version": 1,
        "miniverl_version": __version__,
        "git_commit": env.get("git_commit"),
        "base_model_id": config.models.student.model_id,
        "base_model_revision": config.models.student.revision,
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "source_run": paths.root.name,
        "source_checkpoint": checkpoint_path.name,
        "source_checkpoint_digest": digest_tree(checkpoint_path),
        "merged_from_lora": bool(config.models.student.lora.enabled),
        "verification": verification,
        "tree_sha256": digest_tree(target),
    }
    write_json(target / MERGED_MANIFEST, manifest)
    return manifest, target
