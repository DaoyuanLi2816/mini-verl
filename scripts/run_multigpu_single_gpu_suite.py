"""Run isolated single-GPU PPO, GRPO and OPD verification across GPU tiers.

This script exercises miniVERL's real single-GPU workflows (native Hydra v5
PPO/GRPO, native QLoRA GRPO, and v0.8 OPD) with exact checkpoint-resume parity
checks across consumer, workstation/cloud and datacenter NVIDIA GPUs (for
example Tesla T4, NVIDIA L4 and NVIDIA A100).

Every workload runs in its own clean Python subprocess so peak CUDA allocated
and reserved memory are measured without allocator carry-over from prior runs.
The output JSON contains only portable hardware/software provenance and
measured systems metrics (no local user paths or credentials).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from miniverl import __version__
from miniverl.bridge.direct_v5 import PROFILE as HYDRA_PROFILE
from miniverl.bridge.hydra import compose_verl
from miniverl.bridge.hydra_examples import qualification_overrides
from miniverl.bridge.opd_plan import build_immutable_opd_plan, write_immutable_opd_plan
from miniverl.bridge.opd_runtime import build_system_plan
from miniverl.bridge.opd_v08 import load_verl_opd_v08_source
from miniverl.doctor import run_doctor
from miniverl.utils.runs import read_json, read_jsonl, write_json_atomic

REVISIONS: dict[str, str] = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}

OPD_BUILTIN = "builtin:qwen3-0.6b-1.7b-opd"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _journal_digest(path: Path) -> str:
    if path.name != "rewards.jsonl":
        return _sha256(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("duration_ms", None)
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _driver_version() -> str:
    try:
        return (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            .stdout.splitlines()[0]
            .strip()
        )
    except (FileNotFoundError, IndexError, OSError, subprocess.SubprocessError):
        return "unavailable"


def _git_head(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return "unknown"


def _miniverl_exe() -> str:
    sibling = Path(sys.executable).with_name("miniverl.exe" if os.name == "nt" else "miniverl")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("miniverl")
    if found:
        return found
    raise FileNotFoundError("could not locate miniverl executable")


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(
        PYTHONUTF8="1",
        MINIVERL_LOG_LEVEL="WARNING",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def _run_cli(work: Path, *words: str, as_json: bool = True, timeout: int = 1800) -> Any:
    command = [_miniverl_exe(), *words, *(["--json"] if as_json else [])]
    proc = subprocess.run(
        command,
        cwd=work,
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed (rc={proc.returncode}): {' '.join(words)}\n"
            f"STDOUT: {proc.stdout[-2000:]}\nSTDERR: {proc.stderr[-3000:]}"
        )
    return json.loads(proc.stdout) if as_json else proc.stdout


def _write_opd_dataset(path: Path, rows: int = 16) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    prompts = [
        "Explain why immutable revisions help reproduce a model run.",
        "State one reason to inspect a compatibility report before execution.",
        "Describe one benefit of a checksummed training artifact.",
        "Name one safe response to a CUDA out-of-memory error.",
        "Explain token-mean loss aggregation in one sentence.",
        "State one limitation of a single-GPU runtime.",
        "Explain why a teacher target cache needs policy-version provenance.",
        "Describe the difference between a logical and physical batch.",
    ]
    records = [
        {
            "prompt": [
                {"role": "system", "content": "Answer clearly and briefly."},
                {
                    "role": "user",
                    "content": f"Workload item {idx + 1:02d}: {prompts[idx % len(prompts)]}",
                },
            ],
            "data_source": "miniverl_multigpu_workload",
            "ability": "short_answer",
            "extra_info": {"workload_item": idx + 1},
        }
        for idx in range(rows)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), path)
    return {"rows": rows, "sha256": _sha256(path)}


def _override_replace(overrides: list[str], replacements: dict[str, str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in overrides:
        key, sep, _ = item.partition("=")
        if sep and key in replacements:
            result.append(f"{key}={replacements[key]}")
            seen.add(key)
        else:
            result.append(item)
    for key, val in replacements.items():
        if key not in seen:
            result.append(f"{key}={val}")
    return result


def _run_hydra_rl_case(
    *,
    work: Path,
    case_id: str,
    algorithm: str,
    model_id: str,
    grad_ckpt: bool = False,
    verify_handoff: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    revision = REVISIONS[model_id]
    replacements: dict[str, str] = {
        "actor_rollout_ref.model.path": model_id,
    }
    if grad_ckpt:
        replacements["actor_rollout_ref.model.enable_gradient_checkpointing"] = "true"
    if algorithm == "ppo":
        replacements["critic.model.path"] = model_id
        if grad_ckpt:
            replacements["critic.model.enable_gradient_checkpointing"] = "true"
    overrides = _override_replace(qualification_overrides(algorithm), replacements)
    prefix = [
        "run",
        "--verl-config-name",
        "ppo_trainer",
        "--bind",
        "reward.provider=target_length",
        "--bind",
        "sampling.max_attempted_groups=64",
        "--bind",
        f"actor.revision={revision}",
    ]
    if algorithm == "ppo":
        prefix += ["--bind", f"critic.revision={revision}"]

    dry = _run_cli(work, *prefix, "--dry-run", *overrides)
    if dry.get("semantic_status") != "accepted" or dry.get("profile") != HYDRA_PROFILE:
        raise RuntimeError(f"Hydra dry-run rejected: {dry.get('rejections')}")

    run_rel = f"runs/{case_id}"
    train_started = time.perf_counter()
    _run_cli(work, *prefix, "--output", "runs", "--run-id", case_id, *overrides)
    train_seconds = time.perf_counter() - train_started
    summary = _run_cli(work, "inspect", run_rel)

    root = work / run_rel
    final = root / "checkpoints" / "final"
    before_tensors = {p.name: _sha256(p) for p in sorted(final.glob("*.safetensors"))}
    before_journals = {
        name: _journal_digest(root / name)
        for name in ("trajectories.jsonl", "rewards.jsonl", "advantages.jsonl")
    }

    resume_started = time.perf_counter()
    _run_cli(work, *prefix, "--resume-from", f"{run_rel}/checkpoints/step-000002", *overrides)
    resume_seconds = time.perf_counter() - resume_started
    resumed_summary = _run_cli(work, "inspect", run_rel)
    after_tensors = {p.name: _sha256(p) for p in sorted(final.glob("*.safetensors"))}
    after_journals = {
        name: _journal_digest(root / name)
        for name in ("trajectories.jsonl", "rewards.jsonl", "advantages.jsonl")
    }
    exact_tensor_resume = bool(before_tensors) and before_tensors == after_tensors
    exact_journal_resume = before_journals == after_journals

    handoff_verdict: str | None = None
    if verify_handoff:
        _run_cli(work, "export-adapter", "--run", run_rel, "--out", f"{run_rel}/model")
        _run_cli(
            work,
            "export-verl",
            "--run",
            run_rel,
            "--target-verl",
            "v0.9.0",
            "--out",
            f"handoff-{case_id}",
        )
        bridge_doc = _run_cli(work, "bridge", "doctor", f"handoff-{case_id}")
        handoff_verdict = bridge_doc.get("verdict")

    manifest = read_json(root / "manifest.json")
    models_info = manifest.get("models") or {}
    actor_caps = (models_info.get("student") or {}).get("capabilities") or {}
    critic_caps = (models_info.get("critic") or {}).get("capabilities") or {}
    metrics = read_jsonl(root / "metrics.jsonl")
    rl_updates = [m for m in metrics if m.get("phase") == "rl"]
    critic_updates = [m for m in metrics if m.get("phase") == "critic"]
    gen_tokens = sum(int((m.get("rollouts") or {}).get("generated_tokens") or 0) for m in metrics)
    mem_rows = [m.get("memory") or {} for m in metrics if m.get("memory")]
    peak_alloc = max(
        (float(r.get("peak_allocated_gib") or 0.0) for r in mem_rows),
        default=0.0,
    )
    peak_res = float(summary["memory"]["peak_reserved_gib"])

    # Clean up large checkpoint files after hashing so Colab disk stays spacious.
    shutil.rmtree(root, ignore_errors=True)
    if verify_handoff:
        shutil.rmtree(work / f"handoff-{case_id}", ignore_errors=True)

    return {
        "case_id": case_id,
        "status": "passed" if (exact_tensor_resume and exact_journal_resume) else "failed",
        "workflow": f"hydra_{algorithm}",
        "profile": HYDRA_PROFILE,
        "algorithm": algorithm,
        "model_id": model_id,
        "model_revision": revision,
        "quantization": "none",
        "gradient_checkpointing": grad_ckpt,
        "resolved_actor_dtype": actor_caps.get("dtype"),
        "resolved_critic_dtype": critic_caps.get("dtype") if algorithm == "ppo" else None,
        "actor_trainable_params": actor_caps.get("num_trainable_parameters"),
        "actor_updates": resumed_summary["updates"]["actor_records"],
        "critic_updates": resumed_summary["updates"]["critic_records"],
        "generated_tokens": gen_tokens,
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_res, 4),
        "oom_retries": int((manifest.get("memory_plan") or {}).get("oom_retries_used") or 0),
        "memory_strategy": (manifest.get("memory_plan") or {}).get("strategy"),
        "train_seconds": round(train_seconds, 2),
        "resume_seconds": round(resume_seconds, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "median_actor_update_seconds": (
            round(float(statistics.median(float(m["seconds"]) for m in rl_updates)), 4)
            if rl_updates
            else None
        ),
        "median_critic_update_seconds": (
            round(float(statistics.median(float(m["seconds"]) for m in critic_updates)), 4)
            if critic_updates
            else None
        ),
        "exact_tensor_resume": exact_tensor_resume,
        "exact_semantic_journal_resume": exact_journal_resume,
        "handoff_verdict": handoff_verdict,
        "tensor_hashes": after_tensors,
    }


def _worker_run_native_qlora_grpo(payload_path: Path) -> None:
    """Isolated subprocess entrypoint for native NF4 QLoRA GRPO + exact resume."""
    import torch
    import yaml

    from miniverl.bridge.direct_v5 import build_native
    from miniverl.config import RunConfig
    from miniverl.trainer import OPDTrainer

    cfg_req = read_json(payload_path)
    work = Path(cfg_req["work"])
    case_id = cfg_req["case_id"]
    model_id = cfg_req["model_id"]
    revision = REVISIONS[model_id]
    overrides = _override_replace(
        qualification_overrides("grpo"),
        {
            "actor_rollout_ref.model.path": model_id,
            "actor_rollout_ref.model.enable_gradient_checkpointing": "true",
            "data.train_files": f"[{(work / 'data' / 'rl-prompts.parquet').resolve().as_posix()}]",
            "data.val_files": f"[{(work / 'data' / 'rl-prompts.parquet').resolve().as_posix()}]",
        },
    )
    composed = compose_verl(config_name="ppo_trainer", overrides=overrides)
    source = yaml.safe_load(composed.resolved_yaml)
    source.setdefault("miniverl", {}).setdefault("reward", {})["provider"] = "target_length"
    source["miniverl"].setdefault("actor", {})["revision"] = revision
    source["miniverl"].setdefault("v5", {})["max_attempted_groups"] = 64

    native_dict = build_native(source, cycles=2)
    native_dict["models"]["student"]["quantization"] = "nf4"
    native_dict["models"]["student"]["gradient_checkpointing"] = True
    native_dict["train"]["optimizer"] = "adamw8bit"
    native_dict["memory"]["strategy"] = "resident"
    native = RunConfig.model_validate(native_dict)

    runs_dir = work / "runs"
    t0 = time.perf_counter()
    trainer = OPDTrainer.from_config(native, output_dir=runs_dir, run_id=case_id)
    with trainer:
        result = trainer.train()
    train_seconds = time.perf_counter() - t0
    root = result.run_dir
    final = root / "checkpoints" / "final"
    before_tensors = {p.name: _sha256(p) for p in sorted(final.glob("*.safetensors"))}
    before_journals = {
        name: _journal_digest(root / name)
        for name in ("trajectories.jsonl", "rewards.jsonl", "advantages.jsonl")
    }
    manifest = read_json(root / "manifest.json")
    metrics = read_jsonl(root / "metrics.jsonl")
    mem_rows = [m.get("memory") or {} for m in metrics if m.get("memory")]
    peak_alloc = max(
        [float(r.get("peak_allocated_gib") or 0.0) for r in mem_rows]
        + [torch.cuda.max_memory_allocated() / (1024**3)]
    )
    peak_res = max(
        [float(r.get("peak_reserved_gib") or 0.0) for r in mem_rows]
        + [torch.cuda.max_memory_reserved() / (1024**3)]
    )
    del trainer
    torch.cuda.empty_cache()

    t1 = time.perf_counter()
    resumed = OPDTrainer.from_config(
        native,
        output_dir=runs_dir,
        run_id=case_id,
        resume_from=root / "checkpoints" / "step-000002",
    )
    with resumed:
        resumed.train()
    resume_seconds = time.perf_counter() - t1

    after_tensors = {p.name: _sha256(p) for p in sorted(final.glob("*.safetensors"))}
    after_journals = {
        name: _journal_digest(root / name)
        for name in ("trajectories.jsonl", "rewards.jsonl", "advantages.jsonl")
    }
    actor_caps = ((manifest.get("models") or {}).get("student") or {}).get("capabilities") or {}
    rl_updates = [m for m in metrics if m.get("phase") == "rl"]
    out = {
        "case_id": case_id,
        "status": (
            "passed"
            if (
                bool(before_tensors)
                and before_tensors == after_tensors
                and before_journals == after_journals
            )
            else "failed"
        ),
        "workflow": "native_qlora_grpo",
        "profile": "native_rl_qlora",
        "algorithm": "grpo",
        "model_id": model_id,
        "model_revision": revision,
        "quantization": "nf4",
        "gradient_checkpointing": True,
        "resolved_actor_dtype": actor_caps.get("dtype"),
        "resolved_critic_dtype": None,
        "actor_trainable_params": actor_caps.get("num_trainable_parameters"),
        "actor_updates": len(rl_updates),
        "critic_updates": 0,
        "peak_allocated_gib": round(float(peak_alloc), 4),
        "peak_reserved_gib": round(float(peak_res), 4),
        "oom_retries": int((manifest.get("memory_plan") or {}).get("oom_retries_used") or 0),
        "memory_strategy": (manifest.get("memory_plan") or {}).get("strategy"),
        "train_seconds": round(train_seconds, 2),
        "resume_seconds": round(resume_seconds, 2),
        "total_seconds": round(train_seconds + resume_seconds, 2),
        "median_actor_update_seconds": (
            round(float(statistics.median(float(m["seconds"]) for m in rl_updates)), 4)
            if rl_updates
            else None
        ),
        "exact_tensor_resume": bool(before_tensors) and before_tensors == after_tensors,
        "exact_semantic_journal_resume": before_journals == after_journals,
        "tensor_hashes": after_tensors,
    }
    shutil.rmtree(root, ignore_errors=True)
    write_json_atomic(Path(cfg_req["result_path"]), out)


def _worker_run_opd(payload_path: Path) -> None:
    """Isolated subprocess entrypoint for v0.8 OPD + exact resume."""
    import torch

    from miniverl.config import RunConfig
    from miniverl.trainer import OPDTrainer

    cfg_req = read_json(payload_path)
    work = Path(cfg_req["work"])
    case_id = cfg_req["case_id"]
    student_id = cfg_req["student_id"]
    teacher_id = cfg_req["teacher_id"]
    quantization = cfg_req["quantization"]
    updates = int(cfg_req.get("updates", 4))
    interrupt_after = int(cfg_req.get("interrupt_after", 2))
    vram_gib = float(cfg_req["vram_gib"])
    dataset = work / "data" / "opd-prompts.parquet"

    overrides = [
        f'data.train_files=["{dataset.resolve().as_posix()}"]',
        "data.train_batch_size=2",
        "data.max_prompt_length=128",
        "data.max_response_length=32",
        f"actor_rollout_ref.model.path={student_id}",
        "actor_rollout_ref.actor.ppo_mini_batch_size=2",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=512",
        "actor_rollout_ref.rollout.max_model_len=160",
        "actor_rollout_ref.rollout.max_num_batched_tokens=512",
        "actor_rollout_ref.rollout.max_num_seqs=2",
        f"distillation.teacher_models.teacher_model.model_path={teacher_id}",
        "distillation.teacher_models.teacher_model.inference.dtype=auto",
        "distillation.teacher_models.teacher_model.inference.max_model_len=160",
        "distillation.distillation_loss.topk=32",
        f"trainer.experiment_name={case_id}",
        f"trainer.save_freq={interrupt_after}",
        f"trainer.total_training_steps={updates}",
        f"miniverl.student_revision={REVISIONS[student_id]}",
        f"miniverl.teacher_revision={REVISIONS[teacher_id]}",
        "miniverl.actor_runtime.dtype=auto",
        f"miniverl.actor_runtime.quantization={quantization}",
        f"miniverl.teacher_runtime.quantization={quantization}",
        f"miniverl.memory.vram_limit_gib={round(vram_gib, 1)}",
        "miniverl.batching.rollout_batch_size=2",
        "miniverl.batching.teacher_score_batch_size=2",
        "miniverl.batching.update_trajectory_batch_size=1",
    ]
    compiled = load_verl_opd_v08_source(
        OPD_BUILTIN, overrides=overrides, accept_local_reinterpretations=True
    )
    system = build_system_plan(compiled)
    plan = build_immutable_opd_plan(compiled, source=OPD_BUILTIN, system_plan=system)
    write_immutable_opd_plan(work / f"{case_id}-plan.json", plan)
    native = RunConfig.model_validate(plan.resolved_native_config)

    runs_dir = work / "runs"
    t0 = time.perf_counter()
    uninterrupted = OPDTrainer.from_config(native, output_dir=runs_dir, run_id=f"{case_id}-full")
    with uninterrupted:
        full_result = uninterrupted.train()
    train_seconds = time.perf_counter() - t0
    full_root = full_result.run_dir
    manifest = read_json(full_root / "manifest.json")
    metrics = read_jsonl(full_root / "metrics.jsonl")
    mem_rows = [m.get("memory") or {} for m in metrics if m.get("memory")]
    peak_alloc = max(
        [float(r.get("peak_allocated_gib") or 0.0) for r in mem_rows]
        + [torch.cuda.max_memory_allocated() / (1024**3)]
    )
    peak_res = max(
        [float(r.get("peak_reserved_gib") or 0.0) for r in mem_rows]
        + [torch.cuda.max_memory_reserved() / (1024**3)]
    )
    full_final = full_root / "checkpoints" / "final"
    full_tensors = {p.name: _sha256(p) for p in sorted(full_final.glob("*.safetensors"))}
    full_traj_sha = _sha256(full_root / "trajectories.jsonl")
    del uninterrupted
    torch.cuda.empty_cache()

    t1 = time.perf_counter()
    first = OPDTrainer.from_config(native, output_dir=runs_dir, run_id=f"{case_id}-resumed")
    with first:
        for cycle in range(interrupt_after):
            first.cycle = cycle
            first._run_cycle()
        first.save_checkpoint(name="interrupt")
    del first
    torch.cuda.empty_cache()

    second = OPDTrainer.from_config(native, resume=runs_dir / f"{case_id}-resumed")
    with second:
        resumed_result = second.train()
    resume_seconds = time.perf_counter() - t1

    res_root = resumed_result.run_dir
    res_final = res_root / "checkpoints" / "final"
    res_tensors = {p.name: _sha256(p) for p in sorted(res_final.glob("*.safetensors"))}
    res_traj_sha = _sha256(res_root / "trajectories.jsonl")
    exact_tensor_resume = bool(full_tensors) and full_tensors == res_tensors
    exact_traj_resume = full_traj_sha == res_traj_sha

    models_info = manifest.get("models") or {}
    student_caps = (models_info.get("student") or {}).get("capabilities") or {}
    teacher_caps = (models_info.get("teacher") or {}).get("capabilities") or {}
    cycle_rows = [m for m in metrics if m.get("phase") == "opd_cycle"]
    update_rows = [m for m in metrics if m.get("phase") == "opd"]
    out = {
        "case_id": case_id,
        "status": "passed" if (exact_tensor_resume and exact_traj_resume) else "failed",
        "workflow": "opd_forward_kl_topk",
        "profile": "verl-opd-v0.8-single-gpu-v1",
        "algorithm": "opd_forward_kl_topk",
        "student_model_id": student_id,
        "student_revision": REVISIONS[student_id],
        "teacher_model_id": teacher_id,
        "teacher_revision": REVISIONS[teacher_id],
        "quantization": quantization,
        "resolved_student_dtype": student_caps.get("dtype"),
        "resolved_teacher_dtype": teacher_caps.get("dtype"),
        "actor_updates": len(update_rows),
        "peak_allocated_gib": round(float(peak_alloc), 4),
        "peak_reserved_gib": round(float(peak_res), 4),
        "oom_retries": int((manifest.get("memory_plan") or {}).get("oom_retries_used") or 0),
        "memory_strategy": (manifest.get("memory_plan") or {}).get("strategy"),
        "train_seconds": round(train_seconds, 2),
        "resume_seconds": round(resume_seconds, 2),
        "total_seconds": round(train_seconds + resume_seconds, 2),
        "median_rollout_seconds": (
            round(float(statistics.median(float(m["rollout_seconds"]) for m in cycle_rows)), 4)
            if cycle_rows
            else None
        ),
        "median_teacher_scoring_seconds": (
            round(
                float(statistics.median(float(m["teacher_scoring_seconds"]) for m in cycle_rows)), 4
            )
            if cycle_rows
            else None
        ),
        "median_update_seconds": (
            round(float(statistics.median(float(m["seconds"]) for m in update_rows)), 4)
            if update_rows
            else None
        ),
        "exact_tensor_resume": exact_tensor_resume,
        "exact_trajectory_resume": exact_traj_resume,
        "tensor_hashes": full_tensors,
    }
    shutil.rmtree(full_root, ignore_errors=True)
    shutil.rmtree(res_root, ignore_errors=True)
    write_json_atomic(Path(cfg_req["result_path"]), out)


def _spawn_worker(
    work: Path, mode: str, payload: dict[str, Any], timeout: int = 1800
) -> dict[str, Any]:
    req_path = work / f"req-{payload['case_id']}.json"
    res_path = work / f"res-{payload['case_id']}.json"
    payload = {**payload, "work": str(work), "result_path": str(res_path)}
    write_json_atomic(req_path, payload)
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode",
            mode,
            "--worker-payload",
            str(req_path),
        ],
        cwd=work,
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    if proc.returncode != 0 or not res_path.is_file():
        raise RuntimeError(
            f"Worker {mode}/{payload['case_id']} failed (rc={proc.returncode})\n"
            f"STDOUT: {proc.stdout[-2000:]}\nSTDERR: {proc.stderr[-3000:]}"
        )
    return read_json(res_path)


def _select_profile(requested: str, vram_gib: float) -> str:
    if requested != "auto":
        return requested
    if vram_gib >= 36.0:
        return "a100"
    if vram_gib >= 20.0:
        return "l4"
    return "t4"


def _build_cases(profile: str, vram_gib: float) -> list[dict[str, Any]]:
    base: list[dict[str, Any]] = [
        {
            "kind": "hydra_rl",
            "case_id": "hydra_ppo_qwen3_0.6b",
            "algorithm": "ppo",
            "model_id": "Qwen/Qwen3-0.6B",
            "grad_ckpt": False,
            "verify_handoff": True,
        },
        {
            "kind": "hydra_rl",
            "case_id": "hydra_grpo_qwen3_0.6b",
            "algorithm": "grpo",
            "model_id": "Qwen/Qwen3-0.6B",
            "grad_ckpt": False,
            "verify_handoff": True,
        },
        {
            "kind": "opd",
            "case_id": "opd_qwen3_0.6b_1.7b_nf4",
            "student_id": "Qwen/Qwen3-0.6B",
            "teacher_id": "Qwen/Qwen3-1.7B",
            "quantization": "nf4",
            "updates": 4,
            "interrupt_after": 2,
            "vram_gib": vram_gib,
        },
    ]
    if profile == "t4":
        base.append(
            {
                "kind": "native_qlora_grpo",
                "case_id": "native_grpo_qwen2.5_3b_nf4",
                "model_id": "Qwen/Qwen2.5-3B-Instruct",
            }
        )
    elif profile == "l4":
        base.extend(
            [
                {
                    "kind": "hydra_rl",
                    "case_id": "hydra_ppo_qwen2.5_3b_bf16",
                    "algorithm": "ppo",
                    "model_id": "Qwen/Qwen2.5-3B-Instruct",
                    "grad_ckpt": True,
                    "verify_handoff": False,
                },
                {
                    "kind": "native_qlora_grpo",
                    "case_id": "native_grpo_qwen2.5_7b_nf4",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                },
            ]
        )
    elif profile == "a100":
        base.extend(
            [
                {
                    "kind": "hydra_rl",
                    "case_id": "hydra_grpo_qwen2.5_7b_bf16",
                    "algorithm": "grpo",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "grad_ckpt": True,
                    "verify_handoff": False,
                },
                {
                    "kind": "hydra_rl",
                    "case_id": "hydra_ppo_qwen2.5_7b_bf16",
                    "algorithm": "ppo",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "grad_ckpt": True,
                    "verify_handoff": False,
                },
                {
                    "kind": "opd",
                    "case_id": "opd_qwen2.5_3b_7b_bf16",
                    "student_id": "Qwen/Qwen2.5-3B-Instruct",
                    "teacher_id": "Qwen/Qwen2.5-7B-Instruct",
                    "quantization": "none",
                    "updates": 4,
                    "interrupt_after": 2,
                    "vram_gib": vram_gib,
                },
            ]
        )
    else:
        raise ValueError(f"unknown profile: {profile}")
    return base


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["auto", "t4", "l4", "a100"], default="auto")
    parser.add_argument("--work", type=Path, default=Path("/tmp/miniverl_multigpu_work"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/miniverl_multigpu_result.json"))
    parser.add_argument("--print-b64", action="store_true")
    parser.add_argument("--worker-mode", choices=["native_qlora_grpo", "opd"], default=None)
    parser.add_argument("--worker-payload", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_mode is not None:
        assert args.worker_payload is not None
        if args.worker_mode == "native_qlora_grpo":
            _worker_run_native_qlora_grpo(args.worker_payload)
        else:
            _worker_run_opd(args.worker_payload)
        return 0

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    work = args.work.resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    doctor_report = run_doctor(work / "doctor-probe").to_dict()
    caps = doctor_report["capabilities"]
    vram_gib = float(caps["gpu_total_memory_gib"])
    native_bf16 = bool(caps["bf16_supported"])
    profile = _select_profile(args.profile, vram_gib)

    # Strip any local filesystem path from doctor report checks for portable output.
    portable_checks = [
        {
            "name": c["name"],
            "status": c["status"],
            "detail": (
                "writable"
                if c["name"] == "output directory"
                else (__version__ if c["name"] == "miniverl" else c["detail"])
            ),
            "hint": c["hint"],
        }
        for c in doctor_report["checks"]
    ]

    _run_cli(
        work,
        "data",
        "sample",
        "--reward-profile",
        "target-length",
        "--rows",
        "8",
        "--out",
        "data/rl-prompts.parquet",
        as_json=False,
    )
    _write_opd_dataset(work / "data" / "opd-prompts.parquet", rows=16)

    repo_root = Path(__file__).resolve().parents[1]
    suite_started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for spec in _build_cases(profile, vram_gib):
        case_id = spec["case_id"]
        print(f"=== Running {profile}/{case_id} ===", flush=True)
        try:
            if spec["kind"] == "hydra_rl":
                row = _run_hydra_rl_case(
                    work=work,
                    case_id=case_id,
                    algorithm=spec["algorithm"],
                    model_id=spec["model_id"],
                    grad_ckpt=bool(spec["grad_ckpt"]),
                    verify_handoff=bool(spec["verify_handoff"]),
                )
            elif spec["kind"] == "native_qlora_grpo":
                row = _spawn_worker(work, "native_qlora_grpo", spec)
            else:
                row = _spawn_worker(work, "opd", spec)
        except Exception as exc:
            row = {
                "case_id": case_id,
                "status": "failed",
                "error": str(exc)[-2000:],
            }
        print(
            f"--- Done {case_id}: status={row.get('status')} "
            f"peak_res={row.get('peak_reserved_gib')} GiB "
            f"dtype={row.get('resolved_actor_dtype') or row.get('resolved_student_dtype')} "
            f"secs={row.get('total_seconds')} ---",
            flush=True,
        )
        results.append(row)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "miniverl_multigpu_single_gpu_suite",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile_tier": profile,
        "miniverl_version": __version__,
        "git_commit": _git_head(repo_root),
        "environment": {
            "gpu_name": caps["gpu_name"],
            "gpu_total_memory_gib": vram_gib,
            "gpu_capability": caps["gpu_capability"],
            "gpu_count": int(caps["gpu_count"]),
            "native_bf16_supported": native_bf16,
            "driver_version": _driver_version(),
            "torch": _pkg_version("torch"),
            "torch_cuda": caps.get("torch_cuda_version"),
            "transformers": _pkg_version("transformers"),
            "peft": _pkg_version("peft"),
            "accelerate": _pkg_version("accelerate"),
            "bitsandbytes": _pkg_version("bitsandbytes"),
            "hydra_core": _pkg_version("hydra-core"),
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        },
        "doctor": {
            "verdict": doctor_report["verdict"],
            "checks": portable_checks,
        },
        "suite_seconds": round(time.perf_counter() - suite_started, 2),
        "cases_passed": sum(1 for r in results if r.get("status") == "passed"),
        "cases_total": len(results),
        "cases": results,
        "scientific_scope": (
            "Bounded single-GPU systems verification (peak VRAM, native precision resolution, "
            "throughput, exact checkpoint-resume parity, and scale-out bundle checks). "
            "No task-quality or distributed-execution claim."
        ),
    }
    write_json_atomic(args.output, payload)
    print(
        f"SUITE COMPLETE [{profile}]: {payload['cases_passed']}/{payload['cases_total']} passed "
        f"in {payload['suite_seconds']}s -> {args.output}",
        flush=True,
    )
    if args.print_b64:
        raw = gzip.compress(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"))
        b64 = base64.b64encode(raw).decode("ascii")
        print(f"===MV_MULTIGPU_B64_BEGIN:{profile}.json.gz===", flush=True)
        for idx in range(0, len(b64), 120):
            print(b64[idx : idx + 120], flush=True)
        print("===MV_MULTIGPU_B64_END===", flush=True)
    return 0 if payload["cases_passed"] == payload["cases_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
