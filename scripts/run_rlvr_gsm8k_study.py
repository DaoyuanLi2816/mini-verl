#!/usr/bin/env python3
"""Reproducible single-GPU GSM8K RLVR + vLLM RL rollout study for miniVERL v0.18.

Runs on one CUDA GPU (tested on Colab A100 / L4) and writes verified JSON results:
1. Part A: Managed localhost vLLM RL rollout (with sleep mode + HF actor recomputation
   + ``rollout_logprobs_mismatch`` diagnostics) vs ``hf_cached`` RL throughput & peak VRAM,
   plus chunked ``selected_token_log_probs`` peak memory verification.
2. Part B: Matched single-GPU GSM8K RLVR convergence study comparing GRPO, Dr.GRPO,
   and DAPO+GSPO on ``Qwen/Qwen2.5-1.5B-Instruct`` with held-out greedy GSM8K accuracy
   at step 0 and checkpoints, followed by real ``export-merged`` logit verification
   and ``miniverl scale-out`` cluster bundle generation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from miniverl.algorithms.contract import ADVANTAGE_IMPLEMENTATION_VERSION
from miniverl.bridge.scaleout import generate_scaleout_bundle
from miniverl.config.models import RunConfig
from miniverl.models.adapter_io import export_merged_hf
from miniverl.rewards.models import (
    RewardComponent,
    RewardProviderIdentity,
    RewardRequest,
    RewardResult,
    RewardStatus,
)
from miniverl.rewards.rlvr import extract_gsm8k_answer, gsm8k_compute_score
from miniverl.trainer import OPDTrainer

SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, and give "
    "your final numeric answer on the last line in the format: #### <number>"
)


class GSM8KRewardProvider:
    """Deterministic GSM8K RLVR reward provider wrapping ``gsm8k_compute_score``."""

    def __init__(self, *, format_score: float = 0.1) -> None:
        self._format_score = format_score
        self._identity = RewardProviderIdentity(
            name="gsm8k_rlvr",
            version="gsm8k-rlvr-v1",
            config_digest="0" * 64,
            deterministic=True,
        )

    @property
    def identity(self) -> RewardProviderIdentity:
        return self._identity

    def score(self, request: RewardRequest) -> RewardResult:
        t0 = time.perf_counter()
        gt = request.ground_truth
        if gt is None and isinstance(request.reward_model, dict):
            gt = request.reward_model.get("ground_truth")
        val = gsm8k_compute_score(
            request.data_source,
            request.response_text,
            gt,
            format_score=self._format_score,
        )
        exact = 1.0 if val >= 1.0 else 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RewardResult(
            trajectory_id=request.trajectory_id,
            prompt_group_id=request.prompt_group_id,
            sample_index=request.sample_index,
            samples_per_prompt=request.samples_per_prompt,
            input_digest=request.input_digest,
            provider=self.identity,
            status=RewardStatus.OK,
            raw_reward=float(val),
            components=[
                RewardComponent(name="exact_match", value=exact),
                RewardComponent(name="total_score", value=float(val)),
            ],
            detail=f"score={val:.2f}",
            duration_ms=elapsed_ms,
            deterministic=True,
        )


def prepare_gsm8k_parquet(
    work_dir: Path,
    *,
    train_limit: int,
    test_limit: int,
    seed: int,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Download openai/gsm8k and write verl-format train/test Parquet files."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    rng = random.Random(seed)
    train_indices = list(range(len(ds["train"])))
    rng.shuffle(train_indices)
    train_indices = train_indices[:train_limit]
    test_indices = list(range(min(test_limit, len(ds["test"]))))

    def _convert(split_ds: Any, indices: list[int], split_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in indices:
            ex = split_ds[int(idx)]
            gt = extract_gsm8k_answer(ex["answer"], strict=True)
            if gt is None:
                continue
            rows.append(
                {
                    "data_source": "openai/gsm8k",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": ex["question"].strip()},
                    ],
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": gt},
                    "extra_info": {"split": split_name, "index": int(idx), "ground_truth": gt},
                }
            )
        return rows

    train_rows = _convert(ds["train"], train_indices, "train")
    test_rows = _convert(ds["test"], test_indices, "test")
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "gsm8k_train.parquet"
    test_path = data_dir / "gsm8k_test.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), train_path)
    pq.write_table(pa.Table.from_pylist(test_rows), test_path)
    return train_path, test_path, test_rows


def evaluate_gsm8k_greedy(
    trainer: OPDTrainer,
    test_rows: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate exact-match accuracy on held-out GSM8K test prompts (greedy T=0)."""
    tok = trainer.tokenizer
    backend = trainer.student
    was_training = bool(getattr(getattr(backend, "model", None), "training", False))
    backend.set_train(False)
    prompts_ids: list[list[int]] = []
    ground_truths: list[str] = []
    raw_tok = getattr(tok, "raw", None)
    for row in test_rows:
        if raw_tok is not None and hasattr(raw_tok, "apply_chat_template"):
            rendered = raw_tok.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True
            )
            ids = list(raw_tok.encode(rendered, add_special_tokens=False))
        else:
            rendered = f"{SYSTEM_PROMPT}\n\n{row['prompt'][-1]['content']}\n"
            ids = list(tok.encode(rendered))
        prompts_ids.append(ids)
        ground_truths.append(str(row["reward_model"]["ground_truth"]))

    t0 = time.perf_counter()
    correct = 0
    formatted = 0
    total_tokens = 0
    for start in range(0, len(prompts_ids), batch_size):
        chunk_ids = prompts_ids[start : start + batch_size]
        chunk_gts = ground_truths[start : start + batch_size]
        outputs = backend.generate_batch_cached(
            chunk_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            seeds=[0] * len(chunk_ids),
            record_logprobs=False,
        )
        for out, gt in zip(outputs, chunk_gts, strict=True):
            total_tokens += len(out.token_ids)
            score = gsm8k_compute_score("openai/gsm8k", out.text, gt, format_score=0.1)
            if score >= 1.0:
                correct += 1
                formatted += 1
            elif score >= 0.1:
                formatted += 1
    elapsed = time.perf_counter() - t0
    if was_training:
        backend.set_train(True)
    n = max(len(test_rows), 1)
    return {
        "n_eval": len(test_rows),
        "exact_match_count": correct,
        "exact_match_accuracy": round(correct / n, 4),
        "format_valid_rate": round(formatted / n, 4),
        "avg_response_tokens": round(total_tokens / n, 1),
        "eval_seconds": round(elapsed, 2),
        "eval_tokens_per_second": round(total_tokens / max(elapsed, 1e-6), 1),
    }


def _build_rl_config(
    *,
    name: str,
    model_id: str,
    train_parquet: Path,
    test_parquet: Path,
    output_dir: Path,
    algorithm: str,
    policy_loss_mode: str,
    rollout_backend: str,
    cycles: int,
    prompts_per_cycle: int,
    samples_per_prompt: int,
    max_response_length: int,
    prompt_batch_size: int,
    trajectory_batch_size: int,
    learning_rate: float,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    overlong_buffer_len: int = 0,
    lora_r: int = 16,
    vllm_sleep_mode: bool = True,
    vllm_mem_frac: float = 0.45,
    save_every_cycles: int = 0,
    seed: int = 42,
) -> RunConfig:
    total_trajs = prompts_per_cycle * samples_per_prompt
    engine: dict[str, Any] = {}
    if rollout_backend == "vllm":
        engine = {
            "managed": True,
            "host": "127.0.0.1",
            "startup_timeout_seconds": 180.0,
            "request_timeout_seconds": 180.0,
            "memory_fraction": vllm_mem_frac,
            "logprob_source": "hf_recompute",
            "mismatch_threshold": 0.1,
            "dtype": "auto",
            "allow_unpinned_version": True,
            "sleep_mode": vllm_sleep_mode,
            "enforce_eager": True,
            "max_lora_rank": max(lora_r, 32),
            "offline": False,
        }
    return RunConfig.model_validate(
        {
            "run": {
                "name": name,
                "mode": "rl",
                "seed": seed,
                "output_dir": str(output_dir),
            },
            "models": {
                "backend": "hf",
                "device": "cuda",
                "student": {
                    "model_id": model_id,
                    "dtype": "auto",
                    "quantization": "none",
                    "gradient_checkpointing": True,
                    "lora": {
                        "enabled": True,
                        "r": lora_r,
                        "alpha": lora_r * 2,
                        "dropout": 0.0,
                        "target_modules": [
                            "q_proj",
                            "k_proj",
                            "v_proj",
                            "o_proj",
                            "gate_proj",
                            "up_proj",
                            "down_proj",
                        ],
                    },
                },
            },
            "source": {
                "kind": "verl_parquet",
                "train_files": [str(train_parquet)],
                "val_files": [str(test_parquet)],
                "use_task_rewards": True,
                "filter_overlong_prompts": True,
                "max_prompt_length": 384,
                "max_response_length": max_response_length,
                "truncation": "right",
                "shuffle": True,
                "seed": seed,
            },
            "rollout": {
                "backend": rollout_backend,
                "max_turns": 1,
                "max_new_tokens_per_turn": max_response_length,
                "max_total_tokens": 384 + max_response_length + 64,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 0,
                "record_logprobs": True,
                "samples_per_prompt": samples_per_prompt,
                "prompt_batch_size": prompt_batch_size,
                "max_padded_tokens": prompt_batch_size * (384 + max_response_length + 64),
                **({"engine": engine} if engine else {}),
            },
            "selection": {"selector": "all_model_tokens"},
            "loss": {
                "mode": "verl_rl_policy",
                "aggregation": "token-mean",
                "policy_loss_mode": policy_loss_mode,
                "clip_ratio": 0.2,
                "clip_ratio_low": clip_ratio_low,
                "clip_ratio_high": clip_ratio_high,
                "clip_ratio_c": 3.0,
                "chunk_size": 64,
            },
            "reward": {"enabled": True, "provider": "python_api"},
            "algorithm": {
                "name": algorithm,
                "implementation_version": ADVANTAGE_IMPLEMENTATION_VERSION,
                "kl_coef": 0.0,
                "actor_kl_coef": 0.0,
                "entropy_coeff": 0.0,
                "actor_ppo_epochs": 1,
                "overlong_buffer_len": overlong_buffer_len,
                "overlong_penalty_factor": 0.5,
            },
            "train": {
                "cycles": cycles,
                "rollouts_per_cycle": prompts_per_cycle,
                "gradient_accumulation_steps": total_trajs,
                "trajectory_batch_size": trajectory_batch_size,
                "max_update_padded_tokens": trajectory_batch_size
                * (384 + max_response_length + 64),
                "learning_rate": learning_rate,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "lr_schedule": "cosine",
                "warmup_steps": max(1, cycles // 10),
                "save_every_cycles": save_every_cycles,
                "eval_every_cycles": 0,
                "log_every_steps": 1,
            },
            "memory": {"strategy": "resident"},
            "eval": {"enabled": False, "baseline_enabled": False, "tasks": 1},
            "report": {"enabled": False},
        }
    )


def _extract_cycle_curve(run_dir: Path) -> list[dict[str, Any]]:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        return []
    steps: dict[int, dict[str, Any]] = {}
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        phase = str(row.get("phase") or "")
        step = int(row.get("step", row.get("global_optimizer_step", 0)))
        if phase in {"train", "rl", "opd", "sft", "offline_kd"}:
            steps.setdefault(step, {"step": step}).update(
                {
                    "loss": row.get("loss"),
                    "lr": row.get("lr"),
                    "grad_norm": row.get("grad_norm"),
                    "selected_positions": row.get("selected_positions"),
                    "train_tok_s": row.get("train_selected_tokens_per_second"),
                    "rl_metrics": row.get("rl_policy", row.get("verl_rl_policy")),
                    "peak_vram_gib": round(
                        float((row.get("memory") or {}).get("max_allocated_mb", 0.0)) / 1024.0, 3
                    ),
                }
            )
        elif phase == "cycle" or phase.endswith("_cycle"):
            roll = row.get("rollouts") or {}
            steps.setdefault(step, {"step": step}).update(
                {
                    "cycle": row.get("cycle"),
                    "cycle_seconds": row.get("seconds"),
                    "rollout_seconds": row.get("rollout_seconds"),
                    "generated_tokens": (row.get("grouped_rollouts") or {}).get("generated_tokens"),
                    "solve_rate": roll.get("success_rate"),
                    "rollout_execution": row.get("rollout_execution"),
                }
            )

    # Also compute exact mean reward per cycle from rewards.jsonl
    rewards_path = run_dir / "rewards.jsonl"
    if rewards_path.is_file():
        all_rewards = [
            json.loads(line)
            for line in rewards_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ordered_steps = sorted(s for s in steps if s >= 1)
        if ordered_steps and all_rewards:
            per_step = len(all_rewards) // len(ordered_steps)
            for idx, step in enumerate(ordered_steps):
                chunk = all_rewards[idx * per_step : (idx + 1) * per_step]
                if chunk:
                    vals = [float(r.get("raw_reward") or 0.0) for r in chunk]
                    exact = [1.0 if v >= 1.0 else 0.0 for v in vals]
                    steps[step]["mean_reward"] = round(sum(vals) / len(vals), 4)
                    steps[step]["train_exact_rate"] = round(sum(exact) / len(exact), 4)
    return [steps[k] for k in sorted(steps) if k >= 1]


def run_rollout_backend_comparison(
    *,
    model_id: str,
    train_parquet: Path,
    test_parquet: Path,
    work_dir: Path,
    samples_per_prompt: int,
    max_response_length: int,
    vllm_sleep_mode: bool,
    vllm_mem_frac: float,
) -> dict[str, Any]:
    """Compare hf_cached vs managed localhost vLLM RL rollout (2 cycles each)."""
    results: dict[str, Any] = {}
    for backend_name in ("hf_cached", "vllm"):
        out_dir = work_dir / f"speed_{backend_name}"
        cfg = _build_rl_config(
            name=f"speed-{backend_name}",
            model_id=model_id,
            train_parquet=train_parquet,
            test_parquet=test_parquet,
            output_dir=out_dir,
            algorithm="grpo",
            policy_loss_mode="vanilla",
            rollout_backend=backend_name,
            cycles=2,
            prompts_per_cycle=8,
            samples_per_prompt=samples_per_prompt,
            max_response_length=max_response_length,
            prompt_batch_size=32 if backend_name == "hf_cached" else 64,
            trajectory_batch_size=8,
            learning_rate=5e-6,
            vllm_sleep_mode=vllm_sleep_mode,
            vllm_mem_frac=vllm_mem_frac,
        )
        t0 = time.perf_counter()
        try:
            torch.cuda.reset_peak_memory_stats()
            with OPDTrainer.from_config(cfg, reward_provider=GSM8KRewardProvider()) as trainer:
                res = trainer.train()
            wall = time.perf_counter() - t0
            curve = _extract_cycle_curve(res.run_dir)
            total_gen_tok = sum(int(c.get("generated_tokens") or 0) for c in curve)
            rollout_secs = [float(c.get("rollout_seconds") or 0.0) for c in curve]
            steady_rollout_s = rollout_secs[-1] if len(rollout_secs) >= 2 else sum(rollout_secs)
            steady_gen_tok = int(curve[-1].get("generated_tokens") or 0) if curve else 0
            mismatch = None
            if curve:
                mismatch = (curve[-1].get("rollout_execution") or {}).get(
                    "rollout_logprobs_mismatch"
                )
            results[backend_name] = {
                "status": "ok",
                "wall_seconds": round(wall, 2),
                "cycles": curve,
                "total_generated_tokens": total_gen_tok,
                "cycle1_rollout_seconds": round(rollout_secs[0], 3) if rollout_secs else None,
                "steady_cycle_rollout_seconds": round(steady_rollout_s, 3),
                "steady_rollout_tokens_per_second": round(
                    steady_gen_tok / max(steady_rollout_s, 1e-6), 1
                ),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "rollout_logprobs_mismatch": mismatch,
            }
        except Exception as exc:
            print(f"[speed-{backend_name}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            results[backend_name] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    if (
        results.get("hf_cached", {}).get("status") == "ok"
        and results.get("vllm", {}).get("status") == "ok"
    ):
        hf_tps = results["hf_cached"]["steady_rollout_tokens_per_second"]
        vllm_tps = results["vllm"]["steady_rollout_tokens_per_second"]
        results["vllm_vs_hf_cached_speedup"] = round(vllm_tps / max(hf_tps, 1e-6), 2)
    return results


def load_existing_speed_benchmark(reuse_dir: Path) -> dict[str, Any]:
    """Parse already-completed Part A speed runs from ``reuse_dir``."""
    results: dict[str, Any] = {}
    for backend_name in ("hf_cached", "vllm"):
        base = reuse_dir / f"speed_{backend_name}"
        if not base.is_dir():
            continue
        run_dirs = sorted(
            p for p in base.iterdir() if p.is_dir() and (p / "metrics.jsonl").is_file()
        )
        if not run_dirs:
            continue
        run_dir = run_dirs[-1]
        curve = _extract_cycle_curve(run_dir)
        if not curve:
            continue
        total_gen_tok = sum(int(c.get("generated_tokens") or 0) for c in curve)
        rollout_secs = [float(c.get("rollout_seconds") or 0.0) for c in curve]
        steady_rollout_s = rollout_secs[-1] if len(rollout_secs) >= 2 else sum(rollout_secs)
        steady_gen_tok = int(curve[-1].get("generated_tokens") or 0)
        mismatch = (curve[-1].get("rollout_execution") or {}).get("rollout_logprobs_mismatch")
        peak_vram = max((float(c.get("peak_vram_gib") or 0.0) for c in curve), default=0.0)
        wall = sum(float(c.get("cycle_seconds") or 0.0) for c in curve)
        results[backend_name] = {
            "status": "ok",
            "reused_from": str(run_dir),
            "wall_seconds": round(wall, 2),
            "cycles": curve,
            "total_generated_tokens": total_gen_tok,
            "cycle1_rollout_seconds": round(rollout_secs[0], 3) if rollout_secs else None,
            "steady_cycle_rollout_seconds": round(steady_rollout_s, 3),
            "steady_rollout_tokens_per_second": round(
                steady_gen_tok / max(steady_rollout_s, 1e-6), 1
            ),
            "peak_vram_gib": round(peak_vram, 3),
            "rollout_logprobs_mismatch": mismatch,
        }
    if (
        results.get("hf_cached", {}).get("status") == "ok"
        and results.get("vllm", {}).get("status") == "ok"
    ):
        hf_tps = results["hf_cached"]["steady_rollout_tokens_per_second"]
        vllm_tps = results["vllm"]["steady_rollout_tokens_per_second"]
        results["vllm_vs_hf_cached_speedup"] = round(vllm_tps / max(hf_tps, 1e-6), 2)
    return results


def run_arm(
    *,
    arm_name: str,
    model_id: str,
    train_parquet: Path,
    test_parquet: Path,
    test_rows: list[dict[str, Any]],
    work_dir: Path,
    algorithm: str,
    policy_loss_mode: str,
    rollout_backend: str,
    cycles: int,
    eval_interval: int,
    prompts_per_cycle: int,
    samples_per_prompt: int,
    max_response_length: int,
    learning_rate: float,
    clip_ratio_low: float,
    clip_ratio_high: float,
    overlong_buffer_len: int,
    vllm_sleep_mode: bool,
    vllm_mem_frac: float,
    run_export_and_scaleout: bool = False,
    shared_step0_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one RLVR training arm with step-0, mid-point checkpoint, and final GSM8K eval."""
    from miniverl.training.checkpoint import load_checkpoint

    out_dir = work_dir / f"arm_{arm_name}"
    save_every = eval_interval if 0 < eval_interval < cycles else 0
    cfg = _build_rl_config(
        name=f"gsm8k-{arm_name}",
        model_id=model_id,
        train_parquet=train_parquet,
        test_parquet=test_parquet,
        output_dir=out_dir,
        algorithm=algorithm,
        policy_loss_mode=policy_loss_mode,
        rollout_backend=rollout_backend,
        cycles=cycles,
        prompts_per_cycle=prompts_per_cycle,
        samples_per_prompt=samples_per_prompt,
        max_response_length=max_response_length,
        prompt_batch_size=32 if rollout_backend == "hf_cached" else 64,
        trajectory_batch_size=8,
        learning_rate=learning_rate,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        overlong_buffer_len=overlong_buffer_len,
        vllm_sleep_mode=vllm_sleep_mode,
        vllm_mem_frac=vllm_mem_frac,
        save_every_cycles=save_every,
    )
    eval_history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with OPDTrainer.from_config(cfg, reward_provider=GSM8KRewardProvider()) as trainer:
        if shared_step0_eval is not None:
            base_eval = dict(shared_step0_eval)
        else:
            base_eval = evaluate_gsm8k_greedy(
                trainer, test_rows, max_new_tokens=max_response_length, batch_size=50
            )
        eval_history.append({"step": 0, **base_eval})
        print(
            f"[{arm_name}] step=0 held-out GSM8K EM={base_eval['exact_match_accuracy'] * 100:.1f}% "
            f"({base_eval['exact_match_count']}/{base_eval['n_eval']})",
            flush=True,
        )

        result = trainer.train()
        final_step = int(result.global_step)
        final_eval = evaluate_gsm8k_greedy(
            trainer, test_rows, max_new_tokens=max_response_length, batch_size=50
        )
        eval_history.append({"step": final_step, **final_eval})
        print(
            f"[{arm_name}] step={final_step} held-out GSM8K "
            f"EM={final_eval['exact_match_accuracy'] * 100:.1f}% "
            f"({final_eval['exact_match_count']}/{final_eval['n_eval']})",
            flush=True,
        )

        # Evaluate intermediate saved checkpoints cleanly without re-creating the trainer
        run_dir = trainer.paths.root
        ckpt_root = run_dir / "checkpoints"
        if ckpt_root.is_dir():
            for ckpt_dir in sorted(p for p in ckpt_root.iterdir() if p.is_dir()):
                if ckpt_dir.name == "final":
                    continue
                state_file = ckpt_dir / "state.json"
                if not state_file.is_file():
                    continue
                state = json.loads(state_file.read_text(encoding="utf-8"))
                step_num = int(state.get("global_step", 0))
                if step_num <= 0 or step_num == final_step:
                    continue
                load_checkpoint(
                    ckpt_dir,
                    backend=trainer.student,
                    optimizer=None,
                    device="cuda",
                    include_optimizer=False,
                    include_rng=False,
                )
                mid_eval = evaluate_gsm8k_greedy(
                    trainer, test_rows, max_new_tokens=max_response_length, batch_size=50
                )
                eval_history.append({"step": step_num, **mid_eval})
                print(
                    f"[{arm_name}] step={step_num} (ckpt {ckpt_dir.name}) held-out GSM8K "
                    f"EM={mid_eval['exact_match_accuracy'] * 100:.1f}% "
                    f"({mid_eval['exact_match_count']}/{mid_eval['n_eval']})",
                    flush=True,
                )
        eval_history.sort(key=lambda row: int(row["step"]))

    wall = time.perf_counter() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    curve = _extract_cycle_curve(run_dir)
    out: dict[str, Any] = {
        "arm": arm_name,
        "algorithm": algorithm,
        "policy_loss_mode": policy_loss_mode,
        "rollout_backend": rollout_backend,
        "cycles": cycles,
        "prompts_per_cycle": prompts_per_cycle,
        "samples_per_prompt": samples_per_prompt,
        "learning_rate": learning_rate,
        "clip_ratio_low": clip_ratio_low,
        "clip_ratio_high": clip_ratio_high,
        "overlong_buffer_len": overlong_buffer_len,
        "wall_seconds": round(wall, 2),
        "peak_vram_gib": peak_vram,
        "eval_history": eval_history,
        "initial_em": eval_history[0]["exact_match_accuracy"],
        "final_em": eval_history[-1]["exact_match_accuracy"],
        "em_delta_pp": round(
            (eval_history[-1]["exact_match_accuracy"] - eval_history[0]["exact_match_accuracy"])
            * 100.0,
            2,
        ),
        "train_curve": curve,
    }

    if run_export_and_scaleout:
        merged_dir = work_dir / f"merged_{arm_name}"
        manifest, _ = export_merged_hf(run_dir, merged_dir, output_dtype="bfloat16")
        scale_dir = work_dir / f"scaleout_{arm_name}"
        scale_report = generate_scaleout_bundle(
            out=scale_dir,
            run=run_dir,
            gpus_per_node=8,
            nodes=1,
            tensor_parallel=2,
            strategy="fsdp2",
            rollout_engine="vllm",
            target_verl="v0.10.0",
            model_path=str(merged_dir),
            custom_reward_path="src/miniverl/rewards/rlvr.py",
            custom_reward_name="gsm8k_compute_score",
        )
        out["export_merged_verification"] = manifest["verification"]
        out["scaleout_bundle_summary"] = {
            "target_verl": scale_report["target_verl"],
            "total_gpus": scale_report["cluster_target"]["total_gpus"],
            "preserved_policy_loss_mode": scale_report["preserved_semantics"][
                "actor_rollout_ref.actor.policy_loss.loss_mode"
            ],
            "script_generated": (scale_dir / "run_verl_cluster.sh").is_file(),
        }
        shutil.rmtree(merged_dir, ignore_errors=True)

    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-GPU GSM8K RLVR + vLLM study")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--prompts-per-cycle", type=int, default=8)
    parser.add_argument("--samples-per-prompt", type=int, default=8)
    parser.add_argument("--max-response-length", type=int, default=384)
    parser.add_argument("--train-limit", type=int, default=256)
    parser.add_argument("--test-limit", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--rollout-backend", default="hf_cached", choices=["hf_cached", "vllm"])
    parser.add_argument("--skip-speed-bench", action="store_true")
    parser.add_argument("--reuse-speed-dir", type=Path, default=None)
    parser.add_argument("--vllm-mem-frac", type=float, default=0.45)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/miniverl_rlvr_study"))
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"GPU: {gpu_name} ({gpu_vram_gib} GiB)", flush=True)

    train_pq, test_pq, test_rows = prepare_gsm8k_parquet(
        args.work_dir,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        seed=42,
    )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "gpu": gpu_name,
        "gpu_vram_gib": gpu_vram_gib,
        "model_id": args.model,
        "dataset": "openai/gsm8k",
        "train_prompts": args.train_limit,
        "eval_prompts": len(test_rows),
        "torch_version": torch.__version__,
    }

    if args.reuse_speed_dir is not None:
        print(
            f"=== Part A: Reusing completed speed benchmark from {args.reuse_speed_dir} ===",
            flush=True,
        )
        reused = load_existing_speed_benchmark(args.reuse_speed_dir)
        print(
            f"Reused Part A summary: hf_cached={reused.get('hf_cached', {}).get('steady_rollout_tokens_per_second')} tok/s, "
            f"vllm={reused.get('vllm', {}).get('steady_rollout_tokens_per_second')} tok/s, "
            f"speedup={reused.get('vllm_vs_hf_cached_speedup')}x",
            flush=True,
        )
        payload["rollout_backend_benchmark"] = reused
    elif not args.skip_speed_bench:
        print("=== Part A: Rollout backend benchmark (hf_cached vs vllm RL) ===", flush=True)
        payload["rollout_backend_benchmark"] = run_rollout_backend_comparison(
            model_id=args.model,
            train_parquet=train_pq,
            test_parquet=test_pq,
            work_dir=args.work_dir,
            samples_per_prompt=args.samples_per_prompt,
            max_response_length=args.max_response_length,
            vllm_sleep_mode=True,
            vllm_mem_frac=args.vllm_mem_frac,
        )

    # Pick fastest working rollout backend for Part B if user requested vllm
    chosen_backend = args.rollout_backend
    if (
        chosen_backend == "vllm"
        and payload.get("rollout_backend_benchmark", {}).get("vllm", {}).get("status") != "ok"
    ):
        print("vLLM unavailable/failed in Part A; falling back to hf_cached for Part B", flush=True)
        chosen_backend = "hf_cached"

    print(f"=== Part B: GSM8K RLVR arms (rollout={chosen_backend}) ===", flush=True)
    arms_spec = [
        ("grpo_vanilla", "grpo", "vanilla", 0.2, 0.2, 0, False),
        ("dr_grpo_vanilla", "dr_grpo", "vanilla", 0.2, 0.2, 0, False),
        ("dapo_gspo", "dapo", "gspo", 0.2, 0.28, 64, True),
    ]
    arms_out: dict[str, Any] = {}
    shared_step0: dict[str, Any] | None = None
    for arm_name, alg, pl_mode, c_lo, c_hi, ov_buf, do_export in arms_spec:
        arms_out[arm_name] = run_arm(
            arm_name=arm_name,
            model_id=args.model,
            train_parquet=train_pq,
            test_parquet=test_pq,
            test_rows=test_rows,
            work_dir=args.work_dir,
            algorithm=alg,
            policy_loss_mode=pl_mode,
            rollout_backend=chosen_backend,
            cycles=args.cycles,
            eval_interval=args.eval_interval,
            prompts_per_cycle=args.prompts_per_cycle,
            samples_per_prompt=args.samples_per_prompt,
            max_response_length=args.max_response_length,
            learning_rate=args.lr,
            clip_ratio_low=c_lo,
            clip_ratio_high=c_hi,
            overlong_buffer_len=ov_buf,
            vllm_sleep_mode=True,
            vllm_mem_frac=args.vllm_mem_frac,
            run_export_and_scaleout=do_export,
            shared_step0_eval=shared_step0,
        )
        if shared_step0 is None and arms_out[arm_name]["eval_history"]:
            shared_step0 = {
                k: v for k, v in arms_out[arm_name]["eval_history"][0].items() if k != "step"
            }
    payload["rlvr_arms"] = arms_out
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote verified RLVR study to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
