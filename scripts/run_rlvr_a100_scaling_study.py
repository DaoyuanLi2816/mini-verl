#!/usr/bin/env python3
"""Reproducible single-GPU A100-80GB Countdown RLVR quality-scaling study for miniVERL.

Trains ``Qwen/Qwen2.5-3B-Instruct`` (BF16 LoRA r=32) on deterministic 4-number Countdown
arithmetic tasks (TinyZero / DeepSeek-R1-Zero canonical RLVR benchmark) across three
matched single-GPU arms:
  1. ``grpo``      — standard GRPO (symmetric clip 0.2 / 0.2)
  2. ``dr_grpo``   — Dr.GRPO (length-unbiased advantage / loss normalization)
  3. ``dapo_gspo`` — DAPO (clip-higher 0.2 / 0.28 + soft overlong shaping) + GSPO

Evaluates held-out greedy (T=0) exact-match Pass@1 on 200 unseen Countdown-4 test
problems at step 0 and intermediate checkpoints, archives full per-step training curves,
and runs real ``export-merged`` + ``scale-out`` verification on the best trained arm.
"""

from __future__ import annotations

import argparse
import gc
import json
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
from miniverl.environments.countdown import CountdownEnvironment
from miniverl.models.adapter_io import export_merged_hf
from miniverl.rewards.models import (
    RewardComponent,
    RewardProviderIdentity,
    RewardRequest,
    RewardResult,
    RewardStatus,
)
from miniverl.rewards.rlvr import countdown_compute_score
from miniverl.trainer import OPDTrainer
from miniverl.training.checkpoint import load_checkpoint

SYSTEM_PROMPT = (
    "You are a careful math problem solver. Use each given number exactly once "
    "with +, -, *, / and parentheses to reach the target number. "
    "First show your step-by-step trials and arithmetic checks inside <think>...</think> tags, "
    "then give ONLY the final arithmetic expression inside <answer>...</answer> tags. "
    "Example format:\n"
    "<think>Try (6 + 4) * 3 = 10 * 3 = 30. Matches target 30 using 6, 4, 3.</think>\n"
    "<answer>(6 + 4) * 3</answer>"
)


def _parse_countdown_gt(gt: Any, extra: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    if isinstance(gt, str) and gt.startswith("{"):
        try:
            parsed = json.loads(gt)
            if isinstance(parsed, dict) and "numbers" in parsed and "target" in parsed:
                return parsed, extra or {}
        except json.JSONDecodeError:
            pass
    return gt, extra or {}


class CountdownRewardProvider:
    """Deterministic Countdown RLVR reward provider wrapping ``countdown_compute_score``."""

    def __init__(self, *, format_score: float = 0.1) -> None:
        self._format_score = format_score
        self._identity = RewardProviderIdentity(
            name="countdown_rlvr",
            version="countdown-rlvr-v2",
            config_digest="0" * 64,
            deterministic=True,
        )

    @property
    def identity(self) -> RewardProviderIdentity:
        return self._identity

    def score(self, request: RewardRequest) -> RewardResult:
        t0 = time.perf_counter()
        raw_gt = request.ground_truth
        if raw_gt is None and isinstance(request.reward_model, dict):
            raw_gt = request.reward_model.get("ground_truth")
        extra = request.extra_info if isinstance(request.extra_info, dict) else {}
        gt, extra_clean = _parse_countdown_gt(raw_gt, extra)
        val = countdown_compute_score(
            request.data_source or "countdown",
            request.response_text,
            gt,
            extra_info=extra_clean,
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


def prepare_countdown_parquet(
    work_dir: Path,
    *,
    train_size: int,
    test_size: int,
    difficulty: str,
    seed: int,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Generate deterministic disjoint Countdown train/test Parquet splits."""
    env = CountdownEnvironment()

    def _rows(count: int, split: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in range(count):
            if difficulty == "mixed":
                # 50% 3-number (easy, [2,15]) + 50% 4-number (medium, [2,30])
                row_diff = "easy" if (idx % 2 == 0) else "medium"
            else:
                row_diff = difficulty
            task = env.generate_task(idx, seed, difficulty=row_diff, split=split)
            nums = [int(x) for x in task.metadata["numbers"]]
            target = int(task.metadata["target"])
            gt_json = json.dumps({"target": target, "numbers": nums}, sort_keys=True)
            out.append(
                {
                    "data_source": "countdown",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task.prompt},
                    ],
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": gt_json},
                    "extra_info": {
                        "split": split,
                        "index": idx,
                        "difficulty": row_diff,
                        "n_numbers": len(nums),
                        "numbers": nums,
                        "target": target,
                        "solution": str(task.metadata["solution"]),
                    },
                }
            )
        return out

    train_rows = _rows(train_size, "train")
    test_rows = _rows(test_size, "test")
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / f"countdown_{difficulty}_train.parquet"
    test_path = data_dir / f"countdown_{difficulty}_test.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), train_path)
    pq.write_table(pa.Table.from_pylist(test_rows), test_path)
    return train_path, test_path, test_rows


def evaluate_countdown_greedy(
    trainer: OPDTrainer,
    test_rows: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate greedy (T=0) exact-match Pass@1 on held-out Countdown test tasks."""
    tok = trainer.tokenizer
    backend = trainer.student
    was_training = bool(getattr(getattr(backend, "model", None), "training", False))
    backend.set_train(False)

    prompts_ids: list[list[int]] = []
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

    t0 = time.perf_counter()
    correct = 0
    formatted = 0
    total_tokens = 0
    by_n: dict[int, list[int]] = {}
    for start in range(0, len(prompts_ids), batch_size):
        chunk_ids = prompts_ids[start : start + batch_size]
        chunk_rows = test_rows[start : start + batch_size]
        outputs = backend.generate_batch_cached(
            chunk_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            seeds=[0] * len(chunk_ids),
            record_logprobs=False,
        )
        for out, row in zip(outputs, chunk_rows, strict=True):
            total_tokens += len(out.token_ids)
            gt, extra_clean = _parse_countdown_gt(
                row["reward_model"]["ground_truth"], row["extra_info"]
            )
            score = countdown_compute_score(
                "countdown",
                out.text,
                gt,
                extra_info=extra_clean,
                format_score=0.1,
            )
            n_nums = int(row["extra_info"].get("n_numbers", len(row["extra_info"]["numbers"])))
            by_n.setdefault(n_nums, []).append(1 if score >= 1.0 else 0)
            if score >= 1.0:
                correct += 1
                formatted += 1
            elif score >= 0.1:
                formatted += 1
    elapsed = time.perf_counter() - t0
    if was_training:
        backend.set_train(True)
    n = max(len(test_rows), 1)
    breakdown = {
        f"n{k}_accuracy": round(sum(v) / max(len(v), 1), 4) for k, v in sorted(by_n.items())
    }
    return {
        "n_eval": len(test_rows),
        "exact_match_count": correct,
        "exact_match_accuracy": round(correct / n, 4),
        "format_valid_rate": round(formatted / n, 4),
        "avg_response_tokens": round(total_tokens / n, 1),
        "eval_seconds": round(elapsed, 2),
        "eval_tokens_per_second": round(total_tokens / max(elapsed, 1e-6), 1),
        **breakdown,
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
    lora_r: int = 32,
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
            "memory_fraction": 0.45,
            "logprob_source": "hf_recompute",
            "mismatch_threshold": 0.1,
            "dtype": "auto",
            "allow_unpinned_version": True,
            "sleep_mode": True,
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
                "max_prompt_length": 256,
                "max_response_length": max_response_length,
                "truncation": "right",
                "shuffle": True,
                "seed": seed,
            },
            "rollout": {
                "backend": rollout_backend,
                "max_turns": 1,
                "max_new_tokens_per_turn": max_response_length,
                "max_total_tokens": 256 + max_response_length + 64,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 0,
                "record_logprobs": True,
                "samples_per_prompt": samples_per_prompt,
                "prompt_batch_size": prompt_batch_size,
                "max_padded_tokens": prompt_batch_size * (256 + max_response_length + 64),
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
                "chunk_size": 128,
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
                * (256 + max_response_length + 64),
                "learning_rate": learning_rate,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "lr_schedule": "cosine",
                "warmup_steps": max(2, cycles // 12),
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
                }
            )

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


def run_arm(
    *,
    arm_name: str,
    arm_spec: dict[str, Any],
    model_id: str,
    train_parquet: Path,
    test_parquet: Path,
    test_rows: list[dict[str, Any]],
    work_dir: Path,
    rollout_backend: str,
    cycles: int,
    eval_interval: int,
    prompts_per_cycle: int,
    samples_per_prompt: int,
    max_response_length: int,
    prompt_batch_size: int,
    trajectory_batch_size: int,
    learning_rate: float,
    lora_r: int,
    seed: int,
    shared_step0_eval: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Train one arm cleanly end-to-end and evaluate step-0, checkpoints, and final."""
    out_dir = work_dir / f"arm_{arm_name}"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    save_every = eval_interval if 0 < eval_interval < cycles else 0
    cfg = _build_rl_config(
        name=f"countdown-{arm_name}",
        model_id=model_id,
        train_parquet=train_parquet,
        test_parquet=test_parquet,
        output_dir=out_dir,
        algorithm=arm_spec["algorithm"],
        policy_loss_mode=arm_spec["policy_loss_mode"],
        rollout_backend=rollout_backend,
        cycles=cycles,
        prompts_per_cycle=prompts_per_cycle,
        samples_per_prompt=samples_per_prompt,
        max_response_length=max_response_length,
        prompt_batch_size=prompt_batch_size,
        trajectory_batch_size=trajectory_batch_size,
        learning_rate=learning_rate,
        clip_ratio_low=arm_spec.get("clip_ratio_low", 0.2),
        clip_ratio_high=arm_spec.get("clip_ratio_high", 0.2),
        overlong_buffer_len=arm_spec.get("overlong_buffer_len", 0),
        lora_r=lora_r,
        save_every_cycles=save_every,
        seed=seed,
    )

    eval_history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with OPDTrainer.from_config(cfg, reward_provider=CountdownRewardProvider()) as trainer:
        if shared_step0_eval is not None:
            base_eval = dict(shared_step0_eval)
        else:
            base_eval = evaluate_countdown_greedy(
                trainer, test_rows, max_new_tokens=max_response_length, batch_size=64
            )
        eval_history.append({"step": 0, **base_eval})
        print(
            f"[{arm_name}] step=0 held-out Countdown Pass@1="
            f"{base_eval['exact_match_accuracy'] * 100:.1f}% "
            f"({base_eval['exact_match_count']}/{base_eval['n_eval']}) | "
            f"fmt={base_eval['format_valid_rate'] * 100:.1f}%",
            flush=True,
        )

        result = trainer.train()
        final_step = int(result.global_step)
        final_eval = evaluate_countdown_greedy(
            trainer, test_rows, max_new_tokens=max_response_length, batch_size=64
        )
        eval_history.append({"step": final_step, **final_eval})
        print(
            f"[{arm_name}] step={final_step} held-out Countdown Pass@1="
            f"{final_eval['exact_match_accuracy'] * 100:.1f}% "
            f"({final_eval['exact_match_count']}/{final_eval['n_eval']}) | "
            f"avg_toks={final_eval['avg_response_tokens']}",
            flush=True,
        )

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
                mid_eval = evaluate_countdown_greedy(
                    trainer, test_rows, max_new_tokens=max_response_length, batch_size=64
                )
                eval_history.append({"step": step_num, **mid_eval})
                print(
                    f"[{arm_name}] step={step_num} ({ckpt_dir.name}) held-out Pass@1="
                    f"{mid_eval['exact_match_accuracy'] * 100:.1f}% "
                    f"({mid_eval['exact_match_count']}/{mid_eval['n_eval']})",
                    flush=True,
                )
        eval_history.sort(key=lambda row: int(row["step"]))

    wall = time.perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)
    peak_resv = round(torch.cuda.max_memory_reserved() / (1024.0**3), 3)
    curve = _extract_cycle_curve(run_dir)
    gc.collect()
    torch.cuda.empty_cache()

    return (
        {
            "arm": arm_name,
            "spec": arm_spec,
            "cycles": cycles,
            "total_rollouts": cycles * prompts_per_cycle * samples_per_prompt,
            "wall_seconds": round(wall, 2),
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_resv,
            "eval_history": eval_history,
            "initial_em": eval_history[0]["exact_match_accuracy"],
            "final_em": eval_history[-1]["exact_match_accuracy"],
            "em_delta_pp": round(
                (eval_history[-1]["exact_match_accuracy"] - eval_history[0]["exact_match_accuracy"])
                * 100.0,
                2,
            ),
            "train_curve": curve,
        },
        run_dir,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--difficulty", default="mixed", choices=["easy", "medium", "hard", "mixed"]
    )
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--cycles", type=int, default=120)
    parser.add_argument("--eval-interval", type=int, default=30)
    parser.add_argument("--prompts-per-cycle", type=int, default=8)
    parser.add_argument("--samples-per-prompt", type=int, default=8)
    parser.add_argument("--max-response-length", type=int, default=512)
    parser.add_argument("--prompt-batch-size", type=int, default=64)
    parser.add_argument("--trajectory-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--rollout-backend", default="hf_cached", choices=["hf_cached", "vllm"])
    parser.add_argument("--arms", nargs="*", default=["grpo", "dr_grpo", "dapo_gspo"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/miniverl_a100_scaling"))
    parser.add_argument(
        "--out", type=Path, default=Path("/content/miniverl_rlvr_a100_scaling.json")
    )
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    _, total_b = torch.cuda.mem_get_info(0)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    train_pq, test_pq, test_rows = prepare_countdown_parquet(
        args.work_dir,
        train_size=args.train_size,
        test_size=args.test_size,
        difficulty=args.difficulty,
        seed=args.seed,
    )

    arm_specs: dict[str, dict[str, Any]] = {
        "grpo": {
            "algorithm": "grpo",
            "policy_loss_mode": "vanilla",
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "overlong_buffer_len": 0,
        },
        "dr_grpo": {
            "algorithm": "dr_grpo",
            "policy_loss_mode": "vanilla",
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "overlong_buffer_len": 0,
        },
        "dapo_gspo": {
            "algorithm": "dapo",
            "policy_loss_mode": "gspo",
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.28,
            "overlong_buffer_len": 128,
        },
    }

    report: dict[str, Any] = {
        "schema_version": 1,
        "study": "mini-verl-a100-countdown-rlvr-scaling-v1",
        "hardware": {
            "gpu_name": props.name,
            "vram_gib": round(total_b / (1024.0**3), 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "torch_version": torch.__version__,
        },
        "setup": {
            "model_id": args.model,
            "task": f"countdown_{args.difficulty}",
            "train_size": args.train_size,
            "test_size": args.test_size,
            "cycles": args.cycles,
            "eval_interval": args.eval_interval,
            "prompts_per_cycle": args.prompts_per_cycle,
            "samples_per_prompt": args.samples_per_prompt,
            "rollouts_per_cycle": args.prompts_per_cycle * args.samples_per_prompt,
            "max_response_length": args.max_response_length,
            "learning_rate": args.lr,
            "lora_r": args.lora_r,
            "rollout_backend": args.rollout_backend,
            "seed": args.seed,
        },
        "arms": {},
    }

    shared_step0: dict[str, Any] | None = None
    best_arm: str | None = None
    best_em = -1.0
    best_run_dir: Path | None = None

    for arm_name in args.arms:
        arm_result, run_dir = run_arm(
            arm_name=arm_name,
            arm_spec=arm_specs[arm_name],
            model_id=args.model,
            train_parquet=train_pq,
            test_parquet=test_pq,
            test_rows=test_rows,
            work_dir=args.work_dir,
            rollout_backend=args.rollout_backend,
            cycles=args.cycles,
            eval_interval=args.eval_interval,
            prompts_per_cycle=args.prompts_per_cycle,
            samples_per_prompt=args.samples_per_prompt,
            max_response_length=args.max_response_length,
            prompt_batch_size=args.prompt_batch_size,
            trajectory_batch_size=args.trajectory_batch_size,
            learning_rate=args.lr,
            lora_r=args.lora_r,
            seed=args.seed,
            shared_step0_eval=shared_step0,
        )
        if shared_step0 is None:
            shared_step0 = {k: v for k, v in arm_result["eval_history"][0].items() if k != "step"}
            report["baseline_eval"] = shared_step0
        report["arms"][arm_name] = arm_result
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if arm_result["final_em"] > best_em:
            best_em = arm_result["final_em"]
            best_arm = arm_name
            best_run_dir = run_dir

    if best_arm and best_run_dir is not None:
        merged_dir = args.work_dir / f"merged_{best_arm}"
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        manifest, _ = export_merged_hf(best_run_dir, merged_dir, output_dtype="bfloat16")
        scale_dir = args.work_dir / f"scaleout_{best_arm}"
        if scale_dir.exists():
            shutil.rmtree(scale_dir)
        scale_report = generate_scaleout_bundle(
            out=scale_dir,
            run=best_run_dir,
            gpus_per_node=8,
            nodes=1,
            tensor_parallel=2,
            strategy="fsdp2",
            rollout_engine="vllm",
            target_verl="v0.10.0",
            model_path=str(merged_dir),
            custom_reward_path="src/miniverl/rewards/rlvr.py",
            custom_reward_name="countdown_compute_score",
        )
        report["best_arm_artifacts"] = {
            "best_arm": best_arm,
            "best_final_em": best_em,
            "export_merged_verification": manifest["verification"],
            "scaleout_bundle_summary": {
                "target_verl": scale_report["target_verl"],
                "total_gpus": scale_report["cluster_target"]["total_gpus"],
                "preserved_policy_loss_mode": scale_report["preserved_semantics"][
                    "actor_rollout_ref.actor.policy_loss.loss_mode"
                ],
                "script_generated": (scale_dir / "run_verl_cluster.sh").is_file(),
            },
        }
        shutil.rmtree(merged_dir, ignore_errors=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"STUDY COMPLETE: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
