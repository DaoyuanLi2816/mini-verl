"""Single-GPU training orchestration for SFT, KD, OPD and verl-shaped RL.

The facade owns shared lifecycle, provenance and checkpoint concerns. Objective
work is delegated to target providers and to :class:`PPOPhaseRuntime`, which
coordinates independent actor and critic updates for PPO/GAE. On-policy modes
bind every trajectory and target to the exact policy version that produced it;
offline KD alone may reuse a frozen cache across policy versions.
"""

from __future__ import annotations

import gc
import hashlib
import random
import shutil
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from miniverl import __version__
from miniverl.agent.loop import RolloutRunner, RolloutStats
from miniverl.alignment.workflow import build_alignment_stage_plan
from miniverl.cache.store import TeacherCache
from miniverl.config.models import (
    LossAggregation,
    LossMode,
    MemoryStrategy,
    ModelBackend,
    ModelRuntime,
    OfflineKDTrajectorySource,
    OPDFreshness,
    Quantization,
    RewardProviderKind,
    RLAlgorithm,
    RunConfig,
    SourceKind,
    TeacherContextMode,
    TrainingMode,
    VerlParquetSourceConfig,
)
from miniverl.environments.base import Task, ToolEnvironment, make_splits
from miniverl.environments.registry import make_environment
from miniverl.errors import (
    BackendError,
    CheckpointError,
    ConfigError,
    GpuMemoryError,
    LifecycleError,
    MiniVerlError,
)
from miniverl.models.factory import (
    build_critic,
    build_shared_backends,
    build_student,
    build_teacher,
    build_tokenizer,
    resolve_device,
)
from miniverl.schemas.alignment import AlignmentMap
from miniverl.schemas.trajectory import (
    TRAJECTORY_SCHEMA_VERSION,
    SpanType,
    Trajectory,
    VerificationRecord,
    derive_grouped_trajectory_id,
)
from miniverl.selection.selectors import (
    SelectionResult,
    SelectionStats,
    aggregate_selection_stats,
    select_positions,
)
from miniverl.training.artifacts import ManifestFinalization, RunArtifactRecorder
from miniverl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
from miniverl.training.memory import (
    MemoryPlan,
    move_optimizer_state,
    resolve_strategy,
    run_with_oom_retry,
)
from miniverl.training.optim import LearningRateSchedule, build_optimizer
from miniverl.trajectory.alignment import build_alignment_map
from miniverl.trajectory.io import append_trajectories, append_trajectory_groups
from miniverl.utils import gpu
from miniverl.utils.env import collect_environment
from miniverl.utils.locking import RunLock
from miniverl.utils.logging import EventLog, get_logger
from miniverl.utils.runs import (
    JsonlWriter,
    RunPaths,
    make_run_id,
    read_jsonl,
    utc_now,
    write_bytes,
    write_json,
    write_json_atomic,
    write_text,
)
from miniverl.utils.seeding import capture_rng, restore_rng, seed_everything

if TYPE_CHECKING:  # pragma: no cover - typing only
    from miniverl.teachers.base import TeacherScoreResult

__all__ = ["OPDTrainer", "TrainerState", "TrainResult", "TrainSample"]

logger = get_logger("trainer")
RUN_MANIFEST_SCHEMA_VERSION = 3


class TrainerState(str, Enum):
    """One-shot lifecycle of an :class:`OPDTrainer` instance."""

    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


@dataclass
class TrainSample:
    """One trajectory plus everything needed to compute its loss."""

    trajectory: Trajectory
    alignment: AlignmentMap
    selection: SelectionResult
    teacher: TeacherScoreResult | None = None
    objective_provider: Any | None = None


@dataclass
class TrainResult:
    """Summary returned by :meth:`OPDTrainer.train`."""

    run_id: str
    run_dir: Path
    mode: str
    cycles_completed: int
    global_step: int
    actor_update_count: int
    critic_update_count: int
    policy_version: int
    parameter_version: int
    rollout_policy_version: int
    duration_seconds: float
    stop_criterion: dict[str, Any] = field(default_factory=dict)
    overshoot: dict[str, Any] = field(default_factory=dict)
    final_metrics: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] | None = None
    baseline_eval: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary."""
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "mode": self.mode,
            "cycles_completed": self.cycles_completed,
            "global_step": self.global_step,
            "global_optimizer_step": self.global_step,
            "actor_update_count": self.actor_update_count,
            "critic_update_count": self.critic_update_count,
            "policy_version": self.policy_version,
            "parameter_version": self.parameter_version,
            "rollout_policy_version": self.rollout_policy_version,
            "rollout_iteration": self.cycles_completed,
            "duration_seconds": round(self.duration_seconds, 3),
            "stop_criterion": self.stop_criterion,
            "overshoot": self.overshoot,
            "final_metrics": self.final_metrics,
            "eval": self.eval,
            "baseline_eval": self.baseline_eval,
        }


class OPDTrainer:
    """Run a validated local SFT, KD, OPD or RL plan."""

    def __init__(
        self,
        *,
        config: RunConfig,
        validated_config: RunConfig,
        paths: RunPaths,
        run_id: str,
        environment: ToolEnvironment | None,
        splits: dict[str, list[Task]],
        rollout_runtime: Any,
        prompt_dataset: Any | None,
        prompt_dataset_manifest: Any | None,
        tokenizer: Any,
        student: Any,
        teacher: Any | None,
        reference: Any | None,
        critic: Any | None,
        plan: MemoryPlan,
        run_lock: RunLock,
        evaluation_only: bool = False,
        reward_provider: Any | None = None,
        local_files_only: bool = False,
    ) -> None:
        self._closed = False
        self._state = TrainerState.READY
        self._state_guard = threading.Lock()
        self._operation_guard = threading.Lock()
        self._run_lock: RunLock | None = run_lock
        self._evaluation_only = evaluation_only
        self.config = config
        self.validated_config = validated_config
        self.paths = paths
        self.run_id = run_id
        self.environment = environment
        self.splits = splits
        self.rollout_runtime = rollout_runtime
        self.prompt_dataset = prompt_dataset
        self.prompt_dataset_manifest = prompt_dataset_manifest
        self._prompt_train_iterator: Any | None = None
        self._prompt_train_epoch = 0
        self.tokenizer = tokenizer
        self.student = student
        self.teacher = teacher
        self.plan = plan
        self._started_at = utc_now()
        if paths.manifest_start.is_file():
            try:
                import json

                self._started_at = json.loads(paths.manifest_start.read_text(encoding="utf-8")).get(
                    "started_at", self._started_at
                )
            except (OSError, UnicodeError, ValueError):
                pass

        self.metrics_log = JsonlWriter(paths.metrics)
        from miniverl.reporting.trackers import build_trackers

        self._tracker = (
            build_trackers(config, run_dir=paths.root, run_id=run_id)
            if not evaluation_only
            else build_trackers(None, run_dir=paths.root, run_id=run_id)
        )
        self.events = EventLog(JsonlWriter(paths.events))
        self.runner = getattr(rollout_runtime, "runner", None)
        # Imported here rather than at module scope: the scorer pulls in torch, and
        # `import miniverl.trainer` must stay readable on a bare install so the CLI
        # can raise MissingDependencyError instead of ModuleNotFoundError.
        if teacher is not None:
            from miniverl.teachers.local import LocalTeacherScorer

            self.scorer: Any = LocalTeacherScorer(
                teacher,
                config.loss,
                keep_exact_resident=(
                    plan.strategy is MemoryStrategy.RESIDENT
                    and config.run.mode is not TrainingMode.OFFLINE_KD
                ),
                device=plan.device,
            )
        else:
            self.scorer = None
        from miniverl.runtime.roles import LocalArtifactBridge, LocalRoleGraph

        self.reference = reference
        self.critic = critic
        self.reward_provider: Any | None = reward_provider
        self._owns_reward_provider = False
        if config.loss.mode in {LossMode.VERL_PG_K1_REWARDED, LossMode.VERL_RL_POLICY}:
            from miniverl.rewards.providers import (
                EnvironmentVerifierRewardProvider,
                ExactAnswerRewardProvider,
                RewardProvider,
                TargetLengthRewardProvider,
            )

            if config.reward.provider is RewardProviderKind.EXACT_ANSWER:
                if reward_provider is not None:
                    raise ConfigError("an injected provider requires reward.provider=python_api")
                self.reward_provider = ExactAnswerRewardProvider()
            elif config.reward.provider is RewardProviderKind.TARGET_LENGTH:
                if reward_provider is not None:
                    raise ConfigError("an injected provider requires reward.provider=python_api")
                self.reward_provider = TargetLengthRewardProvider()
            elif config.reward.provider is RewardProviderKind.ENVIRONMENT_VERIFIER:
                if reward_provider is not None:
                    raise ConfigError("an injected provider requires reward.provider=python_api")
                if environment is None:
                    raise ConfigError("environment_verifier requires a ToolEnvironment")
                self.reward_provider = EnvironmentVerifierRewardProvider(environment)
            elif config.reward.provider is RewardProviderKind.HF_SEQUENCE_CLASSIFIER:
                if reward_provider is not None:
                    raise ConfigError("an injected provider requires reward.provider=python_api")
                from miniverl.rewards.providers import HFSequenceClassifierRewardProvider

                if config.reward.model is None:  # pragma: no cover - RunConfig guard
                    raise ConfigError("hf_sequence_classifier requires reward.model")
                self.reward_provider = HFSequenceClassifierRewardProvider.load(
                    config.reward.model,
                    device=plan.device,
                    local_files_only=local_files_only,
                )
                self._owns_reward_provider = True
            elif reward_provider is None or not isinstance(reward_provider, RewardProvider):
                raise ConfigError(
                    "reward.provider=python_api requires a RewardProvider object passed to "
                    "OPDTrainer.from_config(..., reward_provider=...)"
                )
        elif reward_provider is not None:
            raise ConfigError("an injected reward provider requires a reward-driven policy profile")
        self.reward_log = JsonlWriter(paths.root / "rewards.jsonl")
        self.advantage_log = JsonlWriter(paths.root / "advantages.jsonl")
        self.artifact_bridge = LocalArtifactBridge(paths.root)
        self.role_graph = LocalRoleGraph(
            actor_policy=self.student,
            rollout_runtime=self.rollout_runtime,
            teacher_policy=self.teacher,
            reference_policy=self.reference,
            value_policy=self.critic,
            reward_or_verifier=cast(Any, self.reward_provider or self.environment),
            target_builder=self.scorer,
            update_runtime=self,
            evaluation_runtime=self,
            artifact_bridge=self.artifact_bridge,
        )
        self.optimizer = (
            None
            if evaluation_only
            else build_optimizer(student.trainable_parameters(), config.train)
        )
        self.critic_optimizer = (
            build_optimizer(critic.trainable_parameters(), cast(Any, config.critic))
            if critic is not None and not evaluation_only
            else None
        )
        steps_per_cycle = self.optimizer_steps_per_cycle
        total_steps = max(
            1,
            steps_per_cycle * (config.train.cycles + config.train.sft_warmup_cycles),
        )
        self.schedule = LearningRateSchedule(
            kind=config.train.lr_schedule,
            base_lr=config.train.learning_rate,
            warmup_steps=config.train.warmup_steps,
            total_steps=config.train.cycles
            if config.train.lr_step_unit == "rollout_iteration"
            else total_steps,
            zero_indexed_warmup=config.train.zero_indexed_warmup,
        )
        self.critic_schedule = LearningRateSchedule(
            kind=config.critic.lr_schedule,
            base_lr=config.critic.learning_rate,
            warmup_steps=config.critic.warmup_steps,
            zero_indexed_warmup=config.critic.zero_indexed_warmup,
            total_steps=max(
                1,
                config.train.cycles
                * config.critic.ppo_epochs
                * max(
                    1,
                    (
                        config.train.rollouts_per_cycle * config.rollout.samples_per_prompt
                        + (
                            config.critic.gradient_accumulation_steps
                            or config.train.gradient_accumulation_steps
                        )
                        - 1
                    )
                    // (
                        config.critic.gradient_accumulation_steps
                        or config.train.gradient_accumulation_steps
                    ),
                ),
            ),
        )
        self.global_step = 0
        if config.critic.lr_step_unit == "rollout_iteration":
            self.critic_schedule.total_steps = config.train.cycles
        self.critic_update_count = 0
        from miniverl.training.ppo import PPOPhaseRuntime

        self._ppo_runtime = PPOPhaseRuntime(self)
        self.parameter_version = 0
        self.cycle = 0
        self._last_rollout_policy_version = 0
        self.task_cursor = 0
        self._task_order = self._build_task_order()
        self._cache: TeacherCache | None = None
        self._offline_samples: list[TrainSample] | None = None
        self.offline_dataset_digest = ""
        self._offline_collection_checkpoint_digest: str | None = None
        self._teacher_on_device = teacher is not None and plan.strategy is MemoryStrategy.RESIDENT
        self._critic_on_device = critic is not None and plan.strategy is MemoryStrategy.RESIDENT
        #: First cycle `train()` will execute. Set by `load_from_checkpoint` so a
        #: resumed run continues instead of redoing completed cycles.
        self._start_cycle = 0
        self._resumed = False
        self._resumed_from: dict[str, Any] | None = None
        self._cycles_completed = 0
        self._last_cycle_metrics: dict[str, Any] = {}
        self._last_selection_stats: list[SelectionStats] = []
        self._last_rollout_execution: dict[str, Any] | None = None
        self._rollout_group_cursor = 0
        self._trajectory_count = 0
        self._committed_task_cursor = 0
        self._pending_group_identity: list[str] = []
        self._committed_group_identity: list[str] = []
        self._backend_sync_identity = ""

    # -- construction --------------------------------------------------------

    @property
    def optimizer_steps_per_cycle(self) -> int:
        """Optimizer steps performed per training cycle."""
        accum = self.config.train.gradient_accumulation_steps
        rollouts = self.config.train.rollouts_per_cycle
        trajectories = (
            rollouts * self.config.rollout.samples_per_prompt
            if self.config.run.mode is TrainingMode.RL
            else rollouts
        )
        steps = max(1, (trajectories + accum - 1) // accum)
        if self.config.run.mode is TrainingMode.RL:
            steps *= self.config.algorithm.actor_ppo_epochs
        return steps

    @property
    def state(self) -> TrainerState:
        """Current one-shot lifecycle state."""
        with self._state_guard:
            return self._state

    @property
    def policy_version(self) -> int:
        """Deprecated alias for the exact student parameter version."""
        return self.parameter_version

    @policy_version.setter
    def policy_version(self, value: int) -> None:
        self.parameter_version = value

    def set_offline_collection_checkpoint_digest(self, digest: str) -> None:
        """Bind frozen-student collection to the exact loaded cold-start checkpoint."""
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ConfigError("cold-start checkpoint digest must be 64 lowercase hex characters")
        self._offline_collection_checkpoint_digest = digest

    def _apply_checkpoint_progress(self, state: CheckpointState) -> None:
        """Copy validated, non-tensor progress into this trainer.

        Training resume and weights-only standalone evaluation both need the
        evaluated model to report the checkpoint's real parameter version.
        This helper mutates counters only; it never loads optimizer or RNG
        state.
        """
        self.global_step = state.global_step
        self.critic_update_count = state.critic_update_count
        self.parameter_version = (
            state.policy_version if state.parameter_version is None else state.parameter_version
        )
        self.cycle = state.cycle
        self._last_rollout_policy_version = (
            state.policy_version
            if state.rollout_policy_version is None
            else state.rollout_policy_version
        )
        self.task_cursor = state.task_cursor
        self._committed_task_cursor = (
            state.task_cursor if state.prompt_cursor is None else state.prompt_cursor
        )
        self._rollout_group_cursor = state.rollout_group_cursor
        self._trajectory_count = state.trajectory_count
        self._pending_group_identity = list(state.pending_group_identity)
        self._committed_group_identity = list(state.committed_group_identity)
        self._backend_sync_identity = state.backend_sync_identity
        self._cycles_completed = (
            max(state.cycle + 1, 0) if state.rollout_iteration is None else state.rollout_iteration
        )

    @classmethod
    def from_config(
        cls,
        config: RunConfig,
        *,
        output_dir: str | Path | None = None,
        run_id: str | None = None,
        local_files_only: bool = False,
        write_artifacts: bool = True,
        overwrite: bool = False,
        resume: str | Path | None = None,
        resume_from: str | Path | None = None,
        for_evaluation: bool = False,
        lock_timeout: float = 0.0,
        already_acquired_lock: RunLock | None = None,
        reward_provider: Any | None = None,
    ) -> OPDTrainer:
        """Validate, seed, load models and create the run directory.

        ``write_artifacts=False`` attaches to an existing run directory without
        rewriting ``config.original.yaml`` or ``manifest.json``.  The standalone
        evaluator uses it so re-evaluating a run cannot destroy the provenance of
        the run being evaluated.
        """
        resume_options = int(resume is not None) + int(resume_from is not None)
        if resume_options > 1:
            raise ConfigError("--resume and --resume-from are mutually exclusive")
        if overwrite and resume_options:
            raise ConfigError("--overwrite cannot be combined with --resume or --resume-from")
        if not write_artifacts and (overwrite or resume_options):
            raise ConfigError(
                "write_artifacts=False is an evaluator attachment mode and cannot resume "
                "or overwrite a run"
            )
        if for_evaluation and write_artifacts:
            raise ConfigError("for_evaluation=True requires write_artifacts=False")
        if for_evaluation and resume_options:
            raise ConfigError("evaluation attachment cannot use training resume options")
        if already_acquired_lock is not None and not (for_evaluation and not write_artifacts):
            raise ConfigError(
                "already_acquired_lock is reserved for read/write evaluation attachments"
            )
        if already_acquired_lock is not None and not already_acquired_lock.acquired:
            raise ConfigError("already_acquired_lock must already own the run lock")

        validated_config = config
        config = config.resolved_for_runtime()

        # bitsandbytes 4-bit parameters are pinned to the device they were
        # quantized on, so a quantized model cannot be moved off the GPU and
        # back. `swap` is therefore only available for unquantized pairs.
        quantized = config.models.student.quantization is not Quantization.NONE or (
            config.models.teacher is not None
            and config.models.teacher.quantization is not Quantization.NONE
        )
        memory_config = config.memory
        from miniverl.bridge.opd_capabilities import assert_runtime_placement_legal

        assert_runtime_placement_legal(
            strategy=memory_config.strategy.value,
            student_quantization=config.models.student.quantization.value,
            teacher_quantization=(
                config.models.teacher.quantization.value
                if config.models.teacher is not None
                else Quantization.NONE.value
            ),
        )
        if (
            config.models.runtime is ModelRuntime.SHARED_BACKBONE
            and memory_config.strategy is MemoryStrategy.SWAP
        ):
            raise ConfigError(
                "memory.strategy=swap is unavailable with shared_backbone because all "
                "policy roles own one resident physical base",
                hint="use memory.strategy: resident/auto, or models.runtime: dual_model "
                "when host/device teacher swapping is required",
            )
        if (
            config.models.runtime is ModelRuntime.SHARED_BACKBONE
            and memory_config.strategy is MemoryStrategy.AUTO
        ):
            memory_config = memory_config.model_copy(update={"strategy": MemoryStrategy.RESIDENT})
        if quantized and memory_config.strategy is MemoryStrategy.SWAP:
            raise ConfigError(
                "memory.strategy=swap cannot be used with a quantized model: "
                "bitsandbytes 4-bit/8-bit parameters are pinned to the device they "
                "were quantized on and cannot be moved to host memory and back.",
                hint="use memory.strategy: resident (a 0.6B QLoRA student plus a bf16 "
                "1.7B teacher fits in 16 GB), or set both quantization fields to "
                "'none' if you really need swap",
            )
        if quantized and memory_config.strategy is MemoryStrategy.AUTO:
            memory_config = memory_config.model_copy(update={"strategy": MemoryStrategy.RESIDENT})

        seed_everything(config.run.seed, deterministic=config.run.deterministic)
        resolved_id = make_run_id(config.run.name, explicit=run_id or config.run.run_id)
        resume_checkpoint: Path | None = None
        if resume is not None:
            target_root = Path(resume).resolve()
            resolved_id = target_root.name
        elif resume_from is not None:
            resume_checkpoint = Path(resume_from).resolve()
            target_root = resume_checkpoint.parent.parent
            resolved_id = target_root.name
        else:
            target_root = Path(output_dir or config.run.output_dir).resolve() / resolved_id

        external_run_lock = already_acquired_lock is not None
        if already_acquired_lock is not None:
            run_lock = already_acquired_lock
            if (
                run_lock.output_root != target_root.parent.resolve()
                or run_lock.run_id != resolved_id
            ):
                raise ConfigError("already_acquired_lock does not own the requested run directory")
        else:
            run_lock = RunLock(target_root.parent, resolved_id, timeout=lock_timeout)
            run_lock.acquire()
        try:
            if resume is not None or resume_from is not None or not write_artifacts:
                paths = RunPaths.open(target_root)
            else:
                paths = RunPaths.create(
                    target_root.parent,
                    resolved_id,
                    overwrite=overwrite,
                )
        except BaseException:
            if not external_run_lock:
                run_lock.release()
            raise

        environment: ToolEnvironment | None = None
        rollout_runtime: Any | None = None
        prompt_dataset: Any | None = None
        prompt_dataset_manifest: Any | None = None
        student: Any | None = None
        teacher: Any | None = None
        reference: Any | None = None
        critic: Any | None = None
        loaded_teachers: list[Any] = []
        trainer: OPDTrainer | None = None
        try:
            if write_artifacts and resume_options == 0:
                if validated_config.submitted_bytes is not None:
                    write_bytes(paths.config_submitted, validated_config.submitted_bytes)
                write_text(paths.config_validated, validated_config.to_yaml())
                write_text(paths.config_original, config.to_yaml())
            splits: dict[str, list[Task]] = {"train": [], "eval": [], "test": []}
            if config.source.kind is SourceKind.ENVIRONMENT:
                assert config.environment is not None
                environment = make_environment(config.environment.name, **config.environment.params)
                splits = make_splits(
                    environment,
                    counts={
                        "train": config.environment.train_tasks,
                        "eval": config.environment.eval_tasks,
                        "test": config.environment.test_tasks,
                    },
                    seed=config.environment.split_seed,
                    difficulty=config.environment.difficulty,
                )
            else:
                from miniverl.data.verl_parquet import VerlParquetDataset

                assert isinstance(config.source, VerlParquetSourceConfig)
                filter_tokenizer = (
                    build_tokenizer(config, local_files_only=local_files_only)
                    if config.source.filter_overlong_prompts
                    else None
                )
                prompt_dataset = VerlParquetDataset(config.source, tokenizer=filter_tokenizer)
                prompt_dataset_manifest = prompt_dataset.inspect()
                if prompt_dataset_manifest.rows["train"] == 0:
                    raise ConfigError("the Parquet training source contains zero prompt rows")
                if config.eval.enabled and prompt_dataset_manifest.rows["val"] == 0:
                    raise ConfigError(
                        "evaluation is enabled but source.val_files contains zero prompt rows",
                        hint="provide validation prompts or set eval.enabled=false",
                    )
                if (
                    config.eval.enabled
                    and config.eval.tasks is not None
                    and config.eval.task_offset + config.eval.tasks
                    > prompt_dataset_manifest.rows["val"]
                ):
                    raise ConfigError(
                        "eval task range exceeds the number of Parquet validation rows"
                    )
            if (
                config.models.teacher is not None
                and config.models.teacher.mode is TeacherContextMode.PRIVILEGED_CONTEXT
            ):
                assert environment is not None
                probe = environment.privileged_context(splits["train"][0])
                if not probe:
                    raise ConfigError(
                        f"environment {environment.name!r} provides no privileged context, but "
                        "models.teacher.mode is 'privileged_context'",
                        hint="set models.teacher.mode: standard, or use an environment that "
                        "implements privileged_context()",
                    )

            device = resolve_device(config.models)
            tokenizer = build_tokenizer(config, local_files_only=local_files_only)
            plan = resolve_strategy(memory_config, device=device, chunk_size=config.loss.chunk_size)
            if config.models.runtime is ModelRuntime.SHARED_BACKBONE:
                student, teacher, reference = build_shared_backends(
                    config,
                    tokenizer,
                    device=device,
                    local_files_only=local_files_only,
                    include_teacher=(
                        config.run.mode in {TrainingMode.OPD, TrainingMode.OFFLINE_KD}
                        and not for_evaluation
                    ),
                )
                plan.reason = "shared_backbone -> resident: all policy roles share one base"
            else:
                student = build_student(
                    config, tokenizer, device=device, local_files_only=local_files_only
                )
                if config.models.reference is not None:
                    from miniverl.models.factory import build_frozen_reference

                    reference = build_frozen_reference(
                        config, tokenizer, local_files_only=local_files_only
                    )
            if config.algorithm.name is RLAlgorithm.PPO:
                critic_device = device if plan.strategy is MemoryStrategy.RESIDENT else "cpu"
                critic = build_critic(
                    config,
                    tokenizer,
                    device=critic_device,
                    local_files_only=local_files_only,
                    dtype_device=device,
                )
            if quantized and config.memory.strategy is MemoryStrategy.AUTO:
                plan.reason = (
                    "auto -> resident: a quantized model cannot be moved off the "
                    "accelerator, so swap is unavailable"
                )
            if (
                config.models.runtime is ModelRuntime.DUAL_MODEL
                and config.run.mode in {TrainingMode.OPD, TrainingMode.OFFLINE_KD}
                and not for_evaluation
            ):
                if memory_config.strategy is MemoryStrategy.AUTO and device.startswith("cuda"):

                    def teacher_fits() -> bool:
                        try:
                            loaded_teachers.append(
                                build_teacher(
                                    config,
                                    tokenizer,
                                    device=device,
                                    local_files_only=local_files_only,
                                )
                            )
                            return True
                        except (RuntimeError, MemoryError) as exc:
                            if not gpu.is_oom_error(exc):
                                raise
                            gpu.empty_cache()
                            return False

                    plan = resolve_strategy(
                        memory_config,
                        device=device,
                        chunk_size=config.loss.chunk_size,
                        teacher_fits=teacher_fits,
                    )
                    teacher = loaded_teachers[0] if loaded_teachers else None
                if teacher is None:
                    teacher_device = device if plan.strategy is MemoryStrategy.RESIDENT else "cpu"
                    teacher = build_teacher(
                        config,
                        tokenizer,
                        device=teacher_device,
                        local_files_only=local_files_only,
                        dtype_device=device,
                    )
                if teacher.vocab_size != student.vocab_size:
                    raise BackendError(
                        "student and teacher LM-head output dimensions differ "
                        f"({student.vocab_size} vs {teacher.vocab_size})",
                        hint="miniVERL requires a shared output vocabulary for distillation",
                    )

            if config.source.kind is SourceKind.ENVIRONMENT:
                assert environment is not None
                from miniverl.runtime.rollout import ToolEnvironmentRolloutRuntime

                rollout_runtime = ToolEnvironmentRolloutRuntime(
                    RolloutRunner(
                        backend=student,
                        environment=environment,
                        config=config.rollout,
                    )
                )
            else:
                from miniverl.runtime.rollout import PromptDatasetRolloutRuntime

                assert isinstance(config.source, VerlParquetSourceConfig)
                rollout_runtime = PromptDatasetRolloutRuntime(
                    backend=student,
                    source_config=config.source,
                    rollout_config=config.rollout,
                    profile_identity=config.run.profile_identity,
                    execution_plan_digest=config.run.execution_plan_digest,
                )

            trainer = cls(
                config=config,
                validated_config=validated_config,
                paths=paths,
                run_id=resolved_id,
                environment=environment,
                splits=splits,
                rollout_runtime=rollout_runtime,
                prompt_dataset=prompt_dataset,
                prompt_dataset_manifest=prompt_dataset_manifest,
                tokenizer=tokenizer,
                student=student,
                teacher=teacher,
                reference=reference,
                critic=critic,
                plan=plan,
                run_lock=run_lock,
                evaluation_only=for_evaluation,
                reward_provider=reward_provider,
                local_files_only=local_files_only,
            )
            if write_artifacts and resume_options == 0:
                trainer._write_startup_artifacts()
            elif resume_options:
                from miniverl.training.checkpoint import latest_checkpoint

                selected = resume_checkpoint or latest_checkpoint(paths.checkpoints)
                if selected is None:
                    raise ConfigError(
                        f"cannot resume {paths.root}: no valid checkpoint was found",
                        hint="pass --resume-from <checkpoint-dir> or start a new run",
                    )
                if not trainer._operation_guard.acquire(blocking=False):  # pragma: no cover
                    raise LifecycleError("trainer construction could not own checkpoint loading")
                try:
                    state = trainer._load_from_checkpoint_impl(selected)
                finally:
                    trainer._operation_guard.release()
                trainer.events.emit(
                    "resume_start",
                    checkpoint=str(selected),
                    previous_global_step=state.global_step,
                    previous_policy_version=state.policy_version,
                    next_cycle=trainer._start_cycle,
                )
            return trainer
        except BaseException as construction_error:
            # Construction owns every resource it has allocated. Teardown errors
            # are logged because the construction failure is the actionable root
            # cause and must retain its original traceback.
            if trainer is not None:
                trainer._run_lock = None
                try:
                    trainer.close()
                except LifecycleError as cleanup_error:
                    logger.warning("cleanup after trainer construction failure: %s", cleanup_error)
            else:
                owned_teachers = [critic, reference, teacher, *loaded_teachers]
                seen: set[int] = set()
                for backend in [*owned_teachers, student]:
                    if backend is None or id(backend) in seen:
                        continue
                    seen.add(id(backend))
                    try:
                        backend.release()
                    except BaseException as cleanup_error:
                        logger.warning(
                            "backend cleanup after trainer construction failure: %s",
                            cleanup_error,
                        )
                backend = None
                owned_teachers.clear()
                loaded_teachers.clear()
                teacher = None
                reference = None
                critic = None
                student = None
                if environment is not None:
                    closer = getattr(environment, "close", None)
                    if callable(closer):
                        try:
                            closer()
                        except BaseException as cleanup_error:
                            logger.warning(
                                "environment cleanup after trainer construction failure: %s",
                                cleanup_error,
                            )
                environment = None
                closer = None
                try:
                    gc.collect()
                    gpu.empty_cache()
                except BaseException as cleanup_error:
                    logger.warning(
                        "allocator cleanup after trainer construction failure: %s",
                        cleanup_error,
                    )
            if write_artifacts and resume_options == 0 and paths.root.exists():
                try:
                    shutil.rmtree(paths.root)
                except BaseException as cleanup_error:
                    logger.warning(
                        "run-directory cleanup after trainer construction failure: %s",
                        cleanup_error,
                    )
                    failed_manifest = {
                        "manifest_schema_version": RUN_MANIFEST_SCHEMA_VERSION,
                        "status": "failed_construction",
                        "run_id": resolved_id,
                        "failed_at": utc_now(),
                        "failure": {
                            "type": type(construction_error).__name__,
                            "message": str(construction_error),
                        },
                        "cleanup_failure": {
                            "type": type(cleanup_error).__name__,
                            "message": str(cleanup_error),
                        },
                    }
                    try:
                        write_json_atomic(paths.manifest, failed_manifest)
                    except BaseException as manifest_error:
                        logger.warning(
                            "failed-construction manifest cleanup fallback failed: %s",
                            manifest_error,
                        )
            if not external_run_lock:
                run_lock.release()
            raise

    def _write_startup_artifacts(self) -> None:
        config = self.config
        resolved = config.model_copy(deep=True)
        resolved.run.run_id = self.run_id
        resolved.memory.strategy = self.plan.strategy
        resolved.loss.chunk_size = self.plan.chunk_size
        resolved.models.device = self.plan.device
        if config.models.backend is ModelBackend.HF:
            resolved.loss.top_k = min(config.loss.top_k, self.student.vocab_size)
        write_text(self.paths.config_resolved, resolved.to_yaml())
        write_json(self.paths.environment, collect_environment())
        startup = self.build_manifest()
        startup.update(
            {
                "manifest_schema_version": RUN_MANIFEST_SCHEMA_VERSION,
                "status": "ready",
                "started_at": self._started_at,
                "original_config_digest": hashlib.sha256(
                    self.paths.config_original.read_bytes()
                ).hexdigest(),
                "resolved_config_digest": hashlib.sha256(
                    self.paths.config_resolved.read_bytes()
                ).hexdigest(),
                "config_provenance": {
                    "submitted": (
                        "verbatim_file_bytes"
                        if self.paths.config_submitted.is_file()
                        else "generated_no_source_bytes"
                    ),
                    "validated": "canonical_logical_config",
                    "legacy_original": "canonical_runtime_input_compatibility_alias",
                    "resolved": "runtime_choices_and_auto_resolution",
                },
                "config_digests": {
                    "submitted": (
                        hashlib.sha256(self.paths.config_submitted.read_bytes()).hexdigest()
                        if self.paths.config_submitted.is_file()
                        else None
                    ),
                    "validated": hashlib.sha256(
                        self.paths.config_validated.read_bytes()
                    ).hexdigest(),
                    "legacy_original": hashlib.sha256(
                        self.paths.config_original.read_bytes()
                    ).hexdigest(),
                    "resolved": hashlib.sha256(self.paths.config_resolved.read_bytes()).hexdigest(),
                },
                "initial_memory": self.plan.to_dict(),
                "global_step": 0,
                "global_optimizer_step": 0,
                "actor_update_count": 0,
                "critic_update_count": 0,
                "parameter_version": 0,
                "policy_version": 0,
                "rollout_iteration": 0,
                "rollout_policy_version": 0,
            }
        )
        write_json_atomic(self.paths.manifest_start, startup)
        write_json_atomic(self.paths.manifest, startup)

    def _transition_manifest_to_running(self) -> None:
        """Atomically publish RUNNING immediately before training emits events."""
        RunArtifactRecorder(self.paths, started_at=self._started_at).mark_running()

    def build_manifest(self) -> dict[str, Any]:
        """Full provenance record for the run."""
        env_info = collect_environment()
        config = self.config
        if config.run.mode is TrainingMode.SFT:
            objective: dict[str, Any] = {
                "name": "sft_cross_entropy",
                "loss_mode": None,
                "divergence": None,
                "temperature": None,
                "scale_by_temperature_squared": None,
                "top_k": None,
                "jsd_beta": None,
                "sampled_token_nll_weight": None,
                "selector": config.selection.selector.value,
                "selection_ratio": config.selection.ratio,
                "opd_freshness": None,
            }
        else:
            name = "offline_knowledge_distillation"
            if config.run.mode is TrainingMode.OPD:
                name = (
                    "on_policy_distillation"
                    if config.is_on_policy
                    else "online_distillation_with_replay"
                )
            elif config.run.mode is TrainingMode.RL:
                name = config.algorithm.name.value
            objective = {
                "name": name,
                "loss_mode": config.loss.mode.value,
                "divergence": config.loss.divergence.value,
                "temperature": config.loss.temperature,
                "scale_by_temperature_squared": config.loss.scale_by_temperature_squared,
                "top_k": (
                    self.student.vocab_size
                    if config.loss.mode is LossMode.EXACT_FULL_VOCAB
                    else min(config.loss.top_k, self.student.vocab_size)
                ),
                "jsd_beta": config.loss.jsd_beta,
                "sampled_token_nll_weight": config.loss.sampled_token_nll_weight,
                "selector": config.selection.selector.value,
                "selection_ratio": config.selection.ratio,
                "opd_freshness": (
                    config.train.opd_freshness.value
                    if config.run.mode is TrainingMode.OPD
                    else None
                ),
                "algorithm": (
                    config.algorithm.model_dump(mode="json")
                    if config.run.mode is TrainingMode.RL
                    else None
                ),
            }
        if self.environment is not None and config.environment is not None:
            environment_info: dict[str, Any] | None = {
                **self.environment.describe(),
                "difficulty": config.environment.difficulty,
                "split_seed": config.environment.split_seed,
                "split_sizes": {k: len(v) for k, v in self.splits.items()},
            }
            source_info: dict[str, Any] = {
                "kind": "environment",
                "environment": environment_info,
            }
        else:
            assert isinstance(config.source, VerlParquetSourceConfig)
            assert self.prompt_dataset_manifest is not None
            environment_info = None
            source_info = {
                "kind": "verl_parquet",
                "prompt_key": config.source.prompt_key,
                "use_task_rewards": config.source.use_task_rewards,
                "rows": self.prompt_dataset_manifest.rows,
                "schema_digest": self.prompt_dataset_manifest.schema_digest,
                "content_digest": self.prompt_dataset_manifest.content_digest,
                "files": list(self.prompt_dataset_manifest.files),
                "shuffle": config.source.shuffle,
                "seed": config.source.seed,
            }
        return {
            "miniverl_version": __version__,
            "execution_plan_digest": config.run.execution_plan_digest,
            "profile_identity": config.run.profile_identity,
            "run_id": self.run_id,
            "run_name": config.run.name,
            "created_at": self._started_at,
            "git_commit": env_info["git_commit"],
            "python_version": env_info["python_version"],
            "os": env_info["os"],
            "os_release": env_info["os_release"],
            "platform": env_info["platform"],
            "packages": env_info["packages"],
            "gpu": env_info["gpu"],
            "mode": config.run.mode.value,
            "is_on_policy": config.is_on_policy,
            "opd_freshness": (
                config.train.opd_freshness.value if config.run.mode is TrainingMode.OPD else None
            ),
            "seed": config.run.seed,
            "deterministic": config.run.deterministic,
            "source": source_info,
            "environment": environment_info,
            "models": {
                "backend": config.models.backend.value,
                "runtime": config.models.runtime.value,
                "device": self.plan.device,
                "student": {
                    "model_id": config.models.student.model_id,
                    "revision": config.models.student.revision,
                    "tokenizer_revision": config.models.student.tokenizer_revision,
                    "quantization": config.models.student.quantization.value,
                    "precision": config.models.student.dtype.value,
                    "adapter": getattr(self.student, "adapter_provenance", None),
                    "capabilities": self.student.capabilities.to_dict(),
                },
                "teacher": (
                    {
                        "model_id": config.models.required_teacher.model_id,
                        "revision": config.models.required_teacher.revision,
                        "tokenizer_revision": config.models.required_teacher.tokenizer_revision,
                        "quantization": config.models.required_teacher.quantization.value,
                        "precision": config.models.required_teacher.dtype.value,
                        "context_mode": config.models.required_teacher.mode.value,
                        "adapter": getattr(self.teacher, "adapter_provenance", None),
                        "capabilities": self.teacher.capabilities.to_dict(),
                    }
                    if self.teacher is not None
                    else None
                ),
                "reference": (
                    {
                        "model_id": config.models.reference.model_id,
                        "revision": config.models.reference.revision,
                        "tokenizer_revision": config.models.reference.tokenizer_revision,
                        "quantization": config.models.reference.quantization.value,
                        "precision": config.models.reference.dtype.value,
                        "adapter": getattr(self.reference, "adapter_provenance", None),
                        "capabilities": self.reference.capabilities.to_dict(),
                    }
                    if self.reference is not None and config.models.reference is not None
                    else None
                ),
                "role_residency": (
                    "one resident physical base with adapter role switching"
                    if config.models.runtime is ModelRuntime.SHARED_BACKBONE
                    else (
                        "separate resident role models"
                        if self.plan.strategy is MemoryStrategy.RESIDENT
                        else "separate role models with teacher host/device swapping"
                    )
                ),
                "tokenizer_fingerprint": self.tokenizer.fingerprint,
                "tokenizer_identity": getattr(self.tokenizer, "identity", {}),
                "tokenizer_vocab_size": self.tokenizer.vocab_size,
                "student_lm_head_vocab_size": self.student.vocab_size,
                "teacher_lm_head_vocab_size": (
                    self.teacher.vocab_size if self.teacher is not None else None
                ),
            },
            "objective": objective,
            "alignment_workflow": (
                build_alignment_stage_plan(
                    config.alignment,
                    sft_warmup_cycles=config.train.sft_warmup_cycles,
                )
                if config.alignment is not None
                else None
            ),
            "runtime_role_graph": self.role_graph.describe(),
            "rollout_runtime": (
                {
                    "kind": "prompt_generation_v2",
                    "backend": config.rollout.backend.value,
                    "samples_per_prompt": config.rollout.samples_per_prompt,
                    "prompt_batch_size": config.rollout.prompt_batch_size,
                    "max_padded_tokens": config.rollout.max_padded_tokens,
                    "synchronization": config.rollout.synchronization,
                    "compile_backend": config.rollout.compile_backend,
                    "record_logprobs": config.rollout.record_logprobs,
                    "capabilities": self.rollout_runtime.generation_backend.inspect().to_dict(),
                }
                if isinstance(config.source, VerlParquetSourceConfig)
                else {
                    "kind": "tool_environment_v1",
                    "backend": "model_backend_direct",
                }
            ),
            "artifact_bridge": {
                "kind": "local_filesystem",
                "run_root": self.paths.root.name,
            },
            "memory": self.plan.to_dict(),
            "global_optimizer_step": self.global_step,
            "actor_update_count": self.global_step,
            "critic_update_count": self.critic_update_count,
            "parameter_version": self.parameter_version,
            "policy_version": self.policy_version,
            "rollout_iteration": self._cycles_completed,
            "rollout_policy_version": self._last_rollout_policy_version,
            "measurement_status": {
                "cpu_metrics": "measured",
                "cuda_metrics": "measured" if gpu.cuda_available() else "not_run_no_cuda",
                "simulated_results": "none",
            },
        }

    def _finalize_manifest(
        self,
        *,
        status: Literal["completed", "failed", "interrupted"],
        result: TrainResult | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Atomically combine immutable startup provenance with final run state."""
        result_payload = None
        if result is not None:
            result_payload = result.to_dict()
            result_payload["run_dir"] = self.paths.root.name
        RunArtifactRecorder(self.paths, started_at=self._started_at).finalize(
            ManifestFinalization(
                status=status,
                global_step=self.global_step,
                critic_update_count=self.critic_update_count,
                parameter_version=self.parameter_version,
                policy_version=self.policy_version,
                cycles_completed=self._cycles_completed,
                rollout_policy_version=self._last_rollout_policy_version,
                projection_chunk_size=self.plan.chunk_size,
                chunk_size_history=tuple(self.plan.chunk_size_history),
                oom_retries=self.plan.oom_retries_used,
                final_memory=self.plan.to_dict(),
                offline_dataset_digest=self.offline_dataset_digest,
                resumed_from=self._resumed_from,
                require_offline_dataset=(
                    self.config.run.mode is TrainingMode.OFFLINE_KD and self.config.train.cycles > 0
                ),
                result=result_payload,
                error=error,
            ),
            fallback_manifest=(
                {} if self.paths.manifest_start.is_file() else self.build_manifest()
            ),
        )

    # -- task sampling --------------------------------------------------------

    def _build_task_order(self) -> list[int]:
        if self.prompt_dataset is not None:
            return []
        order = list(range(len(self.splits["train"])))
        random.Random(self.config.run.seed ^ 0x5EED).shuffle(order)
        return order

    def _next_tasks(self, count: int) -> list[Any]:
        if self.prompt_dataset is not None:
            from miniverl.data.verl_parquet import render_prompt

            assert isinstance(self.config.source, VerlParquetSourceConfig)
            assert self.prompt_dataset_manifest is not None
            rows_per_epoch = int(self.prompt_dataset_manifest.rows["train"])
            if self.config.source.drop_last:
                if count > rows_per_epoch:
                    raise ConfigError(
                        "logical prompt batch exceeds retained dataset; drop_last yields no batches"
                    )
                remainder = self.task_cursor % rows_per_epoch
                if remainder + count > rows_per_epoch:
                    self.task_cursor += rows_per_epoch - remainder
                    self._prompt_train_iterator = None
            output: list[Any] = []
            while len(output) < count:
                if self._prompt_train_iterator is None:
                    self._prompt_train_epoch = self.task_cursor // rows_per_epoch
                    row_offset = self.task_cursor % rows_per_epoch
                    self._prompt_train_iterator = iter(
                        self.prompt_dataset.iter_split("train", epoch=self._prompt_train_epoch)
                    )
                    for _ in range(row_offset):
                        next(self._prompt_train_iterator)
                try:
                    record = next(self._prompt_train_iterator)
                except StopIteration:
                    self._prompt_train_iterator = None
                    continue
                output.append(render_prompt(record, self.tokenizer, self.config.source))
                self.task_cursor += 1
            return output
        train = self.splits["train"]
        out: list[Task] = []
        for _ in range(count):
            index = self._task_order[self.task_cursor % len(self._task_order)]
            out.append(train[index])
            self.task_cursor += 1
        return out

    # -- teacher preparation ---------------------------------------------------

    def _prepare_toy_teacher(self) -> None:
        """Fit the toy teacher on oracle traces so it is a meaningful oracle."""
        config = self.config
        if (
            config.models.backend is not ModelBackend.TOY
            or self.teacher is None
            or config.models.required_teacher.toy_pretrain_steps <= 0
            or self.environment is None
        ):
            return
        from miniverl.models.toy import ToyBackend, fit_toy_model

        assert isinstance(self.teacher, ToyBackend)
        teacher_runner = RolloutRunner(
            backend=self.teacher, environment=self.environment, config=config.rollout
        )
        # Fit on the whole training split, not a handful of traces: measured on
        # the calculator environment, 48 oracle traces memorize (train loss
        # 0.0006) and generalize at 25%, while 256 traces reach 87.5% -- the
        # copy behaviour the tool protocol needs only emerges with diversity.
        batches = []
        for task in self.splits["train"]:
            traj = teacher_runner.oracle_rollout(task)
            targets = [j for j, flag in enumerate(traj.model_generated_mask) if flag and j > 0]
            if targets:
                batches.append((traj.token_ids, targets))
        started = time.perf_counter()
        # fork_rng: fit_toy_model calls torch.manual_seed, which would otherwise
        # clobber the RNG stream the rollouts (and a restored checkpoint) depend on.
        import torch

        with torch.random.fork_rng(devices=[]):
            losses = fit_toy_model(
                self.teacher,
                batches,
                steps=config.models.required_teacher.toy_pretrain_steps,
                lr=config.models.required_teacher.toy_pretrain_lr,
                seed=config.models.required_teacher.toy_teacher_seed,
                chunk_size=self.plan.chunk_size,
                batch_size=config.train.gradient_accumulation_steps,
            )
        for param in self.teacher.model.parameters():
            param.requires_grad_(False)
        self.teacher.set_train(False)
        self.events.emit(
            "toy_teacher_fitted",
            steps=len(losses),
            traces=len(batches),
            first_loss=round(losses[0], 4) if losses else None,
            last_loss=round(losses[-1], 4) if losses else None,
            seconds=round(time.perf_counter() - started, 2),
        )

    # -- rollout + scoring ------------------------------------------------------

    def _collect(
        self,
        tasks: list[Any],
        *,
        oracle: bool,
        rollout_seed_base: int | None = None,
    ) -> tuple[list[Trajectory], RolloutStats]:
        stats = RolloutStats()
        trajectories: list[Trajectory] = []
        if self.prompt_dataset is not None:
            if oracle:
                raise ConfigError("Parquet prompt rollouts have no oracle trajectory source")
            prompt_cursor_before = self.task_cursor - len(tasks)
            group_cursor_before = self._rollout_group_cursor
            seed = (
                rollout_seed_base
                if rollout_seed_base is not None
                else self.config.run.seed + self.global_step * 1013
            )
            try:
                prepared = self.rollout_runtime.prepare_batch(
                    tasks,
                    group_cursor=group_cursor_before,
                )
                self._pending_group_identity = sorted(
                    {group.prompt_group_id for group in prepared.groups}
                )
                generated = self.rollout_runtime.generate(
                    prepared,
                    policy_version=self.policy_version,
                    seed=seed,
                )
                from miniverl.training.sampling import RolloutGroupFailure, run_sampling

                if run_sampling(self.config) is not None:
                    missing = [
                        not output.token_ids or output.stop_reason in {"error", "failed", "aborted"}
                        for output in generated.outputs
                    ]
                    if not generated.outputs or all(missing):
                        raise RolloutGroupFailure(
                            "rollout group produced no materializable trajectories"
                        )
                    if any(missing):
                        raise ConfigError(
                            "partial failed groups require masked-group semantics, not full-group replacement"
                        )
                self._backend_sync_identity = generated.rollout_policy_identity_digest
                if self.config.rollout.backend.value == "vllm":
                    lifecycle = getattr(
                        self.rollout_runtime.generation_backend,
                        "lifecycle_metrics",
                        None,
                    )
                    self.events.emit(
                        "rollout_policy_synchronized",
                        cycle=self.cycle,
                        policy_version=self.policy_version,
                        rollout_backend="vllm",
                        policy_identity_digest=generated.rollout_policy_identity_digest,
                        lifecycle=(lifecycle() if callable(lifecycle) else {}),
                    )
                self._last_rollout_execution = {
                    "physical_batch_sizes": list(generated.physical_batch_sizes),
                    "physical_generation_batches": len(generated.physical_batch_sizes),
                    "oom_downshifts": generated.oom_downshifts,
                }
                trajectories = self.rollout_runtime.to_trajectories(
                    prepared,
                    generated,
                    policy_version=self.policy_version,
                )
                if (
                    self.config.rollout.backend.value == "vllm"
                    and self.config.rollout.record_logprobs
                    and self.config.rollout.engine.logprob_source == "hf_recompute"
                ):
                    mismatch_summary = self._recompute_vllm_rl_logprobs(trajectories)
                    self._last_rollout_execution["rollout_logprobs_mismatch"] = mismatch_summary
                    self.events.emit(
                        "rollout_logprobs_mismatch",
                        cycle=self.cycle,
                        policy_version=self.policy_version,
                        **mismatch_summary,
                    )
                transaction_id = hashlib.sha256(
                    (
                        f"{self.run_id}:{self.cycle}:{group_cursor_before}:"
                        f"{generated.rollout_policy_identity_digest}"
                    ).encode()
                ).hexdigest()
                append_trajectory_groups(
                    self.paths.trajectories,
                    trajectories,
                    transaction_id=transaction_id,
                )
            except BaseException as exc:
                from miniverl.training.sampling import RolloutGroupFailure

                if isinstance(exc, RolloutGroupFailure):
                    exc.prompt_group_ids = tuple(self._pending_group_identity)
                self.task_cursor = prompt_cursor_before
                self._prompt_train_iterator = None
                self._pending_group_identity = []
                from miniverl.training.sampling import run_sampling

                if isinstance(exc, KeyboardInterrupt) and run_sampling(self.config) is None:
                    try:
                        self._save_checkpoint_impl(name="interrupted-group")
                    except BaseException as checkpoint_error:
                        logger.warning(
                            "could not save the rolled-back interruption checkpoint: %s",
                            checkpoint_error,
                        )
                raise
            self._committed_group_identity = list(self._pending_group_identity)
            self._pending_group_identity = []
            self._rollout_group_cursor += len(tasks)
            self._trajectory_count += len(trajectories)
            self._committed_task_cursor = self.task_cursor
            for trajectory in trajectories:
                stats.observe(trajectory)
            return trajectories, stats
        assert self.runner is not None
        if self.config.run.mode is TrainingMode.RL:
            from miniverl.runtime.generation import RolloutBackendKind, derive_sample_seed
            from miniverl.runtime.policy_sync import build_rollout_policy_identity

            task_cursor_before = self.task_cursor - len(tasks)
            group_cursor_before = self._rollout_group_cursor
            identity = build_rollout_policy_identity(
                backend=self.student,
                parameter_version=self.policy_version,
                generation_backend=RolloutBackendKind.HF_REFERENCE,
                backend_version="agent-hf-reference-v1",
                profile_identity=self.config.run.profile_identity,
                execution_plan_digest=self.config.run.execution_plan_digest,
            )
            self._backend_sync_identity = identity.digest
            self._pending_group_identity = []
            try:
                for offset, task in enumerate(tasks):
                    prompt_digest = hashlib.sha256(
                        (
                            f"{self.environment.name if self.environment else ''}\0"
                            f"{task.task_id}\0{self.environment.system_prompt() if self.environment else ''}"
                        ).encode()
                    ).hexdigest()
                    group_id = f"g{group_cursor_before + offset:012d}-{prompt_digest[:12]}"
                    self._pending_group_identity.append(group_id)
                    for sample_index in range(self.config.rollout.samples_per_prompt):
                        generation_seed = derive_sample_seed(
                            run_seed=(
                                rollout_seed_base
                                if rollout_seed_base is not None
                                else self.config.run.seed + self.global_step * 1013
                            ),
                            prompt_digest=prompt_digest,
                            policy_version=self.policy_version,
                            sample_index=sample_index,
                        )
                        legacy = self.runner.rollout(
                            task,
                            policy_version=self.policy_version,
                            seed=generation_seed,
                        )
                        verification = legacy.verification
                        reward_metadata = {
                            "style": "recorded_environment_verifier",
                            "reward": float(verification.reward)
                            if verification is not None
                            else 0.0,
                            "failure_category": (
                                verification.failure_category
                                if verification is not None
                                else "no_final_answer"
                            ),
                            "detail": (
                                verification.detail
                                if verification is not None
                                else legacy.termination_reason.value
                            ),
                        }
                        trajectory_id = derive_grouped_trajectory_id(
                            prompt_group_id=group_id,
                            sample_index=sample_index,
                            rollout_policy_identity_digest=identity.digest,
                            generation_seed=generation_seed,
                        )
                        trajectory = Trajectory.model_validate(
                            {
                                **legacy.model_dump(mode="python"),
                                "schema_version": TRAJECTORY_SCHEMA_VERSION,
                                "trajectory_id": trajectory_id,
                                "prompt_group_id": group_id,
                                "prompt_digest": prompt_digest,
                                "sample_index": sample_index,
                                "samples_per_prompt": self.config.rollout.samples_per_prompt,
                                "generation_seed": generation_seed,
                                "rollout_backend": "agent_hf_reference",
                                "rollout_policy_identity_digest": identity.digest,
                                "metadata": {
                                    **legacy.metadata,
                                    "row_digest": prompt_digest,
                                    "data_source": f"environment:{legacy.environment}",
                                    "reward_model": reward_metadata,
                                },
                            }
                        )
                        if not any(trajectory.model_generated_mask):
                            raise ConfigError(
                                "RL environment rollout produced no model-generated tokens; "
                                "increase rollout.max_total_tokens beyond the rendered system "
                                "prompt and task context"
                            )
                        trajectories.append(trajectory)
                transaction_id = hashlib.sha256(
                    f"{self.run_id}:{self.cycle}:{group_cursor_before}:{identity.digest}".encode()
                ).hexdigest()
                append_trajectory_groups(
                    self.paths.trajectories,
                    trajectories,
                    transaction_id=transaction_id,
                )
            except BaseException as exc:
                self.task_cursor = task_cursor_before
                self._pending_group_identity = []
                if isinstance(exc, KeyboardInterrupt):
                    try:
                        self._save_checkpoint_impl(name="interrupted-group")
                    except BaseException as checkpoint_error:
                        logger.warning(
                            "could not save the rolled-back interruption checkpoint: %s",
                            checkpoint_error,
                        )
                raise
            self._committed_group_identity = list(self._pending_group_identity)
            self._pending_group_identity = []
            self._rollout_group_cursor += len(tasks)
            self._trajectory_count += len(trajectories)
            self._committed_task_cursor = self.task_cursor
            for trajectory in trajectories:
                stats.observe(trajectory)
            self._last_rollout_execution = {
                "physical_batch_sizes": [1] * len(trajectories),
                "physical_generation_batches": len(trajectories),
                "oom_downshifts": 0,
            }
            return trajectories, stats
        for offset, task in enumerate(tasks):
            if oracle:
                traj = self.runner.oracle_rollout(
                    task,
                    policy_version=self.policy_version,
                    trajectory_id=f"{task.task_id}:oracle:c{self.cycle}",
                )
            else:
                generation_seed = (
                    rollout_seed_base + offset
                    if rollout_seed_base is not None
                    else self.config.run.seed + self.global_step * 1013 + offset
                )
                traj = self.runner.rollout(
                    task,
                    policy_version=self.policy_version,
                    seed=generation_seed,
                )
                traj.metadata["generation_seed"] = generation_seed
            trajectories.append(traj)
            stats.observe(traj)
        append_trajectories(self.paths.trajectories, trajectories)
        self._trajectory_count += len(trajectories)
        self._committed_task_cursor = self.task_cursor
        return trajectories, stats

    def _open_cache(self) -> TeacherCache:
        if self._cache is None:
            from miniverl.bridge.opd_pg_contract import VERL_PG_K1_IMPLEMENTATION_VERSION
            from miniverl.losses.verl_topk import VERL_TOPK_SCORE_IMPLEMENTATION

            assert self.teacher is not None
            pg_k1 = self.config.loss.mode in {
                LossMode.VERL_PG_K1,
                LossMode.VERL_PG_K1_REWARDED,
            }
            top_k = (
                1
                if pg_k1
                else (
                    self.student.vocab_size
                    if self.config.loss.mode is LossMode.EXACT_FULL_VOCAB
                    else min(self.config.loss.top_k, self.student.vocab_size)
                )
            )
            path = Path(self.config.cache.dir or self.paths.teacher_cache)
            identity = {
                "teacher_model_id": self.config.models.required_teacher.model_id,
                "teacher_model_revision": self.config.models.required_teacher.revision,
                "tokenizer_fingerprint": self.tokenizer.fingerprint,
                "tokenizer_identity": getattr(self.tokenizer, "identity", {}),
                "teacher_adapter_provenance": getattr(self.teacher, "adapter_provenance", None),
                "vocab_size": self.student.vocab_size,
                "top_k": top_k,
                "temperature": self.config.loss.temperature,
                "loss_mode": self.config.loss.mode.value,
                "target_representation": (
                    "sampled_token_log_probs" if pg_k1 else "topk_distribution"
                ),
                "score_implementation_version": (
                    VERL_PG_K1_IMPLEMENTATION_VERSION
                    if pg_k1
                    else (
                        VERL_TOPK_SCORE_IMPLEMENTATION
                        if self.config.loss.mode is LossMode.VERL_FORWARD_KL_TOPK
                        else (
                            "verl-v0.10.0-forward-kl-topk-tail-v1"
                            if self.config.loss.mode is LossMode.VERL_FORWARD_KL_TOPK_TAIL
                            else "miniverl-native-v1"
                        )
                    )
                ),
                "estimator_implementation_version": (
                    VERL_PG_K1_IMPLEMENTATION_VERSION if pg_k1 else None
                ),
                "reward_provider_identity_digest": (
                    self.reward_provider.identity.digest
                    if self.reward_provider is not None
                    else None
                ),
                "advantage_composer_version": (
                    self.config.loss.advantage_composer_version
                    if self.config.loss.mode is LossMode.VERL_PG_K1_REWARDED
                    else None
                ),
                "execution_plan_digest": self.config.run.execution_plan_digest,
                "profile_identity": self.config.run.profile_identity,
                "samples_per_prompt": self.config.rollout.samples_per_prompt,
                "trajectory_schema_version": (
                    TRAJECTORY_SCHEMA_VERSION if self.prompt_dataset is not None else 2
                ),
                "group_generation_seed_version": "miniverl-rollout-seed-v1",
                "dtype": self.config.cache.dtype,
            }
            if (path / "index.json").is_file():
                self._cache = TeacherCache.open(
                    path,
                    verify_checksums=self.config.cache.verify_checksums_on_load,
                )
                self._cache.assert_compatible(**identity)
                return self._cache
            self._cache = TeacherCache.create(
                path,
                miniverl_version=__version__,
                **identity,
                entries_per_shard=self.config.cache.entries_per_shard,
            )
        return self._cache

    def _teacher_identity(self) -> dict[str, Any]:
        teacher = self.config.models.required_teacher
        return {
            "model_id": teacher.model_id,
            "revision": teacher.revision,
            "adapter": getattr(self.teacher, "adapter_provenance", None),
        }

    def _persist_offline_dataset(self, samples: list[TrainSample]) -> None:
        from miniverl.training.offline_dataset import create_offline_dataset

        if self._cache is None:
            raise CheckpointError("offline KD produced no teacher cache")
        self.offline_dataset_digest = create_offline_dataset(
            self.paths,
            samples=samples,
            cache=self._cache,
            config=self.config,
            tokenizer_identity=getattr(self.tokenizer, "identity", {}),
            teacher_identity=self._teacher_identity(),
            source=self.config.offline_kd.trajectory_source.value,
            cold_start_checkpoint_digest=self._offline_collection_checkpoint_digest,
            parameter_version=self.parameter_version,
            generation_seeds=[
                int(
                    sample.trajectory.metadata.get(
                        "generation_seed", self.config.offline_kd.collection_seed + offset
                    )
                )
                for offset, sample in enumerate(samples)
            ],
        )
        self.events.emit(
            "offline_dataset_created",
            dataset_digest=self.offline_dataset_digest,
            trajectories=len(samples),
            source=self.config.offline_kd.trajectory_source.value,
        )

    def _offline_batch_for_cycle(self) -> list[TrainSample]:
        samples = self._offline_samples or []
        if not samples:
            return []
        width = self.config.train.rollouts_per_cycle
        start = (self.cycle * width) % len(samples)
        return [samples[(start + offset) % len(samples)] for offset in range(width)]

    def prepare_offline_dataset(self) -> dict[str, Any]:
        """Collect and score a frozen-student dataset without updating parameters."""
        if not self._operation_guard.acquire(blocking=False):
            raise LifecycleError("cannot prepare offline KD while another operation is active")
        try:
            self._ensure_state("prepare_offline_dataset", TrainerState.READY)
            if self.config.run.mode is not TrainingMode.OFFLINE_KD:
                raise ConfigError("prepare-offline-kd requires run.mode=offline_kd")
            if (
                self.config.offline_kd.trajectory_source
                is not OfflineKDTrajectorySource.FROZEN_STUDENT
            ):
                raise ConfigError(
                    "prepare-offline-kd requires offline_kd.trajectory_source=frozen_student"
                )
            if not self._offline_collection_checkpoint_digest:
                raise CheckpointError(
                    "prepare-offline-kd requires a validated cold-start checkpoint digest"
                )
            self._prepare_toy_teacher()
            count = self.config.offline_kd.collection_tasks or self.config.train.rollouts_per_cycle
            tasks = self._next_tasks(count)
            trajectories, stats = self._collect(
                tasks,
                oracle=False,
                rollout_seed_base=self.config.offline_kd.collection_seed,
            )
            swap = self.plan.strategy is MemoryStrategy.SWAP
            student_state = None
            if swap:
                student_state = self._student_off_device()
                self._teacher_to_device()
            try:
                samples = self._build_samples(trajectories)
            finally:
                if swap:
                    self._teacher_off_device()
                    self._student_on_device()
                    if student_state is not None:
                        self.student.load_trainable_state_dict(student_state)
            if swap:
                samples = self._reload_targets_from_cache(samples)
            self._offline_samples = samples
            self._persist_offline_dataset(samples)

            import json

            manifest = json.loads(self.paths.offline_dataset_manifest.read_text(encoding="utf-8"))
            summary = {
                "dataset_digest": self.offline_dataset_digest,
                "trajectories": len(samples),
                "rollouts": stats.rollouts,
                "parameter_version": self.parameter_version,
                "manifest": manifest,
            }
            write_json(self.paths.root / "offline-preparation.json", summary)
            self.events.emit(
                "offline_dataset_prepared",
                dataset_digest=self.offline_dataset_digest,
                trajectories=len(samples),
                parameter_version=self.parameter_version,
            )
            return summary
        finally:
            self._operation_guard.release()

    def _attach_persisted_offline_dataset(self) -> None:
        """Copy a validated immutable bundle into this run before optimization."""
        raw_source = self.config.offline_kd.dataset_path
        if not raw_source:
            raise ConfigError("persisted offline KD has no dataset_path")
        source = Path(raw_source)
        if (source / "offline-dataset" / "manifest.json").is_file():
            dataset = source / "offline-dataset"
            cache = source / "teacher-cache"
        elif (source / "manifest.json").is_file():
            dataset = source
            cache = source.parent / "teacher-cache"
        else:
            raise CheckpointError(f"persisted offline dataset manifest not found under {source}")
        if not cache.is_dir():
            raise CheckpointError(f"persisted offline teacher cache not found: {cache}")

        import json

        manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        dataset_checkpoint_digest = manifest.get("cold_start_checkpoint_digest")
        expected_checkpoint_digest = self._offline_collection_checkpoint_digest
        if expected_checkpoint_digest and dataset_checkpoint_digest != expected_checkpoint_digest:
            raise CheckpointError(
                "persisted offline dataset cold-start checkpoint digest does not match "
                "the loaded checkpoint"
            )
        expected_schedule = self.config.offline_kd.task_schedule_digest
        if expected_schedule and manifest.get("task_schedule_digest") != expected_schedule:
            raise CheckpointError(
                "persisted offline dataset task schedule digest does not match the recipe"
            )
        shutil.copytree(dataset, self.paths.offline_dataset)
        shutil.copytree(cache, self.paths.teacher_cache, dirs_exist_ok=True)
        self._offline_collection_checkpoint_digest = dataset_checkpoint_digest
        self._load_offline_dataset(expected_digest=str(manifest.get("dataset_digest") or ""))
        self.task_cursor = len(self._offline_samples or [])
        self.events.emit(
            "persisted_offline_dataset_attached",
            dataset_digest=self.offline_dataset_digest,
            source=source.name,
        )

    def _load_offline_dataset(self, *, expected_digest: str) -> None:
        from miniverl.losses.bucketed import bucketed_teacher_entropy
        from miniverl.losses.chunked import (
            BucketedTargetProvider,
            VerlTopKTailTargetProvider,
            VerlTopKTargetProvider,
        )
        from miniverl.teachers.base import TeacherScoreResult
        from miniverl.training.offline_dataset import load_offline_dataset

        cache = self._open_cache()
        manifest, trajectories = load_offline_dataset(
            self.paths,
            cache=cache,
            expected_digest=expected_digest,
        )
        if manifest.get("tokenizer_identity") != getattr(self.tokenizer, "identity", {}):
            raise CheckpointError("offline dataset tokenizer identity changed")
        if manifest.get("teacher_identity") != self._teacher_identity():
            raise CheckpointError("offline dataset teacher identity changed")
        expected_schedule = self.config.offline_kd.task_schedule_digest
        if expected_schedule and manifest.get("task_schedule_digest") != expected_schedule:
            raise CheckpointError("offline dataset task schedule digest changed")

        privileged = bool(
            self.config.models.teacher is not None
            and self.config.models.teacher.mode is TeacherContextMode.PRIVILEGED_CONTEXT
        )
        task_by_id = {task.task_id: task for split in self.splits.values() for task in split}
        samples: list[TrainSample] = []
        for trajectory in trajectories:
            selection = select_positions(
                trajectory,
                self.config.selection,
                run_seed=self.config.run.seed,
            )
            teacher_view = None
            if privileged:
                assert self.runner is not None
                task = task_by_id.get(trajectory.task_id)
                if task is None:
                    raise CheckpointError(
                        f"offline trajectory references unknown task {trajectory.task_id!r}"
                    )
                teacher_view = self.runner.privileged_render(trajectory, task)
            alignment = build_alignment_map(
                trajectory,
                selection.positions,
                selection.weights,
                teacher=teacher_view,
            )
            batch = cache.read(trajectory.trajectory_id, device=self.plan.device)
            if batch.positions.tolist() != alignment.teacher_prediction_positions:
                raise CheckpointError(
                    f"offline target positions changed for {trajectory.trajectory_id!r}"
                )
            if batch.target_token_ids.tolist() != alignment.target_token_ids:
                raise CheckpointError(
                    f"offline target token IDs changed for {trajectory.trajectory_id!r}"
                )
            if batch.span_types != alignment.span_types:
                raise CheckpointError(
                    f"offline span order changed for {trajectory.trajectory_id!r}"
                )
            provider = (
                VerlTopKTargetProvider(
                    topk_indices=batch.topk_indices,
                    topk_log_probs=batch.topk_log_probs,
                    log_prob_min_clamp=self.config.loss.log_prob_min_clamp,
                    loss_max_clamp=self.config.loss.loss_max_clamp,
                )
                if self.config.loss.mode is LossMode.VERL_FORWARD_KL_TOPK
                else VerlTopKTailTargetProvider(
                    topk_indices=batch.topk_indices,
                    topk_log_probs=batch.topk_log_probs,
                    tail_epsilon=self.config.loss.tail_epsilon,
                    log_prob_min_clamp=self.config.loss.log_prob_min_clamp,
                    loss_max_clamp=self.config.loss.loss_max_clamp,
                )
                if self.config.loss.mode is LossMode.VERL_FORWARD_KL_TOPK_TAIL
                else BucketedTargetProvider(
                    topk_indices=batch.topk_indices,
                    topk_log_probs=batch.topk_log_probs,
                    tail_log_prob=batch.tail_log_prob,
                    divergence_name=self.config.loss.divergence.value,
                    temperature=self.config.loss.temperature,
                    scale_by_temperature_squared=(self.config.loss.scale_by_temperature_squared),
                    jsd_beta=self.config.loss.jsd_beta,
                    tail_epsilon=self.config.loss.tail_epsilon,
                )
            )
            teacher_score = TeacherScoreResult(
                trajectory_id=trajectory.trajectory_id,
                policy_version=trajectory.policy_version,
                shape="cached",
                provider=provider,
                target_token_ids=batch.target_token_ids,
                weights=batch.weights,
                span_types=list(batch.span_types),
                teacher_entropy=bucketed_teacher_entropy(
                    batch.topk_log_probs,
                    batch.tail_log_prob,
                    tail_epsilon=self.config.loss.tail_epsilon,
                ),
                num_positions=int(batch.positions.numel()),
                cacheable=batch,
                metrics={"selected_positions": float(batch.positions.numel())},
            )
            samples.append(
                TrainSample(
                    trajectory=trajectory,
                    alignment=alignment,
                    selection=selection,
                    teacher=teacher_score,
                )
            )
        selected = manifest.get("selected_positions", [])
        rebuilt = [
            {
                "trajectory_id": sample.trajectory.trajectory_id,
                "count": len(sample.alignment.student_prediction_positions),
                "positions": list(sample.alignment.student_prediction_positions),
            }
            for sample in samples
        ]
        if rebuilt != selected:
            raise CheckpointError("offline dataset selection no longer matches its manifest")
        self._offline_samples = samples
        self.offline_dataset_digest = expected_digest or str(manifest["dataset_digest"])
        self.events.emit(
            "offline_dataset_loaded",
            dataset_digest=self.offline_dataset_digest,
            trajectories=len(samples),
        )

    def _build_samples(self, trajectories: list[Trajectory]) -> list[TrainSample]:
        """Select positions, align, and (for KD modes) score with the teacher."""
        config = self.config
        samples: list[TrainSample] = []
        selections: list[SelectionStats] = []
        privileged = bool(
            config.models.teacher is not None
            and config.models.teacher.mode is TeacherContextMode.PRIVILEGED_CONTEXT
        )
        task_by_id = {t.task_id: t for split in self.splits.values() for t in split}

        for traj in trajectories:
            selection = select_positions(traj, config.selection, run_seed=config.run.seed)
            selections.append(selection.stats)
            if selection.stats.gate_decision is not None:
                selected = set(selection.positions)
                self.events.emit(
                    "alignment_gate_decision",
                    trajectory_id=traj.trajectory_id,
                    task_id=traj.task_id,
                    gate_version=selection.stats.gate_version,
                    gate_signal=selection.stats.gate_signal,
                    decision=selection.stats.gate_decision,
                    spans=[
                        {
                            "span_type": span.span_type.value,
                            "start": span.start,
                            "end": span.end,
                            "selected_positions": sum(
                                1
                                for position in range(span.start, span.end)
                                if position in selected
                            ),
                        }
                        for span in traj.spans
                        if span.is_critical
                    ],
                )
            if not selection.positions:
                continue
            teacher_view: Trajectory | None = None
            if privileged and self.scorer is not None:
                assert self.runner is not None
                task = task_by_id.get(traj.task_id)
                if task is not None:
                    teacher_view = self.runner.privileged_render(traj, task)
            alignment = build_alignment_map(
                traj, selection.positions, selection.weights, teacher=teacher_view
            )
            samples.append(TrainSample(trajectory=traj, alignment=alignment, selection=selection))

        self._last_selection_stats = selections

        if self.scorer is None or config.run.mode is TrainingMode.SFT:
            return samples

        cache = self._open_cache()
        for sample in samples:
            teacher_view = None
            if privileged:
                assert self.runner is not None
                task = task_by_id.get(sample.trajectory.task_id)
                if task is not None:
                    teacher_view = self.runner.privileged_render(sample.trajectory, task)
            result = self.scorer.score(
                student=sample.trajectory,
                alignment=sample.alignment,
                teacher_view=teacher_view,
            )
            sample.teacher = result
            if result.cacheable is not None:
                cache.write(
                    result.cacheable,
                    selector=config.selection.selector.value,
                    tail_is_exact_zero=config.loss.mode is LossMode.EXACT_FULL_VOCAB,
                )
        cache.flush()
        return samples

    def _score_task_rewards(
        self, trajectories: list[Trajectory], *, defer_advantages: bool = False
    ) -> None:
        """Score one complete rollout group and attach explicit task advantages."""
        if self.config.loss.mode not in {
            LossMode.VERL_PG_K1_REWARDED,
            LossMode.VERL_RL_POLICY,
        }:
            return
        if self.reward_provider is None:
            raise ConfigError("reward-driven policy training requires a configured reward provider")
        if self.config.algorithm.name is RLAlgorithm.PPO and not defer_advantages:
            self._score_critic_values(trajectories)
        from miniverl.rewards import (
            AdvantageComposer,
            AdvantageMode,
            RewardRequest,
            RewardStatus,
            score_reward_requests,
        )

        groups: dict[str, list[tuple[Trajectory, Any]]] = {}
        pending: list[tuple[Trajectory, Any]] = []
        for trajectory in trajectories:
            if (
                trajectory.prompt_group_id is None
                or trajectory.sample_index is None
                or trajectory.samples_per_prompt is None
            ):
                raise ConfigError("reward-driven policy training requires grouped trajectories")
            metadata = trajectory.metadata
            row_digest = metadata.get("row_digest")
            data_source = metadata.get("data_source")
            if (
                not isinstance(row_digest, str)
                or not isinstance(data_source, str)
                or not data_source
            ):
                raise ConfigError("reward trajectory is missing bound row/data provenance")
            extra = metadata.get("extra_info")
            ground_truth = extra.get("ground_truth") if isinstance(extra, dict) else None
            if ground_truth is None and isinstance(metadata.get("reward_model"), dict):
                ground_truth = metadata["reward_model"].get("ground_truth")
            response = "".join(
                span.text
                for span in trajectory.spans
                if span.span_type in {SpanType.ASSISTANT_TEXT, SpanType.ASSISTANT_FINAL}
            )
            if metadata.get("raw_prompt") is not None:
                eos = getattr(getattr(self.tokenizer, "_tok", None), "eos_token", None)
                if isinstance(eos, str) and eos:
                    response = response.replace(eos, "")
            first_generated = next(
                (
                    index
                    for index, generated in enumerate(trajectory.model_generated_mask)
                    if generated
                ),
                len(trajectory.token_ids),
            )
            decode = getattr(getattr(self, "tokenizer", None), "decode", None)
            prompt_text = (
                decode(trajectory.token_ids[:first_generated])
                if callable(decode)
                else str(metadata.get("prompt_text", ""))
            )
            request = RewardRequest.create(
                trajectory_id=trajectory.trajectory_id,
                prompt_group_id=trajectory.prompt_group_id,
                sample_index=trajectory.sample_index,
                samples_per_prompt=trajectory.samples_per_prompt,
                row_digest=row_digest,
                response_text=response,
                prompt_text=prompt_text,
                reward_model=metadata.get("reward_model"),
                ground_truth=ground_truth,
                data_source=data_source,
                raw_prompt=metadata.get("raw_prompt"),
                extra_info=extra if metadata.get("raw_prompt") is not None else None,
            )
            if metadata.get("raw_prompt") is not None:
                from miniverl.rewards.trajectory import trajectory_reward_request

                request = trajectory_reward_request(trajectory, self.tokenizer)
            pending.append((trajectory, request))
        reward_actor_state = None
        reward_role = self.reward_provider
        reward_model = self.config.reward.model
        phased_reward = bool(reward_model is not None and reward_model.offload_between_phases)
        try:
            if phased_reward:
                reward_actor_state = self._student_off_device()
                mover = getattr(reward_role, "to_device", None)
                if not callable(mover):  # pragma: no cover - built-in contract guard
                    raise LifecycleError("phased reward model does not expose to_device")
                mover(self.plan.device)
            results = score_reward_requests(
                reward_role,
                [request for _, request in pending],
            )
        finally:
            if phased_reward:
                releaser = getattr(reward_role, "release", None)
                if callable(releaser):
                    releaser()
                self._student_on_device()
                if reward_actor_state is not None:
                    self.student.load_trainable_state_dict(reward_actor_state)
        for (trajectory, _), result in zip(pending, results, strict=True):
            self.reward_log.write(result.model_dump(mode="json"))
            if result.status is not RewardStatus.OK or result.raw_reward is None:
                raise ConfigError(
                    f"reward provider failed closed for {trajectory.trajectory_id}: "
                    f"{result.failure_category or result.status.value}: {result.detail or ''}"
                )
            group_id = trajectory.prompt_group_id
            assert group_id is not None
            groups.setdefault(group_id, []).append((trajectory, result))

        if self.config.loss.mode is LossMode.VERL_RL_POLICY:
            if defer_advantages:
                for members in groups.values():
                    for trajectory, result in members:
                        trajectory.metadata["task_reward"] = result.model_dump(mode="json")
                return
            self._attach_rl_advantages(groups)
            return

        composer = AdvantageComposer(
            mode=AdvantageMode(self.config.loss.advantage_mode),
            distillation_coef=self.config.loss.distillation_coef,
            task_reward_coef=self.config.loss.task_reward_coef,
        )
        for group_id, members in groups.items():
            members.sort(key=lambda item: int(item[0].sample_index or 0))
            expected = members[0][0].samples_per_prompt
            if len(members) != expected:
                raise ConfigError(f"reward group {group_id!r} is incomplete")
            composition = composer.compose_group([float(item[1].raw_reward) for item in members])
            for (trajectory, result), advantage in zip(
                members, composition.task_advantages, strict=True
            ):
                trajectory.metadata["task_reward"] = result.model_dump(mode="json")
                trajectory.metadata["task_advantage"] = advantage
                trajectory.metadata["advantage_composition"] = {
                    "implementation_version": composition.implementation_version,
                    "mode": composition.mode.value,
                    "distillation_coef": composition.distillation_coef,
                    "task_reward_coef": composition.task_reward_coef,
                    "zero_variance": composition.zero_variance,
                }
                self.advantage_log.write(
                    {
                        "trajectory_id": trajectory.trajectory_id,
                        "prompt_group_id": group_id,
                        "sample_index": trajectory.sample_index,
                        "reward_input_digest": result.input_digest,
                        "reward_provider_identity_digest": result.provider.digest,
                        "raw_task_reward": result.raw_reward,
                        "task_advantage": advantage,
                        **trajectory.metadata["advantage_composition"],
                    }
                )
                trajectory.verification = VerificationRecord(
                    solved=bool(result.raw_reward > 0.0),
                    reward=float(result.raw_reward),
                    failure_category=result.failure_category,
                    detail=result.detail,
                )

    def _recompute_vllm_rl_logprobs(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        """Recompute exact HF actor behavior log-probs and measure vLLM sampler drift.

        Matches upstream verl v0.10.0 ``rollout_logprobs_mismatch`` diagnostics:
        actor behavior log-probs use the HF actor at ``rollout.temperature`` in
        chunked O(chunk_size * V) VRAM, while vLLM's raw sampler log-probs are
        compared against HF raw log-probs (T=1.0) computed in the same chunk pass.
        """
        import torch

        threshold = float(self.config.rollout.engine.mismatch_threshold)
        temperature = float(self.config.rollout.temperature)
        chunk_size = int(self.config.loss.chunk_size)
        was_training = bool(getattr(getattr(self.student, "model", None), "training", False))
        self.student.set_train(False)
        total_tokens = 0
        total_mismatch = 0
        max_abs_diff = 0.0
        sum_abs_diff = 0.0
        try:
            for trajectory in trajectories:
                target_positions = [
                    index
                    for index, generated in enumerate(trajectory.model_generated_mask)
                    if generated
                ]
                prediction_positions = [index - 1 for index in target_positions]
                target_ids = [trajectory.token_ids[index] for index in target_positions]
                behavior_lp, raw_lp = self.student.selected_token_log_probs_with_raw(
                    trajectory.token_ids,
                    prediction_positions,
                    target_ids,
                    temperature=temperature,
                    chunk_size=chunk_size,
                )
                trajectory.metadata["actor_rollout_log_probs"] = [
                    float(value) for value in behavior_lp.tolist()
                ]
                trajectory.metadata["actor_rollout_logprob_source"] = "hf_recompute"
                vllm_raw = trajectory.metadata.get("vllm_sampler_log_probs")
                if isinstance(vllm_raw, list) and len(vllm_raw) == len(target_positions):
                    vllm_tensor = torch.tensor(vllm_raw, dtype=torch.float32)
                    diff = (raw_lp - vllm_tensor).abs()
                    count = int((diff > threshold).sum().item())
                    n_tok = int(diff.numel())
                    traj_max = float(diff.max().item()) if n_tok else 0.0
                    traj_mean = float(diff.mean().item()) if n_tok else 0.0
                    trajectory.metadata["rollout_logprobs_mismatch"] = {
                        "count": count,
                        "tokens": n_tok,
                        "rate": (count / n_tok) if n_tok else 0.0,
                        "diff_max": traj_max,
                        "diff_mean": traj_mean,
                        "threshold": threshold,
                    }
                    total_tokens += n_tok
                    total_mismatch += count
                    max_abs_diff = max(max_abs_diff, traj_max)
                    sum_abs_diff += float(diff.sum().item())
        finally:
            if was_training:
                self.student.set_train(True)
        return {
            "rollout_logprobs_mismatch_count": total_mismatch,
            "rollout_logprobs_mismatch_tokens": total_tokens,
            "rollout_logprobs_mismatch_rate": (
                (total_mismatch / total_tokens) if total_tokens else 0.0
            ),
            "rollout_logprobs_mismatch_diff_max": max_abs_diff,
            "rollout_logprobs_mismatch_diff_mean": (
                (sum_abs_diff / total_tokens) if total_tokens else 0.0
            ),
            "threshold": threshold,
        }

    def _attach_rl_advantages(self, groups: dict[str, list[tuple[Trajectory, Any]]]) -> None:
        """Compute one pinned verl estimator over complete reward groups."""
        import torch

        from miniverl.algorithms.advantages import (
            dapo_overlong_reward_penalty,
            gae_advantage_return,
            grpo_outcome_advantage,
            reinforce_plus_plus_advantage,
            rloo_outcome_advantage,
        )

        ordered: list[tuple[Trajectory, Any]] = []
        group_ids: list[str] = []
        for group_id, members in groups.items():
            members.sort(key=lambda item: int(item[0].sample_index or 0))
            expected = int(members[0][0].samples_per_prompt or 0)
            if len(members) != expected:
                raise ConfigError(f"reward group {group_id!r} is incomplete")
            ordered.extend(members)
            group_ids.extend([group_id] * len(members))
        lengths = [sum(trajectory.model_generated_mask) for trajectory, _ in ordered]
        if not lengths or any(length < 1 for length in lengths):
            raise ConfigError("RL requires a non-empty generated response for every sample")
        width = max(lengths)
        rewards = torch.zeros((len(ordered), width), dtype=torch.float32)
        mask = torch.zeros_like(rewards)
        kl_rows = torch.zeros_like(rewards)
        for row, ((_, result), length) in enumerate(zip(ordered, lengths, strict=True)):
            mask[row, :length] = 1.0
            rewards[row, length - 1] = float(result.raw_reward)

        if self.config.algorithm.overlong_buffer_len > 0:
            max_resp = self.config.algorithm.overlong_max_response_length
            if max_resp is None:
                max_resp = (
                    min(
                        self.config.rollout.max_new_tokens_per_turn,
                        self.config.source.max_response_length,
                    )
                    if isinstance(self.config.source, VerlParquetSourceConfig)
                    else self.config.rollout.max_new_tokens_per_turn
                )
            penalties = dapo_overlong_reward_penalty(
                lengths,
                max_response_length=max_resp,
                buffer_len=self.config.algorithm.overlong_buffer_len,
                penalty_factor=self.config.algorithm.overlong_penalty_factor,
            )
            for row, ((trajectory, _), length) in enumerate(zip(ordered, lengths, strict=True)):
                penalty_val = float(penalties[row].item())
                rewards[row, length - 1] += penalty_val
                trajectory.metadata["overlong_shaping"] = {
                    "response_length": length,
                    "max_response_length": max_resp,
                    "buffer_len": self.config.algorithm.overlong_buffer_len,
                    "penalty_factor": self.config.algorithm.overlong_penalty_factor,
                    "penalty": penalty_val,
                }

        if self.config.algorithm.kl_coef > 0.0 or self.config.algorithm.actor_kl_coef > 0.0:
            if self.reference is None:  # pragma: no cover - RunConfig/build guard
                raise ConfigError("RL reference KL requires a loaded reference policy")
            from miniverl.algorithms.kl import reference_kl_penalty

            for row, (trajectory, _) in enumerate(ordered):
                target_positions = [
                    index
                    for index, generated in enumerate(trajectory.model_generated_mask)
                    if generated
                ]
                prediction_positions = [index - 1 for index in target_positions]
                target_ids = [trajectory.token_ids[index] for index in target_positions]
                reference_log_probs = self.reference.selected_token_log_probs(
                    trajectory.token_ids,
                    prediction_positions,
                    target_ids,
                    temperature=self.config.rollout.temperature,
                    chunk_size=self.config.loss.chunk_size,
                )
                old_values = trajectory.metadata.get("actor_rollout_log_probs")
                if not isinstance(old_values, list) or len(old_values) != len(target_positions):
                    raise ConfigError("RL trajectory lacks behavior log-probs for reference KL")
                old = torch.tensor(old_values, dtype=torch.float32)
                penalty = reference_kl_penalty(
                    old,
                    reference_log_probs,
                    penalty=self.config.algorithm.kl_penalty,
                )
                length = lengths[row]
                kl_rows[row, :length] = penalty
                if self.config.algorithm.kl_coef > 0.0:
                    rewards[row, :length] -= self.config.algorithm.kl_coef * penalty
                trajectory.metadata["reference_log_probs"] = reference_log_probs.tolist()
                trajectory.metadata["reward_kl"] = {
                    "penalty": self.config.algorithm.kl_penalty,
                    "coefficient": self.config.algorithm.kl_coef,
                    "token_values": penalty.tolist(),
                    "mean": float(penalty.mean()),
                }

        algorithm = self.config.algorithm.name
        if algorithm in {RLAlgorithm.GRPO, RLAlgorithm.DR_GRPO, RLAlgorithm.DAPO}:
            output = grpo_outcome_advantage(
                rewards,
                mask,
                group_ids,
                epsilon=self.config.algorithm.epsilon,
                normalize_by_std=algorithm is not RLAlgorithm.DR_GRPO,
            )
        elif algorithm is RLAlgorithm.RLOO:
            output = rloo_outcome_advantage(rewards, mask, group_ids)
        elif algorithm is RLAlgorithm.REINFORCE_PLUS_PLUS:
            output = reinforce_plus_plus_advantage(
                rewards,
                mask,
                gamma=self.config.algorithm.gamma,
            )
        elif algorithm is RLAlgorithm.PPO:
            values = torch.zeros_like(rewards)
            for row, (trajectory, _) in enumerate(ordered):
                old_values = trajectory.metadata.get("critic_old_values")
                if not isinstance(old_values, list) or len(old_values) != lengths[row]:
                    raise ConfigError("PPO trajectory lacks aligned old critic values")
                values[row, : lengths[row]] = torch.tensor(old_values, dtype=torch.float32)
            output = gae_advantage_return(
                rewards,
                values,
                mask,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
            )
        else:  # pragma: no cover - RunConfig closes this set
            raise ConfigError(f"unsupported RL algorithm {algorithm.value!r}")

        for row, (trajectory, result) in enumerate(ordered):
            length = lengths[row]
            advantages = [float(value) for value in output.advantages[row, :length].tolist()]
            trajectory.metadata["task_reward"] = result.model_dump(mode="json")
            trajectory.metadata["rl_advantages"] = advantages
            if algorithm is RLAlgorithm.PPO:
                trajectory.metadata["ppo_returns"] = [
                    float(value) for value in output.returns[row, :length].tolist()
                ]
            trajectory.metadata["advantage_estimator"] = {
                "name": algorithm.value,
                "implementation_version": self.config.algorithm.implementation_version,
                "gamma": self.config.algorithm.gamma,
                "lambda": self.config.algorithm.lam,
                "epsilon": self.config.algorithm.epsilon,
                "zero_variance_groups": output.zero_variance_groups,
                "reward_kl_mean": float(kl_rows[row, :length].mean()),
                "reward_kl_coefficient": self.config.algorithm.kl_coef,
            }
            trajectory.verification = VerificationRecord(
                solved=bool(result.raw_reward > 0.0),
                reward=float(result.raw_reward),
                failure_category=result.failure_category,
                detail=result.detail,
            )
            self.advantage_log.write(
                {
                    "trajectory_id": trajectory.trajectory_id,
                    "prompt_group_id": trajectory.prompt_group_id,
                    "sample_index": trajectory.sample_index,
                    "reward_input_digest": result.input_digest,
                    "reward_provider_identity_digest": result.provider.digest,
                    "raw_task_reward": result.raw_reward,
                    "advantages": advantages,
                    "returns": (
                        trajectory.metadata.get("ppo_returns")
                        if algorithm is RLAlgorithm.PPO
                        else None
                    ),
                    **trajectory.metadata["advantage_estimator"],
                }
            )

    # -- optimization --------------------------------------------------------------

    def _score_critic_values(self, trajectories: list[Trajectory]) -> None:
        """Delegate old-value binding to the PPO phase runtime."""
        self._ppo_runtime.score_old_values(trajectories)

    def _compute_critic_group_gradients(self, group: list[TrainSample]) -> dict[str, Any]:
        """Delegate one critic minibatch to the PPO phase runtime."""
        return self._ppo_runtime.compute_group_gradients(group)

    def _commit_critic_update(self) -> dict[str, float]:
        """Delegate a critic optimizer commit to the PPO phase runtime."""
        return self._ppo_runtime.commit_update()

    def _optimize_critic(self, samples: list[TrainSample]) -> list[dict[str, Any]]:
        """Delegate the complete critic phase to the PPO phase runtime."""
        return self._ppo_runtime.optimize(samples)

    def _loss_by_span_type(
        self,
        sample: TrainSample,
        per_token_objective: Any,
    ) -> dict[str, list[float]]:
        totals: dict[str, list[float]] = {}
        weights = sample.alignment.token_weights
        for value, weight, span in zip(
            per_token_objective.tolist(),
            weights,
            sample.alignment.span_types,
            strict=True,
        ):
            entry = totals.setdefault(span, [0.0, 0.0])
            entry[0] += value * weight
            entry[1] += weight
        return totals

    def _compute_group_gradients(
        self,
        group: list[TrainSample],
        chunk_size: int,
    ) -> dict[str, Any]:
        """Retryable forward/backward phase; never mutates optimizer parameters."""
        import torch

        from miniverl.losses.chunked import chunked_selected_position_loss
        from miniverl.training.batching import (
            build_padded_trajectory_batch,
            concatenate_target_providers,
            deterministic_padded_token_batches,
            normalize_trajectory_weights,
        )

        config = self.config
        optimizer = self.optimizer
        if optimizer is None:
            raise LifecycleError("training gradients are unavailable in evaluation-only mode")
        optimizer.zero_grad(set_to_none=True)
        self.student.set_train(True)
        device = self.student.device
        loss_total = 0.0
        positions_total = 0
        entropy_sum = 0.0
        entropy_count = 0
        span_losses: dict[str, list[float]] = {}
        divergence_total = 0.0
        sampled_nll_total = 0.0
        oracle_ce_total = 0.0
        divergence_available = False
        sampled_nll_available = False
        oracle_ce_available = False
        verl_student_mass: list[Any] = []
        verl_teacher_mass: list[Any] = []
        verl_overlap_count: list[Any] = []
        verl_overlap_advantage: list[Any] = []
        verl_pg_estimators: list[Any] = []
        verl_pg_advantages: list[Any] = []
        verl_pg_ratios: list[Any] = []
        verl_pg_metric_rows: list[dict[str, float]] = []
        rl_advantages: list[Any] = []
        rl_ratios: list[Any] = []
        rl_metric_rows: list[dict[str, float]] = []
        group_scale = 1.0 / max(len(group), 1)
        token_mean = config.loss.aggregation is LossAggregation.TOKEN_MEAN
        group_weight_total = sum(sum(sample.alignment.token_weights) for sample in group)
        rl_weights = None
        if config.run.mode is TrainingMode.RL:
            from miniverl.losses.reduction import rl_reduction_weights

            rl_weights, rl_denominator = rl_reduction_weights(
                [torch.tensor(sample.alignment.token_weights, device=device) for sample in group],
                config.loss.aggregation.value,
                response_length=config.rollout.max_new_tokens_per_turn,
                loss_scale_factor=config.loss.loss_scale_factor,
            )
        requested_batch_size = config.train.trajectory_batch_size
        physical_batch_size = (
            len(group) if requested_batch_size == "auto" else int(requested_batch_size)
        )
        physical_batch_size = max(1, min(physical_batch_size, max(len(group), 1)))
        batch_indices = deterministic_padded_token_batches(
            [len(sample.trajectory.token_ids) for sample in group],
            batch_size=physical_batch_size,
            max_padded_tokens=config.train.max_update_padded_tokens,
            sort_by_length=config.train.length_bucketing,
        )

        for index_group in batch_indices:
            samples = [group[index] for index in index_group]
            alignments = [sample.alignment for sample in samples]
            batch = build_padded_trajectory_batch(
                token_ids=[sample.trajectory.token_ids for sample in samples],
                selected_positions=[
                    alignment.student_prediction_positions for alignment in alignments
                ],
                pad_token_id=self.tokenizer.pad_token_id,
                device=device,
            )
            hidden = self.student.hidden_states_at_batch(batch, with_grad=True)
            weight_rows = [
                torch.tensor(alignment.token_weights, dtype=torch.float32, device=device)
                for alignment in alignments
            ]
            targets = torch.cat(
                [
                    torch.tensor(
                        alignment.target_token_ids,
                        dtype=torch.long,
                        device=device,
                    )
                    for alignment in alignments
                ]
            )
            providers = [
                sample.objective_provider
                if sample.objective_provider is not None
                else sample.teacher.provider
                if sample.teacher is not None
                else None
                for sample in samples
            ]
            if all(provider is None for provider in providers):
                provider = None
            elif all(provider is not None for provider in providers):
                provider = concatenate_target_providers(
                    [provider for provider in providers if provider is not None],
                    [alignment.num_positions for alignment in alignments],
                )
            else:
                raise LifecycleError(
                    "one padded trajectory batch cannot mix SFT and distillation targets"
                )
            ce_weight = 1.0 if provider is None else config.loss.sampled_token_nll_weight
            microbatch_scale = 1.0 if token_mean else len(samples) * group_scale
            effective_weights = (
                torch.cat(weight_rows) if token_mean else normalize_trajectory_weights(weight_rows)
            )
            weight_normalizer = group_weight_total if token_mean else float(len(samples))
            if rl_weights is not None:
                effective_weights = torch.cat([rl_weights[index] for index in index_group])
                weight_normalizer = rl_denominator
                microbatch_scale = 1.0
            output = chunked_selected_position_loss(
                hidden_states=hidden,
                lm_head=self.student.project,
                weights=effective_weights,
                weight_normalizer=weight_normalizer,
                provider=provider,
                target_token_ids=targets,
                ce_weight=ce_weight,
                chunk_size=chunk_size,
                backward=True,
                loss_scale=microbatch_scale,
            )
            for target_provider in providers:
                diagnostics = getattr(target_provider, "diagnostics", None)
                if not isinstance(diagnostics, list):
                    continue
                for values in diagnostics:
                    if "student_mass" in values:
                        verl_student_mass.append(values["student_mass"])
                        verl_teacher_mass.append(values["teacher_mass"])
                        verl_overlap_count.append(values["overlap_count"])
                        verl_overlap_advantage.append(values["overlap_token_advantage"])
                    elif "estimator" in values:
                        verl_pg_estimators.append(values["estimator"])
                        verl_pg_advantages.append(values["advantages"])
                        verl_pg_ratios.append(values["ratio"])
                        verl_pg_metric_rows.append(
                            {
                                key: float(value)
                                for key, value in values.items()
                                if isinstance(value, (int, float))
                            }
                        )
                    elif "advantages" in values and "ratio" in values:
                        rl_advantages.append(values["advantages"])
                        rl_ratios.append(values["ratio"])
                        rl_metric_rows.append(
                            {
                                key: float(value)
                                for key, value in values.items()
                                if isinstance(value, (int, float))
                            }
                        )
                diagnostics.clear()
            loss_total += float(output.loss) * microbatch_scale
            positions_total += output.num_positions
            for sample_index, (sample, weight_tensor) in enumerate(
                zip(samples, weight_rows, strict=True)
            ):
                start = batch.selected_offsets[sample_index]
                end = batch.selected_offsets[sample_index + 1]
                for name, (numerator, denominator) in self._loss_by_span_type(
                    sample,
                    output.per_token_objective[start:end],
                ).items():
                    entry = span_losses.setdefault(name, [0.0, 0.0])
                    entry[0] += numerator
                    entry[1] += denominator
                tensor_denominator = (
                    torch.tensor(group_weight_total, device=device).clamp_min(1e-12)
                    if token_mean
                    else weight_tensor.sum().clamp_min(1e-12)
                )
                component_scale = 1.0 if token_mean else group_scale
                if rl_weights is not None:
                    weight_tensor = rl_weights[index_group[sample_index]]
                    tensor_denominator = torch.tensor(rl_denominator, device=device).clamp_min(
                        1e-12
                    )
                    component_scale = 1.0
                if output.per_token_divergence is not None:
                    divergence_available = True
                    divergence_total += (
                        float(
                            (
                                output.per_token_divergence[start:end].to(device) * weight_tensor
                            ).sum()
                            / tensor_denominator
                        )
                        * component_scale
                    )
                if output.per_token_ce is not None:
                    component = (
                        float(
                            (output.per_token_ce[start:end].to(device) * weight_tensor).sum()
                            / tensor_denominator
                        )
                        * component_scale
                    )
                    if provider is None:
                        oracle_ce_available = True
                        oracle_ce_total += component
                    else:
                        sampled_nll_available = True
                        sampled_nll_total += component
                if sample.teacher is not None and sample.teacher.teacher_entropy.numel():
                    entropy_sum += float(sample.teacher.teacher_entropy.sum())
                    entropy_count += int(sample.teacher.teacher_entropy.numel())
            del hidden, output

        result: dict[str, Any] = {
            "loss": loss_total,
            "selected_positions": positions_total,
            "trajectories_in_step": len(group),
            "physical_trajectory_batches": len(batch_indices),
            "padded_trajectory_batch_size": physical_batch_size,
            "loss_aggregation": config.loss.aggregation.value,
            "teacher_entropy_mean": (entropy_sum / entropy_count) if entropy_count else None,
            "divergence_loss": divergence_total if divergence_available else None,
            "sampled_token_nll_loss": (sampled_nll_total if sampled_nll_available else None),
            "oracle_ce_loss": oracle_ce_total if oracle_ce_available else None,
            "loss_by_span_type": {
                name: numerator / denominator if denominator else 0.0
                for name, (numerator, denominator) in sorted(span_losses.items())
            },
        }
        if verl_student_mass:
            student_mass = torch.cat(verl_student_mass).float()
            teacher_mass = torch.cat(verl_teacher_mass).float()
            overlap_count = torch.cat(verl_overlap_count).float()
            overlap_advantage = torch.cat(verl_overlap_advantage).float()
            overlap_positions = overlap_count > 0
            result["verl_forward_kl_topk"] = {
                "student_mass_mean": float(student_mass.mean()),
                "student_mass_min": float(student_mass.min()),
                "student_mass_max": float(student_mass.max()),
                "teacher_mass_mean": float(teacher_mass.mean()),
                "teacher_mass_min": float(teacher_mass.min()),
                "teacher_mass_max": float(teacher_mass.max()),
                "overlap_ratio": float(overlap_count.mean() / config.loss.top_k),
                "overlap_token_advantage": (
                    float(overlap_advantage[overlap_positions].mean())
                    if bool(overlap_positions.any())
                    else 0.0
                ),
            }
        if verl_pg_estimators:
            estimators = torch.cat(verl_pg_estimators).float()
            advantages = torch.cat(verl_pg_advantages).float()
            ratios = torch.cat(verl_pg_ratios).float()
            metric_names = sorted({key for row in verl_pg_metric_rows for key in row})
            result["verl_pg_k1"] = {
                "estimator_mean": float(estimators.mean()),
                "estimator_abs_mean": float(estimators.abs().mean()),
                "advantage_mean": float(advantages.mean()),
                "ratio_mean": float(ratios.mean()),
                **{
                    key: sum(row.get(key, 0.0) for row in verl_pg_metric_rows)
                    / len(verl_pg_metric_rows)
                    for key in metric_names
                },
            }
        if rl_advantages:
            advantages = torch.cat(rl_advantages).float()
            ratios = torch.cat(rl_ratios).float()
            metric_names = sorted(
                {key for row in rl_metric_rows for key in row if key != "metric_weight"}
            )
            metric_weight = sum(row.get("metric_weight", 1.0) for row in rl_metric_rows)
            result["verl_rl"] = {
                "algorithm": config.algorithm.name.value,
                "advantage_mean": float(advantages.mean()),
                "advantage_std": float(advantages.std(unbiased=False)),
                "ratio_mean": float(ratios.mean()),
                **{
                    key: sum(
                        row.get(key, 0.0) * row.get("metric_weight", 1.0) for row in rl_metric_rows
                    )
                    / metric_weight
                    for key in metric_names
                },
            }
        return result

    def _commit_update(self) -> dict[str, float]:
        """Non-retryable optimizer commit; ``step`` is invoked at most once."""
        import torch

        optimizer = self.optimizer
        if optimizer is None:
            raise LifecycleError("optimizer commits are unavailable in evaluation-only mode")
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                self.student.trainable_parameters(),
                self.config.train.max_grad_norm,
            )
        )
        lr = self.schedule.lr_at(
            self.cycle
            if self.config.train.lr_step_unit == "rollout_iteration"
            else self.global_step
        )
        for group_params in optimizer.param_groups:
            group_params["lr"] = lr
        try:
            optimizer.step()
        except (RuntimeError, MemoryError) as exc:
            optimizer.zero_grad(set_to_none=True)
            if gpu.is_oom_error(exc):
                raise GpuMemoryError(
                    "CUDA ran out of memory inside optimizer.step; the update may have "
                    "partially allocated optimizer state and was not retried.",
                    hint=(
                        "reducing loss.chunk_size cannot fix optimizer-state allocation. "
                        "Use a smaller model or optimizer, QLoRA/quantization, or an "
                        "8-bit optimizer, then restart from the last complete checkpoint. "
                        f"Original error: {exc}"
                    ),
                ) from exc
            raise
        optimizer.zero_grad(set_to_none=True)
        return {"grad_norm": grad_norm, "lr": lr}

    def _optimize(
        self,
        samples: list[TrainSample],
        *,
        phase: str,
        allow_ppo_replay: bool = False,
        ppo_epoch: int = 0,
    ) -> list[dict[str, Any]]:
        accum = self.config.train.gradient_accumulation_steps
        records: list[dict[str, Any]] = []
        optimizer = self.optimizer
        if optimizer is None:
            raise LifecycleError("optimization is unavailable in evaluation-only mode")
        rollout_versions = {
            int(sample.trajectory.policy_version)
            for sample in samples
            if getattr(sample, "trajectory", None) is not None
        }
        if len(rollout_versions) > 1:
            raise LifecycleError(
                "one optimizer pass cannot mix trajectories from multiple parameter versions"
            )
        rollout_policy_version = (
            next(iter(rollout_versions)) if rollout_versions else self.parameter_version
        )
        if (
            self.config.run.mode in {TrainingMode.OPD, TrainingMode.RL}
            and self.config.train.opd_freshness is OPDFreshness.STRICT
            and rollout_policy_version != self.parameter_version
            and not allow_ppo_replay
        ):
            raise LifecycleError(
                "strict on-policy training requires rollout policy version to equal the current parameter "
                f"version before update (rollout={rollout_policy_version}, "
                f"parameters={self.parameter_version})"
            )
        for start in range(0, len(samples), accum):
            group = samples[start : start + accum]
            if not group:
                continue
            if self.config.memory.reset_peak_stats_each_cycle:
                gpu.reset_peak_stats()
            started = time.perf_counter()
            retry_rng = capture_rng()

            def run(chunk: int, batch: list[TrainSample] = group) -> dict[str, Any]:
                return self._compute_group_gradients(batch, chunk)

            def note_retry(old_chunk: int, new_chunk: int) -> None:
                self.events.emit(
                    "oom_chunk_retry",
                    old_chunk=old_chunk,
                    new_chunk=new_chunk,
                    note="objective unchanged; only the projection chunk size shrank",
                )

            def clear_grads(snapshot: Any = retry_rng) -> None:
                optimizer.zero_grad(set_to_none=True)
                restore_rng(snapshot)

            record = run_with_oom_retry(
                run,
                plan=self.plan,
                memory=self.config.memory,
                on_retry=note_retry,
                cleanup=clear_grads,
            )
            record.update(self._commit_update())
            from miniverl.training.sampling import run_sampling

            if run_sampling(self.config) is not None:
                record["minibatch_trajectory_ids"] = [s.trajectory.trajectory_id for s in group]
            self.global_step += 1
            self.parameter_version += 1
            elapsed = max(time.perf_counter() - started, 1e-9)
            record.update(
                {
                    "phase": phase,
                    "cycle": self.cycle,
                    "rollout_iteration": self.cycle,
                    "step": self.global_step,
                    "global_optimizer_step": self.global_step,
                    "parameter_version": self.parameter_version,
                    "policy_version": self.policy_version,
                    "rollout_policy_version": rollout_policy_version,
                    "ppo_epoch": ppo_epoch if self.config.run.mode is TrainingMode.RL else None,
                    "seconds": round(elapsed, 4),
                    "train_selected_tokens_per_second": record["selected_positions"] / elapsed,
                    "projection_chunk_size": self.plan.chunk_size,
                    "memory": gpu.snapshot().to_dict(),
                    "ts": utc_now(),
                }
            )
            self.metrics_log.write(record)
            if self._tracker.enabled:
                self._tracker.log(record, step=self.global_step)
            records.append(record)
            if self.global_step % self.config.train.log_every_steps == 0:
                logger.info(
                    "%s step %d cycle %d loss %.4f lr %.2e positions %d",
                    phase,
                    self.global_step,
                    self.cycle,
                    record["loss"],
                    record["lr"],
                    record["selected_positions"],
                )
        return records

    # -- memory strategy ---------------------------------------------------------

    def _teacher_to_device(self) -> None:
        if self.teacher is None or self._teacher_on_device:
            return
        self.teacher.to_device(self.plan.device)
        self._teacher_on_device = True

    def _teacher_off_device(self) -> None:
        if self.teacher is None or not self._teacher_on_device:
            return
        self.teacher.release()
        self._teacher_on_device = False

    def _student_off_device(self) -> dict[str, Any]:
        state = self.student.trainable_state_dict()
        move_optimizer_state(self.optimizer, "cpu")
        self.student.release()
        if self.config.memory.empty_cache_between_phases:
            gpu.empty_cache()
        return state

    def _student_on_device(self) -> None:
        self.student.to_device(self.plan.device)
        move_optimizer_state(self.optimizer, self.plan.device)

    def _critic_to_device(self) -> None:
        if self.critic is None or self._critic_on_device:
            return
        self.critic.to_device(self.plan.device)
        move_optimizer_state(self.critic_optimizer, self.plan.device)
        self._critic_on_device = True

    def _critic_off_device(self) -> None:
        if self.critic is None or not self._critic_on_device:
            return
        move_optimizer_state(self.critic_optimizer, "cpu")
        self.critic.release()
        self._critic_on_device = False

    # -- public API -----------------------------------------------------------------

    def train(self) -> TrainResult:
        """Run once from ``ready`` and enter one terminal lifecycle state."""
        if not self._operation_guard.acquire(blocking=False):
            with self._state_guard:
                state = self._state
            raise LifecycleError(
                f"cannot train: this OPDTrainer is {state.value}",
                hint="wait for the active trainer operation to finish",
            )
        try:
            with self._state_guard:
                if self._state is not TrainerState.READY:
                    raise LifecycleError(
                        f"cannot train: this OPDTrainer is {self._state.value}",
                        hint=(
                            "construct a fresh trainer and use explicit resume/checkpoint "
                            "semantics for additional work"
                        ),
                    )
                self._state = TrainerState.RUNNING
            try:
                self._transition_manifest_to_running()
                result = self._train_impl()
            except KeyboardInterrupt as exc:
                try:
                    self._finalize_manifest(status="interrupted", error=exc)
                except BaseException as manifest_error:
                    logger.warning(
                        "manifest finalization failed while preserving KeyboardInterrupt: %s",
                        manifest_error,
                    )
                with self._state_guard:
                    self._state = TrainerState.INTERRUPTED
                raise
            except BaseException as exc:
                try:
                    self._finalize_manifest(status="failed", error=exc)
                except BaseException as manifest_error:
                    logger.warning(
                        "manifest finalization failed while preserving %s: %s",
                        type(exc).__name__,
                        manifest_error,
                    )
                with self._state_guard:
                    self._state = TrainerState.FAILED
                raise
            try:
                self._finalize_manifest(status="completed", result=result)
            except BaseException:
                with self._state_guard:
                    self._state = TrainerState.FAILED
                raise
            with self._state_guard:
                self._state = TrainerState.COMPLETED
            return result
        finally:
            self._operation_guard.release()

    def _train_impl(self) -> TrainResult:
        """Run the configured schedule and return a summary."""
        config = self.config
        started = time.perf_counter()
        self.events.emit(
            "run_start",
            run_id=self.run_id,
            mode=config.run.mode.value,
            device=self.plan.device,
            strategy=self.plan.strategy.value,
            loss_mode=config.loss.mode.value,
            divergence=config.loss.divergence.value,
            cycles=config.train.cycles,
            opd_freshness=(
                config.train.opd_freshness.value if config.run.mode is TrainingMode.OPD else None
            ),
        )
        if (
            config.run.mode is TrainingMode.OPD
            and config.train.opd_freshness is OPDFreshness.REPLAY
        ):
            self.events.emit(
                "online_distillation_replay",
                steps_per_cycle=self.optimizer_steps_per_cycle,
                note=(
                    "multiple optimizer steps may consume one rollout batch. This run "
                    "is explicitly online distillation with replay, not genuine OPD."
                ),
            )

        if (
            config.run.mode is TrainingMode.OFFLINE_KD
            and config.offline_kd.trajectory_source is OfflineKDTrajectorySource.PERSISTED
            and self._offline_samples is None
        ):
            self._attach_persisted_offline_dataset()

        if not (config.run.mode is TrainingMode.OFFLINE_KD and self._offline_samples is not None):
            self._prepare_toy_teacher()

        baseline = None
        if self._resumed:
            # A resumed run must not repeat the cold start or re-measure a
            # "baseline" that no longer describes an untrained policy.
            self.events.emit(
                "resumed",
                start_cycle=self._start_cycle,
                global_step=self.global_step,
                policy_version=self.policy_version,
                note="skipping the baseline evaluation and the SFT cold start",
            )
        else:
            alignment_warmup = (
                config.alignment is not None
                and config.train.sft_warmup_cycles > 0
                and config.run.mode is not TrainingMode.SFT
            )
            if alignment_warmup:
                self._run_sft_warmup(config.train.sft_warmup_cycles)
            if config.eval.enabled and config.eval.baseline_enabled:
                baseline = self._evaluate_impl(tag="baseline")
            if (
                config.train.sft_warmup_cycles > 0
                and config.run.mode is not TrainingMode.SFT
                and not alignment_warmup
            ):
                self._run_sft_warmup(config.train.sft_warmup_cycles)

        last_records: list[dict[str, Any]] = []
        continuation_started = time.perf_counter()
        cumulative_selected = 0
        if self._resumed:
            cumulative_selected = sum(
                int((row.get("selection") or {}).get("selected_model_tokens") or 0)
                for row in read_jsonl(self.paths.metrics)
                if str(row.get("phase", "")).endswith("_cycle")
            )
        stop_criterion: dict[str, Any] = {
            "kind": "configured_cycles",
            "target": config.train.cycles,
            "actual": self._cycles_completed,
        }
        overshoot: dict[str, Any] = {
            "axis": "optimizer_steps",
            "target": config.train.cycles,
            "actual": self._cycles_completed,
            "value": 0,
        }
        for cycle in range(self._start_cycle, config.train.cycles):
            self.cycle = cycle
            from miniverl.training.sampling import run_sampling

            if config.run.mode is TrainingMode.RL and run_sampling(config) is not None:
                # This transaction includes group selection and both role passes.
                # Interrupted partial work is replayed from this exact boundary.
                self._save_checkpoint_impl()
            last_records = self._run_cycle()
            self._cycles_completed = cycle + 1
            cumulative_selected += int(
                (self._last_cycle_metrics.get("selection") or {}).get("selected_model_tokens") or 0
            )
            elapsed_continuation = time.perf_counter() - continuation_started
            budget_reached = False
            if config.train.max_selected_training_tokens is not None and (
                cumulative_selected >= config.train.max_selected_training_tokens
            ):
                target = config.train.max_selected_training_tokens
                stop_criterion = {
                    "kind": "selected_training_tokens",
                    "target": target,
                    "actual": cumulative_selected,
                }
                overshoot = {
                    "axis": "selected_training_tokens",
                    "target": target,
                    "actual": cumulative_selected,
                    "value": cumulative_selected - target,
                }
                budget_reached = True
            elif config.train.max_wall_seconds is not None and (
                elapsed_continuation >= config.train.max_wall_seconds
            ):
                target_seconds = config.train.max_wall_seconds
                stop_criterion = {
                    "kind": "wall_seconds",
                    "target": target_seconds,
                    "actual": elapsed_continuation,
                }
                overshoot = {
                    "axis": "wall_seconds",
                    "target": target_seconds,
                    "actual": elapsed_continuation,
                    "value": elapsed_continuation - target_seconds,
                }
                budget_reached = True
            if budget_reached:
                self.events.emit(
                    "continuation_budget_reached",
                    stop_criterion=stop_criterion,
                    overshoot=overshoot,
                    optimizer_step=self.global_step,
                )
                break
            if (
                config.eval.enabled
                and config.train.eval_every_cycles
                and (cycle + 1) % config.train.eval_every_cycles == 0
                and cycle + 1 < config.train.cycles
            ):
                self._evaluate_impl(tag=f"cycle{cycle + 1}")
            if (
                config.train.save_every_cycles
                and (cycle + 1) % config.train.save_every_cycles == 0
                and cycle + 1 < config.train.cycles
            ):
                self._save_checkpoint_impl()

        if stop_criterion["kind"] == "configured_cycles":
            stop_criterion["actual"] = self._cycles_completed
            overshoot["actual"] = self._cycles_completed
            overshoot["value"] = max(0, self._cycles_completed - config.train.cycles)

        final_eval = self._evaluate_impl(tag="final") if config.eval.enabled else None
        self._save_checkpoint_impl(name="final")
        duration = time.perf_counter() - started

        result = TrainResult(
            run_id=self.run_id,
            run_dir=self.paths.root,
            mode=config.run.mode.value,
            cycles_completed=self._cycles_completed,
            global_step=self.global_step,
            actor_update_count=self.global_step,
            critic_update_count=self.critic_update_count,
            policy_version=self.policy_version,
            parameter_version=self.parameter_version,
            rollout_policy_version=self._last_rollout_policy_version,
            duration_seconds=duration,
            stop_criterion=stop_criterion,
            overshoot=overshoot,
            final_metrics=last_records[-1] if last_records else {},
            eval=final_eval,
            baseline_eval=baseline,
        )
        summary = result.to_dict()
        if self._cache is not None:
            summary["cache"] = self._cache.stats().model_dump(mode="json")
        write_json(self.paths.eval_json, summary)
        self.events.emit(
            "run_end",
            run_id=self.run_id,
            steps=self.global_step,
            global_optimizer_step=self.global_step,
            actor_update_count=self.global_step,
            critic_update_count=self.critic_update_count,
            parameter_version=self.parameter_version,
            policy_version=self.policy_version,
            rollout_iteration=self._cycles_completed,
            rollout_policy_version=self._last_rollout_policy_version,
            seconds=round(duration, 2),
            success_rate=(final_eval or {}).get("success_rate"),
        )
        return result

    def _run_sft_warmup(self, cycles: int) -> None:
        self.events.emit("sft_warmup_start", cycles=cycles)
        for index in range(cycles):
            self.cycle = -(cycles - index)
            tasks = self._next_tasks(self.config.train.rollouts_per_cycle)
            trajectories, stats = self._collect(tasks, oracle=True)
            samples = self._build_samples_ce_only(trajectories)
            self._optimize(samples, phase="sft_warmup")
            self.events.emit("sft_warmup_cycle", cycle=index, trajectories=stats.rollouts)
        self.cycle = 0

    def _build_samples_ce_only(self, trajectories: list[Trajectory]) -> list[TrainSample]:
        samples: list[TrainSample] = []
        selections: list[SelectionStats] = []
        for traj in trajectories:
            selection = select_positions(traj, self.config.selection, run_seed=self.config.run.seed)
            selections.append(selection.stats)
            if not selection.positions:
                continue
            alignment = build_alignment_map(traj, selection.positions, selection.weights)
            samples.append(TrainSample(trajectory=traj, alignment=alignment, selection=selection))
        self._last_selection_stats = selections
        return samples

    def _build_rl_samples(self, trajectories: list[Trajectory]) -> list[TrainSample]:
        """Bind reward advantages and rollout-policy log-probs to selected response tokens."""
        import torch

        from miniverl.losses.chunked import VerlRLTargetProvider

        samples: list[TrainSample] = []
        selections: list[SelectionStats] = []
        for trajectory in trajectories:
            behavior_version = trajectory.metadata.get("actor_rollout_policy_version")
            if (
                type(behavior_version) is not int
                or behavior_version != trajectory.policy_version
                or behavior_version != self.parameter_version
            ):
                raise LifecycleError(
                    "RL behavior log-probabilities must bind the current rollout policy version"
                )
            selection = select_positions(
                trajectory,
                self.config.selection,
                run_seed=self.config.run.seed,
            )
            selections.append(selection.stats)
            if not selection.positions:
                continue
            alignment = build_alignment_map(trajectory, selection.positions, selection.weights)
            old = trajectory.metadata.get("actor_rollout_log_probs")
            advantages = trajectory.metadata.get("rl_advantages")
            generated_positions = [
                index
                for index, generated in enumerate(trajectory.model_generated_mask)
                if generated
            ]
            if selection.positions != generated_positions:
                raise ConfigError(
                    "RL selection must include every generated response token in order"
                )
            if not isinstance(old, list) or len(old) != len(generated_positions):
                raise ConfigError("RL trajectory lacks aligned behavior-policy log-probabilities")
            if not isinstance(advantages, list) or len(advantages) != len(generated_positions):
                raise ConfigError("RL trajectory lacks aligned reward advantages")
            provider = VerlRLTargetProvider(
                target_token_ids=torch.tensor(alignment.target_token_ids, dtype=torch.long),
                old_actor_log_probs=torch.tensor(old, dtype=torch.float32),
                advantages=torch.tensor(advantages, dtype=torch.float32),
                temperature=self.config.rollout.temperature,
                policy_loss_mode=self.config.loss.policy_loss_mode,
                clip_ratio=self.config.loss.clip_ratio,
                clip_ratio_low=self.config.loss.clip_ratio_low,
                clip_ratio_high=self.config.loss.clip_ratio_high,
                clip_ratio_c=self.config.loss.clip_ratio_c,
                algorithm=self.config.algorithm.name.value,
                reward_kl_mean=float((trajectory.metadata.get("reward_kl") or {}).get("mean", 0.0)),
                reward_kl_coef=self.config.algorithm.kl_coef,
                reference_log_probs=(
                    torch.tensor(trajectory.metadata["reference_log_probs"], dtype=torch.float32)
                    if self.config.algorithm.actor_kl_coef > 0.0
                    else None
                ),
                actor_kl_coef=self.config.algorithm.actor_kl_coef,
                actor_kl_penalty=self.config.algorithm.actor_kl_penalty,
                entropy_coeff=self.config.algorithm.entropy_coeff,
            )
            samples.append(
                TrainSample(
                    trajectory=trajectory,
                    alignment=alignment,
                    selection=selection,
                    objective_provider=provider,
                )
            )
        self._last_selection_stats = selections
        return samples

    def _run_cycle(self) -> list[dict[str, Any]]:
        config = self.config
        mode = config.run.mode
        cycle_started = time.perf_counter()
        rollout_policy_version = self.parameter_version
        self._last_selection_stats = []
        self._last_rollout_execution = None
        rollout_seconds = 0.0
        teacher_scoring_seconds = 0.0
        trajectories: list[Trajectory] = []

        if mode is TrainingMode.OFFLINE_KD and self._offline_samples is not None:
            samples = self._offline_batch_for_cycle()
            if samples:
                rollout_policy_version = samples[0].trajectory.policy_version
            stats = RolloutStats()
            self.events.emit(
                "offline_kd_reuse",
                cycle=self.cycle,
                trajectories=len(samples),
                note="fixed teacher targets reused; this run is explicitly not on-policy",
            )
        else:
            collection_tasks = config.train.rollouts_per_cycle
            if mode is TrainingMode.OFFLINE_KD and config.offline_kd.collection_tasks is not None:
                collection_tasks = config.offline_kd.collection_tasks
            from miniverl.training.sampling import collect_selected_groups, run_sampling

            sampling = run_sampling(config)
            select_groups = (
                mode is TrainingMode.RL
                and sampling is not None
                and (sampling.filter_metric is not None or sampling.refill_failed_groups)
            )
            tasks = [] if select_groups else self._next_tasks(collection_tasks)
            oracle = mode is TrainingMode.SFT or (
                mode is TrainingMode.OFFLINE_KD
                and config.offline_kd.trajectory_source is OfflineKDTrajectorySource.ORACLE
            )
            rollout_started = time.perf_counter()
            if select_groups:
                assert sampling is not None
                trajectories, stats = collect_selected_groups(self, sampling)
            else:
                trajectories, stats = self._collect(
                    tasks,
                    oracle=oracle,
                    rollout_seed_base=(
                        config.offline_kd.collection_seed
                        if mode is TrainingMode.OFFLINE_KD
                        and config.offline_kd.trajectory_source
                        is OfflineKDTrajectorySource.FROZEN_STUDENT
                        else None
                    ),
                )
                self._score_task_rewards(trajectories)
            if trajectories:
                rollout_policy_version = trajectories[0].policy_version
            rollout_seconds = max(time.perf_counter() - rollout_started, 1e-9)

            if mode is TrainingMode.RL:
                samples = self._build_rl_samples(trajectories)
            elif mode is TrainingMode.SFT or self.teacher is None:
                samples = self._build_samples_ce_only(trajectories)
            else:
                teacher_scoring_started = time.perf_counter()
                swap = self.plan.strategy is MemoryStrategy.SWAP
                student_state = None
                if swap:
                    student_state = self._student_off_device()
                    self._teacher_to_device()
                try:
                    samples = self._build_samples(trajectories)
                finally:
                    if swap:
                        self._teacher_off_device()
                        self._student_on_device()
                        if student_state is not None:
                            self.student.load_trainable_state_dict(student_state)
                if swap:
                    samples = self._reload_targets_from_cache(samples)
                teacher_scoring_seconds = time.perf_counter() - teacher_scoring_started

            self.events.emit(
                "rollouts_collected",
                cycle=self.cycle,
                rollout_iteration=self.cycle,
                policy_version=self.policy_version,
                parameter_version=self.parameter_version,
                rollout_policy_version=rollout_policy_version,
                trajectories=stats.rollouts,
                success_rate=(
                    None
                    if self.prompt_dataset is not None
                    else round(stats.to_dict()["success_rate"], 4)
                ),
                reward_status=(
                    "measured"
                    if mode is TrainingMode.RL or self.prompt_dataset is None
                    else "not_applicable_pure_opd"
                ),
                generated_tokens=stats.generated_tokens,
                rollout_tokens_per_second=round(stats.generated_tokens / rollout_seconds, 2),
                rollout_seconds=round(rollout_seconds, 4),
                teacher_scoring_seconds=round(teacher_scoring_seconds, 4),
                grouped_rollouts=self._group_rollout_metrics(trajectories),
            )
            if mode is TrainingMode.OFFLINE_KD:
                self._offline_samples = samples
                self._persist_offline_dataset(samples)
                samples = self._offline_batch_for_cycle()

        if not samples:
            # A selector can legitimately find nothing -- `tool_and_final` on a
            # policy that has not yet learned to emit a tool call, for instance.
            # Say so instead of reporting a cycle that quietly did no work.
            self.events.emit(
                "cycle_skipped_no_selected_positions",
                cycle=self.cycle,
                rollout_iteration=self.cycle,
                policy_version=self.policy_version,
                parameter_version=self.parameter_version,
                rollout_policy_version=rollout_policy_version,
                selector=config.selection.selector.value,
                trajectories=stats.rollouts,
                note=(
                    "no trajectory contained a token this selector would supervise, so "
                    "the cycle performed zero optimizer steps"
                ),
            )

        try:
            if mode is TrainingMode.RL:
                critic_records = (
                    self._optimize_critic(samples)
                    if config.algorithm.name is RLAlgorithm.PPO
                    else []
                )
                records = []
                from miniverl.training.sampling import epoch_samples, run_sampling

                sampling = run_sampling(config)
                orders: Iterator[list[TrainSample]] = (
                    samples for _ in range(config.algorithm.actor_ppo_epochs)
                )
                if sampling is not None:
                    orders = epoch_samples(
                        samples,
                        minibatch=config.train.gradient_accumulation_steps,
                        epochs=config.algorithm.actor_ppo_epochs,
                        shuffle=sampling.actor_shuffle,
                        seed=sampling.actor_seed,
                    )
                for epoch, ordered in enumerate(orders):
                    records.extend(
                        self._optimize(
                            ordered,
                            phase=config.run.mode.value,
                            allow_ppo_replay=epoch > 0,
                            ppo_epoch=epoch,
                        )
                    )
                if records and critic_records:
                    records[-1]["critic"] = {
                        **critic_records[-1],
                        "update_count": self.critic_update_count,
                    }
            else:
                records = self._optimize(samples, phase=config.run.mode.value)
            if config.report.enabled and self.cycle == config.train.cycles - 1:
                tokens = self._write_token_analysis(samples)
                if tokens:
                    self.events.emit("token_analysis_written", tokens=tokens)
        finally:
            # Exact resident targets can close over the teacher's projection
            # method and hidden tensors. OPD never reuses them across cycles, so
            # sever those references immediately after their final consumer.
            if mode is TrainingMode.OPD:
                for sample in samples:
                    sample.teacher = None
            if mode is TrainingMode.RL:
                for sample in samples:
                    sample.objective_provider = None
        selection_stats = aggregate_selection_stats(
            self._last_selection_stats or [sample.selection.stats for sample in samples]
        )
        selected_for_rate = selection_stats.get("selected_model_tokens")
        selected_count = (
            int(selected_for_rate) if isinstance(selected_for_rate, (int, float)) else 0
        )
        cycle_metrics: dict[str, Any] = {
            "phase": f"{config.run.mode.value}_cycle",
            "cycle": self.cycle,
            "rollout_iteration": self.cycle,
            "step": self.global_step,
            "global_optimizer_step": self.global_step,
            "parameter_version": self.parameter_version,
            "policy_version": self.policy_version,
            "rollout_policy_version": rollout_policy_version,
            "seconds": round(time.perf_counter() - cycle_started, 3),
            "rollouts": stats.to_dict(),
            "selection": selection_stats,
            "memory": gpu.snapshot().to_dict(),
            "ts": utc_now(),
        }
        # These phase timings describe the portable prompt-data runtime added
        # for the verl-style OPD path. Keep the established environment-backed
        # metric contract byte-stable so resume comparisons remain exact.
        if self.prompt_dataset is not None:
            cycle_metrics.update(
                {
                    "rollout_seconds": round(rollout_seconds, 4),
                    "teacher_scoring_seconds": round(teacher_scoring_seconds, 4),
                    "teacher_scored_positions_per_second": (
                        round(selected_count / teacher_scoring_seconds, 2)
                        if teacher_scoring_seconds > 0
                        else None
                    ),
                    "rollout_execution": self._last_rollout_execution,
                    "grouped_rollouts": self._group_rollout_metrics(trajectories),
                }
            )
        if self._cache is not None:
            cycle_metrics["cache"] = self._cache.stats().model_dump(mode="json")
        self.metrics_log.write(cycle_metrics)
        if self._tracker.enabled:
            self._tracker.log(cycle_metrics, step=self.global_step)
        self._last_cycle_metrics = cycle_metrics

        self._last_rollout_policy_version = rollout_policy_version
        if mode is TrainingMode.OPD and self._cache is not None and config.cache.keep_cycles:
            versions = sorted(self._cache.index.policy_versions())
            if len(versions) > config.cache.keep_cycles:
                removed = self._cache.prune_before(versions[-config.cache.keep_cycles])
                if removed:
                    self.events.emit("cache_pruned", removed=removed)
        # A rollout iteration is complete only after optimization (including a
        # legitimate no-op) and cycle metrics have both finished. Keeping the
        # counter here also makes an explicit checkpoint taken between public
        # train() calls resume at the next iteration.
        self._cycles_completed = max(self._cycles_completed, self.cycle + 1)
        return records

    def _group_rollout_metrics(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        """Describe logical prompt groups separately from physical batches."""

        grouped: dict[str, list[Trajectory]] = {}
        for trajectory in trajectories:
            group_id = trajectory.prompt_group_id or trajectory.task_id
            grouped.setdefault(group_id, []).append(trajectory)
        reward_variances: dict[str, float] = {}
        for group_id, members in grouped.items():
            rewards = [
                float(member.verification.reward)
                for member in members
                if member.verification is not None
            ]
            if len(rewards) == len(members) and rewards:
                mean = sum(rewards) / len(rewards)
                reward_variances[group_id] = sum((value - mean) ** 2 for value in rewards) / len(
                    rewards
                )
        execution = self._last_rollout_execution or {}
        return {
            "unique_prompts": len(grouped),
            "groups": len(grouped),
            "samples_per_prompt": self.config.rollout.samples_per_prompt,
            "trajectories": len(trajectories),
            "generated_tokens": sum(item.generated_token_count for item in trajectories),
            "per_group_reward_variance": {
                "status": "measured" if reward_variances else "not_applicable",
                "values": reward_variances,
            },
            "physical_generation_batches": int(execution.get("physical_generation_batches", 0)),
        }

    def _write_token_analysis(self, samples: list[TrainSample]) -> int:
        """Persist per-token divergence data for the report's token view.

        Only tokens that are already in the stored trajectory are described --
        the report never invents or reveals anything the policy did not emit.
        """
        import torch

        from miniverl.utils.runs import JsonlWriter

        limit = self.config.report.max_trajectories
        if limit <= 0 or not samples:
            return 0
        writer = JsonlWriter(self.paths.root / "token_analysis.jsonl")
        piece_of = getattr(self.tokenizer, "token_piece", None)
        written = 0
        self.student.set_train(False)
        with torch.no_grad():
            for sample in samples[:limit]:
                alignment = sample.alignment
                traj = sample.trajectory
                hidden = self.student.hidden_states_at(
                    traj.token_ids, alignment.student_prediction_positions, with_grad=False
                )
                per_token: list[float] = []
                student_top: list[int] = []
                for start in range(0, hidden.shape[0], self.plan.chunk_size):
                    end = min(start + self.plan.chunk_size, hidden.shape[0])
                    logits = self.student.project(hidden[start:end]).to(torch.float32)
                    student_top.extend(logits.argmax(dim=-1).tolist())
                    if sample.teacher is not None:
                        per_token.extend(
                            sample.teacher.provider.divergence(start, end, logits).tolist()
                        )
                    else:
                        log_probs = torch.log_softmax(logits, dim=-1)
                        targets = torch.tensor(
                            alignment.target_token_ids[start:end],
                            dtype=torch.long,
                            device=logits.device,
                        )
                        per_token.extend(
                            (-log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).tolist()
                        )
                    del logits
                entropy = (
                    sample.teacher.teacher_entropy.tolist()
                    if sample.teacher is not None
                    else [None] * len(per_token)
                )
                teacher_top: list[int | None] = [None] * len(per_token)
                teacher_sampled_log_prob: list[float | None] = [None] * len(per_token)
                if sample.teacher is not None and sample.teacher.cacheable is not None:
                    cacheable = sample.teacher.cacheable
                    if cacheable.topk_indices is not None:
                        teacher_top = cacheable.topk_indices[:, 0].tolist()
                    if cacheable.teacher_sampled_token_log_probs is not None:
                        teacher_sampled_log_prob = (
                            cacheable.teacher_sampled_token_log_probs.tolist()
                        )
                records = []
                max_tokens = self.config.report.max_tokens_per_trajectory
                for i, target_position in enumerate(alignment.student_prediction_positions):
                    if max_tokens and i >= max_tokens:
                        break
                    token_id = alignment.target_token_ids[i]
                    records.append(
                        {
                            "trajectory_id": traj.trajectory_id,
                            "target_position": target_position + 1,
                            "prediction_position": target_position,
                            "token_id": token_id,
                            "token_piece": piece_of(token_id) if callable(piece_of) else None,
                            "span_type": alignment.span_types[i],
                            "selected": True,
                            "weight": alignment.token_weights[i],
                            "token_loss": per_token[i] if i < len(per_token) else None,
                            "teacher_entropy": entropy[i] if i < len(entropy) else None,
                            "teacher_top_token": teacher_top[i] if i < len(teacher_top) else None,
                            "teacher_sampled_token_log_prob": (
                                teacher_sampled_log_prob[i]
                                if i < len(teacher_sampled_log_prob)
                                else None
                            ),
                            "student_top_token": student_top[i] if i < len(student_top) else None,
                        }
                    )
                for record in records:
                    writer.write(record)
                written += len(records)
                del hidden
        self.student.set_train(True)
        return written

    def _reload_targets_from_cache(self, samples: list[TrainSample]) -> list[TrainSample]:
        """Re-attach providers from the on-disk cache after the teacher is gone."""
        from miniverl.losses.chunked import (
            BucketedTargetProvider,
            VerlPGK1TargetProvider,
            VerlTopKTailTargetProvider,
            VerlTopKTargetProvider,
        )

        cache = self._open_cache()
        config = self.config
        for sample in samples:
            if sample.teacher is None:
                continue
            batch = cache.read(
                sample.trajectory.trajectory_id,
                expect_policy_version=(
                    sample.trajectory.policy_version if config.cache.strict_policy_version else None
                ),
                expect_prompt_row_digest=sample.trajectory.metadata.get("row_digest"),
                expect_actor_response_token_ids=[
                    token_id
                    for token_id, generated in zip(
                        sample.trajectory.token_ids,
                        sample.trajectory.model_generated_mask,
                        strict=True,
                    )
                    if generated
                ],
                device=self.plan.device,
            )
            if config.loss.mode in {LossMode.VERL_PG_K1, LossMode.VERL_PG_K1_REWARDED}:
                if (
                    batch.old_actor_log_probs is None
                    or batch.teacher_sampled_token_log_probs is None
                ):
                    raise CheckpointError("PG-k1 cache is missing sampled-token log-probabilities")
                sample.teacher.provider = VerlPGK1TargetProvider(
                    target_token_ids=batch.target_token_ids,
                    old_actor_log_probs=batch.old_actor_log_probs,
                    teacher_sampled_token_log_probs=batch.teacher_sampled_token_log_probs,
                    clip_ratio=config.loss.clip_ratio,
                    clip_ratio_low=config.loss.clip_ratio_low,
                    clip_ratio_high=config.loss.clip_ratio_high,
                    clip_ratio_c=config.loss.clip_ratio_c,
                    loss_max_clamp=config.loss.loss_max_clamp,
                    rewarded=config.loss.mode is LossMode.VERL_PG_K1_REWARDED,
                    task_advantage=float(sample.trajectory.metadata.get("task_advantage", 0.0)),
                    distillation_coef=config.loss.distillation_coef,
                    task_reward_coef=config.loss.task_reward_coef,
                )
            elif config.loss.mode is LossMode.VERL_FORWARD_KL_TOPK:
                sample.teacher.provider = VerlTopKTargetProvider(
                    topk_indices=batch.topk_indices,
                    topk_log_probs=batch.topk_log_probs,
                    log_prob_min_clamp=config.loss.log_prob_min_clamp,
                    loss_max_clamp=config.loss.loss_max_clamp,
                )
            elif config.loss.mode is LossMode.VERL_FORWARD_KL_TOPK_TAIL:
                sample.teacher.provider = VerlTopKTailTargetProvider(
                    topk_indices=batch.topk_indices,
                    topk_log_probs=batch.topk_log_probs,
                    tail_epsilon=config.loss.tail_epsilon,
                    log_prob_min_clamp=config.loss.log_prob_min_clamp,
                    loss_max_clamp=config.loss.loss_max_clamp,
                )
            else:
                sample.teacher.provider = BucketedTargetProvider(
                    topk_indices=batch.topk_indices,
                    topk_log_probs=batch.topk_log_probs,
                    tail_log_prob=batch.tail_log_prob,
                    divergence_name=config.loss.divergence.value,
                    temperature=config.loss.temperature,
                    scale_by_temperature_squared=config.loss.scale_by_temperature_squared,
                    jsd_beta=config.loss.jsd_beta,
                    tail_epsilon=config.loss.tail_epsilon,
                )
        return samples

    def evaluate(
        self,
        *,
        split: str | None = None,
        tasks: list[Any] | None = None,
        tag: str = "eval",
        write: bool = True,
    ) -> dict[str, Any]:
        """Run an evaluation only when no training operation owns the model."""
        self._ensure_state(
            "evaluate",
            TrainerState.READY,
            TrainerState.COMPLETED,
        )
        if not self._operation_guard.acquire(blocking=False):
            with self._state_guard:
                state = self._state
            raise LifecycleError(
                f"cannot evaluate: this OPDTrainer is {state.value}",
                hint="wait for the active trainer operation to finish",
            )
        try:
            self._ensure_state(
                "evaluate",
                TrainerState.READY,
                TrainerState.COMPLETED,
            )
            return self._evaluate_impl(split=split, tasks=tasks, tag=tag, write=write)
        finally:
            self._operation_guard.release()

    def _evaluate_impl(
        self,
        *,
        split: str | None = None,
        tasks: list[Any] | None = None,
        tag: str = "eval",
        write: bool = True,
    ) -> dict[str, Any]:
        """Deterministic greedy evaluation owned by the current operation."""
        config = self.config
        chosen_split = split or config.eval.split
        if self.prompt_dataset is not None:
            return self._evaluate_prompt_impl(
                chosen_split=chosen_split,
                prompts=tasks,
                tag=tag,
                write=write,
            )
        pool = tasks if tasks is not None else self.splits.get(chosen_split, [])
        limit = config.effective_eval_tasks if tasks is None else len(pool)
        task_offset = config.eval.task_offset if tasks is None else 0
        pool = pool[task_offset : task_offset + limit]
        if not pool:
            return {
                "tag": tag,
                "tasks": 0,
                "success_rate": 0.0,
                "global_step": self.global_step,
                "global_optimizer_step": self.global_step,
                "policy_version": self.policy_version,
                "parameter_version": self.parameter_version,
                "rollout_iteration": self._cycles_completed,
                "rollout_policy_version": self._last_rollout_policy_version,
                "note": "no eval tasks",
            }

        model = getattr(self.student, "model", None)
        was_training = getattr(model, "training", None)
        if not isinstance(was_training, bool):
            raise BackendError(
                "the student backend does not expose its current train/eval mode",
                hint="use a built-in miniVERL backend whose model has a boolean training flag",
            )
        self.student.set_train(False)
        try:
            gpu.reset_peak_stats()
            started = time.perf_counter()
            stats = RolloutStats()
            trajectories: list[Trajectory] = []
            by_difficulty: dict[str, list[int]] = {}
            assert self.runner is not None
            for offset, task in enumerate(pool):
                traj = self.runner.rollout(
                    task,
                    policy_version=self.policy_version,
                    seed=config.eval.seed + task_offset + offset,
                    temperature=config.eval.temperature,
                    max_turns=config.eval.max_turns,
                    trajectory_id=f"{task.task_id}:{tag}:v{self.policy_version}",
                )
                trajectories.append(traj)
                stats.observe(traj)
                solved = int(bool(traj.verification and traj.verification.solved))
                by_difficulty.setdefault(task.difficulty, []).append(solved)
            elapsed = max(time.perf_counter() - started, 1e-9)
            append_trajectories(self.paths.eval_trajectories, trajectories)

            from miniverl.evaluation.diagnostics import lenient_diagnostic_success_rate

            payload = {
                "tag": tag,
                "split": chosen_split,
                "tasks": len(pool),
                "policy_version": self.policy_version,
                "parameter_version": self.parameter_version,
                "global_step": self.global_step,
                "global_optimizer_step": self.global_step,
                "rollout_iteration": self._cycles_completed,
                "rollout_policy_version": self._last_rollout_policy_version,
                "temperature": config.eval.temperature,
                "task_offset": task_offset,
                "seconds": round(elapsed, 3),
                "rollout_tokens_per_second": round(stats.generated_tokens / elapsed, 2),
                "success_by_difficulty": {
                    k: sum(v) / len(v) for k, v in sorted(by_difficulty.items())
                },
                "memory": gpu.snapshot().to_dict(),
                **stats.to_dict(),
                "lenient_diagnostic_success_rate": lenient_diagnostic_success_rate(trajectories),
                "protocol_token_accuracy": None,
                "policy_competence_measurement_status": {
                    "strict_task_success_rate": "measured_primary",
                    "lenient_diagnostic_success_rate": (
                        "measured_diagnostic_not_a_replacement_for_strict"
                    ),
                    "valid_tool_call_rate": (
                        "measured"
                        if stats.tool_calls + stats.invalid_tool_calls
                        else "not_observed"
                    ),
                    "parse_valid_tool_call_rate": (
                        "measured" if stats.emitted_tool_calls else "not_observed"
                    ),
                    "tool_execution_success_rate": (
                        "measured" if stats.parsed_tool_calls else "not_observed"
                    ),
                    "tool_execution_error_rate": (
                        "measured" if stats.parsed_tool_calls else "not_observed"
                    ),
                    "final_answer_format_validity_rate": "measured",
                    "protocol_token_accuracy": (
                        "not_applicable_free_running_trajectories_have_no_aligned_token_target"
                    ),
                },
            }
            if write:
                self.metrics_log.write({"phase": "eval", **payload, "ts": utc_now()})
            self.events.emit(
                "eval",
                tag=tag,
                tasks=len(pool),
                success_rate=round(payload["success_rate"], 4),
                avg_turns=round(payload["avg_turns"], 2),
            )
            return payload
        finally:
            self.student.set_train(was_training)

    def _evaluate_prompt_impl(
        self,
        *,
        chosen_split: str,
        prompts: list[Any] | None,
        tag: str,
        write: bool,
    ) -> dict[str, Any]:
        """Generate validation responses without inventing a reward or success metric."""
        from itertools import islice

        from miniverl.data.verl_parquet import render_prompt
        from miniverl.runtime.rollout import PromptDatasetRolloutRuntime

        config = self.config
        assert isinstance(config.source, VerlParquetSourceConfig)
        assert self.prompt_dataset is not None
        assert self.prompt_dataset_manifest is not None
        if chosen_split not in {"eval", "val"}:
            raise ConfigError(
                "Parquet prompt evaluation uses the validation files",
                hint="set eval.split=eval (the compatibility name for source.val_files)",
            )
        if prompts is None:
            available = self.prompt_dataset_manifest.rows["val"]
            limit = config.eval.tasks if config.eval.tasks is not None else available
            records = islice(
                self.prompt_dataset.iter_split("val", epoch=0),
                config.eval.task_offset,
                config.eval.task_offset + limit,
            )
            prompts = [render_prompt(record, self.tokenizer, config.source) for record in records]
        if not prompts:
            return {
                "tag": tag,
                "split": "val",
                "tasks": 0,
                "success_rate": None,
                "reward_status": "not_applicable_pure_opd",
                "note": "no validation prompts",
            }
        model = getattr(self.student, "model", None)
        was_training = getattr(model, "training", None)
        if not isinstance(was_training, bool):
            raise BackendError("the student backend does not expose train/eval mode")
        self.student.set_train(False)
        runtime = PromptDatasetRolloutRuntime(
            backend=self.student,
            source_config=config.source,
            rollout_config=config.rollout.model_copy(
                update={
                    "temperature": config.eval.temperature,
                    "samples_per_prompt": config.eval.samples_per_prompt,
                    **({"top_p": config.eval.top_p} if config.eval.top_p is not None else {}),
                    **({"top_k": config.eval.top_k} if config.eval.top_k is not None else {}),
                }
            ),
            profile_identity=config.run.profile_identity,
            execution_plan_digest=config.run.execution_plan_digest,
        )
        try:
            gpu.reset_peak_stats()
            started = time.perf_counter()
            prepared = runtime.prepare_batch(prompts)
            generated = runtime.generate(
                prepared,
                policy_version=self.policy_version,
                seed=config.eval.seed + config.eval.task_offset,
            )
            trajectories = runtime.to_trajectories(
                prepared,
                generated,
                policy_version=self.policy_version,
            )
            elapsed = max(time.perf_counter() - started, 1e-9)
            append_trajectories(self.paths.eval_trajectories, trajectories)
            generated_tokens = sum(item.generated_token_count for item in trajectories)
            validation_rewards = None
            if config.run.mode is TrainingMode.RL and self.reward_provider is not None:
                from miniverl.rewards.providers import score_reward_requests
                from miniverl.rewards.trajectory import trajectory_reward_request

                actor_state = None
                phased = (
                    config.reward.model is not None and config.reward.model.offload_between_phases
                )
                try:
                    if phased:
                        actor_state = self._student_off_device()
                        self.reward_provider.to_device(self.plan.device)
                    scored = score_reward_requests(
                        self.reward_provider,
                        [trajectory_reward_request(item, self.tokenizer) for item in trajectories],
                    )
                    if any(item.raw_reward is None or item.status.value != "ok" for item in scored):
                        raise ConfigError("validation reward failed; no numeric value substituted")
                    validation_rewards = [
                        float(item.raw_reward) for item in scored if item.raw_reward is not None
                    ]
                finally:
                    if phased:
                        self.reward_provider.release()
                        self._student_on_device()
                        if actor_state is not None:
                            self.student.load_trainable_state_dict(actor_state)
            payload = {
                "tag": tag,
                "split": "val",
                "tasks": len(trajectories),
                "policy_version": self.policy_version,
                "parameter_version": self.parameter_version,
                "global_step": self.global_step,
                "global_optimizer_step": self.global_step,
                "rollout_iteration": self._cycles_completed,
                "rollout_policy_version": self._last_rollout_policy_version,
                "temperature": config.eval.temperature,
                "task_offset": config.eval.task_offset,
                "seconds": round(elapsed, 3),
                "generated_tokens": generated_tokens,
                "rollout_tokens_per_second": round(generated_tokens / elapsed, 2),
                "physical_batch_sizes": list(generated.physical_batch_sizes),
                "oom_downshifts": generated.oom_downshifts,
                "success_rate": None,
                "reward_status": "not_applicable_pure_opd",
                "measurement_status": {
                    "response_generation": "measured",
                    "task_reward": "not_configured",
                    "task_success": "not_measured",
                },
                "memory": gpu.snapshot().to_dict(),
            }
            if validation_rewards is not None:
                payload["reward_status"] = "measured"
                payload["reward_mean"] = sum(validation_rewards) / len(validation_rewards)
                payload["rewards"] = validation_rewards
                payload["measurement_status"] = {
                    "response_generation": "measured",
                    "task_reward": "measured",
                    "task_success": "not_measured",
                }
            if write:
                self.metrics_log.write({"phase": "eval", **payload, "ts": utc_now()})
            self.events.emit(
                "eval",
                tag=tag,
                tasks=len(trajectories),
                success_rate=None,
                reward_status=payload["reward_status"],
            )
            return payload
        finally:
            runtime.close()
            self.student.set_train(was_training)

    # -- checkpointing -----------------------------------------------------------

    def _config_digest(self) -> str:
        return hashlib.sha256(self.config.training_identity_yaml().encode("utf-8")).hexdigest()

    def _resolved_config_digest(self) -> str:
        if self.paths.config_resolved.is_file():
            return hashlib.sha256(self.paths.config_resolved.read_bytes()).hexdigest()
        return self._config_digest()

    def _checkpoint_identity(self) -> dict[str, Any]:
        student = self.config.models.student
        identity = {
            "backend": self.config.models.backend.value,
            "student_model_id": student.model_id,
            "student_revision": student.revision,
            "tokenizer_identity": student.tokenizer_id or student.model_id,
            "tokenizer_revision": student.tokenizer_revision or student.revision,
            "lora": student.lora.model_dump(mode="json"),
            "execution_plan_digest": self.config.run.execution_plan_digest,
            "profile_identity": self.config.run.profile_identity,
        }
        if self.critic is not None:
            identity["critic"] = self.critic.identity()
        return identity

    def save_checkpoint(self, *, name: str | None = None) -> Path:
        """Write a resumable checkpoint when training does not own the model."""
        self._ensure_state(
            "save_checkpoint",
            TrainerState.READY,
            TrainerState.COMPLETED,
        )
        if not self._operation_guard.acquire(blocking=False):
            with self._state_guard:
                state = self._state
            raise LifecycleError(
                f"cannot save_checkpoint: this OPDTrainer is {state.value}",
                hint="wait for the active trainer operation to finish",
            )
        try:
            self._ensure_state(
                "save_checkpoint",
                TrainerState.READY,
                TrainerState.COMPLETED,
            )
            return self._save_checkpoint_impl(name=name)
        finally:
            self._operation_guard.release()

    def _save_checkpoint_impl(self, *, name: str | None = None) -> Path:
        """Write a checkpoint while the caller owns the trainer operation."""
        label = name or f"step-{self.global_step:06d}"
        target = self.paths.checkpoints / label
        state = CheckpointState(
            miniverl_version=__version__,
            global_step=self.global_step,
            actor_update_count=self.global_step,
            critic_update_count=self.critic_update_count,
            policy_version=self.policy_version,
            parameter_version=self.parameter_version,
            cycle=self.cycle,
            rollout_iteration=self._cycles_completed,
            rollout_policy_version=self._last_rollout_policy_version,
            task_cursor=(
                self._committed_task_cursor if self.prompt_dataset is not None else self.task_cursor
            ),
            prompt_cursor=(
                self._committed_task_cursor if self.prompt_dataset is not None else self.task_cursor
            ),
            rollout_group_cursor=self._rollout_group_cursor,
            trajectory_count=self._trajectory_count,
            samples_per_prompt=self.config.rollout.samples_per_prompt,
            group_generation_seed_version="miniverl-rollout-seed-v1",
            pending_group_identity=list(self._pending_group_identity),
            committed_group_identity=list(self._committed_group_identity),
            backend_sync_identity=self._backend_sync_identity,
            reward_provider_identity_digest=(
                self.reward_provider.identity.digest if self.reward_provider is not None else None
            ),
            advantage_composer_version=(
                self.config.loss.advantage_composer_version
                if self.config.loss.mode is LossMode.VERL_PG_K1_REWARDED
                else None
            ),
            algorithm_identity=(
                self.config.algorithm.model_dump(mode="json")
                if self.config.run.mode is TrainingMode.RL
                else None
            ),
            scheduler=self.schedule.state_dict(),
            critic_scheduler=(self.critic_schedule.state_dict() if self.critic is not None else {}),
            config_digest=self._config_digest(),
            resolved_config_digest=self._resolved_config_digest(),
            execution_plan_digest=self.config.run.execution_plan_digest or "",
            profile_identity=self.config.run.profile_identity,
            offline_dataset_digest=self.offline_dataset_digest,
        )
        if self.config.run.mode is TrainingMode.RL:
            from miniverl.training.journal import capture_logs

            state.artifact_cursors = capture_logs(self.paths.root)
        save_checkpoint(
            target,
            trainable_state=self.student.trainable_state_dict(),
            optimizer=self.optimizer,
            state=state,
            rng=capture_rng(),
            identity=self._checkpoint_identity(),
            critic_trainable_state=(
                self.critic.trainable_state_dict() if self.critic is not None else None
            ),
            critic_optimizer=self.critic_optimizer,
        )
        self.events.emit("checkpoint_saved", path=str(target), step=self.global_step)
        return target

    def load_from_checkpoint(self, directory: str | Path) -> CheckpointState:
        """Restore a checkpoint only while the trainer is ready."""
        self._ensure_state("load_from_checkpoint", TrainerState.READY)
        if not self._operation_guard.acquire(blocking=False):
            with self._state_guard:
                state = self._state
            raise LifecycleError(
                f"cannot load_from_checkpoint: this OPDTrainer is {state.value}",
                hint="wait for the active trainer operation to finish",
            )
        try:
            self._ensure_state("load_from_checkpoint", TrainerState.READY)
            return self._load_from_checkpoint_impl(directory)
        finally:
            self._operation_guard.release()

    def _load_from_checkpoint_impl(self, directory: str | Path) -> CheckpointState:
        """Restore a checkpoint while the caller owns the trainer operation."""
        from miniverl.training.checkpoint import validate_checkpoint

        validated = validate_checkpoint(directory)
        digest = self._config_digest()
        expected_plan_digest = self.config.run.execution_plan_digest or ""
        if validated.state.execution_plan_digest != expected_plan_digest:
            raise ConfigError(
                "the checkpoint was written by a different immutable execution plan",
                hint="resume using the exact plan.json recorded by the original run",
            )
        if validated.state.config_digest and validated.state.config_digest != digest:
            raise ConfigError(
                "the checkpoint was written by a different configuration",
                hint="resume with the run's config.original.yaml compatibility layer, "
                "not config.resolved.yaml or a modified recipe",
            )
        if validated.state.samples_per_prompt != self.config.rollout.samples_per_prompt:
            raise ConfigError(
                "checkpoint samples_per_prompt does not match the current rollout plan"
            )
        if validated.state.group_generation_seed_version != "miniverl-rollout-seed-v1":
            raise ConfigError("checkpoint uses an unsupported group generation seed version")
        expected_reward_digest = (
            self.reward_provider.identity.digest if self.reward_provider is not None else None
        )
        if validated.state.reward_provider_identity_digest != expected_reward_digest:
            raise ConfigError("checkpoint reward provider identity does not match the current run")
        expected_composer = (
            self.config.loss.advantage_composer_version
            if self.config.loss.mode is LossMode.VERL_PG_K1_REWARDED
            else None
        )
        if validated.state.advantage_composer_version != expected_composer:
            raise ConfigError(
                "checkpoint advantage composer version does not match the current run"
            )
        expected_algorithm = (
            self.config.algorithm.model_dump(mode="json")
            if self.config.run.mode is TrainingMode.RL
            else None
        )
        if validated.state.algorithm_identity != expected_algorithm:
            raise ConfigError("checkpoint RL algorithm identity does not match the current run")
        if validated.state.pending_group_identity:
            raise ConfigError(
                "checkpoint contains a pending partial rollout group",
                hint="recover the trajectory transaction before resuming training",
            )
        identity = self._checkpoint_identity()
        if validated.identity:
            mismatches = {
                key: (validated.identity.get(key), value)
                for key, value in identity.items()
                if validated.identity.get(key) != value
            }
            if mismatches:
                details = ", ".join(
                    f"{key}: checkpoint={actual!r}, current={expected!r}"
                    for key, (actual, expected) in sorted(mismatches.items())
                )
                raise ConfigError(f"checkpoint model/tokenizer identity mismatch ({details})")
        if self.config.run.mode is TrainingMode.OFFLINE_KD:
            if not validated.state.offline_dataset_digest:
                raise ConfigError(
                    "offline-KD checkpoint has no persisted dataset identity",
                    hint="restart this legacy run; exact offline-KD resume requires v0.2.1 artifacts",
                )
            self._load_offline_dataset(
                expected_digest=validated.state.offline_dataset_digest,
            )
        state = load_checkpoint(
            directory,
            backend=self.student,
            optimizer=self.optimizer,
            device=self.student.device,
            expected_config_digest=digest,
            expected_identity=identity if validated.identity else None,
            critic_backend=self.critic,
            critic_optimizer=self.critic_optimizer,
        )
        from miniverl.training.journal import restore_logs

        restore_logs(self.paths.root, state.artifact_cursors)
        self._apply_checkpoint_progress(state)
        self._start_cycle = self._cycles_completed
        self._resumed = True
        self._resumed_from = {
            "directory": Path(directory).name,
            "global_step": validated.state.global_step,
            "digest": validated.content_digest,
            "integrity": validated.integrity,
        }
        if state.scheduler:
            self.schedule = LearningRateSchedule.from_state_dict(state.scheduler)
        if state.critic_scheduler:
            self.critic_schedule = LearningRateSchedule.from_state_dict(state.critic_scheduler)
        self.events.emit("checkpoint_loaded", path=str(directory), step=self.global_step)
        return state

    def close(self) -> None:
        """Destructively release every resource owned by this trainer.

        The first call attempts every cleanup stage even if one fails. Later
        calls are no-ops. Core provenance such as ``config`` and ``paths`` stays
        readable, while runtime objects are deliberately unusable.
        """
        if not self._operation_guard.acquire(blocking=False):
            raise LifecycleError(
                "cannot close while another trainer operation is active",
                hint=("wait for the active evaluate/checkpoint/load/train operation to finish"),
            )
        try:
            self._close_impl()
        finally:
            self._operation_guard.release()

    def _close_impl(self) -> None:
        """Release resources while the caller owns the trainer operation."""
        with self._state_guard:
            if self._state is TrainerState.CLOSED:
                return
            if self._state is TrainerState.RUNNING:
                raise LifecycleError(
                    "cannot close: this OPDTrainer is running",
                    hint="wait for train() to reach a terminal state before closing",
                )
            previous_state = self._state
            self._state = TrainerState.CLOSED
            self._closed = True
        failures: list[tuple[str, BaseException]] = []

        def cleanup(stage: str, action: Any) -> None:
            try:
                action()
            except BaseException as exc:
                failures.append((stage, exc))

        if self._tracker.enabled:
            cleanup("tracker", self._tracker.close)

        if previous_state is TrainerState.READY and not self._evaluation_only:

            def close_ready_manifest() -> None:
                import json

                if not self.paths.manifest.is_file():
                    return
                manifest = json.loads(self.paths.manifest.read_text(encoding="utf-8"))
                if manifest.get("status") != "ready":
                    return
                manifest["status"] = "closed_before_training"
                manifest["closed_at"] = utc_now()
                write_json_atomic(self.paths.manifest, manifest)

            cleanup("ready manifest finalization", close_ready_manifest)

        cache = self._cache
        self._cache = None
        if cache is not None:
            cleanup("teacher cache flush", cache.flush)
        cache = None

        samples = self._offline_samples or []
        self._offline_samples = None
        for index in range(len(samples)):
            cleanup(
                f"teacher target release {index}",
                lambda owned_sample=samples[index]: setattr(owned_sample, "teacher", None),
            )
        samples.clear()

        # RolloutRunner and LocalTeacherScorer own strong backend references;
        # drop them before releasing the backends themselves.
        self.runner = None  # type: ignore[assignment]  # destructive close
        self.scorer = None
        self.role_graph = None  # type: ignore[assignment]  # destructive close

        optimizer = self.optimizer
        self.optimizer = None
        if optimizer is not None:
            owned_optimizer: Any = optimizer
            cleanup(
                "optimizer gradient clear",
                lambda: owned_optimizer.zero_grad(set_to_none=True),
            )

            def clear_optimizer() -> None:
                owned_optimizer.state.clear()
                for group in owned_optimizer.param_groups:
                    group["params"] = []
                owned_optimizer.param_groups.clear()

            cleanup("optimizer state clear", clear_optimizer)
        optimizer = None

        critic_optimizer = self.critic_optimizer
        self.critic_optimizer = None
        if critic_optimizer is not None:
            owned_critic_optimizer: Any = critic_optimizer
            cleanup(
                "critic optimizer gradient clear",
                lambda: owned_critic_optimizer.zero_grad(set_to_none=True),
            )

            def clear_critic_optimizer() -> None:
                owned_critic_optimizer.state.clear()
                for group in owned_critic_optimizer.param_groups:
                    group["params"] = []
                owned_critic_optimizer.param_groups.clear()

            cleanup("critic optimizer state clear", clear_critic_optimizer)
        critic_optimizer = None

        critic = self.critic
        self.critic = None
        if critic is not None:
            cleanup("critic release", critic.release)
        critic = None

        reward_provider = self.reward_provider
        self.reward_provider = None
        if self._owns_reward_provider and reward_provider is not None:
            releaser = getattr(reward_provider, "release", None)
            if callable(releaser):
                cleanup("reward model release", releaser)
        reward_provider = None
        self._owns_reward_provider = False

        reference = self.reference
        self.reference = None
        if reference is not None:
            cleanup("reference release", reference.release)
        reference = None

        teacher = self.teacher
        self.teacher = None
        if teacher is not None:
            cleanup("teacher release", teacher.release)
        teacher = None

        student = self.student
        self.student = None
        if student is not None:
            cleanup("student release", student.release)
        student = None

        rollout_runtime = self.rollout_runtime
        self.rollout_runtime = None  # type: ignore[assignment]  # destructive close
        if rollout_runtime is not None:
            cleanup("rollout runtime close", rollout_runtime.close)
        del rollout_runtime

        environment = self.environment
        self.environment = None  # type: ignore[assignment]  # destructive close
        if environment is not None:
            closer = getattr(environment, "close", None)
            if callable(closer):
                cleanup("environment close", closer)
        del environment
        closer = None

        self.metrics_log = None  # type: ignore[assignment]  # destructive close
        self.events = None  # type: ignore[assignment]  # destructive close
        self._teacher_on_device = False
        self._critic_on_device = False
        cleanup("Python garbage collection", gc.collect)
        cleanup("CUDA allocator release", gpu.empty_cache)
        run_lock = self._run_lock
        self._run_lock = None
        if run_lock is not None:
            cleanup("run lock release", run_lock.release)

        if failures:
            details = "; ".join(f"{stage}: {type(exc).__name__}: {exc}" for stage, exc in failures)
            raise LifecycleError(
                f"trainer cleanup failed after all teardown stages were attempted: {details}",
                hint=(
                    "the trainer is closed and cannot be reused; inspect the first cleanup "
                    "error and start a fresh trainer"
                ),
            )

    def _ensure_state(self, operation: str, *allowed: TrainerState) -> None:
        with self._state_guard:
            state = self._state
        if state not in allowed:
            raise LifecycleError(
                f"cannot {operation}: this OPDTrainer is {state.value}",
                hint=(
                    "construct a fresh trainer with OPDTrainer.from_config(...) "
                    "or use an operation allowed by the current lifecycle state"
                ),
            )

    def __enter__(self) -> OPDTrainer:
        self._ensure_state("enter", TrainerState.READY)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        try:
            self.close()
        except LifecycleError as cleanup_error:
            if exc_type is None:
                raise
            logger.warning(
                "trainer cleanup also failed while preserving %s: %s",
                exc_type.__name__,
                cleanup_error,
            )


def _raise_config(message: str, hint: str | None = None) -> None:  # pragma: no cover - helper
    raise MiniVerlError(message, hint)
