"""Pydantic v2 models describing a miniVERL run.

A :class:`RunConfig` is validated before anything is downloaded or allocated.
File-backed recipes retain exact source bytes in ``config.submitted.yaml``;
canonical validated, compatibility and runtime-resolved layers are written
separately so no normalized file is mislabeled as verbatim input.

Cross-field validation lives here on purpose: it is cheaper and far friendlier
to reject ``exact_full_vocab`` + ``top_k: 64`` at parse time than to discover
the contradiction three minutes into a GPU run.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from miniverl.alignment.schema import (
    AlignmentConfig,
    AlignmentMethod,
    GateConfig,
    GateSignal,
    TeacherMode,
)
from miniverl.errors import ConfigError
from miniverl.rewards import ADVANTAGE_COMPOSER_VERSION, AdvantageMode
from miniverl.runtime.generation import RolloutBackendKind
from miniverl.utils.runs import write_text

__all__ = [
    "TrainingMode",
    "RLAlgorithm",
    "AlgorithmConfig",
    "CriticConfig",
    "AlignmentConfig",
    "AlignmentMethod",
    "GateConfig",
    "GateSignal",
    "TeacherMode",
    "OfflineKDTrajectorySource",
    "OPDFreshness",
    "AdapterSource",
    "ModelBackend",
    "ModelRuntime",
    "Precision",
    "Quantization",
    "TeacherContextMode",
    "LossMode",
    "RewardConfig",
    "RewardModelConfig",
    "RewardProviderKind",
    "LossAggregation",
    "Divergence",
    "SelectorName",
    "MemoryStrategy",
    "OptimizerName",
    "LRSchedule",
    "ToyModelConfig",
    "LoRAConfig",
    "StudentModelConfig",
    "TeacherModelConfig",
    "ReferenceModelConfig",
    "StudentAdapterConfig",
    "TeacherAdapterConfig",
    "ModelsConfig",
    "LossConfig",
    "SelectionConfig",
    "RolloutConfig",
    "RolloutEngineConfig",
    "SourceKind",
    "PromptTruncation",
    "EnvironmentSourceConfig",
    "VerlParquetSourceConfig",
    "EnvironmentConfig",
    "TrainConfig",
    "MemoryConfig",
    "CacheConfig",
    "OfflineKDConfig",
    "EvalConfig",
    "ReportConfig",
    "RunMeta",
    "RunConfig",
    "CONFIG_SCHEMA_VERSION",
]

CONFIG_SCHEMA_VERSION = 1


class TrainingMode(str, Enum):
    """Which training loop to run."""

    SFT = "sft"
    OFFLINE_KD = "offline_kd"
    OPD = "opd"
    RL = "rl"


class RLAlgorithm(str, Enum):
    """Pinned upstream advantage estimator executed by the local RL path."""

    NONE = "none"
    GRPO = "grpo"
    DR_GRPO = "dr_grpo"
    DAPO = "dapo"
    RLOO = "rloo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    PPO = "ppo"


class OfflineKDTrajectorySource(str, Enum):
    """Where the immutable state distribution for offline KD comes from."""

    ORACLE = "oracle"
    FROZEN_STUDENT = "frozen_student"
    PERSISTED = "persisted"


class OPDFreshness(str, Enum):
    """Whether each OPD update consumes a newly sampled rollout batch."""

    STRICT = "strict"
    REPLAY = "replay"


class AdapterSource(str, Enum):
    """Where a frozen PEFT teacher adapter is loaded from."""

    LOCAL = "local"
    HUB = "hub"


class ModelBackend(str, Enum):
    """Where student/teacher weights come from."""

    TOY = "toy"
    HF = "hf"


class ModelRuntime(str, Enum):
    """Physical model ownership for local policy roles."""

    DUAL_MODEL = "dual_model"
    SHARED_BACKBONE = "shared_backbone"


class Precision(str, Enum):
    """Compute dtype for model weights and activations."""

    AUTO = "auto"
    FLOAT32 = "float32"
    BFLOAT16 = "bfloat16"
    FLOAT16 = "float16"


class Quantization(str, Enum):
    """Weight quantization scheme."""

    NONE = "none"
    NF4 = "nf4"
    INT8 = "int8"


class TeacherContextMode(str, Enum):
    """What the teacher is allowed to see."""

    STANDARD = "standard"
    PRIVILEGED_CONTEXT = "privileged_context"


class LossMode(str, Enum):
    """Vocabulary treatment of the divergence."""

    EXACT_FULL_VOCAB = "exact_full_vocab"
    BUCKETED_TOPK_TAIL = "bucketed_topk_tail"
    VERL_FORWARD_KL_TOPK = "forward_kl_topk"
    VERL_FORWARD_KL_TOPK_TAIL = "forward_kl_topk_tail"
    VERL_PG_K1 = "verl_pg_k1"
    VERL_PG_K1_REWARDED = "verl_pg_k1_rewarded"
    VERL_RL_POLICY = "verl_rl_policy"


class LossAggregation(str, Enum):
    """How selected token losses form one optimizer-step scalar."""

    NATIVE_PER_TRAJECTORY = "native_per_trajectory"
    TOKEN_MEAN = "token-mean"
    TOKEN_SUM = "token-sum"
    SEQ_MEAN_TOKEN_SUM = "seq-mean-token-sum"
    SEQ_MEAN_TOKEN_MEAN = "seq-mean-token-mean"
    SEQ_MEAN_TOKEN_SUM_NORM = "seq-mean-token-sum-norm"


class Divergence(str, Enum):
    """Which divergence to minimize between teacher and student."""

    FORWARD_KL = "forward_kl"
    REVERSE_KL = "reverse_kl"
    JSD = "jsd"


class SelectorName(str, Enum):
    """Teacher-position budget policy."""

    ALL_MODEL_TOKENS = "all_model_tokens"
    TOOL_AND_FINAL = "tool_and_final"
    UNIFORM_RATIO = "uniform_ratio"
    UNIFORM_BUDGET = "uniform_budget"
    HYBRID = "hybrid"
    VERIFIER_GATED = "verifier_gated"


class MemoryStrategy(str, Enum):
    """How teacher and student share the accelerator."""

    RESIDENT = "resident"
    SWAP = "swap"
    AUTO = "auto"


class OptimizerName(str, Enum):
    """Supported optimizers."""

    ADAMW = "adamw"
    ADAMW_8BIT = "adamw8bit"


class LRSchedule(str, Enum):
    """Learning-rate schedules."""

    CONSTANT = "constant"
    LINEAR = "linear"
    COSINE = "cosine"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class ToyModelConfig(_Base):
    """Shape of the built-in tiny transformer used by the ``toy`` backend."""

    hidden_size: int = Field(default=64, ge=8, le=512)
    num_layers: int = Field(default=2, ge=1, le=8)
    num_heads: int = Field(default=4, ge=1, le=16)
    intermediate_size: int = Field(default=128, ge=8, le=2048)
    max_position_embeddings: int = Field(default=1024, ge=64, le=8192)

    @model_validator(mode="after")
    def _check_heads(self) -> ToyModelConfig:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by num_heads={self.num_heads}"
            )
        return self


class LoRAConfig(_Base):
    """QLoRA / LoRA adapter configuration for the student."""

    enabled: bool = True
    r: int = Field(default=16, ge=1, le=512)
    alpha: int = Field(default=32, ge=1, le=1024)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: str = Field(default="none", pattern="^(none|all|lora_only)$")


class StudentAdapterConfig(_Base):
    """Pinned existing PEFT adapter used as the trainable student initialization."""

    path: str = Field(min_length=1)
    source: AdapterSource = AdapterSource.LOCAL
    revision: str | None = None
    base_model_revision: str = Field(min_length=1)
    tokenizer_fingerprint: str = Field(min_length=1)

    @model_validator(mode="after")
    def _pin_and_bind(self) -> StudentAdapterConfig:
        if self.source is AdapterSource.HUB and not self.revision:
            raise ValueError(
                "a Hub student adapter must pin adapter.revision; moving adapter "
                "branches are not reproducible"
            )
        return self


class StudentModelConfig(_Base):
    """The policy being trained."""

    model_id: str
    revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    dtype: Precision = Precision.AUTO
    quantization: Quantization = Quantization.NONE
    attn_implementation: str = Field(default="sdpa", pattern="^(sdpa|eager)$")
    gradient_checkpointing: bool = False
    #: Standard PEFT k-bit preparation casts selected base parameters to fp32.
    #: Shared-backbone role switching disables that cast so the frozen teacher
    #: remains numerically identical to a separately loaded base+adapter.
    prepare_kbit_training: bool = True
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    adapter: StudentAdapterConfig | None = None
    toy: ToyModelConfig = Field(default_factory=ToyModelConfig)
    trust_remote_code: bool = False

    @model_validator(mode="after")
    def _check_quant(self) -> StudentModelConfig:
        if self.quantization is not Quantization.NONE and not self.lora.enabled:
            raise ValueError(
                "a quantized student must be trained with LoRA adapters "
                "(set models.student.lora.enabled: true)"
            )
        return self


class TeacherAdapterConfig(_Base):
    """Standard PEFT adapter applied to the frozen teacher base model."""

    path: str = Field(min_length=1)
    source: AdapterSource = AdapterSource.LOCAL
    revision: str | None = None
    base_model_revision: str | None = None
    tokenizer_fingerprint: str | None = None
    require_policy_evaluation: bool = False
    minimum_strict_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    minimum_recovery_after_error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    minimum_parse_valid_tool_call_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    minimum_tool_execution_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _pin_hub_adapter(self) -> TeacherAdapterConfig:
        if self.source is AdapterSource.HUB and not self.revision:
            raise ValueError(
                "a Hub teacher adapter must pin adapter.revision; moving adapter "
                "branches are not reproducible"
            )
        thresholds = (
            self.minimum_strict_success_rate,
            self.minimum_recovery_after_error_rate,
            self.minimum_parse_valid_tool_call_rate,
            self.minimum_tool_execution_success_rate,
        )
        if any(value is not None for value in thresholds) and not self.require_policy_evaluation:
            raise ValueError(
                "adapter minimum policy gates require adapter.require_policy_evaluation=true"
            )
        return self


class TeacherModelConfig(_Base):
    """The frozen scoring model."""

    model_id: str
    revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    dtype: Precision = Precision.AUTO
    quantization: Quantization = Quantization.NONE
    attn_implementation: str = Field(default="sdpa", pattern="^(sdpa|eager)$")
    mode: TeacherContextMode = TeacherContextMode.STANDARD
    toy: ToyModelConfig = Field(default_factory=ToyModelConfig)
    trust_remote_code: bool = False
    adapter: TeacherAdapterConfig | None = None
    #: Deterministic perturbation used only by the ``toy`` backend so the toy
    #: teacher is a *different* distribution from the toy student.
    toy_teacher_seed: int = Field(default=99, ge=0)
    #: ``toy`` backend only: cross-entropy steps fitting the teacher to oracle
    #: traces before it supervises anything.  A randomly initialized teacher is
    #: a uniform-noise oracle, so distilling from it would demonstrate nothing.
    #: The fit is an explicit, logged phase written into the run directory.
    toy_pretrain_steps: int = Field(default=120, ge=0, le=100000)
    toy_pretrain_lr: float = Field(default=3e-3, gt=0.0, le=1.0)


class ReferenceModelConfig(_Base):
    """Frozen reference: an explicit adapter or the original pretrained base."""

    model_id: str
    revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    dtype: Precision = Precision.AUTO
    quantization: Quantization = Quantization.NONE
    attn_implementation: str = Field(default="sdpa", pattern="^(sdpa|eager)$")
    trust_remote_code: bool = False
    adapter: TeacherAdapterConfig | None = None
    frozen_base: bool = False

    @model_validator(mode="after")
    def _reference_identity(self) -> ReferenceModelConfig:
        if (self.adapter is None) != self.frozen_base:
            raise ValueError("reference requires either an adapter or explicit frozen_base=true")
        return self


class ModelsConfig(_Base):
    """Student/teacher pair. The current implementation requires one tokenizer."""

    backend: ModelBackend = ModelBackend.TOY
    runtime: ModelRuntime = ModelRuntime.DUAL_MODEL
    device: str = Field(default="auto", pattern="^(auto|cpu|cuda)$")
    student: StudentModelConfig
    teacher: TeacherModelConfig | None = None
    reference: ReferenceModelConfig | None = None

    @property
    def required_teacher(self) -> TeacherModelConfig:
        """Return the configured teacher for a teacher-dependent execution path."""
        if self.teacher is None:
            raise ConfigError("this execution path requires models.teacher")
        return self.teacher

    @model_validator(mode="after")
    def _validate_runtime(self) -> ModelsConfig:
        if self.runtime is ModelRuntime.DUAL_MODEL:
            if self.reference is not None:
                if not self.reference.frozen_base:
                    raise ValueError("reference adapters require runtime=shared_backbone")
                if self.backend is not ModelBackend.HF:
                    raise ValueError("independent frozen-base reference requires the HF backend")
                if (self.reference.model_id, self.reference.revision) != (
                    self.student.model_id,
                    self.student.revision,
                ):
                    raise ValueError(
                        "frozen reference must preserve the actor's initial base identity"
                    )
                if self.reference.quantization is not Quantization.NONE:
                    raise ValueError("CPU frozen reference requires unquantized weights")
                if (
                    self.reference.tokenizer_id or self.reference.model_id,
                    self.reference.tokenizer_revision or self.reference.revision,
                ) != (
                    self.student.tokenizer_id or self.student.model_id,
                    self.student.tokenizer_revision or self.student.revision,
                ):
                    raise ValueError("frozen reference must use the actor's tokenizer identity")
            return self
        if self.backend is not ModelBackend.HF:
            raise ValueError("shared_backbone is available only for the Hugging Face backend")
        if not self.student.lora.enabled:
            raise ValueError("shared_backbone requires a trainable student LoRA adapter")
        if self.student.prepare_kbit_training:
            self.student = self.student.model_copy(update={"prepare_kbit_training": False})
        student_settings = (
            self.student.dtype,
            self.student.quantization,
            self.student.attn_implementation,
            self.student.trust_remote_code,
        )
        student_tokenizer = (
            self.student.tokenizer_id or self.student.model_id,
            self.student.tokenizer_revision or self.student.revision,
        )
        if self.teacher is None and self.reference is None:
            raise ValueError("shared_backbone requires a frozen teacher or reference role")
        if self.teacher is not None:
            if self.teacher.adapter is None:
                raise ValueError("shared_backbone requires a frozen teacher adapter")
            if (self.student.model_id, self.student.revision) != (
                self.teacher.model_id,
                self.teacher.revision,
            ):
                raise ValueError(
                    "shared_backbone student and teacher must use the same model_id and revision"
                )
            teacher_settings = (
                self.teacher.dtype,
                self.teacher.quantization,
                self.teacher.attn_implementation,
                self.teacher.trust_remote_code,
            )
            if student_settings != teacher_settings:
                raise ValueError(
                    "shared_backbone student and teacher must use identical precision, "
                    "quantization, attention and trust_remote_code settings"
                )
            teacher_tokenizer = (
                self.teacher.tokenizer_id or self.teacher.model_id,
                self.teacher.tokenizer_revision or self.teacher.revision,
            )
            if student_tokenizer != teacher_tokenizer:
                raise ValueError("shared_backbone roles must use one tokenizer identity")
        if self.reference is not None:
            if self.reference.adapter is None:
                raise ValueError("shared_backbone reference requires an adapter")
            if (self.reference.model_id, self.reference.revision) != (
                self.student.model_id,
                self.student.revision,
            ):
                raise ValueError("shared_backbone reference must use the shared base")
            reference_settings = (
                self.reference.dtype,
                self.reference.quantization,
                self.reference.attn_implementation,
                self.reference.trust_remote_code,
            )
            if reference_settings != student_settings:
                raise ValueError(
                    "shared_backbone reference must use the shared base runtime settings"
                )
            reference_tokenizer = (
                self.reference.tokenizer_id or self.reference.model_id,
                self.reference.tokenizer_revision or self.reference.revision,
            )
            if reference_tokenizer != student_tokenizer:
                raise ValueError("shared_backbone reference must use the shared tokenizer")
        return self


class LossConfig(_Base):
    """Divergence objective and its vocabulary treatment."""

    mode: LossMode = LossMode.BUCKETED_TOPK_TAIL
    aggregation: LossAggregation = LossAggregation.NATIVE_PER_TRAJECTORY
    loss_scale_factor: float | None = Field(default=None, gt=0.0)
    divergence: Divergence = Divergence.REVERSE_KL
    temperature: float = Field(default=1.0, gt=0.0, le=20.0)
    scale_by_temperature_squared: bool = True
    top_k: int = Field(default=64, ge=1, le=262144)
    jsd_beta: float = Field(default=0.5, ge=0.0, le=1.0)
    tail_epsilon: float = Field(default=1e-9, gt=0.0, lt=1e-2)
    log_prob_min_clamp: float | None = Field(default=None, le=0.0)
    loss_max_clamp: float | None = Field(default=None, gt=0.0)
    #: Number of selected prediction positions projected through the LM head at
    #: once.  Purely a memory/throughput knob -- it does not change the loss.
    chunk_size: int = Field(default=256, ge=1, le=65536)
    #: Guard rail: refuse `exact_full_vocab` above this vocabulary size unless
    #: explicitly overridden, because it materializes ``[chunk, vocab]`` fp32.
    exact_max_vocab: int = Field(default=8192, ge=1)
    allow_large_exact: bool = False
    #: NLL on the token sampled by the student in the current trajectory. This is
    #: deliberately not called supervised CE: the target is not an oracle token.
    sampled_token_nll_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )
    #: Policy-gradient loss variant. PG-k1 OPD stays pinned to ``vanilla``;
    #: ``run.mode=rl`` supports ``vanilla`` (PPO/GRPO/DAPO), ``gspo``, and ``cispo``.
    policy_loss_mode: Literal["vanilla", "gspo", "cispo"] = "vanilla"
    clip_ratio: float = Field(default=0.2, ge=0.0, lt=1.0)
    clip_ratio_low: float = Field(default=0.2, ge=0.0, lt=1.0)
    clip_ratio_high: float = Field(default=0.2, ge=0.0, lt=1.0)
    clip_ratio_c: float = Field(default=3.0, gt=1.0)
    estimator_implementation_version: str | None = None
    advantage_composer_version: str | None = None
    advantage_mode: AdvantageMode = AdvantageMode.NONE
    distillation_coef: float = Field(default=1.0, ge=0.0)
    task_reward_coef: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_ce_weight(cls, value: Any) -> Any:
        """Accept the v0.1 key without relying on runtime alias-class identity."""
        if not isinstance(value, dict) or "ce_weight" not in value:
            return value
        migrated = dict(value)
        if "sampled_token_nll_weight" in migrated:
            return migrated
        migrated["sampled_token_nll_weight"] = migrated.pop("ce_weight")
        return migrated

    @property
    def ce_weight(self) -> float:
        """Compatibility accessor for v0.1 callers; new configs use the explicit name."""
        return self.sampled_token_nll_weight


class SelectionConfig(_Base):
    """Which model-generated positions the teacher is asked to score."""

    selector: SelectorName = SelectorName.ALL_MODEL_TOKENS
    ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    max_positions_per_trajectory: int | None = Field(default=None, ge=1)
    #: Relative weight applied to critical (tool-call / final) tokens.
    critical_weight: float = Field(default=1.0, gt=0.0, le=100.0)
    other_weight: float = Field(default=1.0, gt=0.0, le=100.0)
    gate: GateConfig | None = None

    @model_validator(mode="after")
    def _gate_matches_selector(self) -> SelectionConfig:
        if self.selector is SelectorName.VERIFIER_GATED and self.gate is None:
            raise ValueError("selector=verifier_gated requires selection.gate")
        if self.selector is not SelectorName.VERIFIER_GATED and self.gate is not None:
            raise ValueError("selection.gate applies only to selector=verifier_gated")
        return self


class RolloutEngineConfig(_Base):
    """Lifecycle and resource bounds for an optional managed generation engine."""

    managed: bool = True
    host: str = Field(default="127.0.0.1", min_length=1)
    startup_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)
    request_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)
    memory_fraction: float = Field(default=0.7, gt=0.0, le=1.0)
    #: ``sampler`` keeps the strict direct-GKD / PG-k1 gate. ``hf_recompute``
    #: enables fast vLLM rollouts for ``run.mode=rl`` by recomputing exact
    #: behavior-policy log-probabilities on the HF actor and recording
    #: ``rollout_logprobs_mismatch`` diagnostics against vLLM's raw log-probs.
    logprob_source: Literal["sampler", "hf_recompute"] = "sampler"
    #: Threshold for counting per-token ``|hf_logp - vllm_logp|`` mismatches.
    mismatch_threshold: float = Field(default=0.1, gt=0.0, le=100.0)
    #: Engine weight dtype. ``auto`` selects bfloat16 on Ampere+ and float16 on Turing.
    dtype: Literal["auto", "bfloat16", "float16"] = "bfloat16"
    #: Allow any installed vLLM release instead of strictly pinning the v0.28.0 baseline.
    allow_unpinned_version: bool = False
    #: Use vLLM sleep mode (/sleep + /wake_up) between RL rollout and update phases.
    sleep_mode: bool = False
    max_lora_rank: int = Field(default=64, ge=1, le=512)
    enforce_eager: bool = False
    offline: bool = True


class RolloutConfig(_Base):
    """Bounds and sampling parameters for student rollouts."""

    max_turns: int = Field(default=4, ge=1, le=64)
    max_new_tokens_per_turn: int = Field(default=64, ge=1, le=8192)
    max_total_tokens: int = Field(default=768, ge=16, le=131072)
    temperature: float = Field(default=1.0, ge=0.0, le=5.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    #: Capture the exact sampled-token policy log-probability at rollout time.
    #: Required by the pinned PG-k1 profile; otherwise disabled by default.
    record_logprobs: bool = False
    # Maximum parse errors tolerated in an episode. The rollout terminates as
    # soon as the count reaches this limit; zero therefore terminates on the
    # first parse error.
    max_parse_errors: int = Field(default=2, ge=0, le=32)
    max_repeated_calls: int = Field(default=2, ge=1, le=32)
    #: The historical path remains the default for old recipes. New v2 recipes
    #: select ``hf_cached`` explicitly.
    backend: RolloutBackendKind = RolloutBackendKind.HF_REFERENCE
    samples_per_prompt: int = Field(default=1, ge=1, le=128)
    prompt_batch_size: int = Field(default=1, ge=1, le=1024)
    max_padded_tokens: int = Field(default=4096, ge=16, le=1048576)
    synchronization: Literal["strict"] = "strict"
    compile_backend: bool = False
    engine: RolloutEngineConfig = Field(default_factory=RolloutEngineConfig)

    @model_validator(mode="after")
    def _external_engine_is_fail_closed(self) -> RolloutConfig:
        if self.backend is not RolloutBackendKind.VLLM:
            if self.engine.logprob_source != "sampler":
                raise ValueError(
                    "rollout.engine.logprob_source='hf_recompute' applies only to "
                    "rollout.backend=vllm"
                )
            return self
        if not self.engine.managed or self.engine.host != "127.0.0.1":
            raise ValueError("rollout.backend=vllm requires a managed localhost engine")
        if self.record_logprobs and self.engine.logprob_source != "hf_recompute":
            raise ValueError(
                "rollout.backend=vllm is qualified for direct GKD only; its sampled-token "
                "log-probabilities did not pass the PG numerical-conformance gate "
                "(for RL, set rollout.engine.logprob_source='hf_recompute' to recompute "
                "exact actor log-probs and log rollout_logprobs_mismatch)"
            )
        if self.compile_backend:
            raise ValueError("rollout.compile_backend applies only to hf_cached")
        return self


class SourceKind(str, Enum):
    """Where rollout inputs originate."""

    ENVIRONMENT = "environment"
    VERL_PARQUET = "verl_parquet"


class PromptTruncation(str, Enum):
    """Explicit overlength handling for prompt datasets."""

    ERROR = "error"
    LEFT = "left"
    RIGHT = "right"


class EnvironmentSourceConfig(_Base):
    """Discriminator for the backward-compatible registered-environment path."""

    kind: Literal[SourceKind.ENVIRONMENT] = SourceKind.ENVIRONMENT


class VerlParquetSourceConfig(_Base):
    """Bounded, deterministic verl-style Parquet prompt input."""

    kind: Literal[SourceKind.VERL_PARQUET] = SourceKind.VERL_PARQUET
    train_files: list[str] = Field(min_length=1)
    val_files: list[str] = Field(default_factory=list)
    prompt_key: str = Field(default="prompt", min_length=1)
    allow_plain_string_prompts: bool = False
    use_task_rewards: bool = False
    filter_overlong_prompts: bool = False
    drop_last: bool = False
    validation_shuffle: bool | None = None
    reward_metadata_mode: Literal["builtin", "upstream"] = "builtin"
    unsupported_input_columns: list[str] = Field(default_factory=list)
    max_prompt_length: int = Field(default=512, ge=1, le=131072)
    max_response_length: int = Field(default=256, ge=1, le=131072)
    truncation: PromptTruncation = PromptTruncation.ERROR
    shuffle: bool = True
    seed: int = Field(default=0, ge=0)
    row_batch_size: int = Field(default=256, ge=1, le=65536)


class EnvironmentConfig(_Base):
    """Which deterministic local environment to train and evaluate on."""

    name: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    train_tasks: int = Field(default=64, ge=1, le=100000)
    eval_tasks: int = Field(default=32, ge=1, le=100000)
    test_tasks: int = Field(default=32, ge=0, le=100000)
    split_seed: int = Field(default=7, ge=0)
    difficulty: str = Field(default="easy", pattern="^(easy|medium|hard)$")

    @field_validator("name")
    @classmethod
    def _known_environment(cls, value: str) -> str:
        """Check against the registry rather than a hard-coded list.

        A literal pattern here would have made
        :func:`miniverl.environments.registry.register` useless: a custom
        environment would register successfully and then be rejected by config
        validation. The import is inside the validator so that
        ``import miniverl.config`` stays light.
        """
        from miniverl.environments.registry import available_environments

        known = available_environments()
        if value not in known:
            raise ValueError(
                f"unknown environment {value!r}; registered environments are "
                f"{', '.join(known)}. Custom environments must be imported (which "
                "runs their @register decorator) before the recipe is validated."
            )
        return value


class TrainConfig(_Base):
    """Optimization schedule."""

    #: ``0`` is legal and means "train nothing": load, evaluate, checkpoint.
    #: The benchmark harness uses it for a pure cold-start arm.
    cycles: int = Field(default=4, ge=0, le=100000)
    rollouts_per_cycle: int = Field(default=8, ge=1, le=8192)
    #: Trajectories per optimizer step. This remains the mathematical effective
    #: batch size independently of the padded forward micro-batch below.
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=1048576)
    #: Trajectories per padded backbone forward. ``1`` preserves the sequential
    #: reference path; ``auto`` uses the full optimizer group. The objective and
    #: effective optimizer batch remain independent of this physical batch.
    trajectory_batch_size: int | Literal["auto"] = 1
    #: Maximum padded token cells in one physical actor-update forward. This is
    #: distinct from rollout.max_padded_tokens and never changes the logical
    #: optimizer group or the number of optimizer updates.
    max_update_padded_tokens: int | None = Field(default=None, ge=1, le=1048576)
    #: Stable shortest-first packing reduces padding without changing which
    #: trajectories share an optimizer update.
    length_bucketing: bool = True
    #: ``strict`` permits one optimizer update per freshly sampled rollout
    #: batch. ``replay`` explicitly permits multiple updates from that batch and
    #: must never be reported as genuine on-policy distillation.
    opd_freshness: OPDFreshness = OPDFreshness.STRICT
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=1e4)
    warmup_steps: int = Field(default=0, ge=0, le=100000)
    lr_schedule: LRSchedule = LRSchedule.CONSTANT
    lr_step_unit: Literal["optimizer_update", "rollout_iteration"] = "optimizer_update"
    zero_indexed_warmup: bool = False
    optimizer: OptimizerName = OptimizerName.ADAMW
    adam_beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    adam_beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    adam_eps: float = Field(default=1e-8, gt=0.0, lt=1.0)
    save_every_cycles: int = Field(default=0, ge=0, le=100000)
    eval_every_cycles: int = Field(default=0, ge=0, le=100000)
    #: Optional SFT cold start executed before the KD/OPD loop.
    sft_warmup_cycles: int = Field(default=0, ge=0, le=100000)
    log_every_steps: int = Field(default=1, ge=1, le=10000)
    #: Optional continuation-only budgets. Each is checked after an optimizer
    #: step/cycle, so the exact nonnegative overshoot is part of the result.
    max_selected_training_tokens: int | None = Field(default=None, ge=1)
    max_wall_seconds: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _one_stop_budget(self) -> TrainConfig:
        if self.max_selected_training_tokens is not None and self.max_wall_seconds is not None:
            raise ValueError(
                "train accepts at most one continuation stop budget: selected tokens or wall time"
            )
        return self

    @field_validator("trajectory_batch_size")
    @classmethod
    def _valid_trajectory_batch_size(cls, value: int | str) -> int | str:
        if value == "auto":
            return value
        if not isinstance(value, int) or not 1 <= value <= 1024:
            raise ValueError("trajectory_batch_size must be 'auto' or an integer >= 1 and <= 1024")
        return value


class MemoryConfig(_Base):
    """Consumer-GPU memory controls."""

    strategy: MemoryStrategy = MemoryStrategy.AUTO
    #: Bounded retries on CUDA OOM.  Retries only halve the projection chunk
    #: size, which is mathematically neutral.
    oom_retries: int = Field(default=3, ge=0, le=10)
    min_chunk_size: int = Field(default=8, ge=1, le=4096)
    empty_cache_between_phases: bool = True
    reset_peak_stats_each_cycle: bool = True
    #: Fraction of total VRAM below which ``auto`` prefers ``swap``.
    auto_swap_vram_headroom_gb: float = Field(default=2.0, ge=0.0, le=1024.0)


class CacheConfig(_Base):
    """Teacher-target cache policy."""

    dir: str | None = None
    entries_per_shard: int = Field(default=32, ge=1, le=4096)
    #: ``float32`` round-trips the targets exactly; ``float16`` halves the
    #: log-probability payload at the cost of ~1e-3 relative precision.
    dtype: str = Field(default="float32", pattern="^(float32|float16)$")
    #: Reject entries whose ``policy_version`` differs from the consuming
    #: update.  Must stay ``True`` for genuine on-policy distillation.
    strict_policy_version: bool = True
    #: ``offline_kd`` only: allow the same fixed cache across every update.
    reuse_across_policy_versions: bool = False
    keep_cycles: int = Field(default=1, ge=1, le=100000)
    verify_checksums_on_load: bool = True


class OfflineKDConfig(_Base):
    """Explicit provenance and collection policy for fixed-state distillation."""

    trajectory_source: OfflineKDTrajectorySource = OfflineKDTrajectorySource.ORACLE
    dataset_path: str | None = None
    collection_seed: int = Field(default=1234, ge=0)
    collection_tasks: int | None = Field(default=None, ge=1, le=100000)
    task_schedule_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_source(self) -> OfflineKDConfig:
        if self.trajectory_source is OfflineKDTrajectorySource.PERSISTED and not self.dataset_path:
            raise ValueError(
                "offline_kd.trajectory_source=persisted requires offline_kd.dataset_path"
            )
        if self.trajectory_source is not OfflineKDTrajectorySource.PERSISTED and self.dataset_path:
            raise ValueError(
                "offline_kd.dataset_path is only valid when trajectory_source=persisted"
            )
        return self


class EvalConfig(_Base):
    """Deterministic evaluation settings."""

    enabled: bool = True
    baseline_enabled: bool = True
    tasks: int | None = Field(default=None, ge=1)
    task_offset: int = Field(default=0, ge=0)
    split: str = Field(default="eval", pattern="^(train|eval|test)$")
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    max_turns: int | None = Field(default=None, ge=1)
    seed: int = Field(default=0, ge=0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    samples_per_prompt: int = Field(default=1, ge=1, le=128)


class ReportConfig(_Base):
    """Report generation and optional experiment tracking knobs."""

    enabled: bool = True
    max_trajectories: int = Field(default=5, ge=0, le=200)
    max_tokens_per_trajectory: int = Field(default=400, ge=0, le=8192)
    #: Optional live scalar trackers (imported lazily only when listed).
    trackers: list[Literal["wandb", "tensorboard"]] = Field(default_factory=list)
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_mode: Literal["online", "offline", "disabled"] = "online"
    tensorboard_dir: str | None = None


class RewardProviderKind(str, Enum):
    """Built-in reward-provider registry; no artifact-driven imports."""

    ENVIRONMENT_VERIFIER = "environment_verifier"
    EXACT_ANSWER = "exact_answer"
    TARGET_LENGTH = "target_length"
    PYTHON_API = "python_api"
    HF_SEQUENCE_CLASSIFIER = "hf_sequence_classifier"


class RewardModelConfig(_Base):
    """Pinned local Hugging Face sequence-classification reward role."""

    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    positive_class_index: int = Field(default=1, ge=0)
    max_length: int = Field(default=512, ge=8, le=131072)
    batch_size: int = Field(default=4, ge=1, le=1024)
    timeout_seconds: float = Field(default=120.0, gt=0.0, le=86400.0)
    trust_remote_code: bool = False
    offload_between_phases: bool = True
    input_format: Literal["paired_text", "verl_chat"] = "paired_text"


class RewardConfig(_Base):
    """Fail-closed deterministic task-reward configuration."""

    enabled: bool = False
    provider: RewardProviderKind | None = None
    error_policy: Literal["fail"] = "fail"
    model: RewardModelConfig | None = None

    @model_validator(mode="after")
    def _bind_model_role(self) -> RewardConfig:
        if self.provider is RewardProviderKind.HF_SEQUENCE_CLASSIFIER and self.model is None:
            raise ValueError("hf_sequence_classifier requires reward.model")
        if (
            self.provider is not RewardProviderKind.HF_SEQUENCE_CLASSIFIER
            and self.model is not None
        ):
            raise ValueError("reward.model applies only to provider=hf_sequence_classifier")
        return self


class AlgorithmConfig(_Base):
    """Algorithm semantics kept separate from physical single-GPU controls."""

    name: RLAlgorithm = RLAlgorithm.NONE
    implementation_version: str | None = None
    gamma: float = Field(default=1.0, ge=0.0, le=1.0)
    lam: float = Field(default=1.0, ge=0.0, le=1.0)
    epsilon: float = Field(default=1e-6, gt=0.0, le=1e-2)
    kl_coef: float = Field(default=0.0, ge=0.0)
    kl_penalty: Literal["kl", "abs", "mse", "low_var_kl"] = "kl"
    actor_kl_coef: float = Field(default=0.0, ge=0.0)
    actor_kl_penalty: Literal["kl", "abs", "mse", "low_var_kl"] = "kl"
    entropy_coeff: float = Field(default=0.0, ge=0.0)
    actor_ppo_epochs: int = Field(default=1, ge=1, le=64)
    # Historical critic-free recipes serialize 0.5. PPO normalizes an omitted
    # value to 1.0 because verl v0.9 optimizes its value loss directly.
    value_loss_coef: float = Field(default=0.5, ge=0.0)
    cliprange_value: float = Field(default=0.5, gt=0.0)
    #: DAPO soft overlong reward shaping (0 disables shaping).
    overlong_buffer_len: int = Field(default=0, ge=0, le=131072)
    overlong_penalty_factor: float = Field(default=1.0, ge=0.0, le=100.0)
    overlong_max_response_length: int | None = Field(default=None, ge=1, le=131072)


class CriticConfig(_Base):
    """Independent local value role used by executable PPO."""

    enabled: bool = False
    model: StudentModelConfig | None = None
    gradient_accumulation_steps: int | None = Field(default=None, ge=1, le=1048576)
    learning_rate: float = Field(default=1e-5, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=1e4)
    warmup_steps: int = Field(default=0, ge=0, le=100000)
    lr_schedule: LRSchedule = LRSchedule.CONSTANT
    lr_step_unit: Literal["optimizer_update", "rollout_iteration"] = "optimizer_update"
    zero_indexed_warmup: bool = False
    optimizer: OptimizerName = OptimizerName.ADAMW
    adam_beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    adam_beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    adam_eps: float = Field(default=1e-8, gt=0.0, lt=1.0)
    ppo_epochs: int = Field(default=1, ge=1, le=64)
    head_seed_offset: int = Field(default=1009, ge=1, le=2**31 - 1)


class RunMeta(_Base):
    """Identity and reproducibility settings for the run."""

    name: str = Field(default="miniverl-run", min_length=1, max_length=120)
    mode: TrainingMode = TrainingMode.OPD
    seed: int = Field(default=1234, ge=0)
    output_dir: str = "runs"
    run_id: str | None = None
    deterministic: bool = True
    notes: str = ""
    tags: list[str] = Field(default_factory=list)
    execution_plan_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    profile_identity: dict[str, Any] = Field(default_factory=dict)


class RunConfig(_Base):
    """Top-level miniVERL run configuration."""

    _submitted_bytes: bytes | None = PrivateAttr(default=None)
    _source_path: Path | None = PrivateAttr(default=None)

    schema_version: int = CONFIG_SCHEMA_VERSION
    run: RunMeta = Field(default_factory=RunMeta)
    models: ModelsConfig
    source: Annotated[
        EnvironmentSourceConfig | VerlParquetSourceConfig,
        Field(discriminator="kind"),
    ] = Field(default_factory=EnvironmentSourceConfig)
    environment: EnvironmentConfig | None = None
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    offline_kd: OfflineKDConfig = Field(default_factory=OfflineKDConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    algorithm: AlgorithmConfig = Field(default_factory=AlgorithmConfig)
    critic: CriticConfig = Field(default_factory=CriticConfig)
    alignment: AlignmentConfig | None = None

    # -- cross-field validation ----------------------------------------

    @model_validator(mode="before")
    @classmethod
    def _reject_ambiguous_legacy_ce(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        run = value.get("run") or {}
        loss = value.get("loss") or {}
        if (
            isinstance(run, dict)
            and isinstance(loss, dict)
            and run.get("mode", TrainingMode.OPD.value) != TrainingMode.SFT.value
            and "ce_weight" in loss
            and float(loss.get("ce_weight") or 0.0) > 0.0
        ):
            raise ValueError(
                "loss.ce_weight is ambiguous in distillation modes. Rename it to "
                "loss.sampled_token_nll_weight to state that the targets are tokens "
                "sampled by the student, not oracle SFT labels."
            )
        return value

    @model_validator(mode="after")
    def _validate_combination(self) -> RunConfig:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"config schema_version {self.schema_version} is not supported by this "
                f"miniVERL build (expected {CONFIG_SCHEMA_VERSION})"
            )

        mode = self.run.mode
        if self.source.kind is SourceKind.ENVIRONMENT and self.environment is None:
            raise ValueError("source.kind=environment requires an environment configuration")
        if (
            self.source.kind is SourceKind.ENVIRONMENT
            and self.rollout.backend is not RolloutBackendKind.HF_REFERENCE
        ):
            raise ValueError(
                "non-reference rollout backends currently require source.kind=verl_parquet; "
                "tool-environment episodes retain the hf_reference path"
            )
        if self.source.kind is SourceKind.VERL_PARQUET and self.environment is not None:
            raise ValueError("source.kind=verl_parquet must not define environment")
        if (
            self.source.kind is SourceKind.ENVIRONMENT
            and self.rollout.samples_per_prompt != 1
            and mode is not TrainingMode.RL
        ):
            raise ValueError(
                "rollout.samples_per_prompt > 1 currently requires source.kind=verl_parquet; "
                "multi-turn tool episodes retain one trajectory per task"
            )
        if mode in {TrainingMode.OPD, TrainingMode.OFFLINE_KD} and self.models.teacher is None:
            raise ValueError(f"run.mode={mode.value} requires models.teacher")
        if mode is TrainingMode.RL and self.models.teacher is not None:
            raise ValueError("run.mode=rl is teacher-free; remove models.teacher")
        if self.source.kind is SourceKind.VERL_PARQUET:
            if mode not in {TrainingMode.OPD, TrainingMode.RL}:
                raise ValueError(
                    "source.kind=verl_parquet supports OPD or RL; it has no oracle "
                    "labels for sft or offline_kd"
                )
            if self.train.sft_warmup_cycles:
                raise ValueError(
                    "source.kind=verl_parquet cannot run sft_warmup_cycles without oracle labels"
                )
            if (
                self.models.teacher is not None
                and self.models.teacher.mode is not TeacherContextMode.STANDARD
            ):
                raise ValueError(
                    "source.kind=verl_parquet requires the actor and teacher to score the "
                    "same rendered prompt; privileged_context is outside the v0.8 profile"
                )
            if self.source.use_task_rewards and self.loss.mode not in {
                LossMode.VERL_PG_K1_REWARDED,
                LossMode.VERL_RL_POLICY,
            }:
                raise ValueError(
                    "existing PG-k1 profile is reward-free; source.use_task_rewards=true "
                    "requires the explicit rewarded PG profile"
                )
        if mode in {TrainingMode.OPD, TrainingMode.RL} and self.cache.reuse_across_policy_versions:
            raise ValueError(
                "cache.reuse_across_policy_versions=true contradicts run.mode=opd: "
                "reusing one teacher cache across policy versions is offline KD. "
                "Set run.mode: offline_kd, or keep the cache strictly per-cycle."
            )
        if mode in {TrainingMode.OPD, TrainingMode.RL} and not self.cache.strict_policy_version:
            raise ValueError(
                "run.mode=opd requires cache.strict_policy_version=true so teacher "
                "targets can never be consumed by a different policy version"
            )
        if mode is TrainingMode.OFFLINE_KD and not self.cache.reuse_across_policy_versions:
            raise ValueError(
                "run.mode=offline_kd needs cache.reuse_across_policy_versions=true; "
                "that flag is what makes the offline (fixed-target) semantics explicit"
            )
        if mode is not TrainingMode.OFFLINE_KD and self.offline_kd != OfflineKDConfig():
            raise ValueError("offline_kd settings apply only when run.mode=offline_kd")

        if self.loss.divergence is Divergence.JSD and not 0.0 < self.loss.jsd_beta < 1.0:
            raise ValueError(
                f"loss.jsd_beta must be strictly inside (0, 1) for divergence=jsd, got "
                f"{self.loss.jsd_beta}. At either endpoint the mixture collapses onto one "
                "input and the divergence is identically zero."
            )

        if mode is not TrainingMode.RL and (
            self.loss.aggregation
            not in {LossAggregation.TOKEN_MEAN, LossAggregation.NATIVE_PER_TRAJECTORY}
            or self.loss.loss_scale_factor is not None
        ):
            raise ValueError(
                "verl sequence/sum loss reductions and loss_scale_factor require run.mode=rl"
            )

        if self.loss.mode is LossMode.EXACT_FULL_VOCAB:
            if self.cache.dtype != "float32":
                raise ValueError(
                    "loss.mode=exact_full_vocab requires cache.dtype=float32; a float16 "
                    "teacher-probability cache would make the advertised exact objective lossy"
                )
            # top_k is meaningless in exact mode. Reject it only when the recipe
            # *explicitly* set it to something other than 1, so that omitting the
            # key entirely -- the remedy the message suggests -- actually works.
            explicit = "top_k" in self.loss.model_fields_set
            if explicit and self.loss.top_k != 1:
                raise ValueError(
                    "loss.mode=exact_full_vocab ignores loss.top_k. Remove top_k from "
                    "the recipe (or set it to 1) to avoid implying a truncation that "
                    "does not happen."
                )
            # Normalize so that `to_yaml()` -- which writes every field, including
            # defaults -- produces a config.resolved.yaml that loads again. The
            # standalone evaluator re-reads exactly that file. `model_copy` rather
            # than in-place assignment: pydantic reuses a caller-supplied
            # LossConfig by reference, and rewriting it would be a surprising
            # side effect of merely constructing a RunConfig.
            self.loss = self.loss.model_copy(update={"top_k": 1})

        if self.loss.mode in {
            LossMode.VERL_FORWARD_KL_TOPK,
            LossMode.VERL_FORWARD_KL_TOPK_TAIL,
        }:
            if self.loss.divergence is not Divergence.FORWARD_KL:
                raise ValueError(
                    f"loss.mode={self.loss.mode.value} requires loss.divergence=forward_kl"
                )
            if self.loss.aggregation is not LossAggregation.TOKEN_MEAN:
                raise ValueError(
                    f"loss.mode={self.loss.mode.value} requires loss.aggregation=token-mean "
                    "for the supported verl profile"
                )
            if self.loss.temperature != 1.0 or self.loss.scale_by_temperature_squared:
                raise ValueError(
                    f"loss.mode={self.loss.mode.value} uses upstream logits directly; set "
                    "temperature=1.0 and scale_by_temperature_squared=false"
                )
            if self.loss.sampled_token_nll_weight != 0.0:
                raise ValueError(
                    f"loss.mode={self.loss.mode.value} does not mix sampled-token NLL in the "
                    "supported verl profile"
                )

        if (
            self.rollout.backend is RolloutBackendKind.VLLM
            and self.rollout.engine.logprob_source == "hf_recompute"
            and mode is not TrainingMode.RL
        ):
            raise ValueError(
                "rollout.engine.logprob_source='hf_recompute' is supported only for "
                "run.mode=rl; PG-k1 distillation retains the strict direct GKD gate"
            )
        if self.loss.mode is LossMode.VERL_RL_POLICY:
            from miniverl.algorithms.contract import ADVANTAGE_IMPLEMENTATION_VERSION

            if mode is not TrainingMode.RL:
                raise ValueError("loss.mode=verl_rl_policy requires run.mode=rl")
            if not self.reward.enabled:
                raise ValueError("run.mode=rl requires task rewards and reward.enabled=true")
            if self.source.kind is SourceKind.VERL_PARQUET:
                if (
                    not self.source.use_task_rewards
                    and self.source.reward_metadata_mode != "upstream"
                ):
                    raise ValueError("Parquet RL requires source.use_task_rewards=true")
                if self.reward.provider not in {
                    RewardProviderKind.EXACT_ANSWER,
                    RewardProviderKind.TARGET_LENGTH,
                    RewardProviderKind.PYTHON_API,
                    RewardProviderKind.HF_SEQUENCE_CLASSIFIER,
                }:
                    raise ValueError(
                        "Parquet RL requires exact_answer, target_length, "
                        "hf_sequence_classifier, or an injected python_api provider"
                    )
            elif self.reward.provider is not RewardProviderKind.ENVIRONMENT_VERIFIER:
                raise ValueError("environment RL requires reward.provider=environment_verifier")
            if self.algorithm.name is RLAlgorithm.NONE:
                raise ValueError("run.mode=rl requires an explicit algorithm.name")
            if self.algorithm.implementation_version != ADVANTAGE_IMPLEMENTATION_VERSION:
                raise ValueError(
                    "run.mode=rl requires algorithm.implementation_version="
                    f"{ADVANTAGE_IMPLEMENTATION_VERSION}"
                )
            if self.algorithm.name is RLAlgorithm.PPO and not self.critic.enabled:
                raise ValueError("algorithm.name=ppo requires critic.enabled=true")
            if self.algorithm.name is RLAlgorithm.PPO:
                if "value_loss_coef" not in self.algorithm.model_fields_set:
                    self.algorithm = self.algorithm.model_copy(update={"value_loss_coef": 1.0})
                elif self.algorithm.value_loss_coef != 1.0:
                    raise ValueError(
                        "verl v0.9 PPO has no separate value-loss coefficient; "
                        "set algorithm.value_loss_coef=1.0"
                    )
            if self.algorithm.name is not RLAlgorithm.PPO and self.critic != CriticConfig():
                raise ValueError("critic settings apply only to algorithm.name=ppo")
            reference_required = self.algorithm.kl_coef > 0.0 or self.algorithm.actor_kl_coef > 0.0
            if reference_required:
                if self.models.reference is None:
                    raise ValueError(
                        "algorithm.kl_coef or actor_kl_coef > 0 requires models.reference"
                    )
            elif self.models.reference is not None:
                raise ValueError(
                    "models.reference requires algorithm.kl_coef or actor_kl_coef > 0 in run.mode=rl"
                )
            if self.algorithm.name is not RLAlgorithm.PPO and (
                self.algorithm.value_loss_coef != 0.5 or self.algorithm.cliprange_value != 0.5
            ):
                raise ValueError(
                    "algorithm.value_loss_coef and cliprange_value apply only to "
                    "algorithm.name=ppo critic path; keep their defaults"
                )
            if (
                self.algorithm.name
                in {RLAlgorithm.GRPO, RLAlgorithm.DR_GRPO, RLAlgorithm.DAPO, RLAlgorithm.RLOO}
                and self.rollout.samples_per_prompt < 2
            ):
                raise ValueError(
                    f"algorithm.name={self.algorithm.name.value} requires samples_per_prompt > 1"
                )
            if not self.rollout.record_logprobs:
                raise ValueError("run.mode=rl requires rollout.record_logprobs=true")
            if self.rollout.temperature <= 0:
                raise ValueError("run.mode=rl requires stochastic rollout.temperature > 0")
            if self.selection.selector is not SelectorName.ALL_MODEL_TOKENS:
                raise ValueError("run.mode=rl requires selection.selector=all_model_tokens")
            if self.loss.aggregation is LossAggregation.NATIVE_PER_TRAJECTORY:
                raise ValueError("run.mode=rl requires an explicit verl loss aggregation")
            if self.loss.sampled_token_nll_weight != 0.0:
                raise ValueError("run.mode=rl cannot mix sampled-token NLL")
            if self.loss.policy_loss_mode not in {"vanilla", "gspo", "cispo"}:
                raise ValueError(
                    f"unsupported policy_loss_mode {self.loss.policy_loss_mode!r} in run.mode=rl"
                )
        elif mode is TrainingMode.RL:
            raise ValueError("run.mode=rl requires loss.mode=verl_rl_policy")
        elif self.algorithm != AlgorithmConfig() or self.critic != CriticConfig():
            raise ValueError("algorithm settings apply only to run.mode=rl")

        pg_modes = {LossMode.VERL_PG_K1, LossMode.VERL_PG_K1_REWARDED}
        if self.loss.mode in pg_modes:
            from miniverl.bridge.opd_pg_contract import VERL_PG_K1_IMPLEMENTATION_VERSION

            if mode is not TrainingMode.OPD:
                raise ValueError("loss.mode=verl_pg_k1 requires run.mode=opd")
            if self.source.kind is not SourceKind.VERL_PARQUET:
                raise ValueError("loss.mode=verl_pg_k1 requires source.kind=verl_parquet")
            if self.models.required_teacher.mode is not TeacherContextMode.STANDARD:
                raise ValueError("loss.mode=verl_pg_k1 requires a standard same-prompt teacher")
            if self.loss.divergence is not Divergence.REVERSE_KL:
                raise ValueError("loss.mode=verl_pg_k1 requires divergence=reverse_kl")
            if self.loss.aggregation is not LossAggregation.TOKEN_MEAN:
                raise ValueError("loss.mode=verl_pg_k1 requires loss.aggregation=token-mean")
            if self.loss.temperature != 1.0 or self.loss.scale_by_temperature_squared:
                raise ValueError(
                    "loss.mode=verl_pg_k1 uses sampled log-probabilities directly; set "
                    "temperature=1.0 and scale_by_temperature_squared=false"
                )
            if self.loss.sampled_token_nll_weight != 0.0:
                raise ValueError("loss.mode=verl_pg_k1 cannot mix sampled-token NLL")
            if self.loss.top_k != 1:
                raise ValueError("loss.mode=verl_pg_k1 has no top-k target; set loss.top_k=1")
            if self.loss.policy_loss_mode != "vanilla" or (
                self.loss.clip_ratio,
                self.loss.clip_ratio_low,
                self.loss.clip_ratio_high,
                self.loss.clip_ratio_c,
            ) != (0.2, 0.2, 0.2, 3.0):
                raise ValueError(
                    "loss.mode=verl_pg_k1 supports only the pinned vanilla 0.2/0.2/0.2, "
                    "dual-clip 3.0 policy-loss contract"
                )
            if self.loss.estimator_implementation_version != VERL_PG_K1_IMPLEMENTATION_VERSION:
                raise ValueError(
                    "loss.mode=verl_pg_k1 requires estimator_implementation_version="
                    f"{VERL_PG_K1_IMPLEMENTATION_VERSION}"
                )
            if not self.rollout.record_logprobs:
                raise ValueError("loss.mode=verl_pg_k1 requires rollout.record_logprobs=true")
            if self.selection.selector is not SelectorName.ALL_MODEL_TOKENS:
                raise ValueError(
                    "loss.mode=verl_pg_k1 requires selection.selector=all_model_tokens"
                )
            if (
                self.selection.max_positions_per_trajectory is not None
                or self.selection.critical_weight != 1.0
                or self.selection.other_weight != 1.0
            ):
                raise ValueError(
                    "loss.mode=verl_pg_k1 requires every response token with unit response-mask weight"
                )
            if self.loss.mode is LossMode.VERL_PG_K1:
                if self.source.use_task_rewards or self.reward.enabled:
                    raise ValueError(
                        "existing PG-k1 profile is reward-free; select the explicit rewarded mode"
                    )
                if (
                    self.loss.advantage_composer_version is not None
                    or self.loss.advantage_mode is not AdvantageMode.NONE
                    or self.loss.distillation_coef != 1.0
                    or self.loss.task_reward_coef != 0.0
                ):
                    raise ValueError(
                        "existing PG-k1 profile cannot enable reward advantage composition"
                    )
            else:
                if not self.source.use_task_rewards:
                    raise ValueError(
                        "loss.mode=verl_pg_k1_rewarded requires source.use_task_rewards=true"
                    )
                if not self.reward.enabled:
                    raise ValueError("loss.mode=verl_pg_k1_rewarded requires reward.enabled=true")
                if self.reward.provider not in {
                    RewardProviderKind.EXACT_ANSWER,
                    RewardProviderKind.TARGET_LENGTH,
                    RewardProviderKind.PYTHON_API,
                }:
                    raise ValueError(
                        "rewarded PG requires exact_answer, target_length, or an injected "
                        "python_api provider"
                    )
                if self.loss.advantage_composer_version != ADVANTAGE_COMPOSER_VERSION:
                    raise ValueError(
                        "rewarded PG requires advantage_composer_version="
                        f"{ADVANTAGE_COMPOSER_VERSION}"
                    )
                if self.loss.task_reward_coef <= 0.0:
                    raise ValueError("rewarded PG requires task_reward_coef > 0")
                if self.loss.advantage_mode is AdvantageMode.NONE:
                    raise ValueError("rewarded PG requires an active task advantage_mode")
                if (
                    self.loss.advantage_mode
                    in {
                        AdvantageMode.GROUP_CENTER,
                        AdvantageMode.GROUP_STANDARDIZE,
                        AdvantageMode.LEAVE_ONE_OUT,
                    }
                    and self.rollout.samples_per_prompt == 1
                ):
                    raise ValueError(
                        f"advantage_mode={self.loss.advantage_mode.value} requires "
                        "samples_per_prompt > 1"
                    )
        elif mode is not TrainingMode.RL and (
            self.reward != RewardConfig()
            or self.loss.advantage_composer_version is not None
            or self.loss.advantage_mode is not AdvantageMode.NONE
            or self.loss.distillation_coef != 1.0
            or self.loss.task_reward_coef != 0.0
        ):
            raise ValueError(
                "reward and advantage settings apply only to the explicit rewarded PG profile"
            )
        if mode is TrainingMode.SFT and self.loss.sampled_token_nll_weight not in (0.0, 1.0):
            raise ValueError(
                "run.mode=sft trains with oracle cross-entropy only; "
                "loss.sampled_token_nll_weight must be 0.0 (implicit) or 1.0 "
                "(explicit)"
            )

        trajectories_per_rollout_batch = self.train.rollouts_per_cycle * (
            self.rollout.samples_per_prompt if mode is TrainingMode.RL else 1
        )
        steps_per_rollout_batch = max(
            1,
            (trajectories_per_rollout_batch + self.train.gradient_accumulation_steps - 1)
            // self.train.gradient_accumulation_steps,
        )
        if (
            mode in {TrainingMode.OPD, TrainingMode.RL}
            and self.train.opd_freshness is OPDFreshness.STRICT
            and steps_per_rollout_batch != 1
            and not (mode is TrainingMode.RL and self.algorithm.name is RLAlgorithm.PPO)
        ):
            raise ValueError(
                "train.opd_freshness=strict requires exactly one optimizer step per "
                "fresh rollout batch. Set train.gradient_accumulation_steps greater "
                "than or equal to train.rollouts_per_cycle, or explicitly select "
                "train.opd_freshness: replay (which is not genuine OPD)."
            )

        if self.train.sft_warmup_cycles > 0 and mode is TrainingMode.SFT:
            raise ValueError(
                "train.sft_warmup_cycles applies to offline_kd/opd runs; it is "
                "redundant when run.mode=sft"
            )

        if self.models.backend is ModelBackend.TOY:
            if self.models.student.quantization is not Quantization.NONE:
                raise ValueError(
                    "the toy backend does not support quantization "
                    "(models.student.quantization must be 'none')"
                )
            if (
                self.models.teacher is not None
                and self.models.teacher.quantization is not Quantization.NONE
            ):
                raise ValueError(
                    "the toy backend does not support quantization "
                    "(models.teacher.quantization must be 'none')"
                )
            if self.models.teacher is not None and self.models.teacher.adapter is not None:
                raise ValueError(
                    "the toy backend cannot load a PEFT teacher adapter; use models.backend: hf"
                )
            if self.models.student.adapter is not None:
                raise ValueError(
                    "the toy backend cannot load a PEFT student adapter; use models.backend: hf"
                )

        if self.rollout.max_total_tokens <= self.rollout.max_new_tokens_per_turn:
            raise ValueError("rollout.max_total_tokens must exceed rollout.max_new_tokens_per_turn")

        if self.eval.max_turns is not None and self.eval.max_turns > self.rollout.max_turns * 4:
            raise ValueError("eval.max_turns is implausibly larger than rollout.max_turns")

        alignment = self.alignment

        if self.eval.enabled and self.environment is not None:
            split_sizes = {
                "train": self.environment.train_tasks,
                "eval": self.environment.eval_tasks,
                "test": self.environment.test_tasks,
            }
            capacity = split_sizes[self.eval.split]
            requested = self.eval.tasks if self.eval.tasks is not None else capacity
            if self.eval.task_offset + requested > capacity:
                raise ValueError(
                    f"eval requests tasks [{self.eval.task_offset}, "
                    f"{self.eval.task_offset + requested}) from split {self.eval.split!r}, "
                    f"but that split contains only {capacity} tasks"
                )

        if alignment is not None:
            if alignment.starting_sft_checkpoint is None and self.train.sft_warmup_cycles == 0:
                raise ValueError(
                    "an alignment run requires alignment.starting_sft_checkpoint or an "
                    "explicit train.sft_warmup_cycles stage"
                )
            expected_modes = {
                AlignmentMethod.SFT_CHECKPOINT: TrainingMode.SFT,
                AlignmentMethod.CONTINUED_SFT: TrainingMode.SFT,
                AlignmentMethod.OFFLINE_DISTILLATION: TrainingMode.OFFLINE_KD,
                AlignmentMethod.STANDARD_OPD: TrainingMode.OPD,
                AlignmentMethod.VERIFIER_GATED_OPD: TrainingMode.OPD,
            }
            expected = expected_modes.get(alignment.method)
            if expected is not None and mode is not expected:
                raise ValueError(
                    f"alignment.method={alignment.method.value} requires run.mode={expected.value}"
                )
            if alignment.method in {
                AlignmentMethod.SFT_CHECKPOINT,
                AlignmentMethod.DPO,
            } and (self.train.cycles != 0 or self.train.sft_warmup_cycles != 0):
                raise ValueError(
                    f"alignment.method={alignment.method.value} imports/evaluates a frozen "
                    "checkpoint and requires zero training cycles"
                )
            if (
                alignment.teacher_mode is TeacherMode.POLICY_CONDITIONED
                and self.models.required_teacher.mode is not TeacherContextMode.PRIVILEGED_CONTEXT
            ):
                raise ValueError(
                    "policy_conditioned alignment requires models.teacher.mode=privileged_context"
                )
            if (
                alignment.teacher_mode is TeacherMode.ALIGNED_ADAPTER
                and self.models.required_teacher.adapter is None
            ):
                raise ValueError(
                    "aligned_adapter alignment requires a frozen models.teacher.adapter"
                )
            if alignment.method is AlignmentMethod.VERIFIER_GATED_OPD:
                if self.selection.selector is not SelectorName.VERIFIER_GATED:
                    raise ValueError(
                        "verifier_gated_opd requires selection.selector=verifier_gated"
                    )
                if self.selection.gate != alignment.gate:
                    raise ValueError("alignment.gate and selection.gate must be identical")

        return self

    # -- convenience ----------------------------------------------------

    @property
    def is_on_policy(self) -> bool:
        """``True`` when one fresh rollout batch feeds exactly one update."""
        trajectories = self.train.rollouts_per_cycle * (
            self.rollout.samples_per_prompt if self.run.mode is TrainingMode.RL else 1
        )
        steps_per_batch = max(
            1,
            (trajectories + self.train.gradient_accumulation_steps - 1)
            // self.train.gradient_accumulation_steps,
        )
        return (
            self.run.mode in {TrainingMode.OPD, TrainingMode.RL}
            and self.train.opd_freshness is OPDFreshness.STRICT
            and (
                steps_per_batch == 1
                or (self.run.mode is TrainingMode.RL and self.algorithm.name is RLAlgorithm.PPO)
            )
            and self.cache.strict_policy_version
            and not self.cache.reuse_across_policy_versions
        )

    @property
    def effective_eval_tasks(self) -> int:
        """Number of evaluation tasks after applying the eval override."""
        if self.eval.tasks is not None:
            return self.eval.tasks
        if self.environment is None:
            raise ConfigError(
                "eval.tasks is required when source.kind=verl_parquet",
                hint="set eval.tasks to a bounded number no larger than the validation rows",
            )
        return self.environment.eval_tasks

    def require_environment(self, operation: str = "this operation") -> EnvironmentConfig:
        """Return the registered environment or fail with a source-aware message."""
        if self.environment is None:
            raise ConfigError(
                f"{operation} requires source.kind=environment",
                hint="the verl_parquet source uses prompt rollout and has no ToolEnvironment",
            )
        return self.environment

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        """Load and validate a recipe from a YAML file."""
        p = Path(path)
        if not p.is_file():
            raise ConfigError(
                f"recipe not found: {p}",
                hint="run `miniverl validate <path>` with an existing YAML recipe, "
                "or copy one from the recipes/ directory",
            )
        submitted = p.read_bytes()
        try:
            text = submitted.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConfigError(f"{p} is not valid UTF-8: {exc}") from exc
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{p} is not valid YAML: {exc}") from exc
        if raw is None:
            raise ConfigError(f"{p} is empty")
        if not isinstance(raw, dict):
            raise ConfigError(f"{p} must contain a YAML mapping at the top level")
        alignment = raw.get("alignment")
        if isinstance(alignment, dict):
            for field_name in ("starting_sft_checkpoint", "dpo_adapter_path"):
                local_path = alignment.get(field_name)
                if (
                    isinstance(local_path, str)
                    and local_path
                    and not Path(local_path).is_absolute()
                ):
                    alignment[field_name] = str((p.parent / local_path).resolve())
        config = cls.model_validate(raw)
        config._submitted_bytes = submitted
        config._source_path = p.resolve()
        return config

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> RunConfig:
        """Validate a already-parsed mapping."""
        return cls.model_validate(data)

    @property
    def submitted_bytes(self) -> bytes | None:
        """Exact source bytes for a file-backed recipe, otherwise ``None``."""
        private = getattr(self, "__pydantic_private__", None)
        value = private.get("_submitted_bytes") if isinstance(private, dict) else None
        return value if isinstance(value, bytes) else None

    def resolved_for_runtime(self) -> RunConfig:
        """Return a deep copy with local paths resolved, without mutating provenance."""
        runtime = self.model_copy(deep=True)
        for adapter in (
            runtime.models.student.adapter,
            runtime.models.teacher.adapter if runtime.models.teacher is not None else None,
            runtime.models.reference.adapter if runtime.models.reference is not None else None,
        ):
            if adapter is not None and adapter.source is AdapterSource.LOCAL:
                adapter_path = Path(adapter.path)
                if not adapter_path.is_absolute():
                    private = getattr(self, "__pydantic_private__", None)
                    source = private.get("_source_path") if isinstance(private, dict) else None
                    base = source.parent if isinstance(source, Path) else Path.cwd()
                    adapter.path = str((base / adapter_path).resolve())
        dataset_path = runtime.offline_kd.dataset_path
        if dataset_path:
            path = Path(dataset_path)
            if not path.is_absolute():
                private = getattr(self, "__pydantic_private__", None)
                source = private.get("_source_path") if isinstance(private, dict) else None
                base = source.parent if isinstance(source, Path) else Path.cwd()
                runtime.offline_kd.dataset_path = str((base / path).resolve())
        if isinstance(runtime.source, VerlParquetSourceConfig):
            private = getattr(self, "__pydantic_private__", None)
            source_path = private.get("_source_path") if isinstance(private, dict) else None
            base = source_path.parent if isinstance(source_path, Path) else Path.cwd()

            def resolve_files(paths: list[str]) -> list[str]:
                return [
                    str(path if path.is_absolute() else (base / path).resolve())
                    for raw in paths
                    for path in [Path(raw)]
                ]

            runtime.source.train_files = resolve_files(runtime.source.train_files)
            runtime.source.val_files = resolve_files(runtime.source.val_files)
        return runtime

    def to_yaml(self) -> str:
        """Serialize to canonical YAML (enums as their string values)."""
        payload = self.model_dump(mode="json")
        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100)

    def training_identity_yaml(self) -> str:
        """Serialize training semantics without the orthogonal plan binding."""
        payload = self.model_dump(mode="json")
        payload["run"].pop("execution_plan_digest", None)
        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100)

    def write_yaml(self, path: str | Path) -> Path:
        """Write :meth:`to_yaml` to ``path`` and return it."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_text(p, self.to_yaml())
        return p
