# Custom Multi-Turn Interactions, RLVR Verifiers & Experiment Tracking

miniVERL provides lightweight, zero-core-dependency research primitives so you can prototype custom multi-turn agent loops, verifiable RLVR rewards, and live metric dashboards on one GPU without boilerplate.

## 1. Custom Multi-Turn Agent Loops (`SimpleInteraction`)

Subclass `SimpleInteraction` and wrap it with `InteractionEnvironment` (or `@register_interaction("my_env")`). Every tool observation returned from `on_tool_call` is emitted as `SpanType.TOOL_RESULT` (`model_generated_mask=False`), so **environment observations are automatically masked out of RL and OPD losses**.

```python
from miniverl.environments.base import Task, ToolCall, ToolSpec
from miniverl.environments.interaction import (
    InteractionReply,
    SimpleInteraction,
    register_interaction,
)


@register_interaction("number_probe")
class NumberProbeInteraction(SimpleInteraction):
    def generate_task(self, index: int, seed: int, *, difficulty: str, split: str) -> Task:
        secret = (index + seed) % 20 + 1
        return Task(
            task_id=f"probe-{split}-{index}",
            prompt="Find the secret integer in [1, 20] using the probe tool.",
            answer=str(secret),
            difficulty=difficulty,
            split=split,
            metadata={"secret": secret},
        )

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="probe",
                description="Returns higher, lower, or exact.",
                parameters={"value": "Integer guess"},
                required=("value",),
                example={"value": 10},
            )
        ]

    def on_tool_call(self, state: dict, call: ToolCall) -> InteractionReply:
        secret = int(state["task"].metadata["secret"])
        guess = int(call.arguments["value"])
        obs = "higher" if guess < secret else ("lower" if guess > secret else "exact")
        return InteractionReply(observation=obs)

    def score_answer(self, state: dict, answer: str) -> tuple[bool, float, str | None]:
        solved = answer.strip() == state["task"].answer
        return solved, (1.0 if solved else 0.0), None
```

## 2. Built-in Countdown Environment & `verl`-Compatible RLVR Verifiers

- **Countdown multi-turn environment**: `miniverl.environments.countdown.CountdownEnvironment` (opt-in via `register_countdown()`) with safe Python AST expression verification and an optional `check_expr` scratchpad tool.
- **Portable `verl` `compute_score` functions**: `miniverl.rewards.rlvr` exports `gsm8k_compute_score`, `countdown_compute_score`, and `compute_score(data_source, solution_str, ground_truth, extra_info=None)` matching upstream `verl`'s `custom_reward_function.path` signature verbatim so the exact same verifier runs locally and on a multi-GPU cluster.

## 3. Live Weights & Biases and TensorBoard Tracking

Core miniVERL never imports `wandb` or `tensorboard`. Opt in per recipe after installing `pip install "miniverl[tracking]"`:

```yaml
report:
  enabled: true
  trackers: ["wandb", "tensorboard"]
  wandb_project: "miniverl-rlvr"
  wandb_mode: "online" # or "offline"
```

Every training step and cycle record (loss, learning rate, grad norm, throughput, memory, reward, and `rollout_logprobs_mismatch`) is flattened into finite numeric scalars and forwarded alongside `metrics.jsonl`.
