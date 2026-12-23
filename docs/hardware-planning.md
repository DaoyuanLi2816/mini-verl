# Plan a workload for your GPU

Start by inspecting the schedule, then calibrate OPD memory with a short probe.
Model size, sequence lengths and the roles resident at each phase determine
how much VRAM a run needs. The [single-GPU guide](single-gpu-guide.md) explains
the settings you can adjust.

## Inspect the PPO/GRPO schedule

The maintained release-qualification device for `v0.16.0` is one RTX 4080,
complemented in `0.16.1.dev0` by bounded single-GPU systems runs across Tesla T4
(Turing `sm_75`), NVIDIA L4 (Ada `sm_89`), and NVIDIA A100-SXM4-80GB (Ampere
`sm_80`). For the PPO/GRPO workflow, `train local.yaml --dry-run --json` reports
logical prompts, trajectories, actor updates and critic updates before model
loading. The output counts planned work; actual peak VRAM comes from executing
the recipe.

## Hardware coverage

| GPU class | Architecture / precision | Measured coverage | Source evidence |
| --- | --- | --- | --- |
| 8–12 GB | unmeasured | unknown until measured for the exact recipe | `doctor`, token bounds, actual peak/retries |
| 14.6 GB (`Tesla T4`) | Turing `sm_75` (`fp16` auto) | `0.16.1.dev0` suite: 0.6B PPO/GRPO, 0.6B/1.7B NF4 OPD, 3B NF4 QLoRA GRPO (4/4 exact resume) | [`benchmarks/multigpu-single-gpu-v1/t4.json`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/benchmarks/multigpu-single-gpu-v1/t4.json) |
| 16 GB (`RTX 4080`) | Ada `sm_89` (`bf16` auto) | `v0.16.0` maintainer release qualification + OPD/RecoveryBench/Alignment studies | exact-wheel release record and `inspect` |
| 22.0 GB (`NVIDIA L4`) | Ada `sm_89` (`bf16` auto) | `0.16.1.dev0` suite: 0.6B PPO/GRPO/OPD, unquantized 3B BF16 PPO, 7B NF4 QLoRA GRPO (5/5 exact resume) | [`benchmarks/multigpu-single-gpu-v1/l4.json`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/benchmarks/multigpu-single-gpu-v1/l4.json) |
| 79.3 GB (`A100-SXM4-80GB`) | Ampere `sm_80` (`bf16` auto) | `0.16.1.dev0` suite: 0.6B PPO/GRPO, unquantized 7B BF16 GRPO & 7B BF16 PPO (4/6; see diagnostics below) | [`benchmarks/multigpu-single-gpu-v1/a100.json`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/benchmarks/multigpu-single-gpu-v1/a100.json) |

Measurements include the model/revision, algorithm, role strategy, token bounds,
package versions and GPU so you can compare them to your setup. Check native
kernel and dtype support as well as VRAM capacity: `dtype: auto` checks
**native** BF16 support (`sm_80+`) and selects `float16` automatically on
Turing (`sm_75`). Placement rules keep quantized roles resident and PPO's
trainable critic separate from a frozen teacher.

## Multi-GPU single-GPU measurements

Development `0.16.1.dev0` adds a reproducible single-GPU multi-architecture
systems harness
([`scripts/run_multigpu_single_gpu_suite.py`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/scripts/run_multigpu_single_gpu_suite.py))
run in isolated subprocesses on Linux (`torch 2.14.1+cu130`, `transformers 5.24.1`,
`peft 0.22.0`, `bitsandbytes 0.51.0`, driver `580.82.07`). Each run executes 4
updates, interrupts after update 2, reloads in a fresh process, and verifies
tensor hashes and semantic-journal/trajectory parity. These are bounded systems
measurements (VRAM, precision, throughput, exact resume, handoff), not
task-quality or distributed-execution claims.

| GPU | Workload | Precision / Quant | Peak Alloc / Res | Exact Resume | Status |
| --- | --- | --- | --- | --- | --- |
| Tesla T4 (14.6 GiB) | Hydra PPO Qwen3-0.6B | `fp16` / none | 1.40 / 1.50 GiB | yes (`ok` handoff) | passed |
| Tesla T4 (14.6 GiB) | Hydra GRPO Qwen3-0.6B | `fp16` / none | 1.40 / 1.50 GiB | yes (`ok` handoff) | passed |
| Tesla T4 (14.6 GiB) | OPD Qwen3-0.6B ← 1.7B | `fp16` / NF4 | 2.23 / 3.03 GiB | yes | passed |
| Tesla T4 (14.6 GiB) | Native GRPO Qwen2.5-3B | `fp16` / NF4 (`AdamW8bit`) | 2.91 / 3.45 GiB | yes | passed |
| NVIDIA L4 (22.0 GiB) | Hydra PPO Qwen3-0.6B | `bf16` / none | 1.40 / 1.50 GiB | yes (`ok` handoff) | passed |
| NVIDIA L4 (22.0 GiB) | Hydra GRPO Qwen3-0.6B | `bf16` / none | 1.40 / 1.50 GiB | yes (`ok` handoff) | passed |
| NVIDIA L4 (22.0 GiB) | OPD Qwen3-0.6B ← 1.7B | `bf16` / NF4 | 2.23 / 3.03 GiB | yes | passed |
| NVIDIA L4 (22.0 GiB) | Hydra PPO Qwen2.5-3B (Actor+Critic) | `bf16` / none | 6.47 / 6.67 GiB | yes | passed |
| NVIDIA L4 (22.0 GiB) | Native GRPO Qwen2.5-7B | `bf16` / NF4 (`AdamW8bit`) | 7.84 / 9.62 GiB | yes | passed |
| A100-80GB (79.3 GiB) | Hydra PPO Qwen3-0.6B | `bf16` / none | 1.40 / 1.50 GiB | yes (`ok` handoff) | passed |
| A100-80GB (79.3 GiB) | Hydra GRPO Qwen3-0.6B | `bf16` / none | 1.40 / 1.50 GiB | yes (`ok` handoff) | passed |
| A100-80GB (79.3 GiB) | Hydra GRPO Qwen2.5-7B | `bf16` / none | 15.10 / 15.14 GiB | yes | passed |
| A100-80GB (79.3 GiB) | Hydra PPO Qwen2.5-7B (Actor+Critic) | `bf16` / none | 15.11 / 15.14 GiB | yes | passed |
| A100-80GB (79.3 GiB) | OPD Qwen3-0.6B ← 1.7B | `bf16` / NF4 | 2.23 / 3.03 GiB | no (`sm_80` replay) | diagnostic |
| A100-80GB (79.3 GiB) | OPD Qwen2.5-3B ← 7B | `bf16` / none | — | — | guard (`151936 vs 152064`) |

### Runtime fixes validated by this matrix (`0.16.1.dev0`)

1. **Native hardware BF16 detection (`sm_75` FP16 fallback).** `dtype: auto` now
   checks `torch.cuda.is_bf16_supported(including_emulation=False)`, avoiding
   software BF16 emulation on Turing GPUs (`Tesla T4`) and cleanly selecting
   native Tensor Core `float16`.
2. **Offloaded CUDA role precision (`dtype_device`).** CPU-staged CUDA roles
   (PPO's independent critic and swapped teachers) now resolve `dtype: auto`
   against the target CUDA device (`bf16`/`fp16`, 2 bytes/param) instead of CPU
   `float32` (4 bytes/param). This halves peak VRAM for unquantized PPO — fitting
   unquantized Qwen2.5-3B Actor+Critic PPO in **6.67 GiB** reserved on L4 and
   unquantized Qwen2.5-7B Actor+Critic PPO in **15.14 GiB** reserved on A100-80GB.
3. **Nested `bitsandbytes >= 0.50` optimizer checkpoint resume.** Recursive
   tensor extraction in `checkpoint.py` preserves nested `_bnb_quant_state`
   dictionaries inside `optimizer.safetensors` without pickle, verified with
   byte-identical `AdamW8bit` resume on both T4 (3B QLoRA) and L4 (7B QLoRA).

### Honest A100-80GB diagnostics

- **Ampere `sm_80` NF4+BF16 OPD exact-resume parity:** `opd_qwen3_0.6b_1.7b_nf4`
  completed all 4 updates and resume on A100-80GB with `0` OOM retries (`2.23` /
  `3.03 GiB`, `86.2 s`), but the strict bitwise replay check (`exact_tensor_resume`
  and `exact_trajectory_resume`) diverged across fresh-process reload on Ampere
  `sm_80` (whereas T4 `sm_75` FP16 and L4 `sm_89` BF16 matched byte-for-byte).
  The suite keeps this case marked `failed` rather than relaxing the gate.
- **Qwen2.5-3B ← 7B LM-head dimension guard:** `opd_qwen2.5_3b_7b_bf16` failed
  closed before training (`BackendError: student and teacher LM-head output
  dimensions differ (151936 vs 152064)`), matching Qwen2.5's published configs
  where 3B has 151,936 LM-head rows while 7B pads to 152,064. Same-head pairs
  (such as `Qwen3-0.6B` / `Qwen3-1.7B`) share identical output dimensions.

## OPD calibration

Normal planning is CPU-safe and weight-free. It labels memory as estimated and
time as unknown:

```bash
miniverl plan --config verl-opd.yaml --out plan.json --offline
```

After reviewing the config, an explicit probe can calibrate the exact pinned
models on one visible CUDA GPU:

```bash
miniverl plan --config verl-opd.yaml \
  --accept-local-reinterpretations --out probed-plan.json \
  --probe --offline
```

The bounded probe loads roles sequentially. It measures actor static memory,
greedy 2-token rollout candidates, one selected-position backward, teacher
static memory, and one top-k teacher score. It creates no optimizer, performs
zero parameter updates, and publishes no checkpoint. Role objects and temporary
tensors are destroyed between phases; failure to return allocation near the
starting CUDA baseline invalidates the probe.

Results separate measured phase values, recommendations and failed OOM
candidates. The cache key binds GPU UUID/name/capability/memory, driver, CUDA
runtime, Torch and miniVERL versions, plan digest, model/tokenizer revisions,
quantization, LoRA, token bounds and top-k. A mismatched or modified cache is
never reused. Use `--force-probe` to remeasure deliberately.

Use the recommended batches as starting points and retain the configured
headroom: the probe's tiny inputs calibrate phases, while a complete run measures
the full workload. An OOM stops execution with the model, teacher, context,
top-k and loss settings preserved. See [limitations](limitations.md) for probe scope.
