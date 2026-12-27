<p align="center">
  <picture>
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/banner-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/banner.svg" alt="miniVERL — verl for a single GPU" width="880">
  </picture>
</p>

<div align="center">

[![CI](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/ci.yml/badge.svg)](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/ci.yml)
[![Build](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/build.yml/badge.svg)](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/build.yml)
[![PyPI](https://img.shields.io/pypi/v/miniverl.svg)](https://pypi.org/project/miniverl/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/DaoyuanLi2816/mini-verl/blob/main/LICENSE)

</div>

<p align="center">
  <a href="https://pypi.org/project/miniverl/"><strong>PyPI</strong></a> ·
  <a href="https://daoyuanli2816.github.io/mini-verl/"><strong>Stable docs</strong></a> ·
  <a href="https://daoyuanli2816.github.io/mini-verl/dev/">Development docs</a> ·
  <a href="https://github.com/DaoyuanLi2816/mini-verl/blob/main/README.zh-CN.md">中文</a>
</p>

**verl for a single GPU.**

Run PPO, GRPO and on-policy distillation on one NVIDIA GPU — from consumer RTX
cards and cloud T4/L4 instances to datacenter A100/H100 GPUs. Bring your verl
configs, train locally, pick up interrupted runs and export your models.

PyPI `v0.18.0` is stable; `main` is development.

## Your first local experiment

Install the matching CUDA-enabled build using the [PyTorch installer](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install "miniverl[train,hydra]"
miniverl data sample --reward-profile target-length --rows 8 --out data/rl-prompts.parquet
miniverl run --example hydra-ppo --bind reward.provider=target_length --dry-run
miniverl run --example hydra-ppo --bind reward.provider=target_length --run-id local-ppo
```

This Qwen3-0.6B example trains with a simple length reward. Inspect it in
`rewards.jsonl`, or follow the [five-minute workflow](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/for-verl-users.md)
to use GRPO, resume training and export an adapter.

Already have a verl experiment? Bring its config tree and Hydra overrides:

```bash
miniverl run --verl-config-path /path/to/verl/trainer/config \
  --verl-config-name ppo_trainer --dry-run \
  algorithm.adv_estimator=grpo actor_rollout_ref.rollout.n=8 trainer.n_gpus_per_node=8
```

The [direct-config guide](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/direct-verl-config.md) walks through binding your
data and reward function. The [single-GPU guide](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/single-gpu-guide.md)
helps you choose a model and memory settings. Install extras add training,
Hydra or quantization dependencies; choose the CUDA PyTorch build separately.

## Choose your path

| You want to… | Start here | Take away |
| --- | --- | --- |
| **Train with rewards** | [PPO / GRPO walkthrough](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/for-verl-users.md) | A trained adapter, reward logs and resumable checkpoints |
| **Use v0.10 DAPO/GSPO/CISPO + vLLM RL** | [verl v0.10 & modern RL](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/v010-algorithms.md) | Managed localhost vLLM RL (`2.52x` faster), chunked log-probs (`14.24x` less VRAM), and DAPO/GSPO/CISPO |
| **Distill a teacher** | [OPD quickstart](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/opd-quickstart.md) | A student trained on its own rollouts with teacher feedback |
| **Build custom multi-turn agents** | [Custom interactions & tracking](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/custom-interactions.md) | Automatic tool-observation loss masking, Countdown/GSM8K RLVR verifiers, and W&B/TensorBoard tracking |
| **Move to a larger setup** | [Export & cluster scale-out](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/ecosystem.md) | FP32-verified merged HF weights (`export-merged`) and a multi-GPU `verl` launch bundle (`scale-out`) |

SFT, DPO and offline KD are also available through native recipes.
[Hardware planning](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/hardware-planning.md) helps fit a workload to your GPU.

## What a run gives you

- **Familiar configs.** Reuse verl fields and overrides; inspect how each maps to local execution.
- **Visible training.** Follow rollouts, rewards, losses and teacher targets.
- **Exact recovery.** Resume model, optimizer, data position and random state from a checkpoint.
- **Reusable outputs.** Export adapters, datasets and the configuration and source identities behind the run.

## How it works

<picture>
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/verl-local-runtime-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/verl-local-runtime.svg" alt="One GPU runs rollout, reward, reference, teacher and update phases in sequence, then exports models and data with a readiness report.">
</picture>

Actor, critic, reference, reward and teacher roles share the GPU in phases.
PPO trains an actor and a separate critic; GRPO uses grouped rewards; OPD learns
from teacher targets on the student's current rollouts.

## Measured results

On an RTX 4080, the Qwen3-0.6B/1.7B OPD workload completed eight updates over
32 distinct prompts at **3.1914 GiB** peak reserved VRAM. An interruption after
update four reproduced byte-identical trajectories, adapter and optimizer
tensors on resume. The SmolLM2-360M/1.7B workload used **1.4961 GiB**.
[Workload and measurements](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/verl-opd-reference-workload.md) ·
[24-cell rollout-backend study](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/benchmarks/rollout-runtime-v2.md).

Across additional single-GPU architectures (`v0.17.0`), the multi-GPU
systems suite verified **Tesla T4** (14.6 GiB `sm_75`, auto `fp16`, 4/4 passed
including 3B NF4 QLoRA GRPO at **3.45 GiB** reserved), **NVIDIA L4** (22.0 GiB
`sm_89`, `bf16`, 5/5 passed including unquantized 3B BF16 Actor+Critic PPO at
**6.67 GiB** and 7B NF4 QLoRA GRPO at **9.62 GiB**), and **NVIDIA A100-SXM4-80GB**
(79.3 GiB `sm_80`, `bf16`, unquantized 7B BF16 GRPO and Actor+Critic PPO at
**15.14 GiB** reserved with byte-exact resume, alongside honest diagnostics for
Ampere `sm_80` NF4 OPD replay and Qwen2.5-3B/7B LM-head dimension guarding).
[Multi-GPU single-GPU coverage](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/hardware-planning.md#multi-gpu-single-gpu-measurements).

<picture>
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/multigpu-single-gpu-v1-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/multigpu-single-gpu-v1.svg" alt="Peak reserved VRAM measured across Tesla T4 (fp16), RTX 4080 (bf16), NVIDIA L4 (bf16), and A100-80GB (bf16) from 0.6B to 7B PPO, GRPO, and OPD workloads with byte-exact checkpoint resume.">
</picture>

On **NVIDIA L4 (22.03 GiB)** (`v0.18.0`), managed localhost
**vLLM RL rollout** (`sleep_mode=true` + exact HF actor recompute + `verl v0.10.0`
`rollout_logprobs_mismatch` diagnostics) accelerated `Qwen2.5-1.5B-Instruct`
GSM8K RL from **97.5 tok/s** (`hf_cached`) to **246.1 tok/s** (**2.52x speedup**,
`0.77%` logged sampler drift), while chunked `selected_token_log_probs` reduced
1,024-token peak log-prob VRAM from **1,782.0 MiB to 125.1 MiB (14.24x reduction**,
`max |diff| = 0.0`). Across three matched GSM8K RLVR arms (512 rollouts/arm,
`n=100` held-out greedy EM), `grpo_vanilla`, `dr_grpo_vanilla`, and `dapo_gspo`
rose from **68.0%** baseline to **69.0%** (with `dapo_gspo` peaking at **70.0%**
at step 4 while shortening responses by 6.4 tokens), followed by verified
`export-merged` (`fp32_diff=3.76e-5`, `bf16_kl=0.0283`) and 8-GPU `verl v0.10.0`
`scale-out`. Live multi-architecture L4 smoke verified **Qwen2**, **Qwen3**,
**Llama**, **Mistral**, and **6.79B OLMoE MoE (NF4, 13.03 GiB)**, plus transparent
BF16 KL guard diagnostics on **Gemma 3**.
[L4 RLVR & multi-arch report](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/rlvr-benchmark.md) ·
[Colab notebooks & ecosystem](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/ecosystem.md).

<picture>
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/rlvr-v018-speed-memory-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/rlvr-v018-speed-memory.svg" alt="NVIDIA L4 measurements showing 2.52x RL rollout speedup with vLLM sleep mode and 14.24x peak VRAM reduction for chunked selected-token log-probs.">
</picture>

In a 120-update single-GPU **Countdown RLVR scaling study** (`0.18.1.dev0`,
`Qwen2.5-3B-Instruct` BF16 LoRA `r=32`, 23,040 rollouts across 3 arms, `n=200`
held-out greedy Pass@1, **10.7–11.2 GiB** peak reserved VRAM), vectorized GPU
sampling accelerated `hf_cached` 64-trajectory rollouts by **~4.95x**
(`274.5 -> 1,359 tok/s`), and held-out accuracy climbed from **15.0%** baseline
(4-number: **2.0%**) to **38.5%** with **DAPO+GSPO** (`+23.5 pp`, 4-number
**24.0%**, fastest at **43.7 min**), **34.5%** with **Dr.GRPO** (`+19.5 pp`,
**87.5%** format valid, **202** avg tokens), and **33.5%** with **GRPO**
(`+18.5 pp`, **42.5%** peak at step 60), followed by verified `export-merged`
(`top1_agreement=1.000`, `fp32_diff=4.48e-5`) and 8-GPU `verl v0.10.0` `scale-out`.
[Countdown RLVR 3-arm scaling study](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/rlvr-scaling-study.md).

<picture>
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/rlvr-scaling-curves-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/rlvr-scaling-curves.svg" alt="Single-GPU Countdown RLVR scaling on Qwen2.5-3B-Instruct: held-out greedy Pass@1 rises from 15.0% baseline to 38.5% with DAPO+GSPO (+23.5 pp), 34.5% with Dr.GRPO (+19.5 pp), and 33.5% with GRPO (+18.5 pp) in 10.7 to 11.2 GiB VRAM.">
</picture>

For task outcomes, read the [calculator study](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/benchmarking.md),
[RecoveryBench](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/recoverybench/recoverybench-v1.md),
[Alignment Lab](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/alignment-lab/alignment-lab-v1.md) and
[External Alignment Gate](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/alignment-external/alignment-external-v1.md).
These include negative and mixed results, with their original data and scope.

## About and compatibility

miniVERL is an independent Apache-2.0 project for single-GPU NVIDIA CUDA
training. It supports documented verl configuration profiles; model fit
depends on GPU memory and workload. See the [compatibility matrix](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/compatibility.md)
for supported upstream versions and semantics, and [limitations](https://github.com/DaoyuanLi2816/mini-verl/blob/main/docs/limitations.md)
for hardware coverage, scientific scope and the distributed-execution boundary.

## Development

```bash
git clone https://github.com/DaoyuanLi2816/mini-verl.git
cd mini-verl
python -m pip install -e ".[dev,train]"
pytest -q -m "not gpu and not network"
```

[Contributing](https://github.com/DaoyuanLi2816/mini-verl/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/DaoyuanLi2816/mini-verl/blob/main/CHANGELOG.md) ·
[Citation](https://github.com/DaoyuanLi2816/mini-verl/blob/main/CITATION.cff) · [Security](https://github.com/DaoyuanLi2816/mini-verl/blob/main/SECURITY.md) · [License](https://github.com/DaoyuanLi2816/mini-verl/blob/main/LICENSE)
