# Bring your own GPU

Train with PPO, GRPO or distillation on your NVIDIA GPU. Choose a model,
sequence length and placement strategy to match your available VRAM.
Start with the installed PPO/GRPO examples:

```bash
miniverl import-verl --profile verl-rl-v0.9-single-gpu-v3 --example ppo --out local-ppo.yaml
miniverl train local-ppo.yaml --dry-run --json
```

The [complete walkthrough](local-rl-workflow.md) includes installation, data,
inspection, resume and export. These examples use unquantized Qwen3-0.6B LoRA. PPO's
independent critic owns additional parameters and optimizer state. Its physical
microbatch size can shrink without changing the logical prompt group.

## Distillation recipe defaults

The shipped Qwen3 recipe follows a device-name-agnostic CUDA path and has a
measured RTX 4080 reference. Its portable defaults are:

- `models.device: auto` selects CUDA when PyTorch can use it;
- `dtype: auto` selects bfloat16 when the device has native hardware BF16
  support (`sm_80+`) and float16 otherwise (for example, Turing `sm_75` GPUs
  such as Tesla T4);
- NF4 student weights and paged 8-bit Adam reduce the trainable-model footprint;
- `train.trajectory_batch_size: 1` is the conservative compatibility default;
  `2` or `4` can improve update throughput when measured headroom permits;
- `memory.strategy: auto` resolves the supported resident/swap policy;
- an out-of-memory retry reduces the mathematically neutral vocabulary-loss
  chunk size while keeping the objective, model, rollout length and optimizer
  update fixed.

## Start here

First use the [PyTorch install selector](https://pytorch.org/get-started/locally/)
to install the wheel matching your CUDA driver. For a flexible install:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install "miniverl[train,cuda]"
miniverl doctor
miniverl validate recipes/qwen_consumer_gpu_calc.yaml
miniverl train recipes/qwen_consumer_gpu_calc.yaml --dry-run
```

The `train,cuda` extra adds the training and quantization dependencies; it does
not select a CUDA-enabled PyTorch build on its own.

For the exact stack measured by the maintainer on one RTX 4080, use the
machine-readable
[`environments/known-good-rtx4080-cu130.json`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/environments/known-good-rtx4080-cu130.json)
is the historical Windows v0.10.1 record. Current release
qualification uses the WSL2 stack in
[`environments/known-good-rtx4080-wsl2-cu130.json`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/environments/known-good-rtx4080-wsl2-cu130.json)
and its constraints:

```bash
python -m pip install "torch==2.13.0+cu130" \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install "miniverl[train,cuda,rollout-vllm]" \
  --constraint environments/known-good-rtx4080-wsl2-cu130.txt
python scripts/check_known_good_environment.py
```

The ordinary dependency ranges remain the library contract. In the manifest,
Python and package pins are reproducibility inputs; GPU name, VRAM, driver and
CUDA runtime record the measured machine. In the schema, the driver and CUDA
runtime are observed audit fields; other GPUs are unmeasured by the maintained
reference and can be recorded with the same schema.

Then watch free memory in another terminal before the real run:

```bash
nvidia-smi
miniverl train recipes/qwen_consumer_gpu_calc.yaml
```

`doctor` reports the device, CUDA availability and optional dependencies.
`--dry-run` validates model identity, tokenizer compatibility, adapter
provenance and the resolved configuration. `plan --probe` adds a bounded
measurement before the full run establishes end-to-end fit.

The default calculator recipe owns separate 0.6B student and 1.7B teacher
models, so it uses `models.runtime: dual_model`. When student and teacher use
the same base revision, `models.runtime: shared_backbone` can instead keep one
base with separate adapters. The shipped
[`qwen_consumer_gpu_shared.yaml`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/recipes/qwen_consumer_gpu_shared.yaml)
demonstrates the wiring and batch-4 update path. See the
[measured runtime report](consumer-runtime-v1.md) for its systems evidence and
teacher provenance before adapting it.

## What different cards change

Use these as starting points and record the resulting plan:

| Your card | Sensible first move | Evidence status |
| --- | --- | --- |
| 8–12 GiB (e.g. RTX 3070, Titan V) | Try the shipped 0.6B/1.7B pair, then shorten token budgets or select a smaller teacher if the probe requires it. Keep `dtype: auto`; pre-Ampere cards resolve to `fp16`. | Portable CUDA path; contribute a measured record |
| 14–16 GiB (e.g. Tesla T4, RTX 4080) | Start with shipped 0.6B PPO/GRPO/OPD recipes or 3B NF4 QLoRA GRPO. Turing T4 resolves `dtype: auto` to native `fp16`; Ada RTX 4080 uses `bf16`. | Measured on RTX 4080 (`v0.16.0` qualification) and Tesla T4 (`0.16.1.dev0`, 4/4 passed, 3B QLoRA GRPO at 3.45 GiB) |
| 22–24 GiB (e.g. NVIDIA L4, RTX 3090/4090) | Run shipped 0.6B workloads, unquantized 3B BF16 PPO/GRPO, or 7B NF4 QLoRA GRPO (`AdamW8bit`). | Measured on NVIDIA L4 (`0.16.1.dev0`, 5/5 passed: 3B BF16 PPO at 6.67 GiB, 7B NF4 GRPO at 9.62 GiB) |
| 40–80 GiB (e.g. A100, H100) | Run unquantized 7B BF16 GRPO and 7B BF16 Actor+Critic PPO directly on one GPU with phased CPU offload. | Measured on A100-SXM4-80GB (`0.16.1.dev0`: 7B BF16 GRPO & PPO at 15.14 GiB reserved; see [multi-GPU measurements](hardware-planning.md#multi-gpu-single-gpu-measurements)) |

The default measured run peaked below 5 GiB of CUDA allocated/reserved memory.
Allocator behavior, kernels, driver versions and generation length all affect
the headroom on another machine, which is why the plan records them.

## If the recipe does not fit

Work down this list and preserve the resulting YAML with the run:

1. Close other GPU processes and re-run `nvidia-smi`.
2. Reduce `loss.chunk_size`; the automatic OOM retry can do this down to
   `memory.min_chunk_size`.
3. Reduce `train.trajectory_batch_size` to `2` or `1`; this changes physical
   execution without changing the optimizer-group objective.
4. Reduce rollout token limits or the number of rollouts accumulated in a
   cycle. This changes the experiment budget, so label the run accordingly.
5. Choose a smaller teacher/student pair with byte-identical tokenizers and
   compatible output vocabularies.
6. For an unquantized student, evaluate `memory.strategy: swap`. Quantized
   students remain resident because moving bitsandbytes modules between
   devices is not a supported lifecycle.

Use the strict held-out verifier and terminal manifest alongside the loss. The
published negative controls show why task behavior and teacher protocol
competence belong in the same review.

## Share a hardware result

Hardware reports are useful when they include the full configuration and
provenance rather than only a card name:

```bash
miniverl export-benchmark runs/<run-id> --notes "GPU, VRAM, driver, torch and CUDA versions"
```

Validate the exported JSON and open a pull request following
[`benchmarks/README.md`](https://github.com/DaoyuanLi2816/mini-verl/blob/main/benchmarks/README.md). Results from cards other than
the measured RTX 4080 are welcome and extend the public hardware matrix.
