# Single-GPU RLVR Benchmark & Multi-Architecture Evidence (v0.18)

All measurements on this page were executed on a live **NVIDIA L4 (22.03 GiB, `sm_89`, PyTorch `2.14.0+cu130`, vLLM `0.35.0`)** using reproducible scripts in the repository. Raw verbatim JSON artifacts are archived in `benchmarks/rlvr-v018-v1/l4-gsm8k-rlvr-vllm-v018.json` and `benchmarks/multigpu-single-gpu-v1/l4-multiarch-v018.json`.

<picture>
  <source media="(max-width: 760px)" srcset="../rlvr-v018-speed-memory-mobile.svg">
  <img src="../rlvr-v018-speed-memory.svg" alt="NVIDIA L4 measurements showing 2.52x RL rollout speedup with vLLM sleep mode (246.1 vs 97.5 tok/s) and 14.24x peak VRAM reduction for 1024-token chunked selected-token log-probs (125.1 vs 1,782.0 MiB).">
</picture>

## 1. RL Rollout Throughput & Mismatch (`hf_cached` vs `vllm` RL)

Matched workload: `Qwen/Qwen2.5-1.5B-Instruct` (BF16 LoRA `r=16`), 8 GSM8K prompts × 8 samples/prompt (`64` trajectories/step, `max_response_length=384`, `temperature=0.8`), 2 full RL cycles:

| Backend | Cycle 1 Rollout (s) | Steady Rollout (s) | Steady Throughput | Speedup | Logged Sampler Mismatch (`>0.1`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `hf_cached` (eager KV cache) | 163.68 s | 179.65 s | 97.5 tok/s | 1.00x | n/a (same engine) |
| **`vllm` (`sleep_mode=true`, `hf_recompute`)** | 132.59 s (incl. startup) | **70.74 s** | **246.1 tok/s** | **2.52x** | **0.77%** (`134/17,409`, `diff_mean=0.0054`, `diff_max=0.220`) |

Recomputing exact behavior log-probabilities on the HF actor eliminates the `0.77%–0.93%` sampler drift from PPO/GRPO/GSPO importance ratios while still realizing a **2.52x** steady-state rollout speedup on one L4 GPU.

## 2. Chunked Selected-Token Log-Prob Peak VRAM

Single 1,024-token sequence on `Qwen/Qwen2.5-1.5B-Instruct` (`vocab_size = 151,936`, `temperature = 0.8`):

| Path | Peak Delta VRAM | Reduction | Max `|logp_chunked - logp_full|` |
| --- | ---: | ---: | ---: |
| Unchunked `[T, V]` `float32` `logits_at` | 1,782.0 MiB | 1.00x | reference |
| **Chunked `selected_token_log_probs` (`chunk_size=64`)** | **125.1 MiB** | **14.24x** (-1,656.9 MiB) | **0.0** (exact) |

## 3. Single-GPU GSM8K RLVR Comparison (`GRPO` vs `Dr.GRPO` vs `DAPO+GSPO`)

All three arms ran on `Qwen/Qwen2.5-1.5B-Instruct` (`openai/gsm8k`, 256 train prompts, 8 RL cycles × 64 vLLM rollouts = **512 rollouts per arm**, `lr=2e-5`, cosine schedule) and were evaluated greedily (`T=0.0`) on the exact same **100 held-out GSM8K test problems** at steps `0`, `4`, and `8`:

| Arm | Algorithm / Loss | Step 0 EM | Step 4 EM | Step 8 EM | Format Valid (`0 -> 8`) | Avg Response Tokens (`0 -> 8`) | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_vanilla` | GRPO (`vanilla`, `clip 0.2/0.2`) | 68.0% | 67.0% | **69.0%** (+1.0 pp) | 81% -> **84%** | 280.3 -> 278.9 | 716.0 s |
| `dr_grpo_vanilla` | Dr.GRPO (`vanilla`, no std norm) | 68.0% | 68.0% | **69.0%** (+1.0 pp) | 81% -> 83% | 280.3 -> 283.4 | 732.3 s |
| `dapo_gspo` | DAPO + GSPO (`clip 0.2/0.28`, `overlong=64`) | 68.0% | **70.0%** (+2.0 pp) | **69.0%** (+1.0 pp) | 81% -> 80% | **280.3 -> 273.9** (-6.4 tok) | 735.3 s |

Immediately after training `dapo_gspo`, the benchmark ran end-to-end scale-out handoff verification:

- **`miniverl export-merged` (`bfloat16`)**: `fp32_max_abs_logit_diff = 3.76e-5`, `output_kl_divergence = 0.0283 nats`, `verification_passed = true`.
- **`miniverl scale-out` (`8` GPUs, `verl v0.10.0`, `fsdp2` + `vllm`)**: generated `run_verl_cluster.sh` preserving `policy_loss.loss_mode=gspo`, `clip_ratio_high=0.28`, and `overlong_buffer.len=64`.

> **Scope note:** Eight RL updates on 256 GSM8K prompts (512 rollouts/arm) is a fast single-GPU research & systems study (~12 min/arm on L4), not a large-scale SOTA claim; small ±1–2 pp shifts on `n=100` carry binomial standard error (~4.6 pp).

## 4. Multi-Architecture Single-GPU Matrix (NVIDIA L4, 22.03 GiB)

Reproduced with `scripts/run_multiarch_v018_smoke.py` (CUDA load, `ArchitectureAdapter`, `selected_token_log_probs` exactness vs unchunked logits, backward + AdamW update, and FP32 -> BF16 safe merge verification):

| Architecture | Model | Quant | Params | Peak VRAM | Chunked Log-Prob `max\|diff\|` | FP32 Merge `max\|diff\|` | BF16 Merge KL | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen2ForCausalLM` | `Qwen/Qwen2.5-1.5B-Instruct` | BF16 | 1.55B | 2.94 GiB | 0.0 | `2.57e-5` | 0.0170 | **Pass** |
| `Qwen3ForCausalLM` | `Qwen/Qwen3-0.6B` | BF16 | 0.60B | 1.17 GiB | 0.0 | `2.48e-5` | 0.0060 | **Pass** |
| `LlamaForCausalLM` | `HuggingFaceTB/SmolLM2-360M-Instruct` | BF16 | 0.36B | 0.73 GiB | 0.0 | `2.38e-5` | 0.0074 | **Pass** |
| `MistralForCausalLM` | `Locutusque/TinyMistral-248M-v2.5` | BF16 | 0.25B | 0.49 GiB | 0.0 | `1.10e-5` | 0.0016 | **Pass** |
| `OlmoeForCausalLM` (**MoE**) | `allenai/OLMoE-1B-7B-0924-Instruct` | NF4 | 6.79B | 13.03 GiB | 0.0 | n/a (NF4) | n/a | **Pass** |
| `Gemma3ForCausalLM` | `unsloth/gemma-3-1b-it` | BF16 | 1.00B | — | passed | passed (`<=1e-3`) | **0.0843** (`>0.05`) | **BF16 KL Guard** |

> **Honest Gemma 3 finding:** `unsloth/gemma-3-1b-it` passed CUDA loading, `ArchitectureAdapter.resolve()`, chunked log-prob verification, backward + AdamW update, and strict FP32 merge (`<=1e-3`), then tripped the fail-closed post-merge BF16 KL guard (`0.0843 > 0.05`) due to BF16 rounding over its 262k vocabulary + logit soft-capping. For Gemma 3 exports, pass `--dtype float32` (or an explicit `--verify-atol`).
