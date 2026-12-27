# Single-GPU Countdown RLVR 3-Arm Scaling Study

This study compares three single-GPU RLVR algorithms implemented in miniVERL —
**GRPO**, **Dr.GRPO**, and **DAPO + GSPO** — on a matched long-horizon reasoning
workload (**120 optimizer updates × 64 rollouts = 7,680 rollouts per arm; 23,040
rollouts total**) evaluated greedily (`T = 0.0`) on **200 unseen held-out Countdown
problems** (100 three-number + 100 four-number arithmetic puzzles).

Raw verbatim metrics, per-step reward curves, held-out checkpoint evaluations, and
verified `export-merged` / `scale-out` receipts are archived in
`benchmarks/rlvr-scaling-v1/blackwell-countdown-rlvr-v1.json` and reproduced by
`scripts/run_rlvr_a100_scaling_study.py`.

<picture>
  <source media="(max-width: 760px)" srcset="../rlvr-scaling-curves-mobile.svg">
  <img src="../rlvr-scaling-curves.svg" alt="Single-GPU Countdown RLVR scaling on Qwen2.5-3B-Instruct: held-out greedy Pass@1 rises from 15.0% baseline to 38.5% with DAPO+GSPO (+23.5 pp), 34.5% with Dr.GRPO (+19.5 pp), and 33.5% with GRPO (+18.5 pp, 42.5% peak at step 60) in 10.7 to 11.2 GiB peak VRAM.">
</picture>

## 1. Experimental Setup

- **Model**: `Qwen/Qwen2.5-3B-Instruct` (BF16 base + LoRA `r=32`, `alpha=64`, all 7 linear projections `q/k/v/o/gate/up/down_proj`, gradient checkpointing enabled).
- **Hardware**: Single **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`94.97 GiB`, `sm_120`, `PyTorch 2.14.1+cu130`). Peak reserved VRAM across all three arms stayed at **10.72–11.20 GiB** (`9.76 GiB` allocated), so the exact same 3B BF16 LoRA RLVR configuration also fits on a single 16 GB consumer GPU.
- **Dataset & Reward**: Deterministic disjoint Countdown splits (`2,000` train / `200` held-out test, `seed=42`, mixed 50% 3-number + 50% 4-number) scored by miniVERL's AST-verified `countdown_compute_score` (`1.0` exact arithmetic match using every number once, `0.1` valid `<answer>...</answer>` format, `0.0` otherwise).
- **Optimization & Rollout**: `120` RL cycles, `8` prompts × `8` rollouts (`64` trajectories/step, `temperature=0.8`, `top_p=0.95`, `max_response_length=512`), `lr=2e-5` cosine with 10-step warmup, `kl_coef=0.0`, `actor_ppo_epochs=1`, vectorized `hf_cached` backend (`prompt_batch_size=64`).
- **Evaluation**: Held-out greedy (`T = 0.0`) Pass@1 on all `200` test problems at steps `0`, `30`, `60`, `90`, and `120`.

## 2. Held-Out Pass@1 Learning Curves (`n = 200`, Greedy `T = 0`)

| Arm | Algorithm / Loss | Step 0 | Step 30 | Step 60 | Step 90 | Step 120 (Final) | Delta vs Step 0 | Peak VRAM | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo` | GRPO (`vanilla`, clip `0.2 / 0.2`) | 15.0% | 27.0% | **42.5%** | 33.5% | 33.5% | +18.5 pp (+27.5 peak) | **10.72 GiB** | 51.7 min |
| `dr_grpo` | Dr.GRPO (`vanilla`, length-unbiased) | 15.0% | **34.5%** | 30.5% | 34.0% | 34.5% | +19.5 pp | 11.20 GiB | 59.3 min |
| **`dapo_gspo`** | **DAPO (`0.2 / 0.28`, overlong `128`) + GSPO** | 15.0% | 21.0% | 40.5% | **38.0%** | **38.5%** | **+23.5 pp (2.57x)** | 11.19 GiB | **43.7 min** |

### Breakdown by Difficulty, Format Compliance & Response Length

| Arm (Step 120 vs Baseline) | 3-Number Pass@1 (`n=100`) | 4-Number Pass@1 (`n=100`) | Format Valid Rate | Avg Response Tokens |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`step=0`) | 28.0% | 2.0% | 43.5% | 395.8 |
| `grpo` (`step=120`) | 44.0% (peak 65.0% @60) | 23.0% (11.5x) | 39.5% (peaked 81.0% @30) | 344.8 |
| `dr_grpo` (`step=120`) | 49.0% | 20.0% (10.0x) | **87.5%** | **202.0** (-49%) |
| **`dapo_gspo` (`step=120`)** | **53.0%** | **24.0% (12.0x; peak 29.0% @60)** | 75.0% (peaked 95.0% @30) | 237.1 (-40%) |

## 3. Empirical Takeaways

1. **All three algorithms unlock strong single-GPU reasoning gains**: Even on hard 4-number Countdown where the base `Qwen2.5-3B-Instruct` model solves only **2.0%** (`2/100`), all three single-GPU RLVR arms reach **20%–29%** (`10x–14.5x` improvement) in under one hour and under **11.2 GiB** VRAM.
2. **Textbook algorithmic dynamics reproduced on one GPU**:
   - **Standard `GRPO`** rose steeply to the highest single checkpoint (**42.5%** at step 60), then suffered classic late-step response-length drift (`212.7 -> 344.8` tokens) and format decay (`81.0% -> 39.5%`), ending at `33.5%`.
   - **`Dr.GRPO`** removed length bias cleanly: response length fell by nearly half (`395.8 -> 202.0` tokens) while format compliance climbed monotonically to **87.5%**, ending stably at `34.5%`.
   - **`DAPO + GSPO`** combined asymmetric clip-higher (`0.28`), soft overlong shaping (`overlong_buffer_len=128`), and sequence-level GSPO importance ratios to achieve the **highest final Pass@1 (`38.5%`, `+23.5 pp`)**, the **strongest 4-number accuracy (`29.0%` peak / `24.0%` final)**, and the **fastest wall-clock time (`43.7 min`, 26% faster than Dr.GRPO)** because concise rollouts cut generation time.
3. **~5x Faster Single-GPU `hf_cached` RL Rollouts**: Profiling this study exposed a per-row Python sampling and redundant decode loop in `run_cached_padded_generation`. Replacing it with vectorized GPU inverse-CDF sampling (retaining per-row CPU `torch.Generator` seed determinism and batch-partition invariance) plus skipping per-step `tokenizer.decode()` when `stop_sequences` is empty accelerated 64-trajectory RLVR rollouts on Blackwell from **274.5 tok/s (`94.7 s/cycle`)** to **1,224–1,359 tok/s (`19.9 s/cycle`, ~4.95x speedup)** without any external inference server.

## 4. Verified End-to-End Handoff (`export-merged` + `scale-out`)

Immediately after finishing the three arms, the study ran miniVERL's export and scale-out verification on the winning `dapo_gspo` run:

- **`miniverl export-merged` (`bfloat16`)**: `verification_passed = true`, `fp32_max_abs_logit_diff = 4.48e-5`, `output_kl_divergence = 0.0166 nats`, **`top1_agreement = 1.000`**.
- **`miniverl scale-out` (`8` GPUs, `verl v0.10.0`, `fsdp2` + `vllm`)**: generated `run_verl_cluster.sh` preserving `actor_rollout_ref.actor.policy_loss.loss_mode=gspo` and wiring `src/miniverl/rewards/rlvr.py:countdown_compute_score` directly for multi-node cluster launch.

## 5. Reproduction

```bash
python scripts/run_rlvr_a100_scaling_study.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --difficulty mixed \
  --train-size 2000 \
  --test-size 200 \
  --cycles 120 \
  --eval-interval 30 \
  --prompts-per-cycle 8 \
  --samples-per-prompt 8 \
  --max-response-length 512 \
  --prompt-batch-size 64 \
  --trajectory-batch-size 8 \
  --lr 2e-5 \
  --lora-r 32 \
  --rollout-backend hf_cached
```

> **Scope note:** All three arms share `seed=42`, identical prompt order, and identical 200-problem held-out greedy evaluation (binomial SE ≈ `3.4 pp` at `p=0.385`). Multi-seed variance and >120-step saturation behavior remain outside this single-seed study.
