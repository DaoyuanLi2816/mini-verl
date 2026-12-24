# verl v0.10.0 Alignment, Modern RL Algorithms & Fast Single-GPU RL

miniVERL adds an immutable **v6** profile (`verl-rl-v0.10-single-gpu-v6`) targeting upstream **`verl v0.10.0`** while keeping all earlier profiles (`v1`–`v5`) byte-identical.

## 1. Fast Single-GPU RL: Managed vLLM Rollout & Chunked Log-Probs

### Managed Localhost vLLM Rollout for RL
In `run.mode=rl`, you can accelerate generation with a managed localhost vLLM server (`rollout.backend: vllm`) by setting `rollout.engine.logprob_source: hf_recompute`:

- **Exact on-policy behavior log-probabilities**: vLLM generates completions rapidly with FlashAttention-2 and continuous batching, and miniVERL recomputes `old_log_probs` on the HF actor at `rollout.temperature` in O(`chunk_size * V`) VRAM.
- **vLLM Sleep Mode (`rollout.engine.sleep_mode: true`)**: Between rollout and gradient-update phases, miniVERL calls `/sleep?level=1` and `/wake_up` instead of cold-restarting the server on every RL cycle.
- **Upstream `verl v0.10.0` `rollout_logprobs_mismatch` diagnostics**: Every collected RL batch records `rollout_logprobs_mismatch_count`, `rollout_logprobs_mismatch_rate`, `rollout_logprobs_mismatch_diff_max`, and `rollout_logprobs_mismatch_diff_mean` comparing vLLM's raw sampler log-probs against HF actor raw log-probs (at `T=1.0`).
- **Fail-closed PG-k1 preservation**: Direct GKD / PG-k1 distillation keeps its strict `sampler` conformance gate unchanged.

### Chunked Selected-Token Log-Probs (`selected_token_log_probs`)
Previously, RL reference-KL scoring materialized a full `[T, V]` `float32` logit tensor (`1,782 MiB` delta VRAM for 1,024 tokens on a 151,936-token Qwen2.5 vocabulary). `CausalLMBackend.selected_token_log_probs(...)` projects hidden states in `chunk_size` slices using fused negative cross-entropy, reducing peak delta VRAM on NVIDIA L4 from **1,782.0 MiB to 125.1 MiB (14.24x reduction)** with **`max |diff| = 0.0`**.

## 2. Modern RL Policy Objectives & `forward_kl_topk_tail`

| Capability | Config / API | Semantics |
| --- | --- | --- |
| **DAPO** | `algorithm.name: dapo` + `clip_ratio_low` / `clip_ratio_high` + `overlong_buffer_len` | Group-normalized outcome advantages with asymmetric clipping (e.g. `0.2 / 0.28`), dynamic group filtering (`filter_groups`), and DAPO Eq. (13) soft overlong reward shaping. |
| **GSPO** | `loss.policy_loss_mode: gspo` | Sequence-level geometric-mean importance ratio `s_i = exp(mean_t(log p_cur - log p_old))` with straight-through chunked equivalence (`prepare_for_hidden`), preserving O(`chunk_size * V`) VRAM. |
| **CISPO** | `loss.policy_loss_mode: cispo` | Clipped importance-sampling ratio detached surrogate `-sg(clip(r_t, 1-eps_low, 1+eps_high)) * A_t * log p_cur(y_t)`, keeping gradients flowing on clipped tokens. |
| **Top-K Tail Forward KL** | `loss.mode: forward_kl_topk_tail` | `(K+1)`-category tail-aware forward KL aligned with `verl v0.10.0`, guaranteeing non-negative KL without negative-term truncation distortion. |

## 3. Immutable `verl-rl-v0.10-single-gpu-v6` Direct Profile

Run a resolved `verl v0.10.0` YAML or Hydra configuration directly on a single GPU:

```bash
miniverl run path/to/verl_v010_dapo.yaml \
  --profile verl-rl-v0.10-single-gpu-v6 \
  --bind rollout.backend=vllm \
  --bind vllm.sleep_mode=true \
  --trust-reward-code <SHA256>
```

`v6` recognizes:

- `actor_rollout_ref.actor.policy_loss.loss_mode` in `{"vanilla", "gspo", "cispo"}`
- `algorithm.adv_estimator: dapo` (alongside `grpo`, `dr_grpo`, `rloo`, `reinforce_plus_plus`, `gae`)
- `reward_model.overlong_buffer.{enable,len,penalty_factor}`
- `custom_reward_function.{path,name}` (automatically bound into the fail-closed `reward.function` slot, still requiring `--trust-reward-code <SHA256>`)
- `verl v0.10.0` structured `actor_rollout_ref.rollout.quantization` mappings and default-on kernel flags (`use_fused_kernels`, `use_remove_padding`, `use_dynamic_bsz`).

## 4. Seamless Single-GPU → Cluster Scale-Out

1. **Merge LoRA safely in FP32 with numerical verification**:
   ```bash
   miniverl export-merged --run runs/<run_id> --out ./merged-hf --dtype bfloat16 --json
   ```
   Merges in CPU `float32` (never directly on 4-bit/8-bit weights), checks `fp32_max_abs_logit_diff <= 1e-3`, and validates BF16/FP16 output distribution KL before saving a standalone HF checkpoint.
2. **Generate a multi-GPU / multi-node `verl` launch script**:
   ```bash
   miniverl scale-out --run runs/<run_id> --gpus 8 --nodes 1 --tp 2 \
     --strategy fsdp2 --target-verl v0.10.0 --model-path ./merged-hf \
     --out ./cluster-bundle
   ```
   Produces `run_verl_cluster.sh`, `cluster_overrides.yaml`, and `single_gpu_vs_cluster.json` separating preserved experiment semantics from scaled physical controls.
