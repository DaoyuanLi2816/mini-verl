# Ecosystem Integration & Turnkey Colab Notebooks

miniVERL connects cleanly into an end-to-end post-training workflow from hardware sizing to cluster scale-out:

1. **Preflight VRAM sizing with [`can-i-finetune-this`](https://github.com/DaoyuanLi2816/can-i-finetune-this)** (`pip install canifinetune`):
   Use `miniverl.utils.vram_advisor.estimate_single_gpu_fit(...)` to check calibrated single-GPU fit before downloading checkpoints or choosing BF16 vs NF4 QLoRA.
2. **Pairwise RLHF / RLAIF group rewards with [`pairjudge`](https://github.com/DaoyuanLi2816/pairjudge)** (`pip install pairjudge`):
   Use `miniverl.rewards.pairjudge.PairJudgeRewardProvider` to convert swap-debiased pairwise comparisons across GRPO / RLOO / DAPO rollout groups into scalar `[0, 1]` group rewards.
3. **Single-GPU RL & OPD rehearsal in `mini-verl`**:
   Validate data, prompts, reward functions, advantage estimators (PPO, GRPO, Dr.GRPO, DAPO, RLOO, REINFORCE++), and policy losses (`vanilla`, `gspo`, `cispo`) on one GPU.
4. **Safe checkpoint merge & cluster scale-out to upstream [`verl`](https://github.com/volcengine/verl)**:
   Run `miniverl export-merged` + `miniverl scale-out` to produce a verified standalone HF model and a ready-to-adapt `verl.trainer.main_ppo` cluster launch bundle.

## Turnkey Google Colab Notebooks

All three notebooks live under [`notebooks/`](https://github.com/DaoyuanLi2816/mini-verl/tree/main/notebooks) in the repository:

| Notebook | Target GPU | What It Runs | Launch |
| --- | --- | --- | --- |
| `01_colab_t4_3b_qlora_grpo.ipynb` | Free Tesla T4 (15 GiB, `fp16`) | `canifinetune` VRAM preflight + `Qwen2.5-3B-Instruct` NF4 QLoRA GRPO + 8-GPU `scale-out` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaoyuanLi2816/mini-verl/blob/main/notebooks/01_colab_t4_3b_qlora_grpo.ipynb) |
| `02_colab_l4_gsm8k_vllm_rlvr.ipynb` | Colab L4 (22 GiB, `bf16`) | Managed localhost vLLM RL (`sleep_mode=true` + `hf_recompute` + `rollout_logprobs_mismatch`) on `openai/gsm8k` comparing GRPO, Dr.GRPO, and DAPO+GSPO | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaoyuanLi2816/mini-verl/blob/main/notebooks/02_colab_l4_gsm8k_vllm_rlvr.ipynb) |
| `03_colab_a100_7b_ppo_scaleout.ipynb` | Colab A100 (40/80 GiB, `bf16`) | 7B BF16 Actor+Critic PPO (`verl-rl-v0.10-single-gpu-v6`) + FP32-verified `miniverl export-merged` + 2×8 GPU `verl v0.10.0` `scale-out` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaoyuanLi2816/mini-verl/blob/main/notebooks/03_colab_a100_7b_ppo_scaleout.ipynb) |
