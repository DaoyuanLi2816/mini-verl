<p align="center">
  <picture>
  <source media="(max-width: 760px)" srcset="docs/banner-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/mini-verl/main/docs/banner.svg" alt="miniVERL — 单张 GPU 上的 verl" width="880">
  </picture>
</p>

<div align="center">

[![CI](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/ci.yml/badge.svg)](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/ci.yml)
[![Build](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/build.yml/badge.svg)](https://github.com/DaoyuanLi2816/mini-verl/actions/workflows/build.yml)
[![PyPI](https://img.shields.io/pypi/v/miniverl.svg)](https://pypi.org/project/miniverl/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</div>

<p align="center">
  <a href="https://pypi.org/project/miniverl/"><strong>PyPI</strong></a> ·
  <a href="https://daoyuanli2816.github.io/mini-verl/"><strong>稳定版文档</strong></a> ·
  <a href="https://daoyuanli2816.github.io/mini-verl/dev/">开发版文档</a> ·
  <a href="README.md">English</a>
</p>

**单张 GPU 上的 verl。**

在一张 NVIDIA 显卡上运行 PPO、GRPO 和在线策略蒸馏（OPD）——覆盖从消费级 RTX、
云端 T4/L4 到数据中心 A100/H100 的单卡环境。沿用 verl 配置，本地训练、中断续跑，
再把模型导出到下一步工作流。

PyPI `v0.18.0` 是稳定版；`main` 为开发版。

## 第一次本地实验

先通过 [PyTorch 安装向导](https://pytorch.org/get-started/locally/) 安装匹配的 CUDA 版本，然后运行：

```bash
python -m pip install "miniverl[train,hydra]"
miniverl data sample --reward-profile target-length --rows 8 --out data/rl-prompts.parquet
miniverl run --example hydra-ppo --bind reward.provider=target_length --dry-run
miniverl run --example hydra-ppo --bind reward.provider=target_length --run-id local-ppo
```

这个 Qwen3-0.6B 示例使用简单的长度奖励，可以在 `rewards.jsonl` 中直接查看。
[五分钟工作流](docs/for-verl-users.md) 还介绍了如何换成 GRPO、恢复训练和导出 adapter。

已经有 verl 实验？直接传入配置树和 Hydra overrides：

```bash
miniverl run --verl-config-path /path/to/verl/trainer/config \
  --verl-config-name ppo_trainer --dry-run \
  algorithm.adv_estimator=grpo actor_rollout_ref.rollout.n=8 trainer.n_gpus_per_node=8
```

[直接运行配置](docs/direct-verl-config.md) 介绍数据和奖励函数的绑定方式；
[单 GPU 指南](docs/single-gpu-guide.md) 帮你选择模型与显存设置。
安装 extras 分别补充训练、Hydra 或量化依赖，CUDA PyTorch 版本需要单独选择。

## 选择你的路径

| 你想做什么 | 从这里开始 | 得到什么 |
| --- | --- | --- |
| **用奖励训练** | [PPO / GRPO 工作流](docs/for-verl-users.md) | 训练后的 adapter、奖励日志和可恢复检查点 |
| **使用 v0.10 DAPO/GSPO/CISPO 与 vLLM RL** | [verl v0.10 与现代 RL 算法](docs/v010-algorithms.md) | 托管本地 vLLM RL（实测 **2.52x** 加速）、分块 log-prob（**14.24x** 显存削减）与 DAPO/GSPO/CISPO |
| **蒸馏教师模型** | [OPD 快速上手](docs/opd-quickstart.md) | 学生在自己生成的轨迹上接受教师反馈 |
| **定制多轮 Agent 与实验追踪** | [自定义 Interaction 与追踪](docs/custom-interactions.md) | 工具观察 token 自动 loss masking、Countdown/GSM8K 验证器与 W&B/TensorBoard |
| **迁移到多卡集群** | [安全合并与集群扩展](docs/ecosystem.md) | FP32 校验合并权重（`export-merged`）与多卡 `verl` 集群启动包（`scale-out`） |

原生 recipe 还支持 SFT、DPO 和离线 KD。
[硬件规划](docs/hardware-planning.md) 帮你根据显存安排工作负载。

## 一次运行会得到什么

- **熟悉的配置。** 沿用 verl 字段和 overrides，查看各项配置如何映射到本地执行。
- **看得见的训练过程。** 检查生成轨迹、奖励、loss 和教师目标。
- **精确续训。** 从检查点恢复模型、optimizer、数据位置和随机状态。
- **可复用的产物。** 导出 adapter、数据集，以及对应的配置和来源信息。

## 工作方式

<picture>
  <source media="(max-width: 760px)" srcset="docs/verl-local-runtime-mobile.svg">
  <img src="docs/verl-local-runtime.svg" alt="单张 GPU 按阶段运行 rollout、奖励、reference、teacher 和更新，最后导出模型、数据和交接报告。">
</picture>

actor、critic、reference、reward 和 teacher 按阶段共用 GPU。
PPO 分别训练 actor 和 critic；GRPO 使用分组奖励；OPD 在学生当前策略生成的轨迹上学习教师目标。

## 实测结果

在 RTX 4080 上，Qwen3-0.6B/1.7B OPD 工作负载用 32 条不同 prompt 完成了八次更新，
峰值 reserved 显存为 **3.1914 GiB**。第四次更新后中断并恢复，生成轨迹、adapter
和 optimizer 张量均与连续运行逐字节一致。SmolLM2-360M/1.7B 工作负载使用 **1.4961 GiB**。
[工作负载与测量记录](docs/verl-opd-reference-workload.md) ·
[24 组 rollout 后端测量](docs/benchmarks/rollout-runtime-v2.md)。

在更多单卡架构上的实测（`v0.17.0`）覆盖了 **Tesla T4**（14.6 GiB `sm_75`，自动
`fp16`，4/4 通过，含 3B NF4 QLoRA GRPO 峰值 **3.45 GiB**）、**NVIDIA L4**（22.0 GiB
`sm_89`，`bf16`，5/5 通过，含未量化 3B BF16 Actor+Critic PPO 峰值 **6.67 GiB** 与
7B NF4 QLoRA GRPO 峰值 **9.62 GiB**）以及 **NVIDIA A100-SXM4-80GB**（79.3 GiB
`sm_80`，`bf16`，未量化 7B BF16 GRPO 与 Actor+Critic PPO 峰值 **15.14 GiB** 且逐字节
精确续训，同时如实记录了 Ampere `sm_80` NF4 OPD 跨进程复现差异及 Qwen2.5-3B/7B
LM-head 维度防护拦截）。
[多卡架构单卡实测矩阵](docs/hardware-planning.md#multi-gpu-single-gpu-measurements)。

<picture>
  <source media="(max-width: 760px)" srcset="docs/multigpu-single-gpu-v1-mobile.svg">
  <img src="docs/multigpu-single-gpu-v1.svg" alt="在 Tesla T4、RTX 4080、NVIDIA L4 与 A100-80GB 四款单卡上从 0.6B 到 7B 的 PPO、GRPO、OPD 峰值显存实测与逐字节续训覆盖图。">
</picture>

在 **NVIDIA L4（22.03 GiB）** 的实测（`v0.18.0`）中，托管本地
**vLLM RL rollout**（`sleep_mode=true` + HF actor 精确重算 + `verl v0.10.0`
`rollout_logprobs_mismatch` 诊断）将 `Qwen2.5-1.5B-Instruct` 的 GSM8K RL 稳态吞吐从
**97.5 tok/s**（`hf_cached`）提升至 **246.1 tok/s**（**2.52x 加速**，实时记录
`0.77%` 采样器偏移）；分块 `selected_token_log_probs` 将 1,024-token 峰值 log-prob
增量显存从 **1,782.0 MiB 降至 125.1 MiB（14.24x 削减**，`max |diff| = 0.0`）。在
GSM8K 三臂对比（各 512 条 rollout，`n=100` held-out greedy EM）中，`grpo_vanilla`、
`dr_grpo_vanilla` 与 `dapo_gspo` 均从基线 **68.0%** 提升至 **69.0%**（`dapo_gspo`
第 4 步峰值达 **70.0%** 且平均回复缩短 6.4 token），并实机通过 `export-merged`
（`fp32_diff=3.76e-5`，`bf16_kl=0.0283`）与 8 卡 `verl v0.10.0` `scale-out`。多架构
L4 实测覆盖 **Qwen2**、**Qwen3**、**Llama**、**Mistral** 与 **6.79B OLMoE MoE
（NF4，13.03 GiB）**，并如实记录了 **Gemma 3** 导出时触发的 BF16 KL 安全护栏。
[L4 RLVR 与多架构实测报告](docs/rlvr-benchmark.md) ·
[Colab Notebook 与生态整合](docs/ecosystem.md)。

<picture>
  <source media="(max-width: 760px)" srcset="docs/rlvr-v018-speed-memory-mobile.svg">
  <img src="docs/rlvr-v018-speed-memory.svg" alt="NVIDIA L4 实测：vLLM sleep_mode 实现 2.52x RL rollout 加速，分块 selected_token_log_probs 削减 14.24x 峰值显存。">
</picture>

在 120 步单卡 **Countdown RLVR 三臂规模化实验**（`0.18.1.dev0`，`Qwen2.5-3B-Instruct`
BF16 LoRA `r=32`，三臂共 23,040 条 rollout，`n=200` 未见测试集 greedy Pass@1，峰值
reserved 显存仅 **10.7–11.2 GiB**）中，向量化 GPU 采样将 `hf_cached` 64 轨迹 RL
rollout 提速约 **4.95x**（`274.5 -> 1,359 tok/s`），测试集 Pass@1 从基线 **15.0%**
（4 数难题仅 **2.0%**）分别跃升至：**DAPO+GSPO** **38.5%**（**+23.5 pp**，4 数达
**24.0%**，耗时最短仅 **43.7 分钟**）、**Dr.GRPO** **34.5%**（+19.5 pp，格式合规率
**87.5%**，平均长度压至 **202 token**）、**GRPO** **33.5%**（+18.5 pp，第 60 步峰值
**42.5%**），且最优臂实机通过 `export-merged`（`top1_agreement=1.000`，
`fp32_diff=4.48e-5`）与 8 卡 `verl v0.10.0` `scale-out`。
[Countdown RLVR 三臂实测报告](docs/rlvr-scaling-study.md)。

<picture>
  <source media="(max-width: 760px)" srcset="docs/rlvr-scaling-curves-mobile.svg">
  <img src="docs/rlvr-scaling-curves.svg" alt="单卡 Qwen2.5-3B-Instruct Countdown RLVR 三臂学习曲线：DAPO+GSPO 从 15.0% 提升至 38.5%（+23.5 pp），Dr.GRPO 34.5%，GRPO 33.5%，峰值显存 10.7–11.2 GiB。">
</picture>

任务效果见[计算器实验](docs/benchmarking.md)、
[RecoveryBench](docs/recoverybench/recoverybench-v1.md)、
[Alignment Lab](docs/alignment-lab/alignment-lab-v1.md) 和
[External Alignment Gate](docs/alignment-external/alignment-external-v1.md)。
其中的负面和混合结果、原始数据与研究范围均完整保留。

## 项目与兼容性

miniVERL 是面向单张 NVIDIA CUDA GPU 的独立 Apache-2.0 项目，
支持文档列出的 verl 配置 profile。能容纳多大的模型取决于显存与工作负载。
[兼容性矩阵](docs/compatibility.md) 列出上游版本和配置支持情况；
[限制说明](docs/limitations.md) 集中介绍硬件验证范围、科学结论和分布式执行边界。

## 开发

```bash
git clone https://github.com/DaoyuanLi2816/mini-verl.git
cd mini-verl
python -m pip install -e ".[dev,train]"
pytest -q -m "not gpu and not network"
```

[参与贡献](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) ·
[引用](CITATION.cff) · [安全](SECURITY.md) · [许可证](LICENSE)
