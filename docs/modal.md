# Modal 无服务器 GPU 运行指南

`modal_app.py` 把本项目的 **数据准备 / 模型下载** 放在廉价 CPU 容器里执行，并将 `data/`、`models/`、`outputs/` 持久化到 Modal Volume（默认名 `rlmtc-state`，1 TiB/月免费额度），只有真正预检、训练和评测时才按秒计费拉起 GPU。

## 0. 准备工作

本项目统一由 `uv` 管理（Windows 和 Linux 均可直接锁定安装 `modal` CLI）：

```bash
uv sync --locked --extra modal
uv run --locked --extra modal modal setup
```

以下所有 `modal run ...` / `modal volume ...` 命令均建议加上 `uv run --locked --extra modal` 前缀（或在已激活 `.venv` 后直接运行）。

> 可选：如需在线同步 W&B，提前创建一个名为 `wandb-secret` 的 Secret（包含 `WANDB_API_KEY`），并在 `--task train` 命令里加上 `--wandb-secret wandb-secret --wandb-mode online`。

---

## 1. 纯 CPU 准备数据与模型（花费极低）

```bash
# 下载 VTool-R1 / ReFocus 原始数据并构建 pilot_5000（默认 --table-repeat 3）
uv run --locked --extra modal modal run modal_app.py --task prep

# 下载 4B 基座（训练用）和 8B 基座（协同评测用）
uv run --locked --extra modal modal run modal_app.py --task download --models 4b,8b --workers 8
```

- `4b` 会记录解析到的 Hugging Face commit SHA 到 `models/Qwen3-VL-4B-Instruct/.modal_revision.txt`。
- `8b` 直接复用仓库的 `train/model.py` 按锁定 manifest 和哈希校验下载。
- Modal 的 CPU/GPU 镜像均直接由 `uv_sync(frozen=True)` 从 `pyproject.toml` 和 `uv.lock` 构建（CPU 镜像使用 `hub` extra，GPU 镜像使用 `gpu` extra）。

---

## 2. GPU 预检与 4 步 `smoke`（建议先用 L40S 48GB）

```bash
# 校验配置矩阵、监控回调、4B 权重、数据框和真实 ms-swift 多轮调度
uv run --locked --extra modal modal run modal_app.py --task preflight --gpu L40S --model 4b

# 4 步冒烟训练（4B + L40S 48GB 推荐显式开 --engine vllm，如需高分辨率加 --image-tokens 1152）
uv run --locked --extra modal modal run modal_app.py --task train --gpu L40S --model 4b \
  --stage smoke --strategy grpo --engine vllm --image-tokens 1152
```

- 如需改用更大显存卡，只需把 `--gpu L40S` 换成 `--gpu A100-80GB` 或 `--gpu H100`（80GB/96GB 档默认即启用 `vllm` 与 `1152`）。
- 若 48GB 上 `smoke` 显存偏紧，可加 `--seqs 2` 或把 `--image-tokens` 降为 `896`。

---

## 3. 测速（`pilot`）与正式训练（`full`）

```bash
# 50 步测速，用第 6–50 步平均秒数 × 625 精确估算总费用
uv run --locked --extra modal modal run modal_app.py --task train --gpu L40S --model 4b \
  --stage pilot --strategy grpo --engine vllm --image-tokens 1152

# 正式训练（默认 625 步，每 50 步存 checkpoint，且每 10 分钟自动 commit Volume）
uv run --locked --extra modal modal run modal_app.py --task train --gpu L40S --model 4b \
  --stage full --strategy grpo --engine vllm --image-tokens 1152
```

**断点续训**（保持原 GPU 档位、策略、引擎不变）：

```bash
uv run --locked --extra modal modal run modal_app.py --task train --gpu L40S --model 4b \
  --stage full --strategy grpo --engine vllm --image-tokens 1152 \
  --resume /vol/outputs/full/Qwen3-VL-4B-Instruct-grpo-1x48-vllm/checkpoint-50
```

> 预算提示：按每月 \$30 免费额度，4B + `--strategy grpo`（625 步）在 `L40S` 上跑完一轮训练加批量协同评测通常可以控制在免费额度内；如果改用 `--strategy grpo8`，建议先关注 300–400 步验证集收益。

---

## 4. 批量评估与 4B+8B 协同评测

```bash
# 先跑 64 题验证集摸底（不传 --adapter 只测 8B 直答 vs 4B 基座+8B）
uv run --locked --extra modal modal run modal_app.py --task collab --gpu L40S \
  --split chart_val --limit 64 --batch-size 4 --out outputs/collab/val64_base

# 带上 4B 训练好的适配器跑完整三组配对评测（支持 --resume-eval 断点续评）
ADAPTER=/vol/outputs/full/Qwen3-VL-4B-Instruct-grpo-1x48-vllm/checkpoint-625
uv run --locked --extra modal modal run modal_app.py --task collab --gpu L40S \
  --adapter "$ADAPTER" --split chart_test --batch-size 4 --out outputs/collab/chart_test
uv run --locked --extra modal modal run modal_app.py --task collab --gpu L40S \
  --adapter "$ADAPTER" --split table_test --batch-size 4 --out outputs/collab/table_test

# 单模型评估示例
uv run --locked --extra modal modal run modal_app.py --task eval --gpu L40S \
  --model 4b --adapter "$ADAPTER" --split chart_val --batch-size 4 \
  --out outputs/eval/4b_rl_chart_val.jsonl
```

---

## 5. 查看与拉回结果到本地

```bash
# 查看 Volume 中的输出目录
uv run --locked --extra modal modal volume ls rlmtc-state outputs
uv run --locked --extra modal modal volume ls rlmtc-state outputs/collab

# 将评测汇总与 checkpoint 下载到本地
uv run --locked --extra modal modal volume get rlmtc-state outputs/collab ./outputs/collab
uv run --locked --extra modal modal volume get rlmtc-state outputs/full ./outputs/full
```
