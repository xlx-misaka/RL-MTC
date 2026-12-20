# Modal 无服务器 GPU 运行指南

在项目根目录通过 Bash 执行。数据、模型和结果存放在 `rlmtc-state` 卷的 `/vol` 下。
数据准备和下载使用 CPU，预检、训练和评测会申请 GPU。请按实际用时和账户价格估算费用。

## 安装和上传范围

```bash
uv sync --locked --extra modal
uv run --locked --extra modal modal setup
```

已有本地 CPU 环境时，建议同时指定 `--extra cpu --extra modal`。
以下命令用 Bash 数组复用前缀，换终端后重新定义。

```bash
cli=(uv run --locked --extra modal modal)
job=("${cli[@]}" run modal_app.py)
```

上传清单在 [prep/sources.py](../prep/sources.py)，仅包含指定代码、配置和依赖文件。
本地模型、数据目录、日志、密钥和未列出的文件不会通过目录挂载上传。
在线日志需在 Modal 创建含 `WANDB_API_KEY` 的 Secret，并为训练加上
`--wandb-secret wandb-secret`。默认 `--wandb-mode auto`，传入 Secret 时在线同步，省略时离线记录。
可显式使用 `--wandb-mode offline` 或 `disabled`。指定 `online` 却未提供 Secret 时会在申请 GPU 前报错。
W&B 项目名用 `--wandb-project` 设置，实验名用 `--wandb-name` 设置。

## 准备数据和模型

```bash
"${job[@]}" --task prep --table-repeat 3
"${job[@]}" --task download --models 4b --workers 8
```

4B 先解析 commit，再按该版本下载。可在首次下载时加 `--revision-4b` 指定版本。
再次运行复用模型目录的 `.modal_revision.txt`。训练阶段只需要 4B。
构建参数和训练包可能不同，见 [数据说明](data.md)。

## 预检和训练

以下为单张 L40S 训练 4B 的示例。先检查 smoke 是否成功，再按预算决定后续阶段。
显存不足时降低图像上限和并发，或者切回 Transformers 并去掉 vLLM 专用选项。

```bash
"${job[@]}" --task preflight --gpu L40S --model 4b
opts=(--wandb-secret wandb-secret --gpu L40S --model 4b
      --strategy grpo --engine vllm --image-tokens 1152)
"${job[@]}" --task train --stage smoke "${opts[@]}"
"${job[@]}" --task train --stage pilot "${opts[@]}"
"${job[@]}" --task train --stage full "${opts[@]}"
```

将 `--gpu L40S` 换为 `--gpu A100:2` 可申请双卡，程序按实际可见卡数启动 DDP。
`--memory` 指定每卡训练档位（40、48、80、96），省略时自动检测。它不会改变申请的 GPU 型号。
策略与[自租 GPU](../README.md#选卡与策略)一致。切换引擎时注意移除仅适用于 vLLM 的 `--seqs` 和 `--vllm-mem`。

## 找到实际运行目录和断点

训练输出中 `[READY]` 指向运行目录，`[SAVE]` 给出检查点路径。
ms-swift 会在配置目录下再创建带版本和时间戳的子目录。
若日志显示 `/app/outputs/...`，在卷中对应 `/vol/outputs/...`。
下例的版本目录和步数均需替换成实际值。

```bash
base=outputs/full/Qwen3-VL-4B-Instruct-grpo-1x48-vllm
"${cli[@]}" volume ls rlmtc-state "$base"
run="/vol/$base/实际版本目录"
"${cli[@]}" volume ls rlmtc-state "${run#/vol/}"
"${job[@]}" --task train --stage full "${opts[@]}" \
  --resume "$run/checkpoint-50"
```

旧版实验缺少完整参数时，核实来源后可显式加 `--allow-legacy-resume`。
参数存在明确冲突时仍会停止。续训后查看新一轮的实际运行目录。

## 验证选点与协同评估

```bash
"${job[@]}" --task validate --model 4b --run-dir "$run" \
  --interval 100 --limit 64 --batch-size 2
# 协同评测前再下载冻结的 8B
"${job[@]}" --task download --models 8b --workers 8
# 换成验证命令输出的实际最佳路径
adapter="$run/checkpoint-625"
for split in chart_val chart_test table_test; do
  "${job[@]}" --task collab --adapter "$adapter" --split "$split" \
    --batch-size 4 --out "outputs/collab/$split"
done
"${job[@]}" --task eval --model 4b --adapter "$adapter" --split chart_val \
  --batch-size 4 --out outputs/eval/4b_rl_chart_val.jsonl
```

`validate` 默认检查 64 题，完整验证用 `--limit 813`。仅在验证集上选点。
`eval` 和 `collab` 中断时保留参数及输出路径，加 `--resume-eval`。
正式评估应固定图像上限，比较结果时使用同一版本的验证或测试数据。

## 下载结果

```bash
"${cli[@]}" volume ls rlmtc-state outputs
"${cli[@]}" volume get rlmtc-state outputs/collab ./outputs/collab
"${cli[@]}" volume get rlmtc-state outputs/full ./outputs/full
```
