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
在线日志需在 Modal 创建含 `SWANLAB_API_KEY` 的 Secret，并为训练加上
`--swanlab-secret swanlab-secret`。默认 `--swanlab-mode auto`，传入 Secret 时在线同步，省略时离线记录。
可显式使用 `--swanlab-mode offline` 或 `disabled`。指定 `online` 却未提供 Secret 时会在申请 GPU 前报错。
SwanLab 项目名用 `--swanlab-project` 设置，实验名用 `--swanlab-name` 设置。

## 准备数据和模型

```bash
"${job[@]}" --task prep
"${job[@]}" --task download --models 4b --workers 8
```

4B 先解析 commit，再按该版本下载。可在首次下载时加 `--revision-4b` 指定版本。
再次运行复用模型目录的 `.modal_revision.txt`。训练阶段只需要 4B。
若要完全复用本地文件，可用以下上传步骤代替云端准备。已有卷时跳过创建命令。

```bash
"${cli[@]}" volume create rlmtc-state
"${cli[@]}" volume put rlmtc-state data/vtool /data/vtool
"${cli[@]}" volume put rlmtc-state models/Qwen3-VL-4B-Instruct /models/Qwen3-VL-4B-Instruct
```

## 预检和训练

单卡 L40S 使用 48 GB 档。每个训练任务依次启动 SFT 和 GRPO。首次使用先检查 smoke 的两个阶段。

```bash
"${job[@]}" --task preflight --gpu L40S --model 4b
opts=(--gpu L40S --swanlab-secret swanlab-secret)
"${job[@]}" --task train --stage smoke "${opts[@]}"
```

确认日志、显存和预算后再提交正式训练。可先把 `full` 改成 `pilot` 计时。

```bash
"${job[@]}" --task train --stage full "${opts[@]}"
```

## 找到实际运行目录和断点

`[INIT]` 打印根目录。保留 SFT 父检查点，`run` 使用 GRPO 阶段的 `[READY]` 路径。
下面的续训命令仅用于中断恢复。恢复后改用新日志中的路径。

```bash
"${cli[@]}" volume ls rlmtc-state outputs/full
run=/vol/outputs/full/实际运行目录/grpo
"${cli[@]}" volume ls rlmtc-state "${run#/vol/}"
"${job[@]}" --task train --stage full "${opts[@]}" \
  --resume "$run/checkpoint-50"
```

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
