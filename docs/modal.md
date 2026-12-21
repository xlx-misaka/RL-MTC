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
job=("${cli[@]}" run -m src.modal_app)
```

上传清单在 [src/prep/sources.py](../src/prep/sources.py)，仅包含指定代码、配置和依赖文件。
本地模型、数据目录、日志、密钥和未列出的文件不会通过目录挂载上传。
在线日志需在 Modal 创建含 `SWANLAB_API_KEY` 的 Secret，并为训练加上
`--swanlab-secret swanlab-secret`。默认 `--swanlab-mode auto`，传入 Secret 时在线同步，省略时离线记录。
可显式使用 `--swanlab-mode offline` 或 `disabled`。指定 `online` 却未提供 Secret 时会在申请 GPU 前报错。
`--swanlab-project` 设置 SwanLab 项目名。默认实验名如 `smoke-4b-sft-jzpwzyhg` 和
`smoke-4b-grpo-jzpwzyhg`，末尾对应同一次启动的输出目录后缀。续训会创建新目录并使用新后缀。
传入 `--swanlab-name baseline` 时，两个阶段分别命名为 `baseline-sft` 和 `baseline-grpo`。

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

[训练规模与显存](training.md#训练规模与显存)由单卡训练配置控制。单次训练任务上限为 24 小时，预留保存与续训时间。L40S 若报告 44.4 GiB，会选择 40 GB 档。
以 `[GPU]` 和 `[SFT]` 日志为准，续训时保持原来的显存档位和图像 token 上限。
每个训练任务依次启动 SFT 和 GRPO。首次使用先检查 smoke 的两个阶段。

```bash
"${job[@]}" --task preflight --gpu L40S --model 4b
opts=(--gpu L40S)
# 已配置在线日志时再执行下一行
# opts+=(--swanlab-secret swanlab-secret)
"${job[@]}" --task train --stage smoke "${opts[@]}"
```

确认日志、显存和预算后再提交正式训练。可先把 `full` 改成 `pilot` 计时。
下面的 `--detach` 允许本地断开后继续运行。pilot 和 full 在 GPU 容器中并发读取训练图片，
暂存到本地磁盘后再生成示范和校验数据。`[DATA]` 会报告图片复制进度，这段时间仍会计费。

```bash
"${cli[@]}" run --detach -m src.modal_app --task train --stage full "${opts[@]}"
```

## SwanLab 离线补传

先按[训练监控](training.md#训练监控)确认实际记录模式。仅对 `offline` 阶段执行以下命令。
在本机登录 SwanLab，把路径换成卷内的实际目录。GRPO 对应目录为 `grpo/swanlog`。

```bash
logs=outputs/pilot/实际运行目录/sft/swanlog
dest=$(mktemp -d)
"${cli[@]}" volume get rlmtc-state "$logs" "$dest/swanlog"
find "$dest" -type d -name 'run-*' -exec uvx --from swanlab==0.10.7 swanlab sync {} \;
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

评测顺序和指标见[评测指南](evaluation.md)。使用上节的 `run` 指向当前 GRPO 目录。
仅评 4B 时，跳过 8B 下载和 `collab` 循环。

```bash
"${job[@]}" --task validate --model 4b --run-dir "$run" \
  --interval 100 --limit 64 --batch-size 2
"${job[@]}" --task validate --model 4b --run-dir "$run" \
  --interval 100 --limit 813 --batch-size 2
# 换成验证命令输出的实际最佳路径
adapter="$run/checkpoint-625"
"${job[@]}" --task download --models 8b --workers 8
for split in chart_val chart_test table_test; do
  "${job[@]}" --task collab --adapter "$adapter" --split "$split" \
    --batch-size 4 --out "outputs/collab/$split"
done
"${job[@]}" --task eval --model 4b --adapter "$adapter" --split chart_val \
  --batch-size 4 --out outputs/eval/4b_rl_chart_val.jsonl
```

`eval` 和 `collab` 中断时保留参数及输出路径，加 `--resume-eval`。
正式评估应固定图像上限，比较结果时使用同一版本的验证或测试数据。

## 下载结果

```bash
"${cli[@]}" volume ls rlmtc-state outputs
"${cli[@]}" volume get rlmtc-state outputs/collab ./outputs/collab
"${cli[@]}" volume get rlmtc-state outputs/full ./outputs/full
```
