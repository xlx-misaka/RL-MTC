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
`--swanlab-project` 设置 SwanLab 项目名。输出目录名与 SwanLab 共用运行名，两个阶段追加 `-sft` 和 `-grpo`。
传入 `--swanlab-name baseline` 时，目录示例为
`outputs/pilot/20261221-1244-pilot-baseline-ab12/`。
续训会创建新目录并使用新后缀。
完整的 Modal 提交 ID 保存在目录内的 `run.json`，自动恢复使用完整 ID 匹配。
请保留此文件。旧目录仍按原格式识别，无需改名。详见[训练结果目录](training.md#启动与续训)。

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

效果对比建议从头运行 pilot，使用同一批 `chart_val` 样本比较 SFT 末步和 GRPO 各检查点。
验证 pilot 时默认遍历所有已保存的检查点，full 默认选取 100 的倍数和末步。可用 `--interval` 自定义间隔。
初筛后用全部 813 题复核。默认每步生成 64 条轨迹。可在 pilot 命令后单独追加 `--isolate-sft` 或 `--resample`
进行[对照实验](training.md#训练对照选项)。后者最多将生成量翻倍。

如要固定旧 SFT 做对照，可选择以下命令。它只导入训练完成的 SFT 权重，
不会重新学习修正后的示范，也不会恢复旧优化器。请替换为实际目录并保留上级 `profile.json`。

```bash
"${cli[@]}" run --detach -m src.modal_app --task train --stage pilot "${opts[@]}" \
  --memory 40 --init-from-sft /vol/outputs/pilot/实际运行目录/sft/checkpoint-63
```

本地启动器同样接受 `--init-from-sft`。它和 `--resume` 互斥，后者仅用于训练配置和数据版本一致的断点。

### 复用 12 月 21 日的 SFT 对照批量

先跑上面的 smoke。以下两条命令分别提交付费 pilot，可按[试训基线](training.md#modal-试训基线与对照)
先看第一组结果再决定是否执行第二组。`--micro-batch` 控制训练，`--batch-size` 用于评测。

```bash
sft=/vol/outputs/pilot/20261221-1453-4b-40gb-pilot-v3-baseline-yroo8h9c/sft/checkpoint-63
pilot=(--task train --stage pilot "${opts[@]}" --memory 40 --image-tokens 768 --init-from-sft "$sft")
"${job[@]}" "${pilot[@]}" --micro-batch 4 --swanlab-name v4
"${job[@]}" "${pilot[@]}" --micro-batch 4 --swanlab-name v4-retry --resample
```

## SwanLab 同步与补传

在线模式将 SDK 的批量发送间隔设为 15 秒。每个阶段初始化成功后，
`swanlab.json` 会记录实验 ID、项目和日志目录。出现 HTTP 522 时先等 SDK 重试，
再对照阶段结束的上传结果和 `logging.jsonl` 检查线上缺失的步数。
后台重试不一定触发 `swanlab_log_failed`。

先按[训练监控](training.md#训练监控)确认实际记录模式。仅对 `offline` 阶段执行以下命令。
在本机登录 SwanLab，把路径换成卷内的实际目录。GRPO 对应目录为 `grpo/swanlog`。

```bash
logs=outputs/pilot/实际运行目录/sft/swanlog
dest=$(mktemp -d)
"${cli[@]}" volume get rlmtc-state "$logs" "$dest/swanlog"
find "$dest" -type d -name 'run-*' -exec uvx --from swanlab==0.10.7 swanlab sync {} \;
```

对于已经创建的在线实验，若确认缺少部分指标，单独下载对应阶段的 `swanlog`。
核对同一阶段 `swanlab.json` 中的 `run_id` 和本地目录后，仅补传缺失范围。
以下示例补传第 20 到 25 步。

```bash
uvx --from swanlab==0.10.7 swanlab sync --id 实验ID --start-step 20 --end-step 25 本地路径/run-xxx
```

## 抢占后自动恢复

通过 `--task train` 提交时，每次提交都有独立 ID。Modal 抢占后用原输入重启时，
程序会在同一训练规模、同一提交的所有尝试中查找断点，优先选择 GRPO，再选 SFT，
同阶段按步数从大到小检查。每次恢复会建新目录和新的 SwanLab 实验，
请保留之前的输出目录，尤其是 SFT 父检查点。

保存回调写入 `complete.json` 并通知容器提交 Volume，训练期间也每 120 秒尝试提交。
恢复会核对标记、关键文件大小和训练步数，跳过未保存完整的断点，再按原有规则验证训练配置和数据。
配置不匹配会停止。若 GRPO 最后一步已保存，重启后直接结束。
若还没有可用断点，按原提交的 `--resume` 或从头开始。日志中查找 `[AUTO ]` 和 `[SKIP ]`。

手动停止、超时退出和重新提交命令不会沿用旧提交 ID。需要接续旧任务时，请明确传入 `--resume`。
旧版本没有完成标记的断点仍可手动指定，前提是通过兼容性校验。

## 找到实际运行目录和断点

`[INIT]` 打印根目录。保留 SFT 父检查点，`run` 使用 GRPO 阶段的 `[READY]` 路径。
下面的续训命令仅用于中断恢复。恢复后改用新日志中的路径。

```bash
"${cli[@]}" volume ls rlmtc-state outputs/full
run=/vol/outputs/full/实际运行目录/grpo
"${cli[@]}" volume ls rlmtc-state "${run#/vol/}"
"${cli[@]}" run --detach -m src.modal_app --task train --stage full "${opts[@]}" \
  --resume "$run/checkpoint-50"
```

## 验证选点与协同评估

评测顺序和指标见[评测指南](evaluation.md)。使用上节的 `run` 指向当前 GRPO 目录。
仅评 4B 时，跳过 8B 下载和 `collab` 循环。

```bash
"${job[@]}" --task validate --model 4b --run-dir "$run" \
  --limit 128 --batch-size 2
"${job[@]}" --task validate --model 4b --run-dir "$run" \
  --limit 813 --batch-size 2
# 新划分的表格验证集，仅适用于确认留出的运行
"${job[@]}" --task validate --model 4b --run-dir "$run" \
  --split table_val --limit 37 --batch-size 2
# 换成验证命令输出的实际最佳路径
adapter="$run/checkpoint-620"
"${job[@]}" --task download --models 8b --workers 8
for split in chart_val chart_test table_test; do
  "${job[@]}" --task collab --adapter "$adapter" --split "$split" \
    --batch-size 4 --out "outputs/collab/$split"
done
# 可选：分离图像编辑与标签提示各自的收益，追加 --text-ablation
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
