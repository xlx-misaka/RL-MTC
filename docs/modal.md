# Modal 无服务器 GPU 运行指南

从项目根目录用 Bash 运行。数据、权重和结果保存在 `rlmtc-state` 卷，挂载到 `/vol`。
准备和下载用 CPU，预检、训练和评测使用付费 GPU。仅上传 [清单](../src/prep/sources.py) 中的文件。

## 安装与登录

```bash
uv sync --locked --extra modal
uv run --locked --extra modal modal setup  # 首次登录
cli=(uv run --locked --extra modal modal)
job=("${cli[@]}" run -m src.modal_app)
opts=(--gpu L40S)
# 已创建含 SWANLAB_API_KEY 的 Secret 时取消下一行注释
# opts+=(--swanlab-secret swanlab-secret)
```

新终端需重新定义上面三个数组。保留本地 CPU 环境时，uv 命令同时指定 `--extra cpu --extra modal`。
默认有 Secret 时在线记录，否则离线。可用 `--swanlab-mode disabled` 关闭。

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

旧卷需先执行一次新版 `--task prep` 或上传完整的 `data/vtool/`。确认卷中有 `sft.jsonl`、`grpo.jsonl`、`manifest.jsonl`、`edits/` 和四份评测文件。仅更新教师动作文件无法迁移旧卷。详见[数据说明](data.md)。

## 预检和训练

新训练默认启用 vLLM，Modal 根据 GPU 依赖锁自动构建镜像，已有定稿数据无需重新上传。首轮构建可能较慢。回退时给新训练命令加 `--engine transformers`。续训自动沿用原引擎，切换引擎时用 `--init-from-sft` 指向已完成的 SFT 末步。详见[引擎对照](training.md#grpo-生成引擎)。

如需复测速度，[两步测试脚本](../src/tests/vllm_probe.py) 与正式训练共用镜像和参数。以下命令分别计费，需要指定已有 `sft/merged/` 的 Pilot 目录名。测试写入 `/vol/outputs/probes/`，关闭 SwanLab，不保存适配器。

```bash
parent=20261221-1850-pilot-a758
"${cli[@]}" run -m src.tests.vllm_probe --parent "$parent" --engine vllm
"${cli[@]}" run -m src.tests.vllm_probe --parent "$parent" --engine transformers
```

按顺序逐条提交。先确认 smoke 完成两阶段，再用 pilot 检查显存、耗时和验证集表现。
L40S 若报告 44.4 GiB，会选择 40 GB 档。参数见 [训练规模与显存](training.md#训练规模与显存)。

```bash
"${job[@]}" --task preflight --gpu L40S --model 4b
"${job[@]}" --task train --stage smoke "${opts[@]}"
"${job[@]}" --task train --stage pilot "${opts[@]}"
```

### 关机后继续训练和评测

计划断开终端时，在 `run` 后加 `--detach`。这会让 App 在本地断开后继续存在。[任务入口](../src/modal_app.py) 使用 `.spawn()` 提交训练、验证和评测，再用 `.get()` 等待并报告结果。根据 [Modal 调用说明](https://modal.com/docs/guide/function-invocation-methods)，旧版 `.remote()` 同步调用在调用端断开后两分钟内可能被取消。

看到 `[SUBMITTED] pilot | call=fc-...` 或对应阶段的回执后，记录终端中的 App 链接和调用 ID，再断开。仅看到 App 初始化信息时，训练可能还没有提交。以下两条命令按需要选一条。

```bash
"${cli[@]}" run --detach -m src.modal_app --task train --stage pilot "${opts[@]}"
"${cli[@]}" run --detach -m src.modal_app --task train --stage full "${opts[@]}"
```

断开后仍会计费，单次训练上限 24 小时。重新连接时可用 `"${cli[@]}" app list` 和 `"${cli[@]}" app logs ap-实际应用ID --tail 30 --timestamps` 确认进度。需要停止时，在 Modal 控制台停止对应 App。此提交逻辑仅适用于 `--task train`。

### 固定 SFT 做对照

以下命令复用 12 月 21 日的 SFT 末步。比较 [试训基线](training.md#modal-试训基线与对照) 时固定图像上限。
`--micro-batch` 控制训练，`--batch-size` 用于评测。需要重采样对照时另跑一次并追加 `--resample`。

```bash
sft=/vol/outputs/pilot/20261221-1453-4b-40gb-pilot-v3-baseline-yroo8h9c/sft/checkpoint-63
"${job[@]}" --task train --stage pilot "${opts[@]}" --memory 40 --image-tokens 768 \
  --init-from-sft "$sft" --micro-batch 4
```

扩容时把上面 `sft` 换成当前基线的 SFT 末步。先在 smoke 加 `--grpo-micro-batch 8` 看峰值，
再用相同微批量跑 50 步 pilot。若有效组吞吐量改善，再分别试 `--pilot-steps 100` 和
`--grpo-rank 64`，用相同验证题比较。详见 [训练对照选项](training.md#训练对照选项)。
改变参数要新开实验，续训自动沿用已保存的参数。

## SwanLab 同步与补传

**网页仍显示运行中时**，先看 Modal 的任务数，再查结束日志。

```bash
"${cli[@]}" app list
"${cli[@]}" app logs 实际应用ID --tail 100
```

例如 [12 月 21 日的 GRPO](https://swanlab.cn/@xlx-misaka/RL-MTC/runs/p0tw1ytp/chart) 已完成 50/50 步，
日志先出现 `Upload complete`，随后上报结束状态的 `PUT .../state` 返回 522。
若 Modal 已停止、任务数为 0、末步检查点和卷提交均已确认，无需重跑训练。
只有线上缺少指标时才需要补传。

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

## 续训与结果

从 `[INIT ]` 找到 [运行目录](training.md#启动与续训)，从 `[READY]` 找到具体阶段。
抢占重启按同一提交 ID 选择最近的完整断点，优先 GRPO。保存时及每 120 秒尝试提交卷。
请保留 `run.json`、原 SFT 和所有相关运行目录。手动重提或超时后需显式指定 `--resume`。

```bash
"${cli[@]}" volume ls rlmtc-state outputs/full
run=/vol/outputs/full/实际运行目录/grpo
"${cli[@]}" volume ls rlmtc-state "${run#/vol/}"
# 仅中断时执行，续训后更新 run
"${cli[@]}" run --detach -m src.modal_app --task train --stage full "${opts[@]}" \
  --resume "$run/checkpoint-50"
```

## 验证选点与协同评估

评测顺序和指标见[评测指南](evaluation.md)。使用上节的 `run` 指向当前 GRPO 目录。pilot 默认比较基座、SFT 和最新检查点。加 `--interval 1` 才会遍历全部检查点。
仅评 4B 时，跳过 8B 下载和 `collab` 循环。

下方评测命令使用 `--detach`。请等到对应的 `[SUBMITTED] validate table_val | call=fc-...` 等回执出现后再关闭终端。
每次回执仅对应当前已提交的任务，关闭终端后本地循环不会再提交后续任务。
`validate` 自动复用缓存。中断后用相同参数再次提交，核对 `[CACHE]` 中的 saved 和 pending。
`[DECODE]` 分别记录 CPU 预处理、传输到 GPU、生成并取回结果的耗时，单位为秒。

```bash
# 快速检查同一批题的前 36 题。保持批量和生成上限与已有缓存一致。
"${cli[@]}" run --detach -m src.modal_app --task validate --model 4b --run-dir "$run" \
  --limit 128 --batch-size 4 --prefix 36
# 需要完整初筛时再继续补齐
"${cli[@]}" run --detach -m src.modal_app --task validate --model 4b --run-dir "$run" \
  --limit 128 --batch-size 4
"${cli[@]}" run --detach -m src.modal_app --task validate --model 4b --run-dir "$run" \
  --limit 813 --batch-size 2
# 新划分的表格验证集，仅适用于确认留出的运行
"${cli[@]}" run --detach -m src.modal_app --task validate --model 4b --run-dir "$run" \
  --split table_val --limit 37 --batch-size 2
# 换成验证命令输出的实际最佳路径
adapter="$run/checkpoint-615"
"${job[@]}" --task download --models 8b --workers 8
for split in chart_val chart_test table_test; do
  "${cli[@]}" run --detach -m src.modal_app --task collab --adapter "$adapter" --split "$split" \
    --batch-size 4 --out "outputs/collab/$split"
done
# 可选：分离图像编辑与标签提示各自的收益，追加 --text-ablation
"${cli[@]}" run --detach -m src.modal_app --task eval --model 4b --adapter "$adapter" --split chart_val \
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
