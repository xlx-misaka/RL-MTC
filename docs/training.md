# 单卡 4B 训练操作指南

唯一训练路径为 SFT → GRPO。两个阶段共享 BF16、LoRA rank 32、alpha 64 和视觉上限。
详细参数与验收标准见 [两阶段方案](4b-training.md)。安装与下载见 [README](../README.md#快速训练)。
云端使用 [Modal 指南](modal.md)。

## AutoDL 套件

**已有 AutoDL 套件**时，将 `dist/rlmtc-kit.tar` 和同目录的 `.sha256` 文件上传至
`/root/autodl-tmp/`。套件包括代码、依赖锁文件、训练子集和评估数据，模型权重需另备。

```bash
cd /root/autodl-tmp
sha256sum -c rlmtc-kit.tar.sha256
mkdir -p RL-MTC && cd RL-MTC
tar xf ../rlmtc-kit.tar
mkdir -p data/vtool
tar xf data/vtool_autodl.tar -C data/vtool
```

## 训练前检查

训练机只需准备 4B。下载器先解析版本，再将版本写入模型目录的
`.modal_revision.txt`。结构检查支持单文件和分片权重。

```bash
uv sync --locked --extra gpu
uv pip check
nvidia-smi
uv run --locked --extra gpu python -m tests.check_weights
uv run --locked --extra gpu python -m tests.check --swift
uv run --locked --extra gpu python -m tests.test_turn
```

## 检查示范

在项目根目录运行。训练命令自动生成自己的副本，下面的预览用于人工抽检。

```bash
uv run --locked python -m train.demos
```

`outputs/demo-review/manifest.jsonl` 记录原题 ID、动作和标签，与 `sft.jsonl` 逐行对应。
检查每种动作至少 25 条，按图片路径打开原图和编辑图。优先检查遮挡是否破坏单位、列名和比较对象。
规则先选动作再填答案，不能保证每个示范都正确。修正规则后应重新生成并复查。

## 启动与续训

```bash
uv run --locked --extra gpu bash train/run.sh smoke
uv run --locked --extra gpu bash train/run.sh pilot
uv run --locked --extra gpu bash train/run.sh full
```

按需分别执行。三个规模独立，均执行两阶段。默认只使用首张可见卡。
单卡 40 GB 和 48 GB 的图像上限分别为 768、896。显存紧张时可在启动前设
`export IMAGE_MAX_TOKEN_NUM=640`，保持训练与评测一致。

SFT 运行一轮，中途和末步保存。GRPO 从末步适配器加载可训练参数，使用新优化器。
若任务被中断，传入同一规模下的 `--resume`。未完成的 SFT 会先恢复，再启动 GRPO。
传入已完成的 SFT 末步可直接执行交接。传入 GRPO 断点则检查原始 SFT 目录、摘要和参数后恢复。
不要移动父目录。早期单阶段实验仅供评测。

```bash
uv run --locked --extra gpu bash train/run.sh full \
  --resume outputs/full/实际运行目录/grpo/checkpoint-50
```

## 训练监控

训练机首次运行前可登录 SwanLab。密钥只在登录提示中输入。
设置过 `SWANLAB_API_KEY` 的机器可跳过登录。

```bash
uv run --locked --extra gpu swanlab login
export SWANLAB_PROJECT_NAME=RL-MTC
```

检测到环境变量中的密钥或 SwanLab 登录记录时启用在线同步，否则使用离线模式。
可用 `SWANLAB_MODE=online` 显式要求联网，使用自建服务时建议显式指定。
网络不可用时请提前设置 `SWANLAB_MODE=offline`，在线初始化失败会报错。
用 `SWANLAB_MODE=disabled` 可只写本地日志。
每次启动默认创建独立实验，可用 `SWANLAB_EXPERIMENT_NAME` 命名。
续训从检查点的全局步数继续，若要延续同一在线实验，请同时设置
`SWANLAB_RUN_ID` 为原实验 ID 和 `SWANLAB_RUN_RESUME=must`。

离线训练结束后，联网登录并按终端打印的实际目录补传。
若已导出离线模式，补传前先取消。

```bash
unset SWANLAB_MODE
uv run --locked --extra gpu swanlab sync /实际路径/swanlog/run-xxx
```

默认保留框架警告和错误。排查模型加载或冻结范围时，先执行
`export LOG_LEVEL=INFO`。
每次更新打印一行。以下为模拟示例。

```text
[TRAIN] 26/50   52.0% | reward=0.625 | tools=25.0% | loss=0.0120 | kl=0.0040
```

| 指标 | 含义 |
| --- | --- |
| reward | 训练采样的平均奖励，测试集准确率需单独运行评估 |
| tools | 当前最多两轮且只允许一次编辑，平均轮数减一即工具调用率 |
| zero_std、clip、len | 组内奖励零方差比例、生成截断率、平均回答长度（若底层框架返回） |
| loss、kl、grad、lr | 损失、KL 散度、梯度范数、学习率 |
| GiB、s/it、ETA | 峰值预留显存、本次启动以来平均每步耗时、预计剩余时间 |

终端只展示当前步骤实际返回的字段。SwanLab 使用 `global_step` 为横轴，数值指标归入 `train/*` 和 `tool/*`。
`train/monitor.py` 通过自定义回调上报指标、实验配置和摘要。
保留 `--report_to none` 以避免重复上报和自动上传问答表格。
逐题生成结果、图片、权重和独立评估文件保留在本地。
在 READY 显示的目录中，`logging.jsonl` 保存逐步日志，
`summary.json` 保存正常结束时各指标的最近有效值及实验 ID（如有）。

## 测试集评估

按 [验证集选择检查点](../README.md#按验证集选择检查点) 固定最终适配器后再运行。
将两个路径替换为实际检查点。示例使用 48 GB 档，40 GB 改用 768。

```bash
SFT=outputs/full/实际运行目录/sft/checkpoint-63
FINAL=outputs/full/实际运行目录/grpo/checkpoint-625
export IMAGE_MAX_TOKEN_NUM=896
for split in chart_test table_test; do
  out=outputs/eval/$split
  cmd=(uv run --locked --extra gpu python -m train.eval --split "$split")
  "${cmd[@]}" --out "$out/base.jsonl"
  "${cmd[@]}" --adapter "$SFT" --out "$out/sft.jsonl"
  "${cmd[@]}" --adapter "$FINAL" --out "$out/grpo.jsonl"
  uv run --locked --extra gpu python -m train.compare \
    "$out/sft.jsonl" "$out/grpo.jsonl"
done
unset IMAGE_MAX_TOKEN_NUM
```

分别报告两份测试集的准确率、调用率、耗时和按图片分组的配对置信区间。

## 本地 CPU 检查

Linux x86_64 支持全部依赖组，Windows AMD64 支持基础环境、`hub` 和 `modal`。
Windows 本地可直接运行 `uv sync --locked --extra modal` 提交 Modal 任务。
Windows 离线测试可运行 `test_vtool`、`test_collab`、`test_resume` 与 `test_modal_app`。
完整的 `cpu` / `gpu` 训练框架预检需在 Linux x86_64 或 WSL2 中运行。
`cpu_step` 使用随机初始化的小模型检查 LoRA 梯度更新，不产出正式适配器。
权重、轨迹和梯度检查需要先准备 4B 模型目录。

```bash
uv sync --locked --extra cpu --extra modal
uv run --locked --extra cpu --extra modal python -m tests.test_vtool
uv run --locked --extra cpu --extra modal python -m unittest \
  tests.test_profiles tests.test_collab tests.test_resume \
  tests.test_modal_app tests.test_integrity
uv run --locked --extra cpu --extra modal python -m tests.test_monitor
uv run --locked --extra cpu --extra modal python -m tests.check_weights
uv run --locked --extra cpu --extra modal python -m tests.check --swift
uv run --locked --extra cpu --extra modal python -m tests.test_turn
uv run --locked --extra cpu --extra modal python -m tests.cpu_step
```

## 重新打包

准备好 `data/vtool/` 后，在根目录执行。套件包含代码、文档、锁文件和可直接解压的数据包。
模型权重、虚拟环境、训练输出与密钥不随包分发。
Modal 与 AutoDL 使用 [运行文件清单](../prep/sources.py)，新增脚本时同步更新它。
包内 `manifest.json` 记录项目版本、Git 提交、工作区修改状态和文件摘要。
`--check` 比对当前源码与套件。数据更新后重新打包即可。

```bash
uv run --no-project --python 3.11 python prep/kit.py
uv run --no-project --python 3.11 python prep/kit.py --check
(cd dist && sha256sum -c rlmtc-kit.tar.sha256)
```
