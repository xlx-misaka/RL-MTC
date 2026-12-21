# 单卡 4B 训练操作指南

首次安装和下载见 [快速训练](../README.md#快速训练)。使用云端时参照 [Modal 指南](modal.md)。
[技术架构](architecture.md) 解释工具协议与阶段交接。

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
uv run --locked --extra gpu python -m src.tests.check_weights
uv run --locked --extra gpu python -m src.tests.check --swift
uv run --locked --extra gpu python -m src.tests.test_turn
```

## 检查示范

在项目根目录运行。训练命令自动生成自己的副本，下面的预览用于人工抽检。

```bash
uv run --locked python -m src.train.demos
```

`outputs/demo-review/manifest.jsonl` 记录原题 ID、动作和标签，与 `sft.jsonl` 逐行对应。
按图片路径打开原图和编辑图，检查遮挡是否破坏单位、列名和比较对象。

1. 各动作随机抽查 25 条，人工核对定位、证据可读性和最终答案。建议每类至少 23 条合格。
   不合格先修订规则并重新抽查。配额可浮动，宁可缩至 500 条也不复制错误或含糊示范。
2. 如需诊断选区，可从未入选 SFT 的训练题中另取 64 题，人工记录可接受区域。
   这些题仍可能参与 GRPO，因此不得用来报告泛化能力或选择最终模型。

## 训练规模与显存

| 规模 | SFT 示范 / 更新步数 | GRPO 更新步数 | 用途 |
| --- | --- | ---: | --- |
| `smoke` | 32 / 2 | 4 | 检查工具交互、两阶段交接和保存 |
| `pilot` | 最多 1,000 / 63 | 50 | 测显存和耗时 |
| `full` | 最多 1,000 / 63 | 620 | 在留出验证图片后的 4,960 条训练题上正式训练 |

[训练配置](../src/train/profiles.json) 由三个规模共用。默认使用首张可见卡，按检测到的显存自动选档。
用 `--gpus 1` 选择第二张卡，`--memory 40` 可手动降档。无 GPU 时可以预览两阶段命令。

```bash
uv run --no-project --python 3.11 bash src/train/run.sh smoke --dry-run
```

| 参数 | 单张 40 GB | 单张 48 GB |
| --- | --- | --- |
| 示例硬件 | A100 40 GB | RTX A6000、RTX 6000 Ada、L40S |
| 单图视觉 token 上限 | 768 | 896 |
| 最大序列长度 | 4,096 | 4,096 |
| GRPO 生成引擎 | Transformers | Transformers |
| 每题采样数 / 生成批量 | 8 / 16 | 8 / 16 |
| 每卡微批量 | 4 | 4 |
| SFT / GRPO 梯度累积（pilot、full） | 4 / 16 | 4 / 16 |

默认每次生成两题，每题 8 条。用 `--micro-batch 2` 或 `--micro-batch 1` 可降低显存压力，
这两档均为每批生成 8 条。开启 `--resample` 时所有档位都按单题生成 8 条。
梯度累积按每次更新的样本数自动计算。续训沿用检查点的微批量，指定不一致的值会报错。

两档均使用 BF16、梯度检查点、冻结视觉编码器与连接层。语言层线性投影使用 LoRA，
rank 32、alpha 64、dropout 0。两阶段均设 warmup 比例 0.03、梯度裁剪 1.0、种子 42。
保留相同工具提示，每题最多一次编辑、两轮生成。对照实验固定分辨率，跨卡对比统一用 768。

### 第一阶段 · SFT

学习率 `1e-5`，训练 1 个 epoch，每次更新 16 条示范。500–1,000 条约为 32–63 步。
默认设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 抑制变长多图训练显存碎片峰值。
保存半程和末尾适配器。先用少量样本确认单图直答与双图工具轨迹均可反向传播。

**正式训练前的人工检查**　检查固定诊断题中是否出现合法编辑、是否正确选区，以及编辑后是否给出可解析答案。
若完全不调用工具、只重复同一动作或大量选错区域，先检查监督掩码和标签映射。
同时在固定分层抽取的 128 道 `chart_val` 上比较基座与 SFT，若明显退化则扩至完整验证集复核。

### 第二阶段 · GRPO

SFT 完成后会自动将 SFT LoRA 合并到基座（输出至 `sft/merged/`，记录 `.merged.json` 以支持复用），
再以 `sft/merged/` 作为 `--model` 挂载一套全新 LoRA 启动 GRPO。
替换已损坏的 `sft/merged/` 后会自动清理临时备份目录；若 `sft/merged/` 含非合并文件则会拒绝覆盖并报错。
使用 `--init-from-sft` 时若原运行目录的 `sft/merged/` 已通过校验，会只读复用而不再重复合并。
这样参考策略严格等于 SFT 模型，第 0 步初始 KL 接近 0，避免把模型拉回未 SFT 基座。
原理见 [GRPO 如何接续 SFT](architecture.md#grpo-如何接续-sft)。

- 学习率 `5e-6`，KL 系数 `0.005`，温度 `1.1`，top-p `0.95`，每轮最多生成 512 token。
- pilot 和 full 每次更新采样 8 组 × 8 条轨迹。pilot 共 3,200 条，full 共 39,680 条。
  默认 full 的 4,960 个题位覆盖一轮训练。相对每步 32 条的版本，生成预算翻倍。
  smoke 每次更新 4 组共 32 条，默认累积 8 次。
- 按现有 `refocus_match` 匹配最终答案，正确得 1 分，否则得 0 分。直答与编辑同分。
  监控非法请求和定位质量，不单独奖励调用次数。
- pilot 每 10 步、full 每 50 步及最后一步保存检查点，保留最近 13 个。SFT 适配器与 `sft/merged/` 单独保留。
  下载 GRPO 检查点时保留内部的 `model_manifest.json`，并同步同级阶段目录下的
  `sft/merged/`（含隐藏文件 `.merged.json`），或准备原基座和对应的 `sft/checkpoint-N/`。
  评测先核对合并模型的来源和文件大小，缺失时校验基座及 SFT 适配器摘要并重新合并。

每次记录训练指标时，`grpo/trajectories.jsonl` 按题组保存样本 ID、动作、选区、首轮工具原始输出 `first_turn`、最终回复和奖励。
未能解析为合法工具调用但形似 JSON/工具请求的回复（如单引号键、大写键、仅含 `ids`/`action`、截断的 `{` 或违反协议的 JSON + `<answer>`）会被归类为 `invalid`，避免拉低 `tool/direct_accuracy` 并虚高 `tool/paired_gain`。
若底层未传入 `record_id`/`prompt_id`，则按初始用户消息（而非会随多轮变化的完整 `messages`）及标准答案兜底分组。
`group/effective_rate` 是同组既有正确也有错误答案的比例。`tool/paired_gain` 只统计同题同时出现
直答和有效编辑的组，先计算每组编辑准确率减直答准确率，再按组平均。结合 `tool/paired_count`
解读，不能据此推断工具调用的因果效果。`summary.json` 的 `overall_effective_rate` 和
`overall_paired_gain` 统计本次启动以来的数据，续训从新目录重新累计。

### 训练对照选项

默认保持原有答案奖励。遇到前后相邻关系且仅匹配一个标签时，示范改用直答，避免用 `keep` 遮住答案。
`tool/format_rate` 单独统计工具请求和最终答案的格式合规率，格式不计入奖励。

以下两个选项在本地和 Modal 均可使用，默认关闭。建议固定 SFT、分辨率和验证题，分别运行对照。

- `--isolate-sft` 从 GRPO 中排除所有 SFT 示范原图上的题目，适用于 pilot/full。
  复用 SFT 时保留原运行的 `prepared/manifest.jsonl`。当前剩余 3,883 题，按种子 42 补采 5 题，
  full 自动调整为 486 步。pilot 仍为 50 步。实际步数以准备数据后的日志为准。
- `--resample` 在一批只有一个题组时，对全对或全错的组最多再抽一组。若新组有对错差异则使用新组，
  否则保留原组。生成量上限为默认的两倍。该选项使用固定版本 ms-swift 的内部接口，
  升级后需重测。重采样迭代器在恢复时会重新初始化，额外抽到的题目可能重复。
  `group/generated_count` 包含额外生成，`group/retry_count` 记录重试数。
  `trajectories.jsonl` 中 `selected` 标出被选入训练的轨迹，其他分组指标只统计入选组。

手动和自动恢复都要求检查点内有 `complete.json` 并核对训练状态文件大小。
旧版已完成的 SFT 可通过 `--init-from-sft` 导入权重。新训练数据划分无法直接续接旧版 GRPO 优化器。

## Modal 试训基线与对照

[旧版 p54fmkvh 系统曲线](https://swanlab.cn/@xlx-misaka/RL-MTC/v1/9dnp7i/runs/p54fmkvh/system)
的 155 个采样点中，显存占用均值 47.35%、最高 48.33%，GPU 使用率均值 79.85%。
该次每步 32 条轨迹。下面的新版基线每步 64 条，不能直接比较单步时间。

2026-12-21 Modal 卷中 `yroo8h9c` 的 63 步 SFT 和 `yrq18pax` 的 50 步 GRPO
使用微批量 1、单图上限 768。两份 `logging.jsonl` 的 Swift 预留显存峰值分别为
15.27 和 15.43 GiB。GRPO 的 `step_time` 全程平均 64.66 秒，第 6–50 步平均 64.79 秒。
400 组中 252 组全对、81 组全错、67 组有效，10 步没有组内奖励差异。
末步累计每小时 73.71 个有效组。训练奖励无法证明验证集提升。

1. 先跑新默认配置的 smoke，再固定同一份 SFT 跑 pilot。比较第 6–50 步耗时、
   `group/effective_per_hour` 和同一批验证题准确率。新批量尚待实卡验证。
2. 若仍频繁出现整步无差异，再单独跑 `--resample`。结合 `group/zero_signal_steps`（累计无差异步数）、
   `group/generated_per_hour`（含重试）和有效组每小时数量判断额外生成是否值得。
   该选项同时切换至单题生成。保持答案奖励和学习率不变，暂不单独奖励工具调用。
3. 查看 `gpu/peak_reserved_ratio` 和 `gpu/peak_allocated_gib`，分别为 PyTorch 峰值预留占比和峰值已分配显存。
   另查 SwanLab 整卡占用，确认长双图样本仍有余量。确认速度和验证集表现后再决定是否跑 full。

## 试跑与预算

1. **2 步 SFT + 4 步 GRPO smoke**。确认加载后的策略与 SFT 适配器在同题贪心解码结果一致，
   检查有无非有限损失、真实双图轨迹和可重载的检查点。
2. **50 步 pilot**。先完成一轮 SFT，再启动 50 步 GRPO。测量第 6–50 步平均墙钟时间和峰值显存，
   覆盖长问题和双图样本。建议留出约 10% 显存余量。若大量组奖励完全相同，先查评分和动作分布。
3. **620 步 full**。独立执行 SFT 和完整 GRPO。若提升不明显，保留 SFT 作为候选结果。

新实验出现显存不足时，先按 4 → 2 → 1 降低微批量。若仍然不足，将单图上限从 896 降至 768，再尝试 `export IMAGE_MAX_TOKEN_NUM=640`，评测时保持相同上限，抽查小字可读性。
如仍然超限，保留错误日志并排查显存占用，不自动改变 LoRA 结构或采样策略。

设 pilot 实测每次更新为 t 秒，正式训练约需 620 × t ÷ 3,600 小时。
例如 60 秒/步约 10.4 小时，120 秒/步约 20.8 小时。另计示范审核、SFT、试跑、存盘和评测。
以上仅为估算，实际吞吐和显存需在目标机器测量。

## 启动与续训

首次试跑和正式训练见[快速训练](../README.md#快速训练)。需要估算训练时长时，单独执行 pilot。

```bash
uv run --locked --extra gpu bash src/train/run.sh pilot
```

每次新实验都从基座开始。每次启动会在 `outputs/<规模>/` 下创建独立目录。
例如，下面这次 pilot 在北京时间 2026 年 12 月 21 日 12:44 启动，使用 4B 模型和 40 GB 显存档。
目录名就是运行名，SwanLab 在其后追加 `-sft` 或 `-grpo`。短 ID 用于区分同一分钟启动的实验。

```text
outputs/pilot/20261221-1244-pilot-ab12/
├── run.json
├── prepared/
├── sft/checkpoint-63/
└── grpo/checkpoint-50/
```

`run.json` 记录启动时间、显存档、完整提交 ID、续训来源和两个阶段的预设名称。
实际启动的阶段以 `sft/` 和 `grpo/` 内的日志为准。各阶段的 `swanlab.json` 记录线上或离线实验信息。
`prepared/` 保存训练输入。检查点保留 `checkpoint-步数` 格式，便于 Swift 恢复训练。
设置 `SWANLAB_EXPERIMENT_NAME=baseline` 后，目录末尾会变为 `-baseline-ab12`。
标签只保留字母、数字、下划线和连字符，最长 32 个字符，目录和 SwanLab 共用清洗后的标签。
模型、显存档位、微批量、生成批量、示范隔离、重采样和续训来源均可在 `run.json` 中查看。

人工导出的分析表建议放在 `outputs/reports/`，文件名使用实验名加内容描述，
例如 `<运行名>-grpo-step-metrics.csv` 和 `<运行名>-grpo-sampled-answers.csv`。
训练前生成的示范仍放在 `outputs/demo-review/`。

阶段交接由启动器自动完成。
若任务被中断，传入同一规模下的 `--resume`。未完成的 SFT 会先恢复，再启动 GRPO。
传入已完成的 SFT 末步可直接执行交接。传入 GRPO 断点则检查原始 SFT 目录、摘要和参数后恢复。
不要移动父目录。续训时会校验示范、视觉工具和奖励插件的文件摘要，旧版源码生成的检查点可能无法直接续训。早期单阶段实验仅供评测。

```bash
uv run --locked --extra gpu bash src/train/run.sh full \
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
网络不可用时请提前设置 `SWANLAB_MODE=offline`，在线初始化失败会尝试离线记录。
离线初始化也失败时，`summary.json` 中的 `swanlab_mode` 为 `jsonl`，仅保留本地日志，无法用 `swanlab sync` 补传。
若 `swanlab_log_failed` 为 1，请对照本地日志检查线上缺失的步数。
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

终端只展示当前步骤实际返回的字段。SwanLab 使用 `global_step` 为横轴，数值指标归入 `train/*`、`group/*` 和 `tool/*`。
`src/train/monitor.py` 通过自定义回调上报指标、实验配置和摘要。
保留 `--report_to none` 以避免重复上报和自动上传问答表格。
逐题生成结果、图片、权重和独立评估文件保留在本地。
在 READY 显示的目录中，`logging.jsonl` 保存逐步日志，
`summary.json` 保存正常结束时各指标的最近有效值及实验 ID（如有）。

训练完成后，按[评测指南](evaluation.md)选择检查点并比较三组模型。

## 本地 CPU 检查

Linux x86_64 支持全部依赖组，Windows AMD64 支持基础环境、`hub` 和 `modal`。
Windows 本地可直接运行 `uv sync --locked --extra modal` 提交 Modal 任务。
Windows 离线测试可运行 `test_vtool`、`test_collab`、`test_resume` 与 `test_modal_app`。
完整的 `cpu` / `gpu` 训练框架预检需在 Linux x86_64 或 WSL2 中运行。
`cpu_step` 使用随机初始化的小模型检查 LoRA 梯度更新，不产出正式适配器。
权重、轨迹和梯度检查需要先准备 4B 模型目录。

```bash
uv sync --locked --extra cpu --extra modal
uv run --locked --extra cpu --extra modal python -m src.tests.test_vtool
uv run --locked --extra cpu --extra modal python -m unittest \
  src.tests.test_profiles src.tests.test_collab src.tests.test_resume \
  src.tests.test_modal_app src.tests.test_integrity
uv run --locked --extra cpu --extra modal python -m src.tests.test_monitor
uv run --locked --extra cpu --extra modal python -m src.tests.check_weights
uv run --locked --extra cpu --extra modal python -m src.tests.check --swift
uv run --locked --extra cpu --extra modal python -m src.tests.test_turn
uv run --locked --extra cpu --extra modal python -m src.tests.cpu_step
```

## 重新打包

准备好 `data/vtool/` 后，在根目录执行。套件包含代码、文档、锁文件和可直接解压的数据包。
模型权重、虚拟环境、训练输出与密钥不随包分发。
Modal 与 AutoDL 使用 [运行文件清单](../src/prep/sources.py)，新增脚本时同步更新它。
包内 `manifest.json` 记录项目版本、Git 提交、工作区修改状态和文件摘要。
`--check` 比对当前源码与套件。数据更新后重新打包即可。

```bash
uv run --no-project --python 3.11 python src/prep/kit.py
uv run --no-project --python 3.11 python src/prep/kit.py --check
(cd dist && sha256sum -c rlmtc-kit.tar.sha256)
```
