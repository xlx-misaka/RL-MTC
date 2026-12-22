# 单卡 4B 训练操作指南

云端提交见 [Modal](modal.md)。本地使用 Linux x86_64、Bash、uv、curl，建议预留 100 GB 磁盘。
单卡需支持原生 BF16、40/48 GB 显存和 CUDA 12.8 版 PyTorch 驱动。

首次准备数据和权重。已有定稿数据或已解压套件可跳过前两条，已有完整模型可跳过下载。

```bash
uv run --locked python src/prep/fetch.py
uv run --locked python src/prep/build.py
uv run --locked --extra gpu python src/weights/download_4b.py
```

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

新版训练从头运行 SFT。旧的 `--init-from-sft` 会跳过新示范，旧运行的 `--resume` 与新训练池摘要不兼容。

直接查看 `data/vtool/` 下的定稿数据。[来源、筛选和复现方法](data.md) 中列出了各阶段数量。
按行对照 `manifest.jsonl` 的题目、动作和 `sft.jsonl` 的图片路径。建议每个动作抽查 25 条，
至少 23 条应保留单位、列名和比较对象。若定位错误，先复核标注和区域坐标。
训练题只用于诊断，选模型使用留出的验证集。

## 训练规模与显存

| 规模 | SFT 示范 / 更新步数 | GRPO 更新步数 | 用途 |
| --- | --- | ---: | --- |
| `smoke` | 32 / 2 | 4 | 检查工具交互、两阶段交接和保存 |
| `pilot` | 2,000 / 125 | 50 | 测显存和耗时 |
| `full` | 2,000 / 125 | 615 | 在留出验证图片后的 4,920 条训练题上正式训练 |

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
| GRPO 生成引擎 | vLLM colocate | vLLM colocate |
| 每题采样数 / 生成批量 | 8 / 16 | 8 / 16 |
| 每卡微批量 | 4 | 4 |
| SFT / GRPO 梯度累积（pilot、full） | 4 / 16 | 4 / 16 |

默认每次生成两题，每题 8 条。用 `--micro-batch 2` 或 `--micro-batch 1` 可降低显存压力，
这两档均为每批生成 8 条。开启 `--resample` 时所有档位都按单题生成 8 条。
梯度累积按每次更新的样本数自动计算。续训沿用检查点的微批量，指定不一致的值会报错。

两阶段使用 BF16、梯度检查点和语言层 LoRA（rank 32、alpha 64），冻结视觉编码器与连接层。
默认种子 42。完整参数见 [profiles.json](../src/train/profiles.json)。

- **SFT** 学习率 `1e-5`，训练一轮，每次更新 16 条。保存半程和末步。抽查直答、工具选区及最终答案。
- **GRPO** 将 SFT 权重合并到 `sft/merged/` 作为初始策略和参考模型，再训练新 LoRA。
  学习率 `5e-6`，KL 系数 `0.005`。每题采样 8 条，最多编辑一次，每轮最多生成 512 token。
  只按答案正确与否给 1 或 0 分。详见 [阶段交接](architecture.md#grpo-如何接续-sft)。
- **训练量** smoke 每步 32 条，pilot 和 full 每步 64 条，分别每 4、10、50 步及末步保存。
  默认 full 覆盖 4,920 题，每步 8 题，恰好整除，无需补采。若显存不足，先降低微批量，再降低 `IMAGE_MAX_TOKEN_NUM`，评测保持同一上限。

### GRPO 生成引擎

新任务的 SFT 使用 Transformers，GRPO 默认使用 vLLM 0.16.0。GPU 环境通过 `uv sync --locked --extra gpu` 安装。训练和生成共用单卡，vLLM 显存比例为 0.38，最多同时处理 4 个序列，每条允许两张图片。生成批量 16 会分批调度。使用 eager 执行和一级休眠，生成结束后释放部分显存。仅 vLLM 训练进程排除依赖 Qwen3.5 的可选 `swift_uembed` 插件。

在 L40S、每图 768 token、同一份旧版 SFT 合并权重和新版训练集上，两种引擎按相同顺序各跑 16 题、128 条轨迹。以下为集成前的两步测试，未保存检查点。

| 引擎 | 平均 step_time | 含启动和退出 | PyTorch 峰值已分配显存 | 无效动作 |
| --- | ---: | ---: | ---: | ---: |
| Transformers | 80.0 秒 | 187.6 秒 | 18.6 GiB | 6/128 |
| vLLM | 52.9 秒 | 161.6 秒 | 34.1 GiB | 12/128 |

TRL 0.27.2 对 vLLM 0.16.0 有版本支持警告。两步测试只验证了短程运行。长程稳定性、40 GB 实卡余量和验证集收益仍需实测。显存不足或动作异常时，可以用同一份已完成的 SFT 权重加 `--engine transformers --init-from-sft 路径` 启动新实验。

`--resume` 和 Modal 抢占恢复沿用原引擎。旧版 Transformers 检查点不会自动切换到 vLLM。指定与检查点不同的引擎会报错。查看 `run.json` 的 `grpo_engine` 或 `grpo/profile.json` 的 `engine` 可确认实际配置。

### 训练对照选项

本地和 Modal 均支持以下选项。每次只改一项，固定 SFT、图像上限和验证题。

| 参数 | 用途 |
| --- | --- |
| `--grpo-micro-batch 8` | 只增大 GRPO 微批量。默认生成批量仍为 16，pilot 累积从 16 降到 8，每步仍为 64 条轨迹 |
| `--grpo-rank 64` | 只将 GRPO LoRA 从 rank 32、alpha 64 调至 rank 64、alpha 128，保持缩放比。比较同一批验证题 |
| `--pilot-steps 100` | 从 50 步增至 100 步，常规采样从 400 增至 800 个题位，使用原训练池，学习率调度也随总步数变化 |
| `--init-from-sft 路径` | 导入已完成的 SFT 末步权重，保留原 `profile.json`。与 `--resume` 互斥 |
| `--isolate-sft` | pilot/full 排除示范原图上的所有题目，需保留 `prepared/manifest.jsonl`。当前 full 剩 2,827 题，补 5 题后共 354 步 |
| `--resample` | 全对或全错时最多再抽一组，有差异才替换。最多生成两倍轨迹，恢复后重试题目可能重复 |

重采样依赖固定版本的 ms-swift 内部接口，升级后需复测。轨迹中 `selected` 标记是否入选，
`group/retry_count` 统计重试数。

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
   `group/effective_per_hour` 和同一批验证题准确率。完整 Pilot 的效果仍需用验证题确认。
2. 若仍频繁出现整步无差异，再单独跑 `--resample`。结合 `group/zero_signal_steps`（累计无差异步数）、
   `group/generated_per_hour`（含重试）和有效组每小时数量判断额外生成是否值得。
   该选项同时切换至单题生成。保持答案奖励和学习率不变，暂不单独奖励工具调用。
3. 查看 `gpu/peak_reserved_ratio` 和 `gpu/peak_allocated_gib`，分别为 PyTorch 峰值预留占比和峰值已分配显存。
   另查 SwanLab 整卡占用，确认长双图样本仍有余量。确认速度和验证集表现后再决定是否跑 full。

## 启动与续训

按 [快速训练](../README.md#快速训练) 跑 smoke 和 pilot。确认双图反向传播、断点和验证集表现后，
用 `uv run --locked --extra gpu bash src/train/run.sh full` 从头训练。
按 pilot 平均每步秒数 × 615 ÷ 3,600 估算默认 full 的 GRPO 小时数，另计 SFT、保存与评测。

每次启动生成 `outputs/<规模>/<运行名>/`。例如 `outputs/pilot/20261221-1244-pilot-ab12/`。
运行名由北京时间、规模、可选标签和四位短 ID 组成。SwanLab 追加 `-sft` 或 `-grpo`。
本地用 `SWANLAB_EXPERIMENT_NAME` 设置标签，Modal 用 `--swanlab-name`。

| 想做什么 | 运行目录中打开什么 |
| --- | --- |
| 查参数和来源 | `run.json` 记录提交 ID、批量、续训来源和实验名。每阶段的 `profile.json` 记录实际配置 |
| 看结果 | `sft/summary.json`、`grpo/summary.json` 看末步与汇总，`logging.jsonl` 看逐步变化 |
| 查工具调用 | `grpo/trajectories.jsonl` 保存题组、首轮请求、选区、回答和奖励 |
| 查输入 | `prepared/` 保存本次示范清单和输入 JSONL，编辑图共用 `data/vtool/edits/` |
| 续训或评测 | `sft/checkpoint-N/`、`grpo/checkpoint-N/` 和 `sft/merged/`。保留父目录和隐藏的 `.merged.json` |

中断后指定同一规模的完整断点。续训会新建目录，校验 `complete.json`、配置、源码及数据摘要。
SFT 末步可直接交接到 GRPO。已完成的 GRPO 请转到 [评测](evaluation.md)。

```bash
uv run --locked --extra gpu bash src/train/run.sh full --resume outputs/full/实际运行目录/grpo/checkpoint-50
```

## 训练监控

先看 `summary.json` 中的 `global_step` 和 `max_steps`，再查最后的检查点与 `[DONE ]`。
若 SwanLab 仍显示运行中，按 [云端排查步骤](modal.md#swanlab-同步与补传) 核对。

| 指标 | 怎么看 |
| --- | --- |
| `reward`、`tools` | 训练平均奖励、工具调用率。模型效果看留出集准确率 |
| `zero_std`、`group/effective_rate` | 同题全对或全错的比例、同题有对有错的比例 |
| `tool/paired_gain` | 同题有直答和有效编辑时，两者准确率之差（编辑减直答）。结合 `paired_count` 看样本量，不能据此推断因果 |
| `loss`、`kl`、`grad` | GRPO 组内优势可能相互抵消。损失接近零时，结合梯度范数和 KL 判断 |
| `GiB`、`s/it`、`ETA` | 峰值预留显存、平均每步秒数和预计剩余时间 |

本地运行 `uv run --locked --extra gpu swanlab login` 登录，默认项目为 `RL-MTC`。
`SWANLAB_MODE` 可设 `online`、`offline` 或 `disabled`。在线失败会尝试离线，实际模式见摘要。
`jsonl` 表示只有本地日志，无法用 SDK 补传。每次启动默认新建实验，延续原在线实验需在续训时同时设置
`SWANLAB_RUN_ID` 和 `SWANLAB_RUN_RESUME=must`。

```bash
unset SWANLAB_MODE
uv run --locked --extra gpu swanlab sync /实际路径/swanlog/run-xxx
```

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
