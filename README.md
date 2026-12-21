# RL-MTC

仓配智核 · 基于强化学习的视觉工具规划与双模型核单实验

[快速训练](#快速训练) · [配置](#单卡配置) · [监控与恢复](#监控与恢复) ·
[评测](#评估结果) · [开发指南](#开发指南) · [参考项目](#数据与参考项目)

RL-MTC 使用 ReFocus 图表与表格问答训练 [Qwen3-VL-4B-Instruct][planner] 选择视觉工具。
训练仅更新 4B 的 LoRA 参数。协同评测时，冻结的 [Qwen3-VL-8B-Instruct][model] 根据原图和证据图独立回答。

| 训练框架 | 默认硬件 | 训练方法 | 日志 |
| --- | --- | --- | --- |
| Python 3.11 · ms-swift 4.6.2 | 1 × 48 GB | SFT → GRPO · LoRA | 终端 · SwanLab |

## 快速训练

项目统一使用 [4B 单卡两阶段训练](docs/4b-training.md)。每次新实验自动生成示范，完成 SFT 后，
校验并加载同一份 LoRA 进入 GRPO。自租 GPU 和 Modal 二选一，均在项目根目录用 Bash 和 uv 执行。
先运行 `smoke`，确认两个阶段均有 `[SAVE]` 和 `[DONE]`。正式训练把 `smoke` 改为 `full`。

### 自租 GPU / AutoDL

默认使用单张 48 GB GPU（如 RTX 6000 Ada），每图最多 896 个视觉 token。
需要 Linux x86_64、curl、支持 BF16 的 GPU 和兼容 CUDA 12.8 版 PyTorch 的驱动。
建议预留 100 GB 磁盘空间。

首次运行时准备数据和权重。已有[解压好的 AutoDL 套件](#autodl-套件)可跳过前两行。已有 4B 权重可跳过下载。

```bash
uv run --locked python prep/fetch.py
uv run --locked python prep/build.py
uv run --locked --extra gpu python train/download_4b.py
uv run --locked --extra gpu swanlab login
```

完成准备后，启动单卡试训。

```bash
SWANLAB_MODE=online uv run --locked --extra gpu bash train/run.sh smoke
```

### Modal

在 Modal 控制台创建名为 `swanlab-secret` 的 Secret，保存 `SWANLAB_API_KEY`。
数据与权重存放在持久卷 `rlmtc-state` 中。训练按实际 GPU 用量计费。

首次运行时登录 Modal，并将数据和模型下载到持久卷。

```bash
uv run --locked --extra modal modal setup
uv run --locked --extra modal modal run modal_app.py --task prep
uv run --locked --extra modal modal run modal_app.py --task download --models 4b
```

提交单张 L40S 的试训任务。

```bash
uv run --locked --extra modal modal run modal_app.py --task train \
  --stage smoke --gpu L40S --swanlab-secret swanlab-secret
```

已有本地数据和权重时，可直接上传到持久卷。详见 [Modal 指南](docs/modal.md)。

### 运行规模

| 命令参数 | SFT 示范 / 更新步数 | GRPO 更新步数 | 用途 |
| --- | --- | ---: | --- |
| `smoke` | 32 / 2 | 4 | 检查两轮工具交互、适配器交接与保存 |
| `pilot` | 最多 1,000 / 63 | 50 | 测量显存和耗时 |
| `full` | 最多 1,000 / 63 | 625 | 正式训练 |

三种规模共用同一条流水线。每次新实验独立从基座开始。无 GPU 时可预览两条 Swift 命令。

```bash
uv run --no-project --python 3.11 bash train/run.sh smoke --dry-run
```

## 单卡配置

| GPU | 单图视觉 token | 引擎 | SFT / GRPO 梯度累积 |
| --- | ---: | --- | --- |
| A100 40 GB | 768 | Transformers | 16 / 32 |
| RTX A6000、RTX 6000 Ada、L40S 48 GB | 896 | Transformers | 16 / 32 |

默认选择第一张可见卡并自动检测显存。用 `--gpus 1` 指定单张卡，`--memory 40` 可手动降档。
两档都冻结视觉编码器与连接层，仅更新语言层 LoRA（rank 32、alpha 64）。
SFT 学习率 2e-5，训练一轮。GRPO 学习率 5e-6，每题采样 4 条，每次更新约 8 题。
详见 [配置文件](train/profiles.json) 和 [训练指南](docs/training.md)。

```bash
# 单卡正式训练，登录 SwanLab 后自动在线记录
uv run --locked --extra gpu bash train/run.sh full
```

## 监控与恢复

终端 `[INIT]` 显示实验根目录，`[READY]` 和 `[SAVE]` 分别显示当前阶段目录和检查点。
两个阶段独立记录日志，正式训练的目录示例如下。

```text
outputs/full/4b-1x48-<运行 ID>/
├── prepared/                 # 示范清单、编辑图、SFT 与 GRPO 数据
├── sft/
│   └── checkpoint-63/        # 1,000 条示范时的最终 SFT 适配器
└── grpo/
    ├── profile.json          # 基座、数据、父适配器摘要与参数
    ├── logging.jsonl
    ├── swanlog/
    ├── checkpoint-*/
    └── summary.json
```

主进程将配置和数值指标同步到 SwanLab 的 `RL-MTC` 项目。未检测到凭据时默认离线记录。
可设置 `SWANLAB_MODE=offline` 或 `SWANLAB_MODE=disabled`。图片、逐题回答和权重保留在本地。
离线补传及继续同一在线实验见 [SwanLab 说明](docs/training.md#训练监控)。

- `reward` 是采样回答的平均奖励。判断泛化效果请看独立评估。
- `tools` 是执行了合法编辑的比例。判断工具是否有帮助，需要对比准确率及耗时。
- `frac_reward_zero_std` 长期偏高，表示很多题的多个回答得分相同，可抽查输出和评分规则。

SwanLab 中的 `tool/box_rate`、`tool/highlight_rate` 和 `tool/keep_rate` 按全部轨迹计算。
`tool/valid_rate` 是已执行工具数占可识别请求数的比例。
未执行且含有 `"tool"` 的输出按疑似非法请求统计，完全无法识别的请求可能漏计。
`tool/direct_accuracy` 与 `tool/edited_accuracy` 分别记录两类训练回答的正确率。
题目难度可能不同，判断工具收益仍需配对评测。

续训必须使用相同规模、显存档位与数据，保留父 SFT 目录。只接受此流水线生成的检查点。
将下方路径替换为日志中的实际路径。恢复过程写入新的实验目录。

```bash
uv run --locked --extra gpu bash train/run.sh full \
  --resume outputs/full/实际运行目录/grpo/checkpoint-50
```

## 数据与环境

### AutoDL 套件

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

### 数据划分

| 数据划分 | 题数 | 用途 |
| --- | ---: | --- |
| `smoke_32` | 32 | 训练池前 32 题，检查完整流程 |
| `pilot_5000` | 5,000 | 计时和正式训练共用，含采样重复项时按记录计数 |
| `chart_val` | 813 | 验证、分析错例和选择检查点 |
| `chart_test` | 826 | 报告图表成绩 |
| `table_test` | 304 | 报告表格成绩 |

当前 AutoDL 套件包含 4,650 条图表题和 350 条表格题。
构建时不额外重复表格样本。SFT 从同一训练池选取示范，不能将两阶段样本数直接相加。
示范由规则生成，建议先[抽查工具选区](docs/training.md#检查示范)。

训练池按图片文件哈希排除了与三份评估集重合的图片，未做视觉近重复检测。
`full` 指跑完这 5,000 题的训练计划。完整上游划分与抽样方法见 [数据说明](docs/data.md)。

### 训练前检查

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

## 评估结果

### 按验证集选择检查点

训练结束后单独运行，避免训练与验证争用显存。把 `run` 换成 GRPO 的 `[READY]` 目录。
用训练时的基座，在现存检查点中评估步数为 100 的倍数及最后一步的适配器。

```bash
run=/实际路径/实验目录/grpo
uv run --locked --extra gpu python -m train.validate \
  --run "$run" --model models/Qwen3-VL-4B-Instruct \
  --interval 100 --limit 64
```

`[BEST]` 打印准确率最高的路径，同分取较早一步。
结果在 `$run/validation/chart_val-64/summary.json`，只记录路径，不复制权重。
重复执行会复用同配置的结果。正式选点建议用 `--limit 0` 跑完整验证集。
此处评估单模型读图能力，最终协同效果请另做三组对照。

### 协同评测

此时再准备冻结的 8B。已有完整权重时执行以下校验。若尚未下载，将第一条命令的
`--verify` 改为 `--workers 8`，下载器会按[模型清单](train/model_manifest.json)校验。

```bash
uv run --locked --extra gpu python train/model.py --verify
uv run --locked --extra gpu python -m tests.check_weights --model models/Qwen3-VL-8B-Instruct
```

将 `ADAPTER` 替换为 4B 训练保存的检查点。先在 64 条验证题上检查，再用完整验证集选点。
省略 `--adapter` 可在训练前测两组基线。评测在单卡上依次加载模型。

```bash
ADAPTER=/实际路径/4B实验/grpo/checkpoint-625
uv run --locked --extra gpu python train/eval_collab.py \
  --split chart_val --limit 64 --adapter "$ADAPTER" --out outputs/collab/val64
```

| 结果文件 | 如何阅读 |
| --- | --- |
| `direct.jsonl` | 8B 只看原图 |
| `base.jsonl` | 4B 基座决定是否编辑，再由 8B 回答 |
| `rl.jsonl` | 4B 加载 LoRA 后决定是否编辑，再由 8B 回答 |
| `summary.json` | 各组指标和配对差值，优先看 `base_to_rl` |

8B 只看问题、原图和可选的聚焦证据，不接收 4B 的答案。
未选合法工具时复用 8B 直答。详细协议见 [协同实验](docs/collaboration.md)。

**中断后继续**可在原评测命令末尾加 `--resume`。协同评测逐题缓存规划和读数，
按缺失部分续跑。两种评测都会检查配置、数据清单和已完成题号。
换模型、改样本数或旧输出缺少配置时，请使用新输出路径。

### 单模型评测

这里单独评测 4B，便于判断工具训练对它自身的影响。最终以协同评测的结果判断 8B 是否受益。

先用相同的 64 道验证题跑三组对照。以下示例沿用 48 GB 档的 896 个图像 token。
换档时按 `profile.json` 调整整个对照实验的图像上限。评估只需要一张卡。
`eval.py` 支持 `--batch-size`、`--resume` 断点续评、`--max-new-tokens`（默认 512）
和 `--image-tokens`（别名 `--image-max-tokens`）。
未使用 `--resume` 时每个输出文件只能新建一次，重复实验请换目录。

```bash
SFT=/实际路径/4B实验/sft/checkpoint-63
ADAPTER=/实际路径/4B实验/grpo/checkpoint-625
export IMAGE_MAX_TOKEN_NUM=896
out=outputs/val64
uv run --locked --extra gpu python train/eval.py --split chart_val \
  --limit 64 --adapter "$SFT" --out "$out/sft.jsonl"
uv run --locked --extra gpu python train/eval.py --split chart_val \
  --limit 64 --out "$out/base_tools.jsonl"
uv run --locked --extra gpu python train/eval.py --split chart_val \
  --limit 64 --adapter "$ADAPTER" --out "$out/rl_tools.jsonl"
uv run --locked --extra gpu python train/compare.py \
  "$out/sft.jsonl" "$out/rl_tools.jsonl"
unset IMAGE_MAX_TOKEN_NUM
```

固定工具提示和图像上限。比较基座与 SFT 可评估冷启动效果，比较 SFT 与最终适配器可评估 GRPO 的增益。
`compare.py` 按图片分组做配对重采样，报告准确率差值和 95% 置信区间。
若区间跨过 0，结果仍有不确定性。选定检查点后分别报告图表和表格的准确率、调用率及耗时。
完整命令见 [测试集评估](docs/training.md#测试集评估)。

## 工作原理

例如，问题是“表中三月的发货量是多少？”如果表格拥挤，模型可以先突出显示标为 `R3` 的三月行。
以下是一次示意交互，数值仅用于解释流程。

```text
输入      原图 + 问题 + 区域标签（R2 二月、R3 三月、R4 四月……）
第一轮    {"tool":"highlight","ids":["R3"]}
工具      根据 R3 的像素坐标生成高亮图，保留原图
第二轮    <answer>128</answer>
评分      标准答案为 128，奖励为 1
```

模型也可以第一轮直接给出答案。每题最多执行一次工具，工具只接受预定义 JSON（也容忍 fenced 代码块或简短前导文字），
不执行模型生成的代码。每次选择同一类的 1–8 个不重复区域，表格用行 `R`、列 `C`（新版以列表保留同名行列框），
图表用 `X`、`Y`。没有有效区域时只提供直接回答提示。

| 工具 | 操作 | 使用示例 |
| --- | --- | --- |
| `box` | 用红框标出区域 | 定位一列数字 |
| `highlight` | 加半透明色块 | 沿同一行查找数量 |
| `keep` | 遮住同轴未选区域 | 只保留要比较的两行 |

训练时，同一道题采样多个回答，GRPO 根据组内奖励差异更新语言模型的 LoRA 参数。
视觉编码器和连接层冻结，先从示范学习工具协议。评分器只看最终答案，允许在 `<answer>...</answer>` 前写简短推理，
提取最后一个合法标签并支持表格 `"|||"` 多答案无序多重集合匹配，匹配得 1 分，否则得 0 分。
它会统一大小写、空白和数字千分位，保留百分号差异。调用工具本身没有额外奖励。
标准答案仅传给评分器。实现见 [视觉工具](train/vtool.py) 和 [多轮调度与奖励](train/refocus_plugin.py)。

## 仓配取证

仓配原型按 SKU 与规格逐行汇总。发现异常时可按外部给出的可信坐标裁出两侧商品行、数量格或调拨单号，
把原图和证据图交给独立会话复核。程序核对 4B 和 8B 的读数、逐行合计和状态，缺值或冲突时转人工。
[双单核验示例](docs/collaboration.md#仓配双单核验) 说明了输入格式和手动复核条件。
这些函数尚未连接仓库系统，公开图表上的工具收益不能直接推算业务准确率。

## 验证范围

已验证本地数据、4B 和 8B 权重结构、CPU 小模型的 Swift 两阶段交接、模拟双模型交互和 SwanLab 离线记录。
尚未完成真实 GPU 训练或仓单准确率评测。ReFocus 提供标注区域，实际仓单仍需定位模块和独立业务测试集。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `prep/fetch.py`、`prep/build.py` | 下载校验、抽样、构造图片和 JSONL |
| `train/download_4b.py` | 下载并记录 4B 基座版本 |
| `train/model.py` | 下载并校验冻结的 8B 读数器 |
| `train/run.sh`、`train/launch.py` | 检测 GPU、解析配置、启动 ms-swift |
| `train/vtool.py`、`train/refocus_plugin.py` | 构造提示、执行工具、调度第二轮和评分 |
| `train/monitor.py` | 终端输出、本地日志和 SwanLab |
| `train/eval.py`、`train/compare.py` | 贪心解码评估和配对比较 |
| `train/eval_collab.py`、`train/eval_state.py` | 双模型对照、配置检查与断点续评 |
| `modal_app.py`、`docs/modal.md` | Modal 无服务器 GPU 启动入口与使用指南 |
| `train/warehouse.py`、`train/warehouse_prompts.json` | 双单裁剪、盲审提示和规则仲裁 |
| `tests/` | 权重、数据、工具、梯度、日志和配置检查 |
| `docs/` | 训练和数据说明，原项目 PPT 不随 AutoDL 套件分发 |
| `data/raw/`、`data/vtool/` | 原始文件和统一格式的数据集 |
| `train/demos.py` | 从现有训练题构造单图和双图示范 |
| `outputs/<规模>/<运行目录>/prepared/` | 启动时按当前机器路径重新生成的训练输入 |
| `dist/` | 本地打包的 AutoDL 套件与校验文件 |

## 开发指南

### 本地 CPU 检查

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

### 重新打包

准备好 `data/vtool/` 后，在根目录执行。套件包含代码、文档、锁文件和可直接解压的数据包。
模型权重、虚拟环境、训练输出与密钥不随包分发。
Modal 与 AutoDL 使用 [运行文件清单](prep/sources.py)，新增脚本时同步更新它。
包内 `manifest.json` 记录项目版本、Git 提交、工作区修改状态和文件摘要。
`--check` 比对当前源码与套件。若更换了原始数据，请先重新生成内层数据包。

```bash
uv run --no-project --python 3.11 python prep/package.py
uv run --no-project --python 3.11 python prep/kit.py
uv run --no-project --python 3.11 python prep/kit.py --check
(cd dist && sha256sum -c rlmtc-kit.tar.sha256)
```

## 数据与参考项目

- [Qwen3-VL-4B-Instruct][planner] 提供视觉工具规划基座。
- [Qwen3-VL-8B-Instruct][model] 提供冻结的读数器。
- [VTool-R1][vtool] 和 [training-v2][training] 提供视觉工具训练的参考实现。
- [VTOOL/Refocus_Chart][chart] 和 [ReFocus/ReFocus_Data][refocus] 提供公开数据。
- [assignment5-alignment][alignment] 提供训练日志和实验记录的设计参考。

本项目使用受限 JSON 工具、抽样训练池和规则评分。与上游论文比较时需说明这些差异，
并遵守各模型及数据集的许可和引用要求。

[planner]: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
[model]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
[vtool]: https://github.com/VTool-R1/VTool-R1
[training]: https://github.com/VTool-R1/training-v2
[chart]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[refocus]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[alignment]: https://github.com/xlx-misaka/assignment5-alignment
