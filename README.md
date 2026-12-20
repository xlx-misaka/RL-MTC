# RL-MTC · 仓配智核的视觉工具调用训练

RL-MTC 研究一个具体问题：面对表格或图表，模型能否判断何时直接作答，何时先标出关键区域再读数？
默认以 [Qwen3-VL-8B-Instruct][model] 为基座，使用 ms-swift、LoRA 和 GRPO
训练模型自主选择视觉工具，产出可加载的 LoRA 适配器、训练记录和逐题评估结果。

**4B 规划 + 8B 读数**也可单独运行。用 `MODEL=models/Qwen3-VL-4B-Instruct`
指定训练基座，通过 `train/eval_collab.py` 比较 8B 直答、4B 基座规划和 4B 训练后规划。
见 [4B 下载、训练、三组评测与仓配盲审](docs/collaboration.md)。

**当前范围**为仓配核单场景中的视觉读表与工具选择实验。训练数据来自公开的 VTool-R1 / ReFocus，
依赖数据集提供的区域标注。真实仓单的区域定位、跨单据匹配、SKU 核验和异常拒答仍需单独实现与验证。
目前完成了 CPU 功能检查、配置解析和 W&B 离线测试，尚无真实 GPU 训练成绩或仓配准确率。

[工作原理](#工作原理) · [快速开始](#快速开始) · [选卡与策略](#选卡与策略) ·
[运行训练](#运行训练) · [监控与恢复](#监控与恢复) · [评估结果](#评估结果) ·
[项目结构](#项目结构)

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
视觉编码器和连接层冻结，跳过 SFT。评分器只看最终答案，允许在 `<answer>...</answer>` 前写简短推理，
提取最后一个合法标签并支持表格 `"|||"` 多答案无序多重集合匹配，匹配得 1 分，否则得 0 分。
它会统一大小写、空白和数字千分位，保留百分号差异。调用工具本身没有额外奖励。
标准答案仅传给评分器。实现见 [视觉工具](train/vtool.py) 和 [多轮调度与奖励](train/refocus_plugin.py)。

## 快速开始

命令使用 Bash。除解压步骤外，都在项目根目录运行。训练环境为 Linux x86_64、Python 3.11、
uv、curl，以及支持硬件 BF16 和 CUDA 12.8 版 PyTorch 的 NVIDIA 环境（Turing 如 RTX 2080 Ti 不支持）。
建议预留至少 100 GB 空闲磁盘。
CPU 和 GPU 依赖组互斥，请按机器选择其一。

**只想看训练配置**时，在有 Python 3.11 的机器运行下面的预览即可。无需下载数据和权重，也不占用 GPU。

```bash
uv run --no-project --python 3.11 bash train/run.sh smoke \
  --gpus 0,1 --memory 40 --strategy economy --dry-run
```

### 第一步：准备数据

根据手头文件选择一种方式。已有 `data/vtool/pilot_5000.jsonl` 和配套图片时可直接进入第二步。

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

**从源码仓库开始**时，Git 中没有大文件。在项目根目录下载并构建数据。

```bash
uv run --locked python prep/fetch.py
uv run --locked python prep/build.py
```

| 数据划分 | 题数 | 用途 |
| --- | ---: | --- |
| `smoke_32` | 32 | 训练池前 32 题，检查完整流程 |
| `pilot_5000` | 5,000 | 4,650 道图表题和 350 道表格题，计时和正式训练共用 |
| `chart_val` | 813 | 验证、分析错例和选择检查点 |
| `chart_test` | 826 | 报告图表成绩 |
| `table_test` | 304 | 报告表格成绩 |

训练池按图片文件哈希排除了与三份评估集重合的图片，未做视觉近重复检测。
`full` 指跑完这 5,000 题的训练计划。完整上游划分与抽样方法见 [数据说明](docs/data.md)。

### 第二步：安装环境并校验模型

在训练机运行以下命令。下载器按 [模型清单](train/model_manifest.json) 固定版本并校验文件。
若已复制整个模型目录到 `models/Qwen3-VL-8B-Instruct/`，可将下载命令换成
`uv run --locked --extra gpu python train/model.py --verify`。

```bash
uv sync --locked --extra gpu
uv pip check
nvidia-smi
uv run --locked --extra gpu python train/model.py --workers 8
uv run --locked --extra gpu python -m tests.check_weights
uv run --locked --extra gpu python -m tests.check --swift
uv run --locked --extra gpu python -m tests.test_turn
```

## 选卡与策略

先选卡，再选训练策略。启动时按所选卡中最小的总显存决定档位。
默认沿用 `CUDA_VISIBLE_DEVICES`，未设置时使用 0 号卡。`--gpus` 可指定 1、2、4 或 8 张卡。
多卡使用单机 DDP，每卡保留完整训练模型。两张 A100 40GB 仍按每卡 40GB 配置。

| 每卡显存 | 默认生成引擎 | 每图 token 上限 | 建议起点 |
| --- | --- | ---: | --- |
| 40 GB | Transformers | 768 | A100 40GB，先试 economy |
| 48 GB | Transformers | 896 | RTX 6000 Ada，先试 economy |
| 80 GB | vLLM colocate | 1,152 | A100 80GB，先试 grpo |
| 96 GB | vLLM colocate | 1,152 | RTX PRO 6000，先试 grpo |

Transformers 复用训练模型生成回答。大显存档也可加 `--engine transformers` 减少常驻显存。
以上为待实测预设，实际占用还受图片大小、序列长度和其他进程影响。

| `--strategy` | 每题采样 | LoRA 秩 / alpha | 适用场景 |
| --- | ---: | --- | --- |
| `grpo` | 4 | 32 / 64 | 默认基线 |
| `economy` | 2 | 16 / 32 | 降低采样开销，观察组内奖励是否缺少差异 |
| `dr_grpo` | 4 | 32 / 64 | 固定长度归一化损失，关闭奖励标准差缩放 |

默认学习率为 `5e-6`，KL 系数为 `0.01`，每轮最多生成 512 个 token，并显式传入 `--system ""` 对齐评测。
每次更新约 8 道题，卡数改变时自动调整梯度累积。配置集中在 [profiles.json](train/profiles.json)。
更多参数和预算计算见 [训练指南](docs/training.md)。

## 运行训练

以下以两张 A100 40GB 为例。若使用单张 RTX PRO 6000 96GB，可将数组改为
`opts=(--gpus 0 --strategy grpo)`。在同一 Bash 会话中依次执行，换终端后重新定义 `opts`。

```bash
# 希望在线同步时先登录。密钥仅在提示中输入。
uv run --locked --extra gpu wandb login

opts=(--gpus 0,1 --strategy economy)
uv run --locked --extra gpu bash train/run.sh smoke "${opts[@]}"
```

| 阶段 | 更新步数 | 保存间隔 | 进入下一阶段前检查 |
| --- | ---: | ---: | --- |
| `smoke` | 4 | 4 | 损失有限、有真实工具返回图、检查点可加载 |
| `pilot` | 50 | 25 | 记录稳定阶段的秒数、峰值显存和费用 |
| `full` | 625 | 50 | 用验证集选点，再跑两份测试集 |

`pilot` 是可选的计时实验。用第 6–50 步平均耗时乘以 625，可粗估正式训练时间。
正式训练默认从基座重新开始，避免沿用计时实验的学习率进度。

```bash
uv run --locked --extra gpu bash train/run.sh pilot "${opts[@]}"
# 确认预算后再执行
uv run --locked --extra gpu bash train/run.sh full "${opts[@]}"
```

## 监控与恢复

终端的 `[READY]` 显示本次运行目录，`[TRAIN]` 显示进度、奖励、工具调用率、损失和预计剩余时间，
`[SAVE]` 显示检查点路径。默认保留最近 4 个检查点。双卡示例的目录结构如下。

```text
outputs/full/economy-2x40-transformers/<运行目录>/
├── profile.json       硬件、策略、批次和图像上限
├── logging.jsonl      逐步训练指标
├── checkpoint-*/      LoRA 适配器和恢复训练所需状态
└── summary.json       正常结束时各指标的最近有效值
```

主进程将配置和数值指标同步到 W&B 的 `RL-MTC` 项目。未检测到凭据时默认离线记录。
可设置 `WANDB_MODE=offline` 或 `WANDB_MODE=disabled`。图片、逐题回答和权重保留在本地。
离线补传及继续同一在线实验见 [W&B 说明](docs/training.md#训练监控)。

- `reward` 是采样回答的平均奖励。判断泛化效果请看独立评估。
- `tools` 是执行了合法编辑的比例。判断工具是否有帮助，需要对比准确率及耗时。
- `frac_reward_zero_std` 长期偏高，表示很多题的多个回答得分相同，可抽查输出和评分规则。

断点续训时保持原阶段、卡数、显存档和策略。将下方路径换成实际保存的检查点。

```bash
RESUME=/实际路径/checkpoint-50 \
  uv run --locked --extra gpu bash train/run.sh full "${opts[@]}"
```

## 评估结果

先用相同的 64 道验证题跑三组对照。以下示例沿用 40 GB 档的 768 个图像 token。
换档时按 `profile.json` 调整整个对照实验的图像上限。评估只需要一张卡。
`eval.py` 支持 `--batch-size`、`--resume` 断点续评、`--max-new-tokens`（默认 512）
和 `--image-tokens`（别名 `--image-max-tokens`）。
未使用 `--resume` 时每个输出文件只能新建一次，重复实验请换目录。

```bash
ADAPTER=/实际路径/checkpoint-625
export IMAGE_MAX_TOKEN_NUM=768
out=outputs/val64
uv run --locked --extra gpu python train/eval.py --split chart_val \
  --limit 64 --direct --out "$out/direct.jsonl"
uv run --locked --extra gpu python train/eval.py --split chart_val \
  --limit 64 --out "$out/base_tools.jsonl"
uv run --locked --extra gpu python train/eval.py --split chart_val \
  --limit 64 --adapter "$ADAPTER" --out "$out/rl_tools.jsonl"
uv run --locked --extra gpu python train/compare.py \
  "$out/base_tools.jsonl" "$out/rl_tools.jsonl"
unset IMAGE_MAX_TOKEN_NUM
```

基座直答与基座带工具的差异包含区域标签提示的影响。基座带工具与 LoRA 带工具的差异更适合衡量后训练收益。
`compare.py` 按图片分组做配对重采样，报告准确率差值和 95% 置信区间。
若区间跨过 0，结果仍有不确定性。选定检查点后分别报告图表和表格的准确率、调用率及耗时。
完整命令见 [测试集评估](docs/training.md#d-评估与交付)。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `prep/fetch.py`、`prep/build.py` | 下载校验、抽样、构造图片和 JSONL |
| `train/model.py` | 下载并校验固定版本的模型 |
| `train/run.sh`、`train/launch.py` | 检测 GPU、解析配置、启动 ms-swift |
| `train/vtool.py`、`train/refocus_plugin.py` | 构造提示、执行工具、调度第二轮和评分 |
| `train/monitor.py` | 终端输出、本地日志和 W&B |
| `train/eval.py`、`train/compare.py` | 贪心解码评估和配对比较 |
| `tests/` | 权重、数据、工具、梯度、日志和配置检查 |
| `docs/` | 训练和数据说明，原项目 PPT 不随 AutoDL 套件分发 |
| `data/raw/`、`data/vtool/` | 原始文件和统一格式的数据集 |
| `outputs/prepared/` | 启动时按当前机器路径重新生成的训练输入 |
| `dist/` | 本地打包的 AutoDL 套件与校验文件 |

### 本地 CPU 检查

在独立的 CPU 环境运行。`uv.lock` 仅锁定 Linux x86_64。
Windows 本地请使用 WSL2/Linux，或直接运行 `python -m tests.test_vtool` 验证工具与评分逻辑。
配置、监控和 `test_vtool` 检查无需权重。其余检查建议先准备好数据及模型目录。
`cpu_step` 使用随机初始化的小模型检查 LoRA 梯度更新，不产出正式适配器。

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m tests.test_vtool
uv run --locked --extra cpu python -m unittest tests.test_profiles tests.test_collab
uv run --locked --extra cpu python -m tests.test_monitor
uv run --locked --extra cpu python -m tests.check_weights
uv run --locked --extra cpu python -m tests.check --swift
uv run --locked --extra cpu python -m tests.test_turn
uv run --locked --extra cpu python -m tests.cpu_step
```

### 重新打包

准备好 `data/vtool/` 后，在根目录执行。套件包含代码、文档、锁文件和可直接解压的数据包。
模型权重、虚拟环境、训练输出与密钥不随包分发。

```bash
uv run --no-project --python 3.11 python prep/package.py
uv run --no-project --python 3.11 python prep/kit.py
(cd dist && sha256sum -c rlmtc-kit.tar.sha256)
```

## 数据与参考项目

- [Qwen3-VL-8B-Instruct][model] 提供基座模型。
- [VTool-R1][vtool] 和 [training-v2][training] 提供视觉工具训练的参考实现。
- [VTOOL/Refocus_Chart][chart] 和 [ReFocus/ReFocus_Data][refocus] 提供公开数据。
- [assignment5-alignment][alignment] 提供训练日志和实验记录的设计参考。

本项目使用受限 JSON 工具、抽样训练池和规则评分。与上游论文比较时需说明这些差异，
并遵守各模型及数据集的许可和引用要求。

[model]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
[vtool]: https://github.com/VTool-R1/VTool-R1
[training]: https://github.com/VTool-R1/training-v2
[chart]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[refocus]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[alignment]: https://github.com/xlx-misaka/assignment5-alignment
