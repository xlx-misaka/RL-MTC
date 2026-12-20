# RL-MTC · 仓配智核视觉工具训练与评测

面对一张拥挤的表格，模型能否先找对行列，再读对数字？RL-MTC 用公开的 ReFocus 图表和表格问答
训练 Qwen3-VL，比较直接读图、未经训练的工具选择和强化学习后的工具选择。

| 想验证的问题 | 训练对象 | 最终回答 | 入口 |
| --- | --- | --- | --- |
| 4B 能否帮 8B 找对证据 | 4B LoRA | 固定的 8B | [协同实验](#协同评测) |
| 同一模型能否学会自己调用工具 | 8B LoRA | 8B 自答 | [单模型评测](#单模型评测) |
| 如何复核两张仓单的数量差异 | 无需训练 | 规则比对 | [仓配示例](#仓配取证) |

**第一次使用**建议先[预览命令](#快速开始)，准备数据和权重后跑 4 步 `smoke`。
本文主线是 4B 规划和 8B 读数。已有 8B 的用户可以跳过 4B 下载，按单模型路线运行。
未指定 `--model` 或 `MODEL` 时，训练入口仍默认使用 8B。

**验证范围**包括本地数据、8B 权重结构、CPU 小模型更新、模拟双模型交互和 W&B 离线记录。
尚无真实 GPU 训练和仓单准确率结果。ReFocus 使用标注好的区域，业务系统仍需提供单据定位与真实样本。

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
若准备使用 **Modal 无服务器 GPU** 运行，直接查看 [Modal 运行指南](docs/modal.md)。

```bash
uv run --no-project --python 3.11 bash train/run.sh smoke \
  --model models/Qwen3-VL-4B-Instruct --gpus 0,1 --memory 40 \
  --strategy economy --dry-run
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
| `pilot_5000` | 5,000 | 计时和正式训练共用，含采样重复项时按记录计数 |
| `chart_val` | 813 | 验证、分析错例和选择检查点 |
| `chart_test` | 826 | 报告图表成绩 |
| `table_test` | 304 | 报告表格成绩 |

当前 AutoDL 套件包含 4,650 条图表题和 350 条表格题。
用当前源码默认参数 `--table-repeat 3` 在同一批原始数据上重建得到 3,950 条图表题和
1,050 条表格记录，后者包含重复采样。不要混用两版结果。以 `tests.check` 打印的实际分布为准。

训练池按图片文件哈希排除了与三份评估集重合的图片，未做视觉近重复检测。
`full` 指跑完这 5,000 题的训练计划。完整上游划分与抽样方法见 [数据说明](docs/data.md)。

### 第二步：安装环境并校验模型

两条路线都需要 8B，协同路线的 8B 保持冻结。下载器按 [模型清单](train/model_manifest.json) 固定版本并校验文件。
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

协同路线还需准备 [Qwen3-VL-4B-Instruct][planner]。已下载可跳过第一条命令。
结构检查支持单文件和分片权重。训练仅需 4B，8B 可在协同评测前准备。

```bash
uv run --locked --extra gpu hf download Qwen/Qwen3-VL-4B-Instruct \
  --local-dir models/Qwen3-VL-4B-Instruct
uv run --locked --extra gpu python -m tests.check_weights \
  --model models/Qwen3-VL-4B-Instruct
MODEL=models/Qwen3-VL-4B-Instruct uv run --locked --extra gpu python -m tests.test_turn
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

Transformers 复用训练模型生成回答。40/48 GB 档默认用 Transformers 保障 8B 安全；
训练 4B 时（如单卡 A6000 48GB）可显式传 `--engine vllm`（并按需设 `IMAGE_MAX_TOKEN_NUM=1152`）加速采样。
大显存档也可加 `--engine transformers` 减少常驻显存。
以上为待实测预设，实际占用还受图片大小、序列长度和其他进程影响。

| `--strategy` | 每题采样 | LoRA 秩 / alpha | 适用场景 |
| --- | ---: | --- | --- |
| `grpo` | 4 | 32 / 64 | 默认基线 |
| `grpo8` | 8 | 32 / 64 | 降低二值奖励组内全对/全错零方差比例（推荐 4B） |
| `economy` | 2 | 16 / 32 | 降低采样开销，观察组内奖励是否缺少差异 |
| `dr_grpo` | 4 | 32 / 64 | 固定长度归一化损失，关闭奖励标准差缩放 |

默认学习率为 `5e-6`，KL 系数为 `0.01`，每轮最多生成 512 个 token，`save_total_limit=12`，并显式传入 `--system ""` 对齐评测。
每次更新约 8 道题，卡数改变时自动调整梯度累积。配置集中在 [profiles.json](train/profiles.json)。
更多参数和预算计算见 [训练指南](docs/training.md)。

## 运行训练

以下用两张 A100 40GB 训练 4B。训练 8B 时将 `model` 改为 `models/Qwen3-VL-8B-Instruct`。
使用单张 RTX PRO 6000 96GB 时改用 `--gpus 0 --strategy grpo`。
同一 Bash 会话中复用 `opts`。命令行 `--model` 优先于环境变量 `MODEL`。

```bash
# 希望在线同步时先登录。密钥仅在提示中输入。
uv run --locked --extra gpu wandb login

model=models/Qwen3-VL-4B-Instruct
opts=(--model "$model" --gpus 0,1 --strategy economy)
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
outputs/full/Qwen3-VL-4B-Instruct-economy-2x40-transformers/<运行目录>/
├── profile.json       硬件、策略、批次、图像上限、数据与工具代码摘要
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

新实验会记录输入 JSONL 和视觉工具源码的 SHA-256，续训发现不一致会停止。
旧检查点缺少记录时会提示无法完整校验。断点续训时保持原模型、阶段、卡数、显存档和策略。将下方路径换成实际保存的检查点。

```bash
RESUME=/实际路径/checkpoint-50 \
  uv run --locked --extra gpu bash train/run.sh full "${opts[@]}"
```

## 评估结果

### 协同评测

将 `ADAPTER` 替换为 4B 训练保存的检查点。先在 64 条验证题上检查，再用完整验证集选点。
省略 `--adapter` 可在训练前测两组基线。评测在单卡上依次加载模型。

```bash
ADAPTER=/实际路径/4B实验/checkpoint-625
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

以下示例单独使用 8B 及其适配器。若使用 4B，请给三条 `eval.py` 命令都加上
`--model models/Qwen3-VL-4B-Instruct`，同时使用 4B 的检查点。

先用相同的 64 道验证题跑三组对照。以下示例沿用 40 GB 档的 768 个图像 token。
换档时按 `profile.json` 调整整个对照实验的图像上限。评估只需要一张卡。
`eval.py` 支持 `--batch-size`、`--resume` 断点续评、`--max-new-tokens`（默认 512）
和 `--image-tokens`（别名 `--image-max-tokens`）。
未使用 `--resume` 时每个输出文件只能新建一次，重复实验请换目录。

```bash
ADAPTER=/实际路径/8B实验/checkpoint-625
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

## 仓配取证

仓配原型按 SKU 与规格逐行汇总。发现异常时可按外部给出的可信坐标裁出两侧商品行、数量格或调拨单号，
把原图和证据图交给独立会话复核。程序核对 4B 和 8B 的读数、逐行合计和状态，缺值或冲突时转人工。
[双单核验示例](docs/collaboration.md#仓配双单核验) 说明了输入格式和手动复核条件。
这些函数尚未连接仓库系统，公开图表上的工具收益不能直接推算业务准确率。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `prep/fetch.py`、`prep/build.py` | 下载校验、抽样、构造图片和 JSONL |
| `train/model.py` | 下载并校验固定版本的模型 |
| `train/run.sh`、`train/launch.py` | 检测 GPU、解析配置、启动 ms-swift |
| `train/vtool.py`、`train/refocus_plugin.py` | 构造提示、执行工具、调度第二轮和评分 |
| `train/monitor.py` | 终端输出、本地日志和 W&B |
| `train/eval.py`、`train/compare.py` | 贪心解码评估和配对比较 |
| `train/eval_collab.py`、`train/eval_state.py` | 双模型对照、配置检查与断点续评 |
| `modal_app.py`、`docs/modal.md` | Modal 无服务器 GPU 启动入口与使用指南 |
| `train/warehouse.py`、`train/warehouse_prompts.json` | 双单裁剪、盲审提示和规则仲裁 |
| `tests/` | 权重、数据、工具、梯度、日志和配置检查 |
| `docs/` | 训练和数据说明，原项目 PPT 不随 AutoDL 套件分发 |
| `data/raw/`、`data/vtool/` | 原始文件和统一格式的数据集 |
| `outputs/prepared/` | 启动时按当前机器路径重新生成的训练输入 |
| `dist/` | 本地打包的 AutoDL 套件与校验文件 |

### 本地 CPU 检查

`uv.lock` 同时支持 Linux x86_64（基础 / `cpu` / `gpu` / `hub` / `modal`）与 Windows AMD64（基础 / `hub` / `modal`）。
Windows 本地可直接运行 `uv sync --locked --extra modal` 执行离线测试（`test_vtool`、`test_collab`、`test_resume`、`test_modal_app`）及提交 Modal 任务；
完整的 `cpu` / `gpu` 训练框架预检需在 Linux x86_64 或 WSL2 中运行。
`cpu_step` 使用随机初始化的小模型检查 LoRA 梯度更新，不产出正式适配器。

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m tests.test_vtool
uv run --locked --extra cpu python -m unittest \
  tests.test_profiles tests.test_collab tests.test_resume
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

[planner]: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
[model]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
[vtool]: https://github.com/VTool-R1/VTool-R1
[training]: https://github.com/VTool-R1/training-v2
[chart]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[refocus]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[alignment]: https://github.com/xlx-misaka/assignment5-alignment
