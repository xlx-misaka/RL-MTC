# RL-MTC

仓配智核 · 基于强化学习的视觉工具规划与双模型核单实验

[快速训练](#快速训练) · [配置](#选卡与策略) · [监控与恢复](#监控与恢复) ·
[评测](#评估结果) · [开发指南](#开发指南) · [参考项目](#数据与参考项目)

RL-MTC 使用 ReFocus 图表与表格问答训练 [Qwen3-VL-4B-Instruct][planner] 选择视觉工具。
训练仅更新 4B 的 LoRA 参数。协同评测时，冻结的 [Qwen3-VL-8B-Instruct][model] 根据原图和证据图独立回答。

| 训练框架 | 默认硬件 | 训练方法 | 日志 |
| --- | --- | --- | --- |
| Python 3.11 · ms-swift 4.6.2 | 1 × 48 GB | GRPO + LoRA | 终端 · W&B · JSONL |

## 快速训练

在项目根目录使用 Bash 和 uv，选择一个平台。先运行 4 步 `smoke`，确认终端显示 W&B 链接和检查点路径。
正式训练将 `smoke` 改为 `full`。各阶段独立启动，默认从 4B 基座开始。

### 自租 GPU / AutoDL

默认使用单张 48 GB GPU（如 RTX 6000 Ada），每图最多 896 个视觉 token。
需要 Linux x86_64、curl、支持 BF16 的 GPU 和兼容 CUDA 12.8 版 PyTorch 的驱动。
建议预留 100 GB 磁盘空间。

首次运行时准备数据和权重。已有[解压好的 AutoDL 套件](#autodl-套件)可跳过前两行。已有 4B 权重可跳过下载。

```bash
uv run --locked python prep/fetch.py
uv run --locked python prep/build.py
uv run --locked --extra gpu python train/download_4b.py
uv run --locked --extra gpu wandb login
```

完成准备后，启动单卡试训。

```bash
WANDB_MODE=online uv run --locked --extra gpu bash train/run.sh smoke
```

### Modal

在 Modal 控制台创建名为 `wandb-secret` 的 Secret，保存 `WANDB_API_KEY`。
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
  --stage smoke --gpu L40S --wandb-secret wandb-secret
```

双卡可将 `--gpu L40S` 改为 `--gpu A100:2`。卷管理、续训和结果下载见 [Modal 指南](docs/modal.md)。

### 训练阶段

| 阶段 | 更新步数 | 保存间隔 | 进入下一阶段前检查 |
| --- | ---: | ---: | --- |
| `smoke` | 4 | 4 | 损失有限、有真实工具返回图、检查点可加载 |
| `pilot` | 50 | 25 | 记录稳定阶段的秒数、峰值显存和费用 |
| `full` | 625 | 50 | 用验证集选点，再跑两份测试集 |

只需检查配置时运行以下命令，无需 GPU、数据或模型权重。

```bash
uv run --no-project --python 3.11 bash train/run.sh smoke --dry-run
```

## 选卡与策略

自租 GPU 默认选取 `CUDA_VISIBLE_DEVICES` 中第一张卡，未设置时用 0 号卡。
单卡默认使用 48 GB 档，40 GB 卡自动降档。使用更大显存时传 `--memory auto` 可启用对应档位。
多卡和 Modal 默认按最小单卡总显存选档。支持单机 1、2、4、8 卡，多卡使用 DDP。

```bash
# 单卡 48 GB，降低采样开销
uv run --locked --extra gpu bash train/run.sh pilot --strategy economy

# 双卡 A100 40 GB
uv run --locked --extra gpu bash train/run.sh pilot --gpus 0,1 --memory 40

# 单卡 80 或 96 GB，自动选档
uv run --locked --extra gpu bash train/run.sh pilot --memory auto
```

| 每卡显存 | 默认生成引擎 | 每图 token 上限 | 建议起点 |
| --- | --- | ---: | --- |
| 40 GB | Transformers | 768 | A100 40GB，先试 economy |
| 48 GB | Transformers | 896 | RTX 6000 Ada，默认 grpo |
| 80 GB | vLLM colocate | 1,152 | A100 80GB，先试 grpo |
| 96 GB | vLLM colocate | 1,152 | RTX PRO 6000，先试 grpo |

Transformers 复用训练模型生成回答。40/48 GB 档默认用 Transformers 以减少显存占用。
训练 4B 时（如单卡 A6000 48GB）可显式传 `--engine vllm`（并按需设 `IMAGE_MAX_TOKEN_NUM=1152`）加速采样。
大显存档也可加 `--engine transformers` 减少常驻显存。
以上为待实测预设，实际占用还受图片大小、序列长度和其他进程影响。

| `--strategy` | 每题采样 | LoRA 秩 / alpha | 适用场景 |
| --- | ---: | --- | --- |
| `grpo` | 4 | 32 / 64 | 默认基线 |
| `grpo8` | 8 | 32 / 64 | 降低二值奖励组内全对/全错零方差比例（推荐 4B） |
| `economy` | 2 | 16 / 32 | 降低采样开销，观察组内奖励是否缺少差异 |
| `dr_grpo` | 4 | 32 / 64 | 固定长度归一化损失，关闭奖励标准差缩放 |

默认学习率为 `5e-6`，KL 系数为 `0.01`，每轮最多生成 512 个 token。
默认保留 12 个检查点，并显式传入 `--system ""` 对齐评测。
每次更新约 8 道题，卡数改变时自动调整梯度累积。配置集中在 [profiles.json](train/profiles.json)。
更多参数和预算计算见 [训练指南](docs/training.md)。

## 监控与恢复

终端的 `[READY]` 显示本次运行目录，`[TRAIN]` 显示进度、奖励、工具调用率、损失和预计剩余时间，
`[SAVE]` 显示检查点路径。`[FINAL]` 汇总最近有效指标。
默认保留最近 12 个检查点。单卡实验的目录结构如下。

```text
outputs/full/Qwen3-VL-4B-Instruct-grpo-1x48-transformers/<运行目录>/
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

W&B 中的 `tool/box_rate`、`tool/highlight_rate` 和 `tool/keep_rate` 按全部轨迹计算。
`tool/valid_rate` 是已执行工具数占可识别请求数的比例。
未执行且含有 `"tool"` 的输出按疑似非法请求统计，完全无法识别的请求可能漏计。
`tool/direct_accuracy` 与 `tool/edited_accuracy` 分别记录两类训练回答的正确率。
题目难度可能不同，判断工具收益仍需配对评测。

新实验会在训练前读取权重并记录 SHA-256。首次启动和续训均有额外磁盘读取开销。
续训会检查基座、训练数据、奖励和工具代码，以及学习率、KL 系数、采样和调度参数。
`SEQS` 和 `VLLM_MEM` 可以调整，变化写入日志。旧检查点缺少记录时默认停止。
人工核实后可追加 `--allow-legacy-resume`，明确冲突仍会被拒绝。
将下方路径换成 `[SAVE]` 打印的实际目录，保留版本与时间戳。

```bash
RESUME=/实际路径/checkpoint-50 \
  uv run --locked --extra gpu bash train/run.sh full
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
用当前源码默认参数 `--table-repeat 3` 在同一批原始数据上重建得到 3,950 条图表题和
1,050 条表格记录，后者包含重复采样。不要混用两版结果。以 `tests.check` 打印的实际分布为准。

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

训练结束后单独运行，避免训练与验证争用显存。把 `run` 换成 `[READY]` 显示的目录。
用训练时的基座，在现存检查点中评估步数为 100 的倍数及最后一步的适配器。

```bash
run=/实际路径/实验版本目录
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

这里单独评测 4B，便于判断工具训练对它自身的影响。最终以协同评测的结果判断 8B 是否受益。

先用相同的 64 道验证题跑三组对照。以下示例沿用 48 GB 档的 896 个图像 token。
换档时按 `profile.json` 调整整个对照实验的图像上限。评估只需要一张卡。
`eval.py` 支持 `--batch-size`、`--resume` 断点续评、`--max-new-tokens`（默认 512）
和 `--image-tokens`（别名 `--image-max-tokens`）。
未使用 `--resume` 时每个输出文件只能新建一次，重复实验请换目录。

```bash
ADAPTER=/实际路径/4B实验/checkpoint-625
export IMAGE_MAX_TOKEN_NUM=896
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

## 仓配取证

仓配原型按 SKU 与规格逐行汇总。发现异常时可按外部给出的可信坐标裁出两侧商品行、数量格或调拨单号，
把原图和证据图交给独立会话复核。程序核对 4B 和 8B 的读数、逐行合计和状态，缺值或冲突时转人工。
[双单核验示例](docs/collaboration.md#仓配双单核验) 说明了输入格式和手动复核条件。
这些函数尚未连接仓库系统，公开图表上的工具收益不能直接推算业务准确率。

## 验证范围

已验证本地数据结构、8B 权重结构、CPU 小模型参数更新、模拟双模型交互和 W&B 离线记录。
尚未完成真实 GPU 训练或仓单准确率评测。ReFocus 提供标注区域，实际仓单仍需定位模块和独立业务测试集。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `prep/fetch.py`、`prep/build.py` | 下载校验、抽样、构造图片和 JSONL |
| `train/download_4b.py` | 下载并记录 4B 基座版本 |
| `train/model.py` | 下载并校验冻结的 8B 读数器 |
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
