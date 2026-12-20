# RL-MTC｜单机单卡与多卡 ReFocus 训练方案

目标是在 Qwen3-VL-8B-Instruct 上学习何时直接回答，何时对表格行列或柱状图做一次视觉编辑后再答。
此次只用 VTool-R1 / ReFocus 数据，跳过 SFT。仓配双单核验、中文 SKU 读取、遮挡拒答的效果必须另行评测。
本方案不把原论文成绩写成本地训练结果。

## 1. 文件和使用范围

- 基座放在 `models/Qwen3-VL-8B-Instruct`。来自 [Qwen 官方模型][ref-1]，
  固定 revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`，保留原始权重、分词器、图像处理器和聊天模板。
  只训练 LoRA。
- 数据和工具参考 [VTool-R1][ref-2]、[training-v2][ref-3]、
  [ReFocus][ref-4] 和 [VTOOL 图表集][ref-5]。论文和仓库应在报告中引用。
  数据处理及原划分的重复图片见 docs/data.md。
- 上传包 data/vtool_autodl.tar 内有 5000 题、其前 32 题、813 道图表验证题以及 826 道图表和 304 道表格测试题。
  运行 `prep/build.py` 默认 `--table-repeat 3` 会将有效非泄漏的表格训练题重复 3 次后再用图表题补足至 5000 题，
  以减轻表格占比过低的问题（按图像文件哈希剔除与评估集重合的图片）。完整官方来源文件仍在 data/raw。
  试训分数不可直接与论文全量训练对比。
- 训练端忽略反向或零面积框，并在 `keep` 遮挡与画框时把坐标裁剪到图像边界内。
  新构建的表格数据以列表保留同名行列框，`vtool.regions()` 同时兼容旧版字典格式。
  模型只看到图像、候选标签、问题和工具协议。标准答案单独传给评分函数。
- 训练工具由本项目按框实现。模型输出如 `{"tool":"box","ids":["X1","X2"]}` 的 JSON
  （也容忍 JSON 代码块或简短前导文字），可选 box 画框、
  highlight 高亮、keep 遮住同轴其他区域。一次选 1–8 个同轴区域，返回一张图，最多 2 次生成。无工具时直接答。
  工具环境不执行模型生成的代码。与原版 Python 调用协议不同。
- 绝对路径在训练机上由 train/vtool.py 生成。不要将本机 outputs 下的转换文件带到训练机复用。

## 2. 租卡前与环境

预算示例按单卡 96GB PRO 6000 计算，且要求 Ampere+（SM 8.0+）原生支持硬件 BF16。
Turing 显卡（如 RTX 2080 Ti）不支持。优先备好 100GB 以上空闲盘和充足主存。运行命令的工作目录为项目根。
上传 dist/rlmtc-kit.tar 和 models/Qwen3-VL-8B-Instruct/ 到租用实例。若使用预打包的训练套件，按以下命令解开。
磁盘已有 data/vtool 的本地项目无需解包数据。不要在已装好其他项目依赖的共享环境覆盖安装。

```bash
mkdir -p /root/autodl-tmp/RL-MTC
cd /root/autodl-tmp/RL-MTC
tar -xf ../rlmtc-kit.tar
mkdir -p data/vtool
tar -xf data/vtool_autodl.tar -C data/vtool
# 如已上传完整模型文件夹，使用此命令验证。缺文件时报错。
python3 train/model.py --verify
# 仅在未上传模型时，从固定 revision 下载，支持按分段续传
# python3 train/model.py --workers 8
```

使用 Linux x86_64、Python 3.11、可运行 CUDA 12.8 PyTorch 的驱动。根目录 `pyproject.toml` 和 `uv.lock` 统一管理 Linux x86_64（基础 / `cpu` / `gpu` / `hub` / `modal`）与 Windows AMD64（基础 / `hub` / `modal`）。
Windows 本地可直接执行 `uv sync --locked --extra modal` 运行离线测试或提交 Modal 任务；本地 `torch`/`ms-swift` 预检请在 WSL2/Linux 下运行。
uv 不存在时先安装 uv。CPU 与 GPU 两组互斥，分别在本地和云端执行，不要在同一目录交替安装。

### 本地 CPU 预检

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m tests.check --swift
uv run --locked --extra cpu python -m tests.test_turn
uv run --locked --extra cpu python -m tests.cpu_step
uv run --locked --extra cpu python -m tests.check_weights
```

test_turn.py 通过脚本回复检查 ms-swift Agent Loop，cpu_step.py 对随机小模型做双图前向与 LoRA 更新，
不读取 8B 权重。check_weights.py 用空模型比对权重索引及形状。以上不测准确率。

### AutoDL GPU 环境

```bash
uv sync --locked --extra gpu
uv pip check
nvidia-smi
uv run --locked --extra gpu python - <<'PYGPU'
import torch, vllm, swift
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))
x = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16)
print((x @ x)[0, 0])
PYGPU
uv run --locked --extra gpu python -m tests.check --swift
uv run --locked --extra gpu python -m tests.test_turn
uv run --locked --extra gpu python -m tests.check_weights
mkdir -p outputs
uv pip freeze > outputs/versions.txt
```

目录脱机搬运后先确认模型文件夹层级和 data/vtool/images 都正确。下载器只用 Python 标准库和 curl。
下载临时分段在 `models/.chunks-*`，校验成功后清理。上游文件哈希不匹配会停止。

## 3. 实验设计

### 硬件和训练策略

`train/run.sh` 调用 `train/launch.py`，配置由 `train/profiles.json` 管理。
选用 1、2、4 或 8 张同机、原生支持 BF16 的 GPU。多卡使用 DDP，每卡一份训练模型。
卡数增加时降低梯度累积步数，每次优化仍约 8 道题。两张 40GB 卡分别存放模型，不能按单张 80GB 配置。

| 每卡标称显存 | 默认生成引擎 | 每图 token 上限 | 建议起点 |
| --- | --- | --- | --- |
| 40GB | Transformers | 768 | 双 A100 先试 economy |
| 48GB | Transformers | 896 | 单 RTX 6000 Ada 先试 economy |
| 80GB | vLLM colocate | 1152 | grpo |
| 96GB | vLLM colocate | 1152 | grpo |

按最小卡的总显存选择档位，允许标称值有 6% 偏差。未扣除其他进程占用。
可用 `--memory 40` 手动选较低档位。40/48GB 档默认复用训练模型生成，避免 8B 常驻额外推理模型；
训练 4B 时（如 A6000 48GB）可显式传 `--engine vllm`（48GB 预设 `memory=0.4, sequences=4`，40GB 预设 `memory=0.35, sequences=2`）启用 vLLM colocate 加速。
80/96GB 档可加 `--engine transformers` 降低占用。
所有档位都是预设，未经 GPU 实测。先在目标卡跑 smoke，再用 pilot 估算费用。
图表小字可能受降分辨率影响，记录并统一对照组的图像上限。

| --strategy | 每题采样 | LoRA rank / alpha | 每次更新轨迹 | 目的 |
| --- | --- | --- | --- | --- |
| grpo | 4 | 32 / 64 | 32 | 标准基线，默认 |
| grpo8 | 8 | 32 / 64 | 64 | 提高组内奖励方差，推荐 4B + vLLM |
| economy | 2 | 16 / 32 | 16 | 减少采样，组内奖励相同的概率可能升高 |
| dr_grpo | 4 | 32 / 64 | 32 | 按固定长度归一化损失，关闭奖励标准差缩放 |

economy 同时改变采样数和 LoRA 容量，适合预算试跑。观察 `train/frac_reward_zero_std`，
若大量组没有奖励差异，优先试标准策略。dr_grpo 适合比较长度偏差，未保证准确率提升。
例如双卡标准策略每卡累积 16 步，economy 每卡累积 8 步。

```bash
# 本地预览，明确指定每卡显存。预览不检查 GPU、权重或数据。
bash train/run.sh full --gpus 0,1 --memory 40 --strategy grpo --dry-run
# 双卡，保持后续训练阶段的参数一致
opts=(--gpus 0,1 --strategy economy)
uv run --locked --extra gpu bash train/run.sh smoke "${opts[@]}"
uv run --locked --extra gpu bash train/run.sh pilot "${opts[@]}"
uv run --locked --extra gpu bash train/run.sh full "${opts[@]}"
# 在单张大显存卡上试另一种损失
uv run --locked --extra gpu bash train/run.sh smoke --gpus 0 --strategy dr_grpo
```

`--gpus` 覆盖 `CUDA_VISIBLE_DEVICES`，默认沿用该变量，未设置时选 0。
使用单机启动入口即可，无需额外 torchrun。每个阶段按策略、卡数、档位和引擎分目录。
主进程记录 W&B 和 `profile.json`。断点续训时保留原选项，使用 `RESUME` 指向 checkpoint 目录。
`GEN_BATCH` 必须同时为每题采样数和全局微批量的倍数，且整除每次更新的轨迹数。
`SEQS` 和 `VLLM_MEM` 只适用于 vLLM。

### 单卡 96GB 默认实验

| 选项 | 数值 |
| --- | --- |
| 基座 | BF16 Qwen3-VL-8B-Instruct，冻结视觉编码器和连接层 |
| 可训练部分 | 语言层线性投影 LoRA，r=32、alpha=64、dropout=0 |
| 强化学习 | ms-swift 4.6.2 GRPO，vLLM colocate，标准结果奖励，KL beta=0.01 |
| 学习率 | 5e-6，warmup_ratio=0.03，最大梯度范数 1 |
| 采样 | 默认每题 4 条（`grpo`），温度 1，top_p=0.95，随机种子 42 |
| 序列 | 总长上限配置 4096，单次生成最多 512，最多两次生成，每图设置 1152 视觉 token 上限 |
| 系统提示 | 显式 `--system ""` 对齐评测 |
| 批次 | micro=1，累积 32 条轨迹，单次 rollout 批量 8 条轨迹，vLLM 同时最多 4 条序列 |
| 规模 | 每次优化约 8 题，默认 `full` 跑 625 次更新（约 20000 条轨迹）。以训练日志实际步数为准 |
| 显存控制 | 梯度检查点、vLLM 比例 0.40，比例只影响推理引擎 |
| 存档 | `save_total_limit=12`，避免长跑后早期更优验证点被清理 |
| 日志 | 使用自定义 W&B 回调（`train/monitor.py`），保持 `report_to=none` 避免重复上报 |

训练配置见 train/profiles.json。多轮接口参照 [ms-swift Multi-turn Training][ref-6]。
参考策略使用 LoRA 禁用时的基座，
训练时确认日志没有另起独立 Judge。确认可训练参数没有 visual 或 merger 权重。

### 奖励

整条轨迹只给最终回答 0 或 1 分。允许在 `<answer>...</answer>` 前写简短推理，提取最后一个合法 `<answer>` 标签
（忽略大小写及标签后标点），无标签时允许裸短答；统一 Unicode、大小写、空白和数字千分位，保留百分号差异。
对表格多答案（`|||` 分隔），按 `Counter` 无序多重集合匹配，
支持 `|||`、`|`、`;`、换行、逗号加空格、`&`、带空格的 `and` 及非千分位逗号拆分。
禁止用答案字段构造工具参数。没有过程奖励、额外评分模型或部分分。与论文中的 Judge 评分口径不同，语义同义词和四舍五入可能被判错。
开跑前用验证集抽查 30 个错例并固定评分规则，禁止看测试集后调奖励。

## 4. 按顺序执行

### A. 原模型基线

用相同的验证题分别评测不提供工具、提供工具。直接回答组不提供额外区域标签。若希望隔离标签提示本身带来的收益，可另设看标签但不执行工具的对照。
评估脚本采用 Transformers 贪心解码，默认单次一题，支持 `--batch-size`、`--resume` 断点续评。
`--image-tokens`（别名 `--image-max-tokens`）优先于环境变量
`IMAGE_MAX_TOKEN_NUM`，其次读取适配器的 `profile.json`，默认 1152。
 `--max-new-tokens`（默认 512）。
先限 64 条跑通。未使用 `--resume` 时结果文件独占创建，重复实验改名保留原记录。

```bash
uv run --locked --extra gpu python train/eval.py \
    --direct --limit 64 --out outputs/direct64.jsonl
uv run --locked --extra gpu python train/eval.py \
    --limit 64 --out outputs/tools64.jsonl
```

### 训练监控

训练机首次登录后即可使用下面的 smoke、pilot 和 full 命令。密钥只在登录提示中输入。
设置过 `WANDB_API_KEY` 的机器可跳过登录。

```bash
uv run --locked --extra gpu wandb login
export WANDB_PROJECT=RL-MTC
```

检测到环境变量中的密钥或默认 W&B 服务的 netrc 登录记录时启用在线同步，否则使用离线模式。
可用 `WANDB_MODE=online` 显式要求联网，使用自建服务时建议显式指定。
网络不可用时请提前设置 `WANDB_MODE=offline`，在线初始化失败会报错。
用 `WANDB_MODE=disabled` 可只写本地日志。
每次启动默认创建独立实验，可用 `WANDB_NAME` 命名。
续训从检查点的全局步数继续，若要延续同一在线实验，请同时设置
`WANDB_RUN_ID` 为原实验 ID 和 `WANDB_RESUME=must`。

离线训练结束后，联网登录并按终端打印的实际目录补传。
若已导出离线模式，补传前先取消。

```bash
unset WANDB_MODE
uv run --locked --extra gpu wandb sync /实际路径/wandb/offline-run-xxx
```

默认保留框架警告和错误。排查模型加载或冻结范围时，先执行
`export LOG_LEVEL=INFO VLLM_LOGGING_LEVEL=INFO`。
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

终端只展示当前步骤实际返回的字段。W&B 使用 `global_step` 为横轴，数值指标归入 `train/*`。
`train/monitor.py` 通过自定义回调上报指标、实验配置和摘要。
保留 `--report_to none` 以避免重复上报和自动上传问答表格。
逐题生成结果、图片、权重和独立评估文件保留在本地。
在 READY 显示的目录中，`logging.jsonl` 保存逐步日志，
`summary.json` 保存正常结束时各指标的最近有效值及实验 ID（如有）。

### B. 先测 4 次更新

```bash
set -o pipefail
uv run --locked --extra gpu bash train/run.sh smoke 2>&1 |
  tee outputs/smoke.log
```

检查至少一次真实 edit → 原图加返回图 → 最终回答的流程，输出可解析，loss 有限，adapter 能保存和重新加载。若全是直答，先查模型原文、
区域编号及 JSON 是否符合协议，不急着开长跑。若所有组奖励一样，检查 solution 是否正确传入及短答是否被解析。持续无工具轨迹时，
不能将训练成功当成工具能力已经学会。

### C. 测量预算与正式训练

```bash
uv run --locked --extra gpu bash train/run.sh pilot 2>&1 |
  tee outputs/pilot.log
# 确认预算后，使用基座从头完整训练，50 步计时实验不并入主结果
uv run --locked --extra gpu bash train/run.sh full 2>&1 |
  tee outputs/full.log
```

pilot 在同一训练池上只跑 50 次更新，学习率进度与正式训练不同。预算紧时用 smoke 后直接 full 并在第 50 步存档时判断是否继续。
真正续训使用同一个 full 任务产生的目录，保留优化器、调度器和 RNG 文件。

```bash
RESUME=/实际路径/checkpoint-50 uv run --locked --extra gpu bash train/run.sh full
```

从第 6 到 50 步取平均墙钟秒数 t，完整主训练约 625t/3600 小时，乘实际卡价估算。按示例每小时 8.36 元，
60/120/180/240 秒每步分别约 87/174/261/348 元。还需计入环境、验证、预热、存盘、单独 pilot、重试及最终评估。
若预算 300 元且预留其他工作 5 小时，完整训练要求 t 不超过约 178 秒。此处没有承诺单卡吞吐。

在 vLLM 档位显存不足时先降低并发，用下面的命令重试。

```bash
SEQS=2 GEN_BATCH=4 uv run --locked --extra gpu bash train/run.sh smoke
```

另开终端监控显存和 GPU 利用率。

```bash
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5
```

- 若训练激活仍超限，进一步降低 `IMAGE_MAX_TOKEN_NUM`，检查读数清晰度，并在 `eval.py` 中传一致的 `--image-tokens`（或同设该环境变量）。
  vLLM 初始化提示 KV 缓存不足时，先降低并发，确认训练侧余量再微调 `VLLM_MEM`。
- 若 50 步后完成率、工具调用率或奖励没有变化，先抽查回复与权重同步。
  若显存接近单卡容量、截断率超过 2%，或连续出现非有限 loss，先停查原因。
- 对比最新几个 checkpoint 的 chart_val 结果，预先固定验证题和评分器。默认只保留最近四个目录，有价值的较早节点另行备份。
  没有表格独立验证集，不用 table_test 选模型。

### D. 评估与交付

适配器评估默认读取 checkpoint 上一级的 `profile.json`。
基座没有这个文件，默认使用 1152。比较时为所有命令指定一致的
`--image-tokens` 或提前导出 `IMAGE_MAX_TOKEN_NUM`，例如 40GB 档使用 768。

```bash
ADAPTER=/实际路径/checkpoint-625
uv run --locked --extra gpu python train/eval.py \
    --adapter "$ADAPTER" --limit 64 --out outputs/rl64.jsonl
# 先完成验证和选点。锁定模型后，每个测试集跑三组
for split in chart_test table_test; do
  uv run --locked --extra gpu python train/eval.py \
    --split "$split" --direct --out "outputs/${split}_direct.jsonl"
  uv run --locked --extra gpu python train/eval.py \
    --split "$split" --out "outputs/${split}_base_tools.jsonl"
  uv run --locked --extra gpu python train/eval.py \
    --split "$split" --adapter "$ADAPTER" \
    --out "outputs/${split}_rl_tools.jsonl"
done
```

分别报告 Chart 和 Table 的准确率、调用率、平均耗时和逐题差异。相同图片多题按图片分组做配对重采样，避免把同一图片的所有题视为独立。
调用率只表示实际执行了合法动作，不能当作选对工具的比例。没有仓配样本时不发布仓配准确率。可能出现工具加持低于直接回答的情况，保留负结果。
保留基座 revision、LoRA adapter、版本清单、配置、日志和逐题输出。无需合并权重即可用 eval.py 加载。

比较同一批题的两个结果文件。按图片分组，固定种子 42 做 2000 次配对 bootstrap。置信区间跨过 0 时，只报告差值与不确定性。
相同图片不同问题可以共用一个分组，单种子区间不包含不同训练种子造成的波动。

```bash
python train/compare.py \
  outputs/tools64.jsonl outputs/rl64.jsonl
python train/compare.py \
  outputs/chart_test_base_tools.jsonl outputs/chart_test_rl_tools.jsonl
python train/compare.py \
  outputs/table_test_base_tools.jsonl outputs/table_test_rl_tools.jsonl
```

[ref-1]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
[ref-2]: https://github.com/VTool-R1/VTool-R1
[ref-3]: https://github.com/VTool-R1/training-v2
[ref-4]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[ref-5]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[ref-6]: https://swift.readthedocs.io/en/v4.6/Instruction/GRPO/DeveloperGuide/multi_turn.html
