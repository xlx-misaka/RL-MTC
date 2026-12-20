# RL-MTC｜单张 RTX PRO 6000 96GB 的 ReFocus 训练方案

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
  重新运行 `prep/build.py` 时默认 `--table-repeat 3` 会将有效非泄漏的表格训练题重复 3 次后再用图表题补足至 5000 题，以减轻表格占比过低的问题（按图像文件哈希剔除与评估集重合的图片）。完整官方来源文件仍在 data/raw。
  试训分数不可直接与论文全量训练对比。
- 训练端忽略反向或零面积框，并在 `keep` 遮挡与画框时把坐标裁剪到图像边界内。新构建的表格数据以列表保留同名行列框，`vtool.regions()` 同时兼容旧版字典格式。
  模型只看到图像、候选标签、问题和工具协议。标准答案单独传给评分函数。
- 训练工具由本项目按框实现。模型输出如 `{"tool":"box","ids":["X1","X2"]}` 的 JSON（也容忍 fenced ```` ```json ```` 代码块或简短前导文字），可选 box 画框、
  highlight 高亮、keep 遮住同轴其他区域。一次选 1–8 个同轴区域，返回一张图，最多 2 次生成。无工具时直接答。
  工具环境不执行模型生成的代码。与原版 Python 调用协议不同。
- 绝对路径在训练机上由 train/vtool.py 生成。不要将本机 outputs 下的转换文件带到训练机复用。

## 2. 租卡前与环境

单卡 96GB PRO 6000，且要求 Ampere+（SM 8.0+）支持硬件 BF16；Turing 显卡（如 RTX 2080 Ti）不支持本方案的 BF16 训练。旧款 48GB 不按此预算。优先备好 100GB 以上空闲盘和充足主存。运行命令的工作目录为项目根。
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

使用 Linux x86_64、Python 3.11、可运行 CUDA 12.8 PyTorch 的驱动。根目录 pyproject.toml 管理依赖，
uv.lock 仅锁定 Linux x86_64 环境（Windows 本地请使用 WSL2/Linux，或仅运行 `python -m tests.test_vtool` 做离线逻辑自检）。uv 不存在时先安装 uv。CPU 与 GPU 两组互斥，分别在本地和云端执行，不要在同一目录交替安装。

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

## 3. 固定实验设计

| 选项 | 数值 |
| --- | --- |
| 基座 | BF16 Qwen3-VL-8B-Instruct，冻结视觉编码器和连接层 |
| 可训练部分 | 语言层线性投影 LoRA，r=32、alpha=64、dropout=0 |
| 强化学习 | ms-swift 4.6.2 GRPO，vLLM colocate，标准结果奖励，KL beta=0.01 |
| 学习率 | 5e-6，warmup_ratio=0.03，最大梯度范数 1 |
| 采样 | 默认每题 8 条（`NUM_GEN=8`），温度 1，top_p=0.95，随机种子 42 |
| 序列 | 总长上限配置 4096，单次生成最多 512（`MAX_COMPLETION_LEN=512`），最多两次生成，每图设置 1152 视觉 token 上限，显式 `--system ""` 对齐评测 |
| 批次 | micro=1，累积 32 条轨迹（`GRAD_ACCUM=32`），单次 rollout 批量默认 8 条轨迹（`GEN_BATCH=8`），vLLM 同时最多 4 条序列 |
| 规模 | `NUM_GEN=8` 时每次优化 4 题；默认 `full` 跑 625 次更新（约半个 epoch），可通过 `MAX_STEPS=1250` 覆盖为约 1 epoch。以训练日志实际步数为准 |
| 显存控制 | 梯度检查点、vLLM 比例 0.40。默认启用 TensorBoard（`REPORT_TO=tensorboard`）。此比例仅影响推理引擎，训练进程仍占显存 |

训练配置见 run.sh。多轮接口参照 [ms-swift Multi-turn Training][ref-6]。参考策略使用 LoRA 禁用时的基座，
训练时确认日志没有另起独立 Judge。确认可训练参数没有 visual 或 merger 权重。

### 奖励

整条轨迹只给最终回答 0 或 1 分。允许在 `<answer>...</answer>` 前写简短推理，提取最后一个合法 `<answer>` 标签（忽略大小写及标签后标点），无标签时允许裸短答；统一 Unicode、大小写、空白和数字千分位，保留百分号差异。
对表格多答案（`|||` 分隔），按 `Counter` 无序多重集合匹配，支持 `|||`、`|`、`;`、换行、`, `、`&`、` and ` 及非千分位逗号拆分。
禁止用答案字段构造工具参数。没有过程奖励、额外评分模型或部分分。与论文中的 Judge 评分口径不同，语义同义词和四舍五入可能被判错。
开跑前用验证集抽查 30 个错例并固定评分规则，禁止看测试集后调奖励。

## 4. 按顺序执行

### A. 原模型基线

用相同的验证题分别评测不提供工具、提供工具。直接回答组不提供额外区域标签。若希望隔离标签提示本身带来的收益，可另设看标签但不执行工具的对照。
评估脚本采用 Transformers 贪心解码，默认单次一题，支持 `--batch-size`、`--resume` 断点续评、`--image-max-tokens`（默认读取 `IMAGE_MAX_TOKEN_NUM` 或 1152）和 `--max-new-tokens`（默认 512）。先限 64 条跑通。未使用 `--resume` 时结果文件独占创建，重复实验改名保留原记录。

```bash
uv run --locked --extra gpu python train/eval.py \
    --direct --limit 64 --out outputs/direct64.jsonl
uv run --locked --extra gpu python train/eval.py \
    --limit 64 --out outputs/tools64.jsonl
```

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

显存不足时先降低并发，用下面的命令重试。

```bash
SEQS=2 NUM_GEN=4 GEN_BATCH=4 uv run --locked --extra gpu bash train/run.sh smoke
```

另开终端监控显存和 GPU 利用率。

```bash
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5
```

- 若训练激活仍超限，将 `IMAGE_MAX_TOKEN_NUM` 降至 896，检查读数清晰度，并在 `eval.py` 中传 `--image-max-tokens 896`（或同设该环境变量）。
  vLLM 初始化提示 KV 缓存不足时，先降低并发，确认训练侧余量再微调 `VLLM_MEM`。
- 若 50 步后完成率、工具调用率或奖励没有变化，先抽查回复与权重同步。
  若显存超过 90GB、截断率超过 2%，或连续出现非有限 loss，先停查原因。
- 对比最新几个 checkpoint 的 chart_val 结果，预先固定验证题和评分器。默认只保留最近四个目录，有价值的较早节点另行备份。
  没有表格独立验证集，不用 table_test 选模型。

### D. 评估与交付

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
