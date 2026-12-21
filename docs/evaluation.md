# ReFocus 评测

先用验证集选检查点，再用两份测试集衡量训练收益。只评估 4B 时，完成前两节即可。
所有命令从项目根目录执行。云端命令见 [Modal 评测](modal.md#验证选点与协同评估)。

## 选择检查点

将 `RUN` 换成训练日志中 GRPO 的 `[READY]` 目录。pilot 默认只评估最新可用的检查点，传入 `--interval 1` 可遍历全部。
full 评测 100 的倍数及末步。可用 `--interval` 指定间隔。按题型比例固定抽取 `chart_val` 的 128 题初筛，含 51 道横向和 77 道纵向题。正式选点用全部 813 题。

```bash
RUN=outputs/full/实际运行目录/grpo
uv run --locked --extra gpu python -m src.evaluation.validate --run "$RUN"
uv run --locked --extra gpu python -m src.evaluation.validate --run "$RUN" --limit 0
```

加 `--limit 128 --prefix 36 --batch-size 4` 只检查固定 128 题的前 36 题，结果写入同目录
`summary-prefix36.json`。前缀仅用于快速排查，题型比例可能与完整样本不同。
去掉 `--prefix` 后继续补齐剩余题目。前缀要在完整批次处结束，保持其他参数和权重不变。
直接修改 `--limit` 会重新选题。`--max-new-tokens` 默认 512，改动后单独存放结果，避免混用。

验证 GRPO 时会在相同分辨率下加入基座和对应 SFT。请保留 SFT 检查点。
准确率相同依次优先基座、SFT、较早的 GRPO。若基座最佳，推理时省略 `--adapter`。
`summary.json` 包含分来源准确率、调用率、编辑后的准确率及各 GRPO 相对 SFT 的得失题数、
按图片配对的准确率差和 95% 自助法区间。区间未校正多次选点。若 GRPO 分数最高但区间下界不大于零，
`best` 仍记录最高分，`recommended` 保守保留基座与 SFT 中更好的模型。
另加 `--split table_val --limit 0` 可以检查 37 题表格留出集，单独报告，不使用测试集选点。`summary.json` 的 `scores` 同时记录每个检查点的 `accuracy` 和 `tool_rate`，校验基座时仅比对权重 SHA-256（与 `single.py` / `launch.py` 一致）。
两次结果分别保存在 `$RUN/validation/chart_val-128/` 和 `$RUN/validation/chart_val-all/`。
检查各自的 `summary.json`，避免把初筛结果当成正式结果。
本地脚本用 `--limit 0` 表示全部题目，Modal 的 validate 任务需显式传 `--limit 813`。

## 单模型对照

在 [相同数据](data.md#jsonl-使用) 上比较原始 4B、SFT 和 SFT + GRPO。
三个模型使用相同的工具提示、图像上限和贪心解码。使用新的输出目录，保留各组逐题记录。
将两个路径替换为实际检查点。将图像上限设为训练时实际使用的值，示例为 896。

```bash
SFT=outputs/full/实际运行目录/sft/checkpoint-125
FINAL=outputs/full/实际运行目录/grpo/checkpoint-615
export IMAGE_MAX_TOKEN_NUM=896
for split in chart_test table_test; do
  out=outputs/eval/$split
  cmd=(uv run --locked --extra gpu python -m src.evaluation.single --split "$split")
  "${cmd[@]}" --out "$out/base.jsonl"
  "${cmd[@]}" --adapter "$SFT" --out "$out/sft.jsonl"
  "${cmd[@]}" --adapter "$FINAL" --out "$out/grpo.jsonl"
  compare=(uv run --locked --extra gpu python -m src.evaluation.compare)
  "${compare[@]}" "$out/base.jsonl" "$out/sft.jsonl"
  "${compare[@]}" "$out/sft.jsonl" "$out/grpo.jsonl"
done
unset IMAGE_MAX_TOKEN_NUM
```

| 比较 | 回答的问题 |
| --- | --- |
| 基座 → SFT | 学习示范后，最终答案是否更准确 |
| SFT → GRPO | 强化学习在监督微调基础上带来了多少增益 |

分别报告 `chart_test`（826 题）和 `table_test`（304 题）的结果。主指标为最终答案准确率，
工具调用率和平均耗时辅助解释结果。比较脚本按图片分组做配对 bootstrap。
差值以百分点计，95% 置信区间跨过零时，现有数据不足以判定提升方向。
请保留基座版本与摘要、数据清单、适配器、日志和逐题结果。测试集只用于最终报告。

## 协同评测

固定 8B 读数器，比较是否提供 4B 选出的证据对最终答案的影响。
默认不加额外系统提示词，提示模板见 [vtool.py](../src/train/vtool.py)。
真实仓单需要另行准备区域标注和独立测试集，见[仓单核验](warehouse.md)。

### 准备读数器

先按 [快速训练](../README.md#快速训练) 准备 4B 和数据。协同评测才需要 8B。
有完整权重时，给第一条命令加上 `--verify` 可仅校验本地文件。

```bash
uv run --locked --extra gpu python src/weights/download_8b.py --workers 8
uv run --locked --extra gpu python -m src.tests.check_weights \
  --model models/Qwen3-VL-8B-Instruct
```

### 三组配对评测

示例使用 48 GB 档，40 GB 档将 `896` 改为 `768`。
在单卡上依次加载 4B 基座、4B 加载适配器后的版本和同一个 8B 读数器。
省略 `--adapter` 可在训练前只跑前两组。首次指定新输出目录。

```bash
ADAPTER=/实际路径/4B实验/grpo/checkpoint-615
uv run --locked --extra gpu python -m src.evaluation.collab \
  --adapter "$ADAPTER" --split chart_val --limit 64 --image-tokens 896 \
  --batch-size 4 --system "" --out outputs/collab/val64
```

| 文件 | 8B 收到的输入 |
| --- | --- |
| `direct.jsonl` | 原图和问题 |
| `base.jsonl` | 原图、问题及未训练 4B 选出的编辑图和标签（若有） |
| `rl.jsonl` | 原图、问题及后训练 4B 选出的编辑图和标签（若有） |

8B 使用新会话，不接收 4B 的答案或理由。若未执行合法工具，复用相同的 8B 原图贪心输出。
`seconds` 按每题规划与读数耗时相加，复用时也计入原图读数耗时，不含模型加载。
`config.json` 保存运行选项。默认从适配器上一级的 `profile.json` 读取图像上限，
命令行 `--image-tokens` 和环境变量 `IMAGE_MAX_TOKEN_NUM` 可覆盖。

脚本对每组报告准确率、调用率和平均耗时，按图像分组计算配对准确率差和 95% 置信区间。
重点看 rl 相对 base 的变化。即使三组准确率依次提高，也要检查置信区间和工具误导的错例。
默认对照中编辑图与标签同时变化，无法仅凭这个对照分离图像编辑和标签提示各自的收益。
加上 `--text-ablation` 可额外生成 `base_text.jsonl` 和 `rl_text.jsonl`（只给原图和 4B 选出的区域标签提示，不提供编辑图），
并输出 `direct -> *_text` 与 `*_text -> *`（例如 `direct -> rl_text`、`rl_text -> rl`）的配对 bootstrap 对比。
选好检查点后再跑完整测试，保留负结果。

```bash
for split in chart_test table_test; do
  uv run --locked --extra gpu python -m src.evaluation.collab \
    --adapter "$ADAPTER" --split "$split" --out "outputs/collab/$split"
done
```

## 续评与结果

`base.plans.jsonl` 和 `rl.plans.jsonl` 分别保存两个规划阶段的逐题输出。
给原命令添加 `--resume`，已完成的阶段无需重新加载模型。全部完成后可用同一命令重新汇总。
`summary.json` 中的 `change_pp` 和 `ci95_pp` 单位为百分点，正值表示后组更高。

续评要求输出配置、题号顺序、输入 JSONL 摘要、工具脚本摘要和模型文件元数据匹配。
模型检查使用路径、文件大小及修改时间，不逐字节校验权重或原图。
单模型结果旁保存 `*.jsonl.config.json`，协同结果目录中保存 `config.json`。
缺配置或中断产生不完整行时请保留原始记录，检查最后一行或改用新目录。
