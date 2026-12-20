# 4B 规划与 8B 读数

## ReFocus 实验

4B 用原有 GRPO 管线独立训练。第一轮根据区域标签直答或选择一次编辑，第二轮看到原图、编辑图、
工具名称和所选标签后回答。奖励取自 4B 自己的最终答案，8B 只在协同评测时读图。
训练和评测均不加额外系统提示词。完整英文提示词在 [vtool.py](../train/vtool.py)。

### 准备与训练

先按 [README](../README.md) 准备数据、GPU 环境和 8B 权重。
`train/model.py` 只下载 8B，`tests.check_weights --model` 可检查两个尺寸。
另用项目环境里的 Hugging Face CLI
获取 4B，并记录下载使用的 revision，复现实验时通过 `--revision` 固定。

```bash
uv run --locked --extra gpu hf download Qwen/Qwen3-VL-4B-Instruct \
  --local-dir models/Qwen3-VL-4B-Instruct
```

以下示例使用两张 A100 40GB。每条命令单独指定模型，避免影响后续的 8B 实验。
预览不需要权重或 GPU。先检查 4 步生成记录和工具返回图，再开始正式训练。

```bash
planner=models/Qwen3-VL-4B-Instruct
opts=(--gpus 0,1 --strategy grpo)
MODEL="$planner" uv run --no-project --python 3.11 bash train/run.sh smoke \
  "${opts[@]}" --memory 40 --dry-run
MODEL="$planner" uv run --locked --extra gpu bash train/run.sh smoke "${opts[@]}"
MODEL="$planner" uv run --locked --extra gpu bash train/run.sh full "${opts[@]}"
```

4B 输出目录包含模型名。独立评测 4B 时，给 `train/eval.py` 同时传入
`--model "$planner"` 和该模型训练出的 `--adapter`。4B 与 8B 的适配器不可互换。

### 三组配对评测

在单卡上依次加载 4B 基座、4B 加载适配器后的版本和同一个 8B 读数器。
省略 `--adapter` 可在训练前只跑前两组。首次指定新输出目录。

```bash
ADAPTER=/实际路径/4B实验/checkpoint-625
uv run --locked --extra gpu python train/eval_collab.py \
  --adapter "$ADAPTER" --split chart_val --limit 64 --image-tokens 768 \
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
编辑图与标签同时变化，无法仅凭这个对照分离图像编辑和标签提示各自的收益。
选好检查点后再跑完整测试，保留负结果。

```bash
for split in chart_test table_test; do
  uv run --locked --extra gpu python train/eval_collab.py \
    --adapter "$ADAPTER" --split "$split" --out "outputs/collab/$split"
done
```

### 续评与结果

`base.plans.jsonl` 和 `rl.plans.jsonl` 分别保存两个规划阶段的逐题输出。
给原命令添加 `--resume`，已完成的阶段无需重新加载模型。全部完成后可用同一命令重新汇总。
`summary.json` 中的 `change_pp` 和 `ci95_pp` 单位为百分点，正值表示后组更高。

续评要求输出配置、题号顺序、输入 JSONL 摘要、工具脚本摘要和模型文件元数据匹配。
模型检查使用路径、文件大小及修改时间，不逐字节校验权重或原图。
单模型结果旁保存 `*.jsonl.config.json`，协同结果目录中保存 `config.json`。
缺配置或中断产生不完整行时请保留原始记录，检查最后一行或改用新目录。

### 可选的冷启动提示词

若持续全直答，可以离线让 8B 生成候选动作，经原工具执行后再读图验证。
仅从训练集筛选，不能用测试答案构造示范。当前 GRPO 入口不会自动执行 SFT。

```text
Before answering, choose ONE helpful visual edit to isolate the relevant regions.
Return only JSON with keys "tool" ("box", "highlight", or "keep") and "ids"
(1 to 8 unique region labels from the same axis). No explanations or answer tags.

Regions: {regions_json}
Question: {question}
```

## 仓配双单核验

中文模板在 [warehouse_prompts.json](../train/warehouse_prompts.json)，
[warehouse.py](../train/warehouse.py) 提供汇总、盲审提示与结果比对函数。
模板中的竖线表示允许的取值，实际模型回复必须是合法 JSON。
替换具名占位符时保留示例对象的 JSON 花括号。

1. **8B 初读**。对出库单和实收明细分别使用 `extract`，保留逐行记录和单号前导零。
2. **规则比对**。对每张单调用 `totals(document)`，按 SKU 与规格分组。
   数量缺失、有疑点或无效时该组合计为空。缺 SKU 需人工复核。
   业务端需另行比对两侧单号、缺行、多行和数量。
3. **4B 取证**。用 `plan` 提供异常类型、目标和候选区域。
   将可信标注和动作传给 `crop_evidence`，支持 `crop_sku_rows`、`zoom_qty_cell`、
   `collect_multi_rows` 或 `crop_order_no`，使用 `review` 读回两侧证据。
   四个仓配工具独立于 ReFocus，后者仅支持 box、highlight、keep。
4. **8B 盲审**。用 `blind_prompt(target, anomaly, tool)` 建立独立请求，
   只发送两份原图和对应证据图。目标只传 SKU 与规格或字段名，不能拼入预测值。
   异常类型取单号冲突、数量差异、同 SKU 分行或缺值遮挡。
   调用 `reconcile(target, preliminary, audit)` 核对双方逐侧读数、合计和状态。
   数量差值按实收减出库计算，输出十进制字符串。比对单号时传 `order_number=True`。

若没有可信区域或双侧证据、读取失败、读数冲突、任一方要求人工审核，业务端应保留原图和证据并转人工。
规则函数只核对传入数据的一致性，无法发现两次相同的误读或漏行。
目前未接入真实仓单定位、工单流转和业务准确率评测。

### 从标注裁剪成对证据

下面用两张示例底图演示坐标格式。真实调用时请换成单据原图和对应的可信标注。
坐标按像素给出左、上、右、下，右边界和下边界不包含在内。
模型只提供工具名和 ID。候选表由业务端维护，不能让模型自行指定像素位置。

```python
from PIL import Image
from train.warehouse import crop_evidence

outbound = Image.new("RGB", (640, 480), "white")
received = Image.new("RGB", (640, 480), "white")
regions = {
    "P1": {
        "target": "SKU-42/M",
        "tool": "zoom_qty_cell",
        "outbound": [[400, 40, 490, 70], [400, 200, 490, 232]],
        "received": [[380, 60, 470, 90], [380, 160, 470, 196]],
    }
}
action = {"tool": "zoom_qty_cell", "ids": ["P1"]}
pair = crop_evidence(outbound, received, "SKU-42/M", action, regions)
assert pair["outbound"].size == (180, 124)
```

数量格先给表头再给数值框，裁后放大两倍。商品行和单号使用原始像素。
多行收集需选中候选表中同目标、同工具的全部 ID，每侧按顺序纵向拼接。
每个 ID 可包含多行框。请让两侧分别覆盖完整记录，不要为缺失行虚构配对。
单侧输出上限为 3,200 万像素。
坐标越界、目标错配或缺少一侧时会抛出 `ValueError`，调用方应转人工。
