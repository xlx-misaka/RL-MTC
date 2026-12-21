# 仓配双单核验

本页说明如何用外部标注核对两张单据。公开图表与表格上的[协同评测](evaluation.md#协同评测)无法衡量真实仓单准确率。

中文模板在 [prompts.json](../src/warehouse/prompts.json)，
[checks.py](../src/warehouse/checks.py) 提供汇总、盲审提示与结果比对函数。
模板中的竖线表示允许的取值，实际模型回复必须是合法 JSON。
替换具名占位符时保留示例对象的 JSON 花括号。

1. **8B 初读**。对出库单和实收明细分别使用 `extract`，保留逐行记录和单号前导零。
2. **规则比对**。对每张单调用 `totals(document)`，按 SKU 与规格分组。
   数量缺失、有疑点或无效时该组合计为空。缺 SKU、重复或无效行号需人工复核。不同真实行号仍会累加。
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

## 从标注裁剪成对证据

下面用两张示例底图演示坐标格式。真实调用时请换成单据原图和对应的可信标注。
坐标按像素给出左、上、右、下，右边界和下边界不包含在内。
模型只提供工具名和 ID。候选表由业务端维护，不能让模型自行指定像素位置。

```python
from PIL import Image
from src.warehouse.checks import crop_evidence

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
