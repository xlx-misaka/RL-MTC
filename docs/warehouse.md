# 仓配双单核验规范

本模块用于基于可信外部区域标注核对出库单与实收明细；公开图表/表格协同评测不代表真实仓单准确率。

- 中文提示词模板：[configs/warehouse_prompts.json](../configs/warehouse_prompts.json)
- 规则与裁剪实现：[src/rlmtc/warehouse/checks.py](../src/rlmtc/warehouse/checks.py)

## 流程

1. **8B 初读**：对出库单和实收明细使用 `extract` 模板，保留逐行记录与单号前导零。
2. **规则比对**：调用 `totals(document)` 按 `(sku_code, spec)` 分组求和；数量异常/缺失置 `None`，缺 SKU 或重复/非法行号抛出 `ValueError` 转人工。
3. **4B 取证**：支持四个独立工具：`crop_sku_rows`、`zoom_qty_cell`（放大 2 倍，首框须为表头）、`collect_multi_rows`（须选全同目标全部 ID）、`crop_order_no`。由 `crop_evidence()` 基于可信标注裁剪双侧证据。
4. **8B 盲审**：用 `blind_prompt(target, anomaly, tool)` 构造不含预测值的请求；调用 `reconcile(target, preliminary, audit, order_number=...)` 严格核对双方读数、行合计与判定状态，不一致或异常一律输出 `manual_review`。

## 裁剪示例

```python
from PIL import Image
from rlmtc.warehouse.checks import crop_evidence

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
pair = crop_evidence(outbound, received, "SKU-42/M", {"tool": "zoom_qty_cell", "ids": ["P1"]}, regions)
assert pair["outbound"].size == (180, 124)
```

单侧输出像素上限为 3,200 万；坐标越界、目标错配或缺少一侧均抛出 `ValueError`，调用方应转人工复核。
