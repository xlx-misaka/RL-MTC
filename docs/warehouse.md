# 仓配双单核验系统

本模块实现完整的 **「仓配核单」5 阶段双模型协作系统**（`Qwen3-VL-8B-Instruct` 初读 → 确定性规则比对 → `Qwen3-VL-4B · GRPO-50` 视觉工具取证 → `Qwen3-VL-8B-Instruct` 独立盲审 → `reconcile()` 终审工单 + 持久化审计台账），界面遵循中期汇报 [warehouse_system_deck.pptx](assets/warehouse_system_deck.pptx) 第 8–10 页的极简业务风格，并升级接入 **Qwen3-VL-8B-Instruct + Qwen3-VL-4B · GRPO-50** 双模型协作架构。

> 声明：公开图表/表格协同评测不代表真实仓单准确率；真实生产核单须结合可信外部区域标注、零锚定盲审与人工兜底。

## 模块结构

- 中文提示词模板：[configs/warehouse_prompts.json](../configs/warehouse_prompts.json)
- 确定性规则与裁剪实现：[src/rlmtc/warehouse/checks.py](../src/rlmtc/warehouse/checks.py)
- 持久化单据素材库管理：[src/rlmtc/warehouse/library.py](../src/rlmtc/warehouse/library.py)
- 多后端视觉模型客户端：[src/rlmtc/warehouse/backends.py](../src/rlmtc/warehouse/backends.py)
- 5 阶段编排引擎、台账与 CLI：[src/rlmtc/warehouse/pipeline.py](../src/rlmtc/warehouse/pipeline.py)
- Web 工作台与内置单据渲染：[src/rlmtc/demo/server.py](../src/rlmtc/demo/server.py)、[src/rlmtc/demo/warehouse_sim.py](../src/rlmtc/demo/warehouse_sim.py)

## 本地持久化单据素材库（`data/warehouse/`）

服务启动时自动将 7 笔示例待核调拨单（`1200 × 840` 扫描仿真三联 ERP 单据）落盘至 `data/warehouse/builtin/<01..07>/`（含 `outbound.png`、`received.png`、`regions.json`、`meta.json`），且不覆盖用户手工替换的 PNG。Web 端通过左侧可折叠「**单据素材库**」边栏支持统一列表浏览、搜索、`+ 上传单据` 弹窗新增、替换编辑与删除，自定义单据持久化至 `data/warehouse/custom/<doc_id>/`（已被 `.gitignore` 排除）。

常用 REST API：

- `GET /api/warehouse/cases`：列出所有自定义与示例待核调拨单（含缩略图 URL 与坐标标注状态）
- `POST /api/warehouse/cases`：上传双单图片与可选 `regions.json` 并持久化保存（返回 `201`）
- `PUT /api/warehouse/case/{id}`：编辑自定义单据元数据、替换图片或更新标注
- `DELETE /api/warehouse/case/{id}`：永久删除自定义单据（示例单据返回 `400` 保护）
- `DELETE /api/warehouse/runs/{run_id}` / `DELETE /api/warehouse/runs`：删除单条或清空核单台账

## 5 阶段闭环流程

1. **视觉解析专家（`Qwen3-VL-8B-Instruct`）**：对出库单和实收明细使用 `extract` 模板，保留逐行记录与单号前导零；JSON 解析失败则整单转人工复核。
2. **规则对账引擎（`totals()`）**：按 `(sku_code, spec)` 分组求和；数量异常/缺失置 `None`，缺 SKU 或重复/非法行号抛出 `ValueError` 转人工；单号严格按原样字符串比较，冲突时暂停本批次核对。
3. **视觉取证规划器（`Qwen3-VL-4B · GRPO-50`）**：支持四个独立工具：`crop_sku_rows`、`zoom_qty_cell`（放大 2 倍，首框须为表头）、`collect_multi_rows`（须选全同目标全部 ID）、`crop_order_no`。由 `crop_evidence()` 基于可信标注裁剪双侧证据；若违反协议或未提供标注，自动安全拦截或降级复核。
4. **独立盲审专家（`Qwen3-VL-8B-Instruct`）**：用 `blind_prompt(target, anomaly, tool)` 构造不含初读预测值的零锚定隔离请求，避免锚定偏见。
5. **确定性终审引擎（`reconcile()`）与归档**：严格核对双方读数、行合计与判定状态，不一致或异常一律输出 `manual_review`，并将原图、证据图与 `report.json` 持久化到 `outputs/warehouse_runs/<run_id>/`。

## 7 笔示例待核调拨单

所有单据统一采用 `华东智慧总仓` 出库、`2026-12-24` 制单日期与连续调拨单号 `TR-00261224-001`–`TR-00261224-007`（保留前导零）。工作台首屏不剧透异常类型，启动双智能体核验后自动揭示差异、冲突或遮挡。

| 编号 | 待核调拨单 | 调拨单号 | 核验覆盖能力 |
| --- | --- | --- | --- |
| `01` | `TR-00261224-001 · 杭州城西电商仓`（默认） | `TR-00261224-001` | 7 行高密度 + 倒序 + 同值规格干扰（`SOCK-BLK-XL=48`），含 2 项差异与 1 项炭黑墨渍遮挡 |
| `02` | `TR-00261224-002 · 杭州西湖商超仓` | `TR-00261224-002` | 7 行饮料单，相邻同值干扰（`SKU-1042-S=42`）+ 热敏断针偏淡，`zoom_qty_cell` 2× 核清少收 6 件 |
| `03` | `TR-00261224-003 · 宁波北仑保税仓` | `TR-00261224-003` | 7 行日化单，同系多规格干扰（`SKU-1108-M=18`），`zoom_qty_cell` 2× 核清多发 4 盒 |
| `04` | `TR-00261224-004 · 苏州园区精益仓` | `TR-00261224-004` | 7 行茶叶礼盒单，行序完全打乱 `[5,2,7,1,6,3,4]`，按规格精确对齐零误报 |
| `05` | `TR-00261224-005 · 南京江宁冷链仓` | `TR-00261224-005` | 出库 7 行 / 实收满表 8 行，跨三冷库位 `15+25` vs `10+18+12`，`collect_multi_rows` 全量拼接放行 |
| `06` | `TR-00261224-006 · 无锡太湖分仓` | `TR-00261224-006` ≠ `060` | 6 行咖啡原料明细全一致，仅单号末两位颠倒，`crop_order_no` 取证并暂停本批次 |
| `07` | `TR-00261224-007 · 城南包装分仓` | `TR-00261224-007` | 7 行包材单，`BOX-L` 实收被不透明牛皮纸封签完全遮挡，`crop_sku_rows` 零脑补留存证据转人工 |

## 启动 Web 工作台与切换后端

```bash
make demo
# 访问 http://localhost:7860
```

点击右上角「**模型配置**」按钮可切换三种后端（同一套界面无缝切换）：

1. **离线仿真试跑（默认）**：本机零显存秒开；规则比对、裁剪放大、盲审校验与台账落盘均为真实代码运行，模型 JSON 输出采用预设示例。
2. **OpenAI 兼容 API（本机可真跑上传双单）**：填入百炼 DashScope（`https://dashscope.aliyuncs.com/compatible-mode/v1`）、Ollama（`http://127.0.0.1:11434/v1`）或自建 vLLM 地址与密钥。
3. **本地 GPU 真实权重（AutoDL / Modal 24 GB+）**：直接串行加载 `Qwen3-VL-8B-Instruct` 与 `outputs/full/full-cot-v2.1/grpo/checkpoint-50` 真跑；亦支持可选 `load_in_4bit=True`（需额外安装 `bitsandbytes`）。

## 命令行（CLI）调用

```bash
# 1. 对接 OpenAI 兼容 API（本机即可真跑，无需大显存 GPU）
PYTHONPATH=src .venv/bin/python -m rlmtc.warehouse.pipeline \
  --outbound path/to/outbound.png \
  --received path/to/received.png \
  --regions path/to/regions.json \
  --backend openai \
  --planner-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --reader-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api-key "$DASHSCOPE_API_KEY" \
  --planner-model qwen-vl-plus \
  --reader-model qwen-vl-max

# 2. 本地单卡 GPU（AutoDL / Modal 24GB+ 跑我们训好的 4B LoRA + 8B）
PYTHONPATH=src uv run --no-sync python -m rlmtc.warehouse.pipeline \
  --outbound path/to/outbound.png \
  --received path/to/received.png \
  --regions path/to/regions.json \
  --backend local_hf \
  --adapter outputs/full/full-cot-v2.1/grpo/checkpoint-50
```
