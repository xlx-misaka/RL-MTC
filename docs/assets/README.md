# 仓库素材与产物目录索引

本目录存放可纳入 Git 追踪的演示文稿素材，大体积训练数据、模型权重与历史运行产物均通过 `.gitignore` 在本地管理。

## 受版本控制素材（`docs/assets/`）

| 文件 | 说明 | 大小 |
| --- | --- | --- |
| [仓配智核_RL-MTC_西电杭研院_最终定稿.pptx](仓配智核_RL-MTC_西电杭研院_最终定稿.pptx) | 西电杭研院最终答辩幻灯片（23 页，含同步实测数据与内嵌视频） | ~6.4 MB |
| [rlmtc_final_report.pptx](rlmtc_final_report.pptx) | RL-MTC 精简汇报幻灯片（12 页） | ~2.5 MB |
| [warehouse_system_deck.pptx](warehouse_system_deck.pptx) | 仓配核单系统设计与中期汇报幻灯片 | ~1.3 MB |

## 本地持久化目录（`.gitignore` 排除）

| 目录 | 用途 | 管理方式 |
| --- | --- | --- |
| `data/warehouse/builtin/` | 7 笔示例待核调拨单落盘副本（`outbound.png` / `received.png` / `regions.json` / `meta.json`） | 服务启动自动生成；可直接替换磁盘 PNG |
| `data/warehouse/custom/` | Web 左侧「单据素材库」通过「+ 上传单据」保存的自定义调拨单素材 | 通过 Web UI 或 REST API 新增、编辑、删除 |
| `data/vtool/` | 图表/表格训练与评测数据集（6,296 张图 + JSONL） | 见 [docs/data.md](../data.md) |
| `outputs/warehouse_runs/` | 每次仓配双单核验归档报告与证据图 | 通过 Web「核单台账」查看、导出 CSV、单条删除或一键清空 |
| `outputs/eval/`、`outputs/collab_v2/`、`outputs/full/` | 正式评测与训练 LoRA 检查点 | 见 [docs/experiments.md](../experiments.md) |
| `dist/` | 可移植打包归档（数据 + 核心 LoRA 适配器 + SHA-256 校验） | 见 [docs/operations.md](../operations.md) |
