# RL-MTC

仓配智核 · 基于 Qwen3-VL 与强化学习的视觉工具规划与核单实验框架（v2.1）。

- 只训练 `Qwen3-VL-4B-Instruct` 的语言层 LoRA（SFT → GRPO），视觉编码器与连接层冻结。
- 可选的 `Qwen3-VL-8B-Instruct` 仅用于冻结读数器协同评测。
- 视觉工具协议 v2.1 支持 `box`、`highlight`、`keep`；表格题在 `box`/`highlight` 下允许同时组合行 `R` 与列 `C`；重复 ID 自动保序去重，`keep` 限 1–8 个、`box`/`highlight` 限 1–20 个；训练入口支持 `--from-base` 直训 GRPO。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `src/rlmtc/config.py` | 路径、模型别名、统一默认值与校验函数 |
| `src/rlmtc/tools/visual.py` | 视觉工具协议 v2.1、图像编辑、答案评分与留出校验 |
| `src/rlmtc/data/` | 数据抓取（`fetch.py`）、教师提取（`teacher.py`）、SFT 示范（`demos.py`）、构建（`build.py`）、打包与运行时清单（`package.py`） |
| `src/rlmtc/models/download.py` | 统一的 4B / 8B 权重下载与校验 CLI |
| `src/rlmtc/train/` | 断点管理（`checkpoint.py`）、规划（`planner.py`）、执行（`runner.py`）、ms-swift 插件（`plugin.py`）、监控（`monitor.py`） |
| `src/rlmtc/eval/` | 推理加载与 Conv3d 提速（`inference.py`）、状态缓存（`state.py`）、单模型（`single.py`）、8B 协同（`collab.py`）、选点（`validate.py`）、配对比较（`compare.py`） |
| `src/rlmtc/cloud/modal_app.py` | Modal 无服务器 GPU/CPU 任务入口 |
| `src/rlmtc/warehouse/checks.py` | 仓配双单核验规则与证据裁剪 |
| `configs/` | 集中管理训练超参、复核清单、表格留出、8B 清单与仓单提示词 |
| `scripts/` | 启动脚本与离线/模型检查脚本（`train.sh`、`check_dataset.py`、`check_weights.py`、`smoke_turn.py`、`smoke_cpu_step.py`） |
| `tests/` | 独立单元测试套件（不打入 Modal 运行镜像） |
| `docs/` | 架构、数据、实验记录、统一运维手册与仓单说明 |

## 快速开始

```bash
# 1. 本地离线测试与检查
make test
make check
make dry-run

# 2. 单卡训练（默认 smoke → pilot → full）
bash scripts/train.sh smoke
bash scripts/train.sh pilot

# 3. Modal 云端提交（详见 docs/operations.md）
PYTHONPATH=src uv run --locked --extra modal modal run --detach -m rlmtc.cloud.modal_app \
  --task train --stage pilot --gpu L40S --memory 40
```

## 统一默认值

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--batch-size`（评测/验证/协同） | `4` | 本地与 Modal 一致 |
| `--limit`（`eval` / `collab`） | `0` | 全量评测（`0` 始终表示全量） |
| `--limit`（`validate`） | `128` | 初筛 128 题，传 `--limit 0` 跑全量 813 题 |
| `--max-new-tokens` | `512` | 所有评测入口统一 |
| `--image-tokens`（缺省兜底） | `768` | 优先读适配器 `profile.json`，否则回退 768 |
| `--engine`（GRPO） | `vllm` | 可选 `vllm` 或 `transformers`，写入统一的 `engine` 字段 |

## 文档索引

- [架构与工具协议 v2.1](docs/architecture.md)
- [数据来源、筛选与复现](docs/data.md)
- [实验记录与评测结果](docs/experiments.md)
- [最终实验汇报 PPT](docs/assets/rlmtc_final_report.pptx)
- [运维手册（训练 / Modal / 评测 / 打包）](docs/operations.md)
- [仓配双单核验规范](docs/warehouse.md)

## 参考与许可

基于 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)、[VTool-R1](https://github.com/VTool-R1/VTool-R1)、[VTOOL/Refocus_Chart](https://huggingface.co/datasets/VTOOL/Refocus_Chart) 和 [ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data)。使用前请遵守各模型与数据集许可要求。
