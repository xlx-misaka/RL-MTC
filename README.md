# RL-MTC

仓配智核 · 基于 Qwen3-VL 与强化学习的视觉工具规划与双模型仓配核单系统（v2.1）。

- 只训练 `Qwen3-VL-4B-Instruct` 的语言层 LoRA（CoT-SFT → Full GRPO），视觉编码器与连接层冻结。
- 冻结的 `Qwen3-VL-8B-Instruct` 用于协同读数消融与仓配双单初读/独立盲审。
- 视觉工具协议 v2.1 支持 `box`、`highlight`、`keep`；表格题在 `box`/`highlight` 下允许同时组合行 `R` 与列 `C`；重复 ID 自动保序去重，`keep` 限 1–8 个、`box`/`highlight` 限 1–20 个；训练入口支持 `--from-base` 直训 GRPO。

## 核心实测成绩（AutoDL RTX 5090 BF16，零无效调用）

| 评测集 | 最优模型 | 准确率 | 关键增量 / 对比 |
| --- | --- | ---: | --- |
| **全量综合（n=1,130）** | **`GRPO-50` + 冻结 8B（双模型协同）** | **74.87%**（Macro **73.97%**） | 全表第一；较单模型 `GRPO-50` **`+6.37 pp*`**，双赛道超越 8B 直答 |
| `chart_test` (n=826) | `GRPO-354`（单模型）/ `4B+8B` 协同 | **76.88%** / **75.91%** | 单模较 Base `+28.57 pp*`，领先 8B 直答 `75.06%` **`+1.82 pp`**（1.28 s/题） |
| `table_test` (n=304) | `GRPO-50` + 冻结 8B / `GRPO-354` | **72.04%** / **65.13%** | 协同较 `GRPO-354` **`+6.91 pp*`**，较 8B 直答 `70.07%` `+1.97 pp` |

完整分析与统计检验见 [实验记录与评测总报告](docs/experiments.md) 与 [23 页最终汇报 PPT](docs/assets/仓配智核_RL-MTC_最终汇报.pptx)。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `src/rlmtc/config.py` | 路径、模型别名、统一默认值与校验函数 |
| `src/rlmtc/tools/visual.py` | 视觉工具协议 v2.1、图像编辑、答案评分与留出校验 |
| `src/rlmtc/data/` | 抓取（`fetch.py`）、教师提取（`teacher.py`）、示范（`demos.py`）、CoT 拒绝采样（`cot.py`）、构建（`build.py`）、打包清单（`package.py`） |
| `src/rlmtc/models/download.py` | 统一的 4B / 8B 权重下载与校验 CLI |
| `src/rlmtc/train/` | 断点（`checkpoint.py`）、规划（`planner.py`）、执行（`runner.py`）、ms-swift 插件（`plugin.py`）、监控（`monitor.py`） |
| `src/rlmtc/eval/` | 推理与 Conv3d 提速（`inference.py`）、状态缓存（`state.py`）、单模型（`single.py`）、8B 协同（`collab.py`）、选点（`validate.py`）、配对检验（`compare.py`） |
| `src/rlmtc/warehouse/` | 仓配核单规则与裁剪（`checks.py`）、持久化单据素材库（`library.py`）、多后端视觉客户端（`backends.py`）、5 阶段编排引擎与台账 CLI（`pipeline.py`） |
| `src/rlmtc/demo/` | 「仓配核单」Web 工作台（`server.py`、`store.py`、`warehouse_sim.py`、`static/index.html`） |
| `src/rlmtc/cloud/modal_app.py` | Modal 无服务器 GPU/CPU 任务入口 |
| `configs/` | 集中管理训练超参、复核清单、表格留出、8B 清单与仓单提示词 |
| `scripts/` | 启动脚本与离线/模型检查脚本 |
| `tests/` | 独立单元测试套件（不打入 Modal 运行镜像） |
| `docs/` | 架构、数据、实验总报告、运维手册、仓配系统说明与汇报 PPT |

## 快速开始

```bash
# 0. 安装锁定依赖（按需二选一：CPU 离线验收 / GPU 训练评测）
uv sync --locked --extra cpu   # 或 --extra gpu

# 1. 启动「仓配核单」双模型 Web 工作台（默认离线秒开，支持切换 API / 本地 GPU）
make demo
# 访问 http://localhost:7860

# 2. 本地离线质量验收（Ruff + Pyright + 85 项单元测试）
make qa
make check
make dry-run

# 3. 单卡训练（默认 smoke → pilot → full）
bash scripts/train.sh smoke
bash scripts/train.sh pilot

# 4. Modal 云端提交（详见 docs/operations.md）
PYTHONPATH=src uv run --locked --extra modal modal run --detach -m rlmtc.cloud.modal_app \
  --task train --stage pilot --gpu L40S --memory 40
```

## 统一默认值

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--batch-size`（评测/验证/协同） | `4`（`collab` 为 `12`） | `collab` 面向 A800 80GB 默认 `12`，32GB 显存可传 `--batch-size 4` |
| `--limit`（`eval` / `collab`） | `0` | 全量评测（`0` 始终表示全量） |
| `--limit`（`validate`） | `128` | 初筛 128 题，传 `--limit 0` 跑全量 813 题 |
| `--max-new-tokens` | `512`（`collab` 为 `1024`） | 协同 8B 读数默认 1024 防长表截断 |
| `--edit-mode`（`collab`） | `overlay` | `overlay`（原图叠加高亮/框选保留完整上下文）或 `zoom`（裁剪放大） |
| `--image-tokens`（缺省兜底） | `768` | 优先读适配器 `profile.json`，否则回退 768 |
| `--engine`（GRPO） | `vllm` | 可选 `vllm` 或 `transformers`，写入统一的 `engine` 字段 |

## 文档索引

- [架构与工具协议 v2.1](docs/architecture.md)
- [数据工程、筛选与校验报告](docs/data.md)
- [实验记录与评测总报告](docs/experiments.md)
- [最终汇报 PPT（23 页，含内嵌演示视频）](docs/assets/仓配智核_RL-MTC_最终汇报.pptx)
- [中期汇报 PPT（11 页，仓配核单系统设计）](docs/assets/中期汇报.pptx)
- [运维手册（训练 / Modal / 评测 / 演示 / 打包）](docs/operations.md)
- [仓配双单核验系统](docs/warehouse.md)

## 参考文献

1. Bai et al. (2025). *Qwen3-VL Technical Report*. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631) · 模型权重：[Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)（Apache-2.0）。
2. Wu et al. (2025). *VTool-R1: VLMs Learn to Think with Images via Reinforcement Learning on Multimodal Tool Use* (ICLR 2026). [arXiv:2505.19255](https://arxiv.org/abs/2505.19255) · [GitHub](https://github.com/VTool-R1/VTool-R1) · 数据集：[VTOOL/Refocus_Chart](https://huggingface.co/datasets/VTOOL/Refocus_Chart)。
3. Fu et al. (2025). *ReFocus: Visual Editing as a Chain of Thought for Structured Image Understanding*. [arXiv:2501.05452](https://arxiv.org/abs/2501.05452) · 数据集：[ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data)。
4. Shao et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)。
5. Zhao et al. (2024). *SWIFT: A Scalable lightWeight Infrastructure for Fine-Tuning* (`ms-swift`). [arXiv:2408.05517](https://arxiv.org/abs/2408.05517) · [modelscope/ms-swift](https://github.com/modelscope/ms-swift)（Apache-2.0）。

## 开源许可

本仓库源代码采用 [Apache License 2.0](LICENSE) 开源许可。上游模型权重（`Qwen3-VL` 系列）与数据集（`VTOOL/Refocus_Chart`、`ReFocus/ReFocus_Data`）仍受其各自原始许可协议约束，使用前请确认合规。
