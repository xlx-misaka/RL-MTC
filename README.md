# RL-MTC

仓配智核 · 视觉工具规划与核单实验

用 ReFocus 图表和表格问答训练 [Qwen3-VL-4B-Instruct][planner]。
模型可以直接回答，也可以先框选、高亮或遮挡区域，再看图回答。
只训练 4B 的语言层 LoRA。可选的 [8B 读数器][model] 仅用于协同评测。

已完成 Modal GPU [pilot 试训](docs/training.md#modal-试训基线与对照)。新实验默认使用 vLLM 生成 GRPO 轨迹，可加 `--engine transformers` 回退。[两步对照结果](docs/training.md#grpo-生成引擎)仅用于估计速度，尚无真实仓单准确率数据。

## 快速训练

默认训练数据在 `data/vtool/`。SFT 读取 `sft.jsonl` 的 2,000 条示范，GRPO 读取 `grpo.jsonl` 的 4,920 道题。详见[数据来源、筛选与复现](docs/data.md)。

- **Modal**　按 [云端指南](docs/modal.md) 先跑 smoke，再跑 pilot。GPU 任务会计费。
- **自租单卡**　按 [训练指南](docs/training.md) 准备 Linux、数据和 4B 权重，在项目根目录运行以下命令。

```bash
uv run --locked --extra gpu bash src/train/run.sh smoke
uv run --locked --extra gpu bash src/train/run.sh pilot
```

确认两阶段均完成保存，再用 [验证集](docs/evaluation.md) 选择检查点。看结果时从
[运行目录](docs/training.md#启动与续训) 下的 `grpo/summary.json` 开始。

## 文档与源码

| 任务 | 指南 | 源码 |
| --- | --- | --- |
| 理解工具调用、SFT 和 GRPO | [技术架构](docs/architecture.md) | [视觉工具](src/train/vtool.py) |
| 准备数据、理解划分和去重 | [数据](docs/data.md) | [数据处理](src/prep/) |
| 配置单卡训练、查看日志、打包 | [训练指南](docs/training.md) | [训练](src/train/) · [权重下载](src/weights/) |
| 对比基座、SFT、GRPO 和 8B 协同效果 | [评测](docs/evaluation.md) | [评测脚本](src/evaluation/) |
| 提交云端任务、下载结果 | [Modal](docs/modal.md) | [云端入口](src/modal_app.py) |
| 核对出库单和实收明细 | [仓单核验](docs/warehouse.md) | [业务规则](src/warehouse/) |
| 本地预检 | [CPU 检查](docs/training.md#本地-cpu-检查) | [测试](src/tests/) |

源码和测试统一放在 `src/`。数据、权重、实验输出和部署包依次位于 `data/`、`models/`、
`outputs/` 和 `dist/`。演示材料见源码仓库中的 `docs/assets/`（部署包不含演示附件）。

## 数据与参考项目

- [Qwen3-VL-4B-Instruct][planner] 提供视觉工具规划基座。
- [Qwen3-VL-8B-Instruct][model] 提供冻结的读数器。
- [VTool-R1][vtool] 和 [training-v2][training] 提供视觉工具训练的参考实现。
- [VTOOL/Refocus_Chart][chart] 和 [ReFocus/ReFocus_Data][refocus] 提供公开数据。
- [assignment5-alignment][alignment] 提供训练日志和实验记录的设计参考。

本项目使用受限 JSON 工具、抽样训练池和规则评分。与上游论文比较时需说明这些差异，
并遵守各模型及数据集的许可和引用要求。

[planner]: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
[model]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
[vtool]: https://github.com/VTool-R1/VTool-R1
[training]: https://github.com/VTool-R1/training-v2
[chart]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[refocus]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[alignment]: https://github.com/xlx-misaka/assignment5-alignment
