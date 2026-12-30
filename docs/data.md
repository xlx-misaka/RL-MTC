# 数据工程、筛选与校验报告

训练与评测统一读取 `data/vtool/` 下的定稿文件。本文档集中记录数据清单、SHA-256 摘要、拒绝采样 CoT-SFT 合成统计、GRPO 隔离池构成与全链路重建校验方法。

## 1. 定稿数据清单（`data/vtool/`）

| 文件 / 目录 | 条数 / 数量 | SHA-256 前缀 | 用途 |
| --- | ---: | --- | --- |
| `sft.jsonl` | 2,000 | `6f7faf9643593d48` | **CoT-SFT 正式示范**（保留 84.15% 思维链） |
| `sft_short.jsonl` | 2,000 | `10b20aa7ca1b7bb9` | v1/v2.0 短答案示范备份 |
| `sft_cot_report.json` | 1 | - | CoT 拒绝采样分桶覆盖率与示例报告 |
| `manifest.jsonl` | 2,000 | - | 每张 SFT 原图与动作/编辑图的映射清单 |
| `grpo.jsonl` | 4,920 | `8048236c2afb78b1` | GRPO 候选全池（4,612 图表 + 308 表格） |
| `chart_val.jsonl` | 813 | `1959c3b4df084042` | 图表验证集（初筛默认前 128 题） |
| `table_val.jsonl` | 37 | `dce2c46b98afcb1d` | 固定表格留出验证集（[configs/table_val.json](../configs/table_val.json)） |
| `chart_test.jsonl` | 826 | `13b00214eb91f2d5` | 图表正式测试集（413 张图） |
| `table_test.jsonl` | 304 | `5a43f3b59805a8bf` | 表格正式测试集（243 张图） |
| `images/` | 6,296 张 | - | 训练、验证与测试共用原始图像 |
| `edits/` | 1,240 张 | - | SFT 示范预生成编辑图 |

> SFT 示范动作分布（2,000 条，每张原图一题）：`direct` 760、`box` 390、`highlight` 750、`keep` 100。

## 2. 原始来源、人工复核与防泄漏划分

- **上游数据源**：
  - [VTOOL/Refocus_Chart](https://huggingface.co/datasets/VTOOL/Refocus_Chart)（源自 `VTool-R1`，[arXiv:2505.19255](https://arxiv.org/abs/2505.19255)）：图表训练/测试 Parquet 与教师轨迹。
  - [ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data)（源自 `ReFocus`，[arXiv:2501.05452](https://arxiv.org/abs/2501.05452)）：图表验证集、表格图像与坐标标注。
- **去重与划分**：表格按 `VTabFact`、`VWTQ`、`VWTQ_syn` 去重，1,013 个唯一键以种子 `42` 置乱两次后按 70/30 划分训练/测试。
- **严格防泄漏**：训练池按文件摘要排除所有验证/测试原图，并做 RGB 像素级无泄漏校验；应用 [configs/review.json](../configs/review.json) 人工复核规则（修正 10 题、排除 43 题），固定留出 37 道表格验证题。
- **示范优先级**：优先保留 [configs/visual_review.jsonl](../configs/visual_review.jsonl) 人工标注，再补充通过校验的教师轨迹与对齐规则候选；只提取字面量工具调用，不将教师推理代码写入用户提示。

## 3. CoT-SFT 拒绝采样合成报告（v2.1）

使用 `rlmtc.data.cot` 调用 vLLM 驱动 `Qwen3-VL-4B-Instruct` 在不改变原 2,000 条动作标签与标准答案的前提下生成简短思维链，经答案精确校验后保留（L40S 耗时 **`402.9 s`**）：

| 指标 | 数值 |
| --- | ---: |
| 总样本 / 成功保留 CoT / 回退短答案 | `2,000` / **`1,683`（`84.15%`）** / `317` |
| Pass-1 命中 / Pass-2 挽救 | `1,586`（`79.3%`） / `97`（`4.9%`） |
| 平均 CoT 前缀长度 | `213.0` 字符（对比旧版短答案 `23.6` 字符） |

分桶 CoT 覆盖率（来源：`data/vtool/sft_cot_report.json`）：

| 题型与动作 | CoT 成功 | 回退短答案 | 总数 | 覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| `chart:direct` | 602 | 147 | 749 | 80.4% |
| `chart:box` | 321 | 54 | 375 | 85.6% |
| `chart:highlight` | 581 | 87 | 668 | 87.0% |
| `chart:keep` | 87 | 13 | 100 | 87.0% |
| `table:direct` | 10 | 1 | 11 | 90.9% |
| `table:box` | 14 | 1 | 15 | 93.3% |
| `table:highlight` | 68 | 14 | 82 | 82.9% |

## 4. GRPO 隔离训练池构成

| 阶段 | 总题数 | 图表占比 | 表格占比 | 说明 |
| --- | ---: | ---: | ---: | --- |
| 原始 `grpo.jsonl` | 4,920 | 4,612（93.7%） | 308（6.3%） | 完整训练池 |
| 开启 `--isolate-sft` 后 | **2,827** | **2,720（96.2%）** | **107（3.8%）** | 排除与 SFT 示范重合的原图 |
| 补齐至整批（`batch=8`） | **2,832** | - | - | 1 epoch 恰好为 **`354` 步** |

> 表格题在隔离后仅剩 3.8%（107 题），是导致 Full GRPO 后期整体策略被图表主导而出现「去工具化」的关键数据因素之一，详见 [experiments.md](experiments.md#34-图表-vs-表格训练轨迹拆解与去工具化原因)。

## 5. 重建与校验命令

```bash
# 1. 拉取原始数据集并构建定稿 v2.1 文件
PYTHONPATH=src uv run --locked python -m rlmtc.data.fetch
PYTHONPATH=src uv run --locked python -m rlmtc.data.build

# 2. （可选，需 GPU + vLLM）重新生成 CoT-SFT 示范（自动备份 sft_short.jsonl 并输出 sft_cot_report.json）
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.data.cot \
  --data data/vtool --model models/Qwen3-VL-4B-Instruct

# 3. 全量防泄漏、图像摘要与工具协议校验
PYTHONPATH=src uv run --locked --extra cpu python scripts/check_dataset.py --full --swift
```

全量检查核对文件摘要、RGB 像素级无泄漏、全部 SFT 编辑图回放和工具调用合法性。使用数据时请遵守上游数据集与论文许可。
