# 数据来源、筛选与复现

训练与评测直接读取 `data/vtool/` 下的定稿文件。

| 文件 | 条数 | 用途 |
| --- | ---: | --- |
| `sft.jsonl` / `manifest.jsonl` | 2,000 | 每张原图一道题（直答 760、box 390、highlight 750、keep 100） |
| `grpo.jsonl` | 4,920 | 4,612 道图表题 + 308 道表格题（开启 `--isolate-sft` 后排除示范原图剩 2,827 题） |
| `images/`、`edits/` | 原图与 1,240 张编辑图 | 两阶段与评测共用原图，仅 SFT 引用编辑图 |
| `chart_val.jsonl`、`table_val.jsonl` | 813、37 | 验证与检查点选择 |
| `chart_test.jsonl`、`table_test.jsonl` | 826、304 | 最终测试报告 |

## 原始来源与去重

- [VTOOL/Refocus_Chart](https://huggingface.co/datasets/VTOOL/Refocus_Chart)：图表训练/测试 Parquet 与教师轨迹。
- [ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data)：图表验证集、表格图像与坐标标注。
- 表格按 VTabFact、VWTQ、VWTQ_syn 去重，1,013 个唯一键以种子 42 置乱两次后按 70/30 划分训练/测试。
- 训练池按文件摘要排除所有验证/测试原图，应用 [configs/review.json](../configs/review.json) 人工复核规则（修正 10 题、排除 43 题），并留出 [configs/table_val.json](../configs/table_val.json) 的 37 道表格验证题。
- SFT 示范优先保留 [configs/visual_review.jsonl](../configs/visual_review.jsonl) 人工标注，再补充通过校验的教师轨迹与对齐规则候选；只提取字面量调用，不将教师推理或代码写入用户提示。

## 重建与校验

```bash
PYTHONPATH=src uv run --locked python -m rlmtc.data.fetch
PYTHONPATH=src uv run --locked python -m rlmtc.data.build
PYTHONPATH=src uv run --locked --extra cpu python scripts/check_dataset.py --full --swift
```

全量检查核对文件摘要、RGB 像素级无泄漏、全部 SFT 编辑图回放和工具调用合法性。使用数据时请遵守上游数据集与论文许可。
