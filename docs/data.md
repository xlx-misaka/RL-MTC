# 训练数据从哪里来

训练直接读取 `data/vtool/` 下的定稿数据。Pilot 和 Full 共用同一批题，更新步数不同。

| 文件 | 数量 | 用途 |
| --- | ---: | --- |
| `sft.jsonl` | 2,000 | 每张原图一道题，学习直接回答或编辑一次后回答 |
| `manifest.jsonl` | 2,000 | 与 SFT 逐行对应，记录题目 ID、原图、工具、选区和示范来源 |
| `grpo.jsonl` | 4,920 | 4,612 道图表题和 308 道表格题。模型只看原图和用户提示，标准答案供评分器使用 |
| `images/`、`edits/` | 原图与 1,240 张编辑图 | 两阶段和评测共用原图，只有 SFT 引用预生成的编辑图 |
| `chart_val.jsonl`、`table_val.jsonl` | 813、37 | 验证和选点 |
| `chart_test.jsonl`、`table_test.jsonl` | 826、304 | 最终测试 |

图片路径相对于 `data/vtool/`。启动时 [训练入口](../src/train/launch.py) 把路径展开到本机，在运行目录的 `prepared/` 写入本次使用的 JSONL。Smoke 从首两批复核示范中按工具配额取 32 条，GRPO 取清洗后的前 31 题。默认 GRPO 包含 SFT 用过的题，两阶段数量不能相加。使用 `--isolate-sft` 会按原图排除示范涉及的所有题，剩 2,827 题。

## 原始来源与划分

[下载脚本](../src/prep/fetch.py) 将数据和上游索引放在 `data/raw/`，构建前核对 LFS SHA-256 或 Git blob ID。

- [VTOOL/Refocus_Chart](https://huggingface.co/datasets/VTOOL/Refocus_Chart) 的训练和测试 Parquet 提供 14,344 道训练题、826 道测试题，以及图像、工具坐标和训练教师轨迹。
- [ReFocus/ReFocus_Data](https://huggingface.co/datasets/ReFocus/ReFocus_Data) 提供 813 道图表验证题、表格原图和三份带坐标的标注。
- 表格参照 [VTool-R1 处理脚本](https://github.com/VTool-R1/VTool-R1/blob/main/preprocess/table_dataset_creator.py)，依次按 VTabFact、VWTQ、VWTQ_syn 的键去重。1,013 个唯一键以种子 42 两次置乱，取前 30% 向上取整为测试，剩 709 题。保留图片原始字节，行列框转成像素坐标。为复现本批复核记录，沿用按标签建字典的区域编号，同名行列可能只保留最后一个框。

## 从 5,000 道候选题到 4,920 道训练题

1. [构建脚本](../src/prep/build.py) 按图片文件摘要排除图表验证、图表测试和表格测试中出现的原图。保留 350 道有有效框的表格题，同表可有多题。以种子 42 置乱图表训练集，按原图去重补入 4,650 题，再用种子 42 混排。最终保留的图表题中有 17 道只能直接回答。
2. [复核清单](../src/train/review.json) 按 ID、原图、题干和原答案逐项核对。修正 10 题，排除 43 题，剩 4,957 题。修正不减少题数。例如法国 2020 年的标答由 2.27 改为 2.28。排除项包括题意不明、缺少精确读数，以及与验证题 chart_val-162 解码像素相同的 chart_train-956。
3. [固定留出](../src/train/table_val.json) 37 道表格题，包括 27 道 VWTQ 和 10 道 VTabFact。候选限定在原始前 32 题之外且图片只出现一次，按来源分别取 `sha256("42:" + id)` 升序靠前的题。两阶段均排除这些图片。旧版模型可能已见过这些题。
4. 其余 4,920 题写入 GRPO，包含 4,791 张不同原图。每行的 `record_id` 可与示范清单的 `id` 关联，`region_map` 供工具执行。教师轨迹、编辑图和正确动作不进入 GRPO 提示。

## 示范候选

[教师提取](../src/prep/teacher.py) 按原始行号、图 ID 和题干关联图表训练题。末答必须通过项目评分器。直答需明确声明无需操作且没有编辑图。编辑需有编辑图，且单次白名单调用、唯一标签和关注框一致。只解析字面量，不执行上游代码。通过的 2,262 个候选包括直答 822、画框 485、高亮 955。候选仅在构建时使用。

[示范生成器](../src/train/demos.py) 优先保留[固定标注](../src/train/visual_review.jsonl)，过滤部分时间区间歧义和偏移框。画框与高亮共用单区域候选池，减少工具与坐标轴方向的关联。自动遮挡要求教师和题干规则选中同一密集图区域，并留出中心两侧的空间。

| 清单中的 origin | 条数 | 依据 |
| --- | ---: | --- |
| `reviewed`、`visual` | 100、50 | 对照原图复核 |
| `column_review` | 59 | 核对题目和表头，尚未逐图验证 |
| `teacher` | 1,311 | 沿用教师动作与选区 |
| `teacher_region` | 480 | 沿用教师选区，调整工具 |

最终包含 1,892 条图表示范、108 条表格示范，其中 198 条涉及多个区域。[工具配额](architecture.md#sft-示范构造) 为直答 760、画框 390、高亮 750、遮挡 100。

## 重建和核验

已有定稿或解压套件可直接训练。需要从原始数据复现时，在项目根目录运行以下命令。重建会更新定稿，修改标注应修改上述复核清单或固定标注。

```bash
uv run --locked python src/prep/fetch.py
uv run --locked python src/prep/build.py
uv run --locked --extra cpu python -m src.tests.check --full --swift
```

全量检查验证文件摘要、训练与评测集之间的 RGB 像素重复、示范答案和编辑回放。缩放、裁剪等近重复仍可能遗漏，自动检查也无法保证每个标答和选区语义正确。使用数据时保留 [VTool-R1](https://github.com/VTool-R1/VTool-R1)、ReFocus 与原始任务的引用并遵守各自许可。
