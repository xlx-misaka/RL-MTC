# VTool-R1 / ReFocus 数据

从项目根目录执行 `uv sync --locked`、`uv run --locked python src/prep/fetch.py`、
`uv run --locked python src/prep/build.py`。已生成文件无需重新下载。原始元数据索引在 data/raw，
构建前检查上游 LFS SHA-256 或 Git blob ID。

- [VTOOL/Refocus_Chart][ref-1] 提供图表训练集和测试集。
  `data/raw/chart-{train,test}.parquet` 包含官方 agent 提示、图片及工具元数据。
  使用 training-v2 时优先用这两个文件。
- [ReFocus/ReFocus_Data][ref-2] 提供原图表验证集 data/raw/val.parquet、表格压缩包与三份带框标注。
  原仓库旧 Google Drive 链接访问失败。
- 表格按 [VTool-R1 表格脚本][ref-3] 先 VTabFact、VWTQ、VWTQ_syn 去重，再以种子 42 两次置乱，
  取前 30% 向上取整为测试。按当前源文件共 1013 个唯一键。data/vtool/table_{train,test}.parquet 保留原图字节，
  不做二次 JPEG 压缩。并非作者发布的逐字节原件。行列框转像素坐标，figure_bbox 保留源文件归一化值。

## JSONL 使用

从 data/vtool 或上传包解压目录解析 images 相对路径。chart_train/val/test 共 14344/813/826 题，
table_train/test 共 709/304 题。新构建的表格元数据以列表 `[label, bbox]` 保存行列框，避免同名行列被字典覆盖（训练与评测仍兼容旧版字典）。
完整划分有 4 张 Chart 图和 140 张 Table 图跨训练测试出现。
不要把 pilot 或 smoke 再叠加进全量训练集。

上传包包含 teacher.jsonl、smoke_32、pilot_5000 和三份评估 JSONL 及其所需图片。smoke 是 pilot 的前 32 题。
构建时保留符合条件的表格题，每条使用一次，再用有效图表题补足至 5,000 条。
按图片文件 SHA-256 排除与三份评估集重合的图片，过滤无有效正面积框的样本，保留同表不同题。
运行 `python -m src.tests.check --full --swift` 可检查文件摘要、解码后的 RGB 像素重合和全部示范的编辑结果。缩放、裁剪等近重复图片仍可能遗漏。该抽样分数不等同论文复现实验。

准备训练输入时，SFT 和 GRPO 共用 [训练题复核清单](../src/train/review.json)。
按题目 ID、图片、题干和原答案精确核对，修正 10 题，排除 43 题，剩余 4,957 题。排除项包含与 chart_val-162 像素相同的 chart_train-956。原始 smoke 的 32 题中有 1 题缺少可核对的精确读数，GRPO 可用 31 题。
从中固定留出 [37 道表格题](../src/train/table_val.json)，包括 27 道 VWTQ 和 10 道 VTabFact。
只选 smoke 之外、每张图片在池中只出现一次的题，按 `sha256("42:" + id)` 升序分来源取样。
SFT 与 GRPO 都排除这些图片，默认训练池剩余 4,920 题。旧 SFT 可能已见过这些题。
命中记录写入 `prepared/*.review.json`。原始 JSONL、验证集和测试集保持不变。

每题 images 为相对路径列表，messages 是图片占位符和原题，solution 为原答案字符串，metadata 为工具环境使用的框，
source 和 figure_id 标明来源。GRPO 的标准答案只交给奖励函数。
图表训练 Parquet 包含教师轨迹。SFT 仅使用核验后的动作和标准答案，构造方法见
[示范生成](../src/train/demos.py)。训练时每次按当前机器的绝对路径重新生成两阶段输入。
保留对 [VTool-R1][ref-4] 及 ReFocus 和原始任务数据的引用，遵守各自许可。

[ref-1]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[ref-2]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[ref-3]: https://github.com/VTool-R1/VTool-R1/blob/main/preprocess/table_dataset_creator.py
[ref-4]: https://github.com/VTool-R1/VTool-R1

## 示范候选

`src/prep/build.py` 会自动建立 `teacher.jsonl`。已有原始 Parquet 和旧训练池时，在项目根目录运行
`uv run --locked python -m src.prep.teacher` 即可重建。这个文件只含训练题 ID、行摘要、动作和区域 ID。
评测集和 GRPO 都不读取教师示范。

1. [提取脚本](../src/prep/teacher.py) 核验原始图表训练文件，按行号、图 ID 和题干关联训练池。教师末答必须通过项目原有评分器，不放宽单位、百分号或货币匹配。
2. 直答要求明确声明无需操作且没有编辑图。编辑要求有编辑图、单次白名单调用、唯一标签匹配及一致的关注框。仅解析字面量，不运行上游代码。当前通过 2,262 条，含直答 822、画框 485、高亮 955。
3. [固定示范](../src/train/visual_review.jsonl) 包含前两批看图复核的 100 条、追加看图复核的 50 条和核对题目与表头的 59 条。最后一组标为 `column_review`，尚未逐图验证。表格只采用固定示范。
4. 图表自动示范过滤部分时间区间歧义和偏移框。单区域画框和高亮共用候选池，固定种子抽取，降低工具与坐标轴的关联。自动 Keep 限教师与题干规则选中同一密集图区域且中心两侧都有足够空间的样本。
5. 最终 2,000 条包括固定示范 209 条、沿用教师动作 1,311 条和采用教师区域调整工具的 480 条。图表 1,892 条，表格 108 条，多区域示范 198 条。自动筛选无法保证所有选区语义正确。
6. 默认 GRPO 复用训练池，不能将两阶段样本数相加当作独立题数。可用 `--isolate-sft` 排除示范图片。动作分布见 [SFT 示范构造](architecture.md#sft-示范构造)。
