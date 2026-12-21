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

上传包包含 smoke_32、pilot_5000 和三份评估 JSONL 及其所需图片。smoke 是 pilot 的前 32 题。
构建时保留符合条件的表格题，每条使用一次，再用有效图表题补足至 5,000 条。
按图片文件 SHA-256 排除与三份评估集重合的图片，过滤无有效正面积框的样本，保留同表不同题。
没有做视觉近重复检测。该抽样分数不等同论文复现实验。

准备训练输入时，SFT 和 GRPO 共用 [人工复核清单](../src/train/review.json)。
按题目 ID、图片、题干和原答案精确核对，修正 2 题，排除 3 题，复核后剩余 4,997 题。
从中固定留出 [37 道表格题](../src/train/table_val.json)，包括 27 道 VWTQ 和 10 道 VTabFact。
只选 smoke 之外、每张图片在池中只出现一次的题，按 `sha256("42:" + id)` 升序分来源取样。
SFT 与 GRPO 都排除这些图片，默认训练池剩余 4,960 题。旧 SFT 可能已见过这些题。
命中记录写入 `prepared/*.review.json`。原始 JSONL、验证集和测试集保持不变。

每题 images 为相对路径列表，messages 是图片占位符和原题，solution 为原答案字符串，metadata 为工具环境使用的框，
source 和 figure_id 标明来源。GRPO 的标准答案只交给奖励函数。
SFT 先按问题和区域生成动作，再用标准答案监督最终回复。原始数据没有专家轨迹，构造方法见
[示范生成](../src/train/demos.py)。训练时每次按当前机器的绝对路径重新生成两阶段输入。
保留对 [VTool-R1][ref-4] 及 ReFocus 和原始任务数据的引用，遵守各自许可。

[ref-1]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[ref-2]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[ref-3]: https://github.com/VTool-R1/VTool-R1/blob/main/preprocess/table_dataset_creator.py
[ref-4]: https://github.com/VTool-R1/VTool-R1

## 示范候选

**固定版本**　采用本地 `data/vtool/pilot_5000.jsonl` 的 4,650 条图表题和 350 条表格题。
SFT 从此训练池选取示范，GRPO 复用完整训练池。两阶段存在训练样本重用，不能合计为 6,000 道独立题。
保存数据文件 SHA-256、入选 ID、工具参数、图像摘要、筛选原因和种子 42。
云端使用同一份数据。重新构建后应重新统计。

**本地初筛**　使用 [区域解析器](../src/train/vtool.py) 提取有效区域。对标签去首尾空白、忽略大小写，
保留长度至少 2、图内唯一且在问题中按完整词边界出现的标签。命中 1–3 个同轴区域时计为候选。
下表记录初筛规模，实际生成还会过滤干扰词、全局问题并检查画面变化。此次按图片路径比对，训练池与三份评估集没有相同路径。

| 类型 | 命中一个区域 | 命中两至三个区域 | 候选合计 |
| --- | ---: | ---: | ---: |
| 图表 | 2,355 | 194 | 2,549 |
| 表格 | 110 | 24 | 134 |
| 合计 | 2,465 | 218 | 2,683 |

候选属于弱标注。问题含年份、单位或同名字段时仍可能误匹配。未命中的题也不能自动标为直答。

动作配额与监督方式见 [SFT 示范构造](architecture.md#sft-示范构造)。
