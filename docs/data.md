# VTool-R1 / ReFocus 数据

从项目根目录执行 `uv sync --locked`、`uv run --locked python prep/fetch.py`、
`uv run --locked python prep/build.py`。已生成文件无需重新下载。原始元数据索引在 data/raw，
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
构建时可用 `python prep/build.py --table-repeat 3`（默认 3）对有效非泄漏的表格训练题过采样，
再用有效图表题补足至 5000 条（不修改原始 `table_train.jsonl`）；
按图片文件 SHA-256 排除与三份评估集重合的图片，过滤无有效正面积框的样本，保留同表不同题。
没有做视觉近重复检测。该抽样分数不等同论文复现实验。

每题 images 为相对路径列表，messages 是图片占位符和原题，solution 为原答案字符串，metadata 为工具环境使用的框，
source 和 figure_id 标明来源。仅将问题与图片发给模型，solution 仅在奖励计算中使用。此版没有 CORD、仓配合成题、
SFT 轨迹或证据真值。建议先用原版结果奖励。JSONL 是统一数据格式，需由训练端注入原版工具提示并执行工具，
不能当作已经接好工具的 ms-swift 训练脚本。保留对 [VTool-R1][ref-4] 及 ReFocus 和原始任务数据的引用，遵守各自许可。

[ref-1]: https://huggingface.co/datasets/VTOOL/Refocus_Chart
[ref-2]: https://huggingface.co/datasets/ReFocus/ReFocus_Data
[ref-3]: https://github.com/VTool-R1/VTool-R1/blob/main/preprocess/table_dataset_creator.py
[ref-4]: https://github.com/VTool-R1/VTool-R1
