# RL-MTC

仓配智核 · 视觉工具规划与核单实验

用 ReFocus 图表和表格问答训练 [Qwen3-VL-4B-Instruct][planner]。
模型可以直接回答，也可以先框选、高亮或遮挡区域，再看图回答。
只训练 4B 的语言层 LoRA。可选的 [8B 读数器][model] 仅用于协同评测。

[快速训练](#快速训练) · [训练方案](docs/4b-training.md) · [续训与日志](docs/training.md) ·
[Modal](docs/modal.md) · [数据](docs/data.md) · [评测](#评测)

## 快速训练

在项目根目录使用 Bash 和 uv。自租 GPU 和 Modal 二选一。
每次启动都会自动生成示范，完成 SFT 再加载同一份 LoRA 做 GRPO。

### 自租 GPU / AutoDL

默认单张 48 GB 卡，也支持 A100 40 GB。需要 Linux x86_64、curl、原生 BF16
和兼容 CUDA 12.8 版 PyTorch 的驱动。建议预留 100 GB 磁盘。

**数据和 4B 权重已就绪时**，先试跑，确认两个阶段都打印 `[SAVE ]` 和 `[DONE ]`。

```bash
uv run --locked --extra gpu bash train/run.sh smoke
```

正式训练独立启动，直接运行以下命令。

```bash
uv run --locked --extra gpu bash train/run.sh full
```

首次使用请先完成以下准备。已解压 [AutoDL 套件](docs/training.md#autodl-套件)
可跳过前两行。已有完整 4B 权重可跳过下载。登录 SwanLab 后自动同步，未登录默认离线记录。

```bash
uv run --locked python prep/fetch.py
uv run --locked python prep/build.py
uv run --locked --extra gpu python train/download_4b.py
uv run --locked --extra gpu swanlab login
```

### Modal

在 Modal 创建包含 `SWANLAB_API_KEY` 的 Secret，命名为 `swanlab-secret`。
首次使用先登录并将数据和 4B 下载到持久卷 `rlmtc-state`。

```bash
uv run --locked --extra modal modal setup
uv run --locked --extra modal modal run modal_app.py --task prep
uv run --locked --extra modal modal run modal_app.py --task download --models 4b
```

提交单张 L40S 试训，正式训练将 `smoke` 改为 `full`。GPU 任务会产生费用。

```bash
uv run --locked --extra modal modal run modal_app.py --task train \
  --stage smoke --gpu L40S --swanlab-secret swanlab-secret
```

省略 `--swanlab-secret` 可离线记录。上传已有数据、续训和下载结果见 [Modal 指南](docs/modal.md)。

## 训练规模与显存

| 规模 | SFT 示范 / 更新步数 | GRPO 更新步数 | 用途 |
| --- | --- | ---: | --- |
| `smoke` | 32 / 2 | 4 | 检查工具交互、两阶段交接和保存 |
| `pilot` | 最多 1,000 / 63 | 50 | 测显存和耗时 |
| `full` | 最多 1,000 / 63 | 625 | 在 5,000 条训练题上正式训练 |

三种规模共用[一套配置](train/profiles.json)，每次新实验从基座开始。
SFT 示范从同一训练池按规则生成，建议正式训练前[抽查选区](docs/training.md#检查示范)。

默认使用第一张可见卡。40 GB 和 48 GB 档每图分别最多 768 和 896 个视觉 token。
用 `--gpus 1` 选择第二张卡，`--memory 40` 可手动降档。没有 GPU 也能预览两阶段命令。

```bash
uv run --no-project --python 3.11 bash train/run.sh smoke --dry-run
```

## 输出与续训

每次运行在 `outputs/<规模>/<运行目录>/` 创建独立目录。
`prepared/` 保存训练输入，`sft/` 和 `grpo/` 分别保存配置、逐步日志、检查点和结束摘要。
终端与 SwanLab 记录训练指标。训练奖励不能代替测试集准确率。

中断后按原规模传入实际检查点，保留原 SFT 目录。
详见[恢复规则](docs/training.md#启动与续训)和[离线日志补传](docs/training.md#训练监控)。

```bash
uv run --locked --extra gpu bash train/run.sh full \
  --resume outputs/full/实际运行目录/grpo/checkpoint-50
```

## 评测

### 按验证集选择检查点

训练结束后，把路径换成 GRPO 阶段的 `[READY]` 目录。默认用 64 道验证题快速检查，
评估已保存的每 100 步检查点及末步。正式选点加 `--limit 0` 跑完整验证集。

```bash
uv run --locked --extra gpu python -m train.validate \
  --run outputs/full/实际运行目录/grpo
```

`[BEST ]` 打印最佳适配器路径，同分取较早一步。结果在 `grpo/validation/` 下。
固定适配器后再做[基座、SFT、GRPO 测试集对照](docs/training.md#测试集评估)。

### 协同评测

[协同评测指南](docs/collaboration.md) 对比 8B 直接读图、基座 4B 辅助、训练后 4B 辅助三组结果。
8B 独立读图，不接收 4B 的答案。报告准确率、工具调用率、耗时和配对置信区间。

ReFocus 提供区域标注。[仓配双单核验](docs/collaboration.md#仓配双单核验)
仍需外部定位和独立仓单测试集。目前没有真实 GPU 训练结果或仓单准确率数据。

## 开发与交付

- [数据构建](docs/data.md) 说明公开数据来源、抽样和图片去重。
- [训练方案](docs/4b-training.md) 说明工具协议、奖励规则、超参数和验收方法。
- [CPU 自检](docs/training.md#本地-cpu-检查) 覆盖训练参数、工具轨迹和小模型更新。
- [AutoDL 打包](docs/training.md#重新打包) 使用 `python prep/kit.py` 一次生成代码和数据套件。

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
