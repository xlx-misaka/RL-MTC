# RL-MTC · Qwen3-VL-8B + ReFocus

单卡 LoRA GRPO，面向 RTX PRO 6000 96GB。只使用 VTool-R1 / ReFocus 数据。
见 [训练、断点恢复、预算和评估](docs/training.md) 与 [数据处理说明](docs/data.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `train/` | 模型下载、训练入口、视觉工具、奖励插件与评估 |
| `prep/` | 下载原始数据、构造样本和打包 |
| `tests/` | 数据、权重、工具交互和梯度检查 |
| `docs/` | 训练方案、数据说明和项目 PPT（PPT 仅本地） |
| `data/raw/`、`data/vtool/` | 原始数据与项目使用的 ReFocus 数据 |
| `models/` | 模型权重，可在训练机上单独下载 |
| `outputs/prepared/` | 本机生成的绝对路径 JSONL，换机器后自动重建 |
| `outputs/{smoke,pilot,full}/` | 各阶段检查点和训练记录 |
| `dist/` | 本地构建的数据包、AutoDL 套件和 SHA-256 校验文件 |

在项目根目录重新打包时依次运行 `python3 prep/package.py` 和 `python3 prep/kit.py`。
在 `dist/` 下执行 `sha256sum -c rlmtc-kit.tar.sha256` 校验套件。

## AutoDL

上传 `dist/rlmtc-kit.tar` 至 /root/autodl-tmp。
解压后把本地 models/Qwen3-VL-8B-Instruct 整个目录复制到 RL-MTC/models 下，或者用下载器取相同版本。
套件不含权重和虚拟环境。以下命令要求 Linux x86_64、uv、curl、可运行 CUDA 12.8 PyTorch 的驱动，以及支持硬件 BF16 的 Ampere+ 显卡（Turing 如 RTX 2080 Ti 不支持）。

```bash
cd /root/autodl-tmp
mkdir -p RL-MTC && cd RL-MTC
tar xf ../rlmtc-kit.tar
mkdir -p data/vtool outputs
tar xf data/vtool_autodl.tar -C data/vtool
uv sync --locked --extra gpu
# 已经上传模型时将下一行改成 python3 train/model.py --verify
python3 train/model.py --workers 8
uv run --locked --extra gpu python -m tests.check_weights
uv run --locked --extra gpu python -m tests.check --swift
uv run --locked --extra gpu python -m tests.test_turn
uv run --locked --extra gpu bash train/run.sh smoke
```

检查 4 步小跑结果与生成内容，确认返回图参与下一次回答。通过后再开正式训练。pilot 是可选的独立计时任务。

```bash
uv run --locked --extra gpu bash train/run.sh pilot
uv run --locked --extra gpu bash train/run.sh full
```

## 本地检查

在项目根目录运行以下命令。`uv.lock` 仅锁定 Linux x86_64（Windows 本地请使用 WSL2/Linux，或直接运行 `python -m tests.test_vtool` 验证工具/评分逻辑）。CPU 组与 GPU 组互斥，请在各自的机器上使用对应的 extra。已有项目目录无需再次解包数据。

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m tests.test_vtool
uv run --locked --extra cpu python -m tests.check --swift
uv run --locked --extra cpu python -m tests.test_turn
uv run --locked --extra cpu python -m tests.cpu_step
```

cpu_step 使用随机初始化的小模型和脚本指定的回答验证一次 LoRA 梯度更新，不产生正式 adapter。
正式训练由 train/run.sh 调用 ms-swift，插件为 train/refocus_plugin.py，评估使用 train/eval.py。
不把工具执行率解释为工具选择正确率。
