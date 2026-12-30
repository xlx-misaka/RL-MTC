# 架构与视觉工具协议 v2.1

`rlmtc.train.runner` 默认按顺序调度两个独立进程：先执行 SFT，再在 CPU 上将 SFT LoRA 合并到基座（`sft/merged/`），最后以合并模型为基座和 KL 参考策略挂载全新 LoRA 启动 GRPO。也支持传入 `--from-base` 跳过 SFT 直接从基座启动 GRPO（用于保留原始 CoT 推理能力）。只训练 4B 的语言层 LoRA，视觉编码器与连接层冻结；8B 仅参与冻结读数器协同评测。

## 训练路线

| 阶段 | 输入 | 输出 | 验证目标 |
| --- | --- | --- | --- |
| 基线 | 原始 4B | 验证集逐题预测 | 原始工具调用与答题能力 |
| SFT | `sft.jsonl`（2,000 条） | SFT LoRA 与 `sft/merged/` | 学习直答与单步编辑协议 |
| GRPO | `sft/merged/` + `grpo.jsonl`（4,920 题） | GRPO LoRA 检查点 | 自主决策是否及如何调用工具 |
| 验收 | 基座 / SFT / GRPO | 图像分组配对 bootstrap 区间 | 相对 SFT 的真实准确率增益 |

## 视觉工具协议 v2.1

实现位于 [visual.py](../src/rlmtc/tools/visual.py)，ms-swift 插件注册位于 [plugin.py](../src/rlmtc/train/plugin.py)。不接受模型生成的 Python 代码或本地路径。

```text
第一轮  {"tool":"highlight","ids":["R3","C2"]}
执行    基于 R3、C2 像素坐标生成编辑图（保留原图）
第二轮  <answer>128</answer>
评分    精确匹配标准答案得 1 分，否则 0 分（工具调用本身无额外奖励）
```

- **合法动作**：`box`（红框定位）、`highlight`（半透明高亮）、`keep`（遮挡同轴未选区域），或直接输出 `<answer>...</answer>`。
- **选区规则（v2.1）**：每轮最多执行一次工具，`ids` 须均为存在的区域标签，重复 ID 自动按首次出现顺序去重；`keep` 限 1–8 个，`box` / `highlight` 限 1–20 个。图表编辑与 `keep` 必须为单轴；**表格的 `box` / `highlight` 允许同时组合行 `R` 与列 `C`**，用于定位单元格交叉区域。
- **评分器**：提取最后一个合法 `<answer>...</answer>`（容忍标签内 `<` / `>` 及前置简短推理），统一大小写、空白、句末标点与千分位，保留货币符号和百分号语义，支持表格 `"|||"` 多答案无序多重集合匹配。

## SFT → GRPO 交接

SFT 末步权重合并至 `sft/merged/` 并写入 `.merged.json` 清单。GRPO 以合并目录作为 `--model` 重新挂载新 LoRA，确保第 0 步 KL 散度接近 0、参考策略严格等于 SFT 而非未微调基座。GRPO 检查点目录内同时写出 `model_manifest.json`，评测加载器据此校验基座与 SFT 身份。

## 推理加速（PyTorch 2.9.x）

`pyproject.toml` 锁定 `torch==2.9.1`。Qwen3-VL 视觉分支的 `patch_embed.proj`（`nn.Conv3d`）在批量传入数千个 patch 时会触发 cuDNN 严重性能回退。训练时 `ms-swift` 自动进行 patch；独立评测在 [inference.py](../src/rlmtc/eval/inference.py) 的 `patch_vision_conv3d` 中对单 patch 形状走等价的 `F.linear` 路径，启动日志打印 `conv3d_patched=1`。

## 参考方法

- 视觉编辑链式推理（`box` / `highlight` / `keep`）：`ReFocus`（[arXiv:2501.05452](https://arxiv.org/abs/2501.05452)）与 `VTool-R1`（[arXiv:2505.19255](https://arxiv.org/abs/2505.19255)）。
- 组相对策略优化（GRPO）：`DeepSeekMath`（[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)）。
- 单卡训练框架：`ms-swift`（[arXiv:2408.05517](https://arxiv.org/abs/2408.05517)）。
