# 运维手册（训练 · 评测 · Modal · 打包）

所有命令默认在仓库根目录执行。统一超参配置见 [configs/training.json](../configs/training.json)。

## 1. 训练规格与显存档位

| 规模 | SFT 示范 / 步数 | GRPO 步数 | 保存间隔 | 用途 |
| --- | ---: | ---: | ---: | --- |
| `smoke` | 32 / 2 | 4 | 4 | 验证链路、交接与保存 |
| `pilot` | 2,000 / 125 | 50 | 10 | 验证显存、速度与初步效果 |
| `full` | 2,000 / 125 | 615（`--isolate-sft` 后 354） | 50 | 正式训练（4,920 题；隔离 SFT 原图后 2,832 题） |

| 参数 | 40 GB 档 | 48 GB 档 |
| --- | --- | --- |
| 单图视觉 token 上限 | 768 | 896 |
| 最大序列长度 | 4,096 | 4,096 |
| 每题采样 / 生成批量 | 8 / 16 | 8 / 16 |
| 微批量 / 梯度累积（pilot、full） | 4 / SFT 4, GRPO 16 | 4 / SFT 4, GRPO 16 |
| 默认 GRPO 引擎 | `vllm`（colocate, mem_util=0.38） | `vllm`（colocate, mem_util=0.38） |

常用实验开关（每次建议只改一项，本地与 Modal 通用）：
`--engine {vllm,transformers}`、`--from-base`、`--init-from-sft <ckpt>`、`--resume-from <ckpt>`、`--isolate-sft`、`--resample`、`--micro-batch {1,2,4}`、`--grpo-micro-batch {1,2,4,8}`、`--grpo-rank {32,64}`、`--pilot-steps {30,50,100}`、`--grpo-lr <lr>`、`--grpo-beta <beta>`。

## 2. 本地单卡训练与检查

```bash
# 准备数据与权重
PYTHONPATH=src uv run --locked python -m rlmtc.data.fetch
PYTHONPATH=src uv run --locked python -m rlmtc.data.build
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.models.download --model 4b

# 预检与试跑
make test
make check
make check-weights
make dry-run

# 启动训练
bash scripts/train.sh smoke
bash scripts/train.sh pilot
bash scripts/train.sh full --resume-from outputs/full/<run>/grpo/checkpoint-50
```

运行产物位于 `outputs/<stage>/<北京时间-stage-可选标签-4位ID>/`，包含 `run.json`、`prepared/`、`sft/`、`grpo/`（`profile.json`、`logging.jsonl`、`trajectories.jsonl`、`summary.json`、`checkpoint-N/`）。

## 3. Modal 云端运行

`train`、`validate`、`eval`、`collab` 均通过 `.spawn()` 提交并打印 `[SUBMITTED] ... | call=fc-...`，配合 `--detach` 可在关闭本地终端后继续运行。

```bash
export PYTHONPATH=src
cli=(uv run --locked --extra modal modal)
run=/vol/outputs/pilot/<运行目录>/grpo

# 准备数据与权重（CPU 容器）
"${cli[@]}" run -m rlmtc.cloud.modal_app --task prep
"${cli[@]}" run -m rlmtc.cloud.modal_app --task download --models 4b --workers 8

# 预检与训练
"${cli[@]}" run -m rlmtc.cloud.modal_app --task preflight --gpu L40S
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task train --stage pilot --gpu L40S --memory 40 \
  --swanlab-secret swanlab-secret --swanlab-name baseline

# 断点续训 / 复用 SFT
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task train --stage pilot --gpu L40S --memory 40 \
  --resume-from "$run/checkpoint-20"
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task train --stage pilot --gpu L40S --memory 40 \
  --init-from-sft /vol/outputs/pilot/<run>/sft/checkpoint-125 --isolate-sft --resample

# 验证（默认 --batch-size 4，--limit 128；传 --limit 0 跑全量 813 题）
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task validate --gpu L40S --model 4b --run-dir "$run" --split chart_val --prefix 36
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task validate --gpu L40S --model 4b --run-dir "$run" --split chart_val
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task validate --gpu L40S --model 4b --run-dir "$run" --split table_val --limit 0

# 单模型与 8B 协同评测（默认 --limit 0 全量，eval --batch-size 4 / collab --batch-size 12；中断加 --resume）
"${cli[@]}" run -m rlmtc.cloud.modal_app --task download --models 8b --workers 8
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task eval --gpu L40S --model 4b --adapter "$run/checkpoint-50" --split chart_test
"${cli[@]}" run --detach -m rlmtc.cloud.modal_app \
  --task collab --gpu L40S --adapter "$run/checkpoint-50" --split chart_test --text-ablation

# 下载结果
"${cli[@]}" volume get rlmtc-state outputs/pilot ./outputs/pilot
```

## 4. 本地评测

```bash
# 检查点选点（复用缓存；--prefix N 仅评前 N 题，需对齐 batch-size）
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.eval.validate \
  --run outputs/pilot/<run>/grpo --split chart_val --limit 128 --batch-size 4

# 单模型与配对比较
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.eval.single \
  --adapter outputs/pilot/<run>/grpo/checkpoint-50 --split chart_test --out outputs/eval/grpo.jsonl
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.eval.compare \
  outputs/eval/sft.jsonl outputs/eval/grpo.jsonl

# 8B 协同评测（传入 --adapter 时仅对比 8B direct vs 训练后 4B+8B，省略未训练 base 4B+8B；
# 默认 --edit-mode overlay 原图叠加高亮/框选保留完整上下文，--max-new-tokens 1024，统一格式约束（不限推理句数）；
# --edit-mode zoom 可用于裁剪放大消融；--text-ablation 可分离标签提示与编辑图收益；
# 默认 --batch-size 12（A800 80GB）；RTX 5090 32GB 等小显存卡可显式传 --batch-size 4）
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.eval.collab \
  --adapter outputs/full/full-cot-v2.1/grpo/checkpoint-50 \
  --split chart_test --edit-mode overlay --max-new-tokens 1024 --batch-size 12 \
  --text-ablation --out outputs/collab_v3/chart_test
```

## 5. 监控与排障

- 核心指标：`reward`、`tool_rate`、`group/effective_rate`、`group/zero_signal_steps`、`tool/paired_gain`、`tool/invalid_rate`、`kl`、`grad_norm`、`gpu/peak_reserved_ratio`。
- 评测日志：`[DEVICE]` 应包含 `conv3d_patched=1`；`[DECODE]` 分别输出 `prep`、`transfer`、`generate` 耗时。
- SwanLab 离线补传：`uv run --locked --extra gpu swanlab sync <swanlog/run-xxx>`。

## 6. 打包 AutoDL 部署套件与启动双模型 Web 演示台

```bash
# 生成轻量部署套件 dist/rlmtc-kit.tar + .sha256
make kit
make kit-check

# 启动「仓配核单」Web 工作台（本机默认离线模式秒开；AutoDL 24GB+ 可直接选本地 GPU 权重）
make demo
# 若在远端 AutoDL 启动，使用 SSH 端口转发到本地浏览器打开 http://localhost:7860：
# ssh -N -L 7860:127.0.0.1:7860 -p <端口> root@<主机>
```

部署机校验后解压 `rlmtc-kit.tar` 至仓库目录，再将包内 `data/vtool_autodl.tar` 解压至 `data/vtool/`，即可按第 2 节或第 4 节执行训练与全量评测。

## 7. CoT-SFT 示范合成与归档复现

```bash
# 生成拒绝采样 CoT-SFT（需 GPU + vLLM）
PYTHONPATH=src uv run --locked --extra gpu python -m rlmtc.data.cot \
  --in data/vtool/sft_short.jsonl --out data/vtool/sft.jsonl \
  --report data/vtool/sft_cot_report.json

# 完整零重训还原（GitHub + dist/ 两份归档包）
sha256sum -c rlmtc-data-and-experiments-v2.1.tar.gz.sha256 rlmtc-core-loras-v2.1.tar.gz.sha256
tar -xzf rlmtc-data-and-experiments-v2.1.tar.gz
tar -xzf rlmtc-core-loras-v2.1.tar.gz
```
