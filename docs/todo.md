# 待办清单与后续计划（TODO）

基于当前已完成进度（v2.1 + CoT-SFT + Full GRPO 354 步、全部 11 个权重双端备份、双域验证集出分与 GitHub CI 绿勾），按优先级整理剩余待办。历史成绩与分析详见 [实验记录与评测结果](experiments.md)。

## P0｜立刻收尾（零算力成本）

- [ ] **提交并推送文档更新**：提交 `docs/experiments.md`、`docs/todo.md`、`README.md` 与 `src/rlmtc/data/package.py`，确认 GitHub Actions CI 保持绿勾。
- [ ] **准备部署包（如选 AutoDL）**：执行 `make kit && make kit-check` 生成 `dist/rlmtc-kit.tar` 与 `.sha256` 校验文件。

## P1｜核心闭环：正式测试集评测（`chart_test` + `table_test`）

> 本机 `RTX 5060 Laptop 8 GB` 无法按 BF16 同口径运行 4B/8B 评测，需使用 **AutoDL 单卡 4090（24 GB，约 ¥3–¥4）** 或 **新 Modal 账号（\$30 免费额度）**。

- [ ] **全量测试集对比评测**（`chart_test` 826 题 + `table_test` 304 题，合计 1,130 题，参数 `--batch-size 4 --image-tokens 768 --max-new-tokens 512`）：
  - [ ] `Base (v2.1)`（无 adapter）
  - [ ] `CoT-SFT`（`outputs/full/full-cot-v2.1/sft/checkpoint-125`）
  - [ ] `GRPO-354`（`outputs/full/full-cot-v2.1/grpo/checkpoint-354`，单模型首选）
  - [ ] （可选）`GRPO-50`（`outputs/full/full-cot-v2.1/grpo/checkpoint-50`，高工具率代表）
- [ ] **显著性检验**：用 `rlmtc.eval.compare` 对 `Base → CoT-SFT`、`CoT-SFT → GRPO-354`、`Base → GRPO-354` 计算图像分组配对 bootstrap 95% CI。
- [ ] **回填文档**：将最终测试集成绩与 CI 写入 [experiments.md](experiments.md) 并整理答辩/交付图表。

## P2｜加分项：4B + 8B 协同评测与仓配业务 Demo

- [ ] **8B 冻结读数协同评测**（需 **48 GB GPU**）：
  - [ ] 同步/下载 `Qwen3-VL-8B-Instruct` 权重（`--task download --models 8b --workers 8`）。
  - [ ] 使用高工具率断点 **`GRPO-50`**（图表工具率 `86.72%`、表格 `67.57%`）执行 `collab --text-ablation`，分离「标签文字提示」与「编辑图视觉高亮」各自收益。
  - [ ] 将 `collab` 消融结论补充至 [experiments.md](experiments.md)。
- [ ] **仓配双单核验联调**（可选）：结合 [仓配双单核验规范](warehouse.md) 与 `src/rlmtc/warehouse/checks.py` 跑通演示样例，用于项目展示。

## P3｜下一代模型迭代（v2.2，解决去工具化）

针对 Full GRPO 第 100 步后出现的去工具化现象（详见 [experiments.md](experiments.md#34-图表-vs-表格训练轨迹拆解与去工具化原因)）：

- [ ] **过滤 `all_ok` 简单题**：剔除 Base/CoT-SFT 多次采样全对的题目，把算力集中到真正有梯度的难题，提升 `effective_rate`。
- [ ] **提升表格与密集难例占比**：当前 GRPO 隔离池中表格仅 107 题（`3.8%`），补充带框表格数据或做轻度过采样。
- [ ] **引入高分辨率增益工具 `crop/zoom`**：在原图画框/高亮之外新增真实局部裁剪放大动作，让工具在小字/密集柱图场景具备不可替代的像素增益。
- [ ] **（可选）探索温和工具约束 / R1-Zero `--from-base` 对照**：对比 `CoT-SFT → GRPO` 与直接 `Base → GRPO` 在保留工具率上的差异。

## 资源与复用备忘

| 资源项 | 当前状态 |
| --- | --- |
| 本地权重备份 | `outputs/full/full-cot-v2.1/` 完整保存全部 11 个目录（`sft/63, 125, merged` + `grpo/50..354`），总计约 13 GB，已通过完整性校验 |
| SwanLab 看板 | 5 条历史与主实验全部 `FINISHED`，命名与本地目录一一对应 |
| Modal 旧号（`xlx-misaka`） | 仅剩约 \$0.04，仅保留历史日志参考 |
| Modal 新号（`zmhs-123` / `new-acct`） | 已完成 `table_val-all` 与 3 模型 `chart_val-128`，剩余免费额度约 \$0.05–\$0.15（不足以跑测试集） |
| 复用提示 | 后续无论在 AutoDL 还是新 Modal 号跑测试，直接上传本地 `sft/merged/` 与目标 LoRA（如 `grpo/checkpoint-354` / `50`）即可，**无需重新训练** |
