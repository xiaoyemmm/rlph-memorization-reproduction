# Random Label Prediction Heads 论文复现

本项目复现 **Random Label Prediction Heads for Studying Memorization in Deep Neural Networks** 的核心思想：冻结已经训练好的骨干网络，在中间层接入随机标签预测头，用探针对完全随机标签的拟合能力来度量各层表示中的记忆化信息。

复现以 **CIFAR-10 + ResNet-18** 为主线，包含端到端训练脚本、RLPH 探针训练、随机标签比例消融、多 seed 稳定性验证、分析指标与课程报告材料。

## 项目亮点

| 模块 | 内容 |
|---|---|
| 方法实现 | ResNet-18 CIFAR 适配版、多层 RLPH 探针、随机标签数据集 |
| 训练流程 | 骨干网络训练、冻结骨干、RLPH 探针训练、自动分析 |
| 实验配置 | CPU smoke、本机过夜、标准参考、H800 高性能配置 |
| 结果分析 | 记忆化分数、达到阈值速度、ratio 消融、seed 稳定性 |
| 文档材料 | 技术设计文档、课程报告、PPT 大纲 |

## 目录结构

```text
configs/      实验配置文件
src/          模型、数据、训练、分析代码
scripts/      训练、RLPH、分析和一键运行入口
tests/        单元测试和轻量集成测试
docs/         技术设计文档、课程报告与 PPT 大纲
```

以下内容不会提交到 Git：`data/`、`experiments/`、checkpoint、运行日志、缓存目录和本地智能体过程文件。

## 环境安装

```bash
pip install -r requirements.txt
```

快速检查：

```bash
python -m pytest tests/ -q
```

当前测试覆盖数据集、随机标签、RLPH 模块、训练接口、分析路径和 H800 配置契约。

## 快速运行

先用 smoke 配置验证完整链路：

```bash
python scripts/run_all.py --config configs/smoke.yaml
```

smoke 配置只使用少量样本和短 epoch，用于确认数据下载、训练、RLPH、分析和绘图流程可运行。

标准参考实验：

```bash
python scripts/run_all.py --config configs/default.yaml --seed 42 --random-ratio 0.5
```

H800 全量实验：

```bash
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 0.5
```

运行后输出会写入：

```text
experiments/ratio_x.xx/seed_xx/
experiments/h800/ratio_x.xx/seed_xx/
```

## 实验配置

| 配置 | 用途 |
|---|---|
| `configs/smoke.yaml` | 快速验证完整链路 |
| `configs/cpu_overnight.yaml` | CPU 本机较短训练 |
| `configs/default.yaml` | 标准参考配置 |
| `configs/h800.yaml` | H800 全量配置，200 epoch 骨干 + 100 epoch RLPH |

H800 配置启用 AMP、channels-last、TF32、warmup + cosine 调度，并将输出隔离到 `experiments/h800/`。

## 已复现实验结果

主实验：`ratio=0.5, seed=42`，ResNet-18 骨干训练 200 epoch，RLPH 训练 100 epoch。

| Layer | Memorization Score | Speed to 15% |
|---|---:|---:|
| layer1 | 0.11644 | not reached |
| layer2 | 0.13966 | not reached |
| layer3 | 0.22480 | 30 epochs |
| layer4 | 0.12924 | not reached |

核心观察：`layer3` 的随机标签拟合能力最强，说明中后层表示更容易暴露样本特定信息。

## 随机标签比例消融

| Random Ratio | layer1 | layer2 | layer3 | layer4 | 主要观察 |
|---:|---:|---:|---:|---:|---|
| 0.00 | 0.11470 | 0.12462 | 0.15830 | 0.10956 | 纯净标签下仍有轻微信号 |
| 0.25 | 0.11428 | 0.14252 | 0.20326 | 0.11722 | 轻度噪声增强 layer3 信号 |
| 0.50 | 0.11644 | 0.13966 | 0.22480 | 0.12924 | 中等噪声下 layer3 显著增强 |
| 0.75 | 0.11332 | 0.14316 | 0.26560 | 0.13890 | 高噪声下 layer3 最强 |
| 1.00 | 0.10786 | 0.10524 | 0.10542 | 0.10864 | 极端随机标签下接近随机基准 |

从 `ratio=0.0` 到 `ratio=0.75`，layer3 记忆化分数持续升高；`ratio=1.0` 回落到随机基准附近，作为负对照说明 RLPH 信号不是方法本身的 artifact。

## Seed 稳定性

`ratio=0.5` 下重复三次：

| Seed | layer1 | layer2 | layer3 | layer4 | layer3 Speed |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.11644 | 0.13966 | 0.22480 | 0.12924 | 30 |
| 123 | 0.11728 | 0.14484 | 0.21896 | 0.11892 | 32 |
| 456 | 0.11452 | 0.14168 | 0.22958 | 0.12526 | 28 |

layer3 均值为 `0.22445`，标准差为 `0.00434`，说明主结论在不同随机种子下稳定。

## 文档

| 文件 | 说明 |
|---|---|
| `docs/spec.md` | 完整技术设计文档 |
| `docs/report.md` | 深度学习课程设计报告 |
| `docs/method_ppt_outline.md` | 方法复现 PPT 大纲 |
| `docs/report_ppt_outline.md` | 论文详细报告 PPT 大纲 |

## 复现实验命令

单个 ratio：

```bash
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 0.25
```

只重新分析已有日志：

```bash
python scripts/analyze.py --config configs/h800.yaml --seed 42 --random-ratio 0.5
```

完整 ratio 消融可依次运行：

```bash
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 0.0
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 0.25
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 0.5
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 0.75
python scripts/run_all.py --config configs/h800.yaml --seed 42 --random-ratio 1.0
```

## 说明

本仓库仅包含可公开的复现代码、配置、测试和课程文档。数据集、模型权重、实验日志、生成图表和本地运行过程文件均通过 `.gitignore` 排除，以保持仓库轻量、清晰和可复现。
