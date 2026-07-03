# 技术设计文档 (Spec)
# Random Label Prediction Heads — 深度网络记忆化研究复现

| 字段 | 内容 |
|------|------|
| 项目 | 深度学习课程论文复现 |
| 文档版本 | v1.0 |
| 日期 | 2026-07-03 |
| 状态 | Draft → Ready for Codex |

---

## 1. 背景与动机

### 1.1 问题陈述

深度神经网络在训练过程中会同时学习"泛化性特征"和"记忆化特征"。Zhang et al. (2017) 发现 DNN 能完美拟合随机标签，说明其具有强大的记忆化能力。然而，**逐层度量记忆化**的方法一直缺乏轻量级、非侵入式的手段。

### 1.2 论文贡献

论文 "Random Label Prediction Heads for Studying Memorization in Deep Neural Networks" 提出 RLPH 方法：
- 在已训练网络的中间层接入简单的线性探针
- 用完全随机的标签训练探针（骨干冻结）
- 通过探针对随机标签的拟合能力量化该层的记忆化程度

核心假设：如果某层表示已"记住"了训练样本的个体信息，则从该表示出发可以预测任何标签（包括随机标签）。

### 1.3 复现目标

1. 完整实现 RLPH 方法
2. 在 CIFAR-10 上复现主实验
3. 完成随机标签比例消融实验
4. 生成可视化分析图表
5. 产出方法复现 PPT 大纲 + 论文报告 PPT 大纲（≥20页）

---

## 2. 系统约束

### 2.1 硬件环境

| 资源 | 规格 |
|------|------|
| CPU | Intel i5-1340P (12C/16T) |
| RAM | 32 GB |
| GPU | 无独显（Intel Iris Xe 集显） |
| 存储 | 本地 SSD |
| 运行模式 | CPU-only，过夜训练（~6-8h 预算） |

### 2.2 软件环境

- OS: Windows 11 Home
- Python: 3.9+
- PyTorch >= 2.0 (CPU build)
- 不使用 CUDA / MPS

### 2.3 非功能性约束

- `num_workers=0`（Windows multiprocessing 兼容）
- Batch size ≤ 64（CPU 内存友好）
- 所有随机操作必须可复现（固定 seed）
- 实验数据和 checkpoint 不入版本控制

---

## 3. 架构设计

### 3.1 模块依赖图

```
┌─────────────────────────────────────────────────┐
│                  scripts/                        │
│  train_backbone.py → train_rlph.py → analyze.py │
└─────────┬──────────────┬──────────────┬─────────┘
          │              │              │
          ▼              ▼              ▼
┌─────────────┐  ┌─────────────┐  ┌──────────────┐
│ src/training│  │ src/models  │  │ src/analysis │
│  trainer    │  │  backbone   │  │ memorization │
│  rlph_trainer│ │  rlph       │  │ visualization│
│  metrics    │  │  wrapper    │  └──────────────┘
└──────┬──────┘  └──────┬──────┘
       │                │
       ▼                ▼
┌─────────────┐  ┌─────────────┐
│  src/data   │  │  src/utils  │
│  datasets   │  │  config     │
│ random_labels│ │  logger     │
└─────────────┘  │  seed       │
                 └─────────────┘
```

### 3.2 数据流

```
CIFAR-10 原始数据
       │
       ▼
┌─────────────────────┐
│ RandomLabelDataset  │ ← 部分样本标签替换为随机（训练骨干时用）
│ RLPHLabelDataset    │ ← 全部随机标签（训练 RLPH 时用）
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  ResNetBackbone     │ → logits + {layer1, layer2, layer3, layer4} 特征
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  RLPHWrapper        │ → 骨干 logits + 各层 RLPH logits
│   ├─ backbone (冻结)│
│   └─ MultiLayerRLPH │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Metrics / Analysis │ → memorization_score, memorization_speed
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Visualization      │ → PNG 图表
└─────────────────────┘
```

---

## 4. 接口定义

### 4.1 模型层

```python
# src/models/backbone.py
class ResNetBackbone(nn.Module):
    layer_dims: dict[str, int]  # {"layer1": 64, "layer2": 128, ...}

    def forward(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """返回 (logits, {layer_name: feature_map})"""

def get_backbone(arch: str, num_classes: int, pretrained: bool = False) -> ResNetBackbone
```

```python
# src/models/rlph.py
class RandomLabelPredictionHead(nn.Module):
    def __init__(self, in_channels: int, spatial_size: int, hidden_dim: int, num_classes: int)
    def forward(self, feature_map: Tensor) -> Tensor  # [B, num_classes]

class MultiLayerRLPH(nn.Module):
    probes: nn.ModuleDict  # {layer_name: RandomLabelPredictionHead}
    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]
```

```python
# src/models/wrapper.py
class RLPHWrapper(nn.Module):
    def freeze_backbone(self) -> None
    def unfreeze_backbone(self) -> None
    def forward(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]
    def get_rlph_parameters(self) -> Iterator[Parameter]
    def get_backbone_parameters(self) -> Iterator[Parameter]
```

### 4.2 数据层

```python
# src/data/random_labels.py
class RandomLabelDataset(Dataset):
    """返回 (image, label, true_label, is_random_flag)"""
    def __init__(self, base_dataset, random_ratio: float, num_classes: int, seed: int)

class RLPHLabelDataset(Dataset):
    """返回 (image, random_label)"""
    def __init__(self, base_dataset, num_classes: int, seed: int)
```

### 4.3 训练层

```python
# src/training/trainer.py
class BackboneTrainer:
    def train_epoch(self, dataloader) -> dict[str, float]   # {"loss": ..., "accuracy": ...}
    def evaluate(self, dataloader) -> dict[str, float]

# src/training/rlph_trainer.py
class RLPHTrainer:
    def train_epoch(self, dataloader) -> dict[str, float]   # {"layer1/loss": ..., "layer1/accuracy": ...}
    def evaluate(self, dataloader) -> dict[str, float]
```

### 4.4 分析层

```python
# src/training/metrics.py
def compute_memorization_score(rlph_accuracies: dict[str, list[float]]) -> dict[str, float]
def compute_memorization_speed(rlph_accuracies: dict[str, list[float]], threshold: float) -> dict[str, int]

# src/analysis/memorization.py
def analyze_layer_memorization(experiment_dir: str) -> dict
def compare_random_ratios(experiment_base_dir: str, ratios: list[float], seed: int) -> dict

# src/analysis/visualization.py
def plot_rlph_accuracy_curves(layer_accuracies, save_path, title) -> None
def plot_memorization_scores(scores, save_path) -> None
def plot_ratio_comparison(ratio_results, save_path) -> None
```

---

## 5. 实验设计矩阵

### 5.1 主实验

| 变量 | 值 |
|------|-----|
| 数据集 | CIFAR-10 |
| 骨干网络 | ResNet-18 (CIFAR 适配: 3x3 首层, 无 maxpool) |
| 训练 epoch | 200 |
| RLPH 探针层 | layer1, layer2, layer3, layer4 |
| RLPH 训练 epoch | 50 |
| 随机标签比例(骨干训练) | 50% |
| 随机种子 | 42 |

### 5.2 消融实验

| 消融维度 | 变量范围 |
|----------|---------|
| 随机标签比例 | 0%, 25%, 50%, 75%, 100% |
| 多次运行 | seed ∈ {42, 123, 456} |
| (可选) RLPH hidden_dim | 64, 128, 256, 512 |
| (可选) 骨干深度 | ResNet-18, ResNet-34 |

### 5.3 时间预算估算

| 实验 | 预计耗时 (CPU) |
|------|---------------|
| 单次骨干训练 (200 epoch) | ~2h |
| 单次 RLPH 训练 (50 epoch) | ~30min |
| 主实验 (1 ratio × 1 seed) | ~2.5h |
| 消融实验 (5 ratios × 3 seeds) | ~37.5h |
| **建议首次运行** | 主实验仅 1 配置 ~2.5h |

H800 实际运行记录：主实验使用 200 epoch 骨干 + 100 epoch RLPH；已完成 `ratio ∈ {0.0, 0.25, 0.5, 0.75, 1.0}` 的 seed=42 消融，以及 `ratio=0.5` 的 seed=123/456 稳定性实验。

---

## 6. 数据格式

### 6.1 实验输出目录结构

```
experiments/
└── ratio_0.50/
    └── seed_42/
        ├── checkpoints/
        │   ├── backbone_epoch_10.pt
        │   ├── backbone_epoch_20.pt
        │   ├── ...
        │   ├── backbone_final.pt
        │   └── rlph_final.pt
        ├── logs/
        │   ├── backbone_training.json
        │   ├── rlph_training.json
        │   └── analysis_results.json
        └── figures/
            ├── rlph_accuracy_curves.png
            ├── memorization_scores.png
            └── ratio_comparison.png
```

### 6.2 日志 JSON 格式

**backbone_training.json:**
```json
[
  {"epoch": 1, "train_loss": 2.31, "train_accuracy": 0.10, "test_loss": 2.30, "test_accuracy": 0.10},
  {"epoch": 2, ...}
]
```

**rlph_training.json:**
```json
[
  {"epoch": 1, "layer1/loss": 2.30, "layer1/accuracy": 0.10, "layer2/loss": ..., ...},
  {"epoch": 2, ...}
]
```

**analysis_results.json:**
```json
{
  "memorization_scores": {"layer1": 0.12, "layer2": 0.18, "layer3": 0.35, "layer4": 0.52},
  "memorization_speeds": {"layer1": 50, "layer2": 42, "layer3": 20, "layer4": 8}
}
```

---

## 7. 错误处理策略

| 场景 | 处理方式 |
|------|---------|
| CIFAR-10 下载失败 | torchvision 自动重试；失败则报错退出，提示手动下载 |
| 训练中断 (电脑意外关机) | 每 10 epoch 保存 checkpoint；恢复时从最近 checkpoint 继续 |
| 内存不足 | batch_size 已设为 64；如仍 OOM 则降至 32 |
| 数值溢出 (NaN loss) | 检测 NaN 后立即终止并报告异常 epoch |
| 文件路径中文问题 | 所有 IO 使用 utf-8 encoding；路径使用 pathlib |

---

## 8. 测试矩阵

| 测试文件 | 覆盖范围 | 类型 |
|----------|---------|------|
| `tests/test_rlph.py` | RLPH 输出维度、多层探针 | 单元测试 |
| `tests/test_random_labels.py` | 随机比例正确性、确定性、分布 | 单元测试 |
| `tests/test_training.py` | 前向传播维度、冻结/解冻 | 集成测试 |

验收标准：
- 所有测试 `python -m pytest tests/` 通过
- `python scripts/run_all.py` 从零运行不报错
- 生成的 PNG 图表非空且内容合理
- `analysis_results.json` 中 layer4 记忆化分数 > layer1

---

## 9. 里程碑与交付件

### Milestone 1: 基础可运行 ✅ (已完成)
- [x] 工程骨架搭建
- [x] 所有模块接口实现
- [x] 配置文件
- [x] 单元测试

### Milestone 2: 端到端验证 ✅ (已完成)
- [x] `pip install -r requirements.txt` 无报错
- [x] `python -m pytest tests/` 全通过
- [x] `python scripts/run_all.py` 完整跑通（smoke 快速验证）
- [x] 生成图表 + analysis_results.json

### Milestone 3: 完整实验 ✅ (已完成)
- [x] 200 epoch 骨干训练完成
- [x] 100 epoch RLPH 训练完成
- [x] 5 个不同 random_ratio 的对比实验
- [x] `ratio=0.5` 三 seed 稳定性实验
- [x] 生成完整的对比图表

### Milestone 4: 文档产出 ✅ (已完成)
- [x] 方法复现 PPT 大纲完善（含实际实验数据引用）
- [x] 论文详细报告 PPT 大纲完善（≥20页，含实验截图位置标记）

---

## 10. Codex 自迭代指令

### 执行顺序

```
Phase 1: 验证 → pip install + pytest + 快速 run_all (epoch=5)
Phase 2: 修 bug → 若 Phase 1 有报错，逐一修复
Phase 3: 完整训练 → epoch=200/50 正式运行
Phase 4: 分析 → 检查输出图表和 JSON 是否合理
Phase 5: 消融 → 多 ratio 实验
Phase 6: 文档 → 根据实际结果更新 PPT 大纲
```

### 自检清单 (每次迭代后)

1. `python -m pytest tests/` 是否全绿？
2. 是否有 import 错误或路径问题？
3. 生成的 JSON 日志是否格式正确？
4. 图表是否成功保存为 PNG？
5. 记忆化分数是否呈现 layer4 > layer3 > layer2 > layer1 的趋势？

### 已知需注意的点

- Windows 路径使用 `pathlib`，不要 hardcode `/`
- `num_workers=0` 不能改（Windows 限制）
- CPU 训练需耐心，一个完整实验 ~2.5h
- 随机种子必须固定：骨干用 `seed`，RLPH 用 `seed + 1000`
- 骨干网络首层已适配 CIFAR (3x3, stride=1, 无 maxpool)

---

## 11. 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| CPU 训练太慢 | 实验不完整 | 先跑 1 个配置验证正确性，消融实验分批过夜跑 |
| 记忆化趋势不明显 | 结论弱 | 增加 epoch、调整 RLPH lr、尝试不同 hidden_dim |
| 随机标签 100% 时骨干不收敛 | 正常现象 | 这本身就是实验要观察的行为，记录即可 |
| Windows 路径编码问题 | 文件读写报错 | 全部使用 pathlib + utf-8 |
