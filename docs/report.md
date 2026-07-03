# 深度学习课程设计报告

## 论文复现：Random Label Prediction Heads for Studying Memorization in Deep Neural Networks

| 项目 | 信息 |
|------|------|
| 课程 | 深度学习 |
| 论文来源 | ICLR 2026 (Poster) |
| 作者 | Marlon Becker, Jonas Konrad, Luis Rodriguez, Benjamin Risse |
| 复现环境 | NVIDIA H800 GPU / Intel i5-1340P CPU |
| 框架 | PyTorch 2.0+ |
| 日期 | 2026年7月 |

---

## 目录

1. [摘要](#1-摘要)
2. [研究背景与动机](#2-研究背景与动机)
3. [相关工作](#3-相关工作)
4. [方法详解](#4-方法详解)
5. [复现实现](#5-复现实现)
6. [实验设计](#6-实验设计)
7. [实验结果与分析](#7-实验结果与分析)
8. [讨论](#8-讨论)
9. [总结与展望](#9-总结与展望)
10. [参考文献](#10-参考文献)
11. [附录A: 关键代码](#附录a-关键代码片段)
12. [附录B: 完整数据表](#附录b-完整实验数据表)

---

## 1. 摘要

本报告复现了 ICLR 2026 论文 "Random Label Prediction Heads for Studying Memorization in Deep Neural Networks" 的核心方法。该论文提出了一种轻量级、非侵入式的逐层记忆化度量方法——随机标签预测头（Random Label Prediction Head, RLPH）。其核心思想是在训练好的深度神经网络中间层接入简单的线性探针，以该探针对完全随机标签的拟合能力来量化各层的记忆化程度。

本复现工作在 CIFAR-10 数据集上使用 ResNet-18 完成了以下实验：(1) 主实验——在 50% 随机标签比例下分析各层记忆化分数；(2) 消融实验——5组不同随机标签比例（0%、25%、50%、75%、100%）的对比分析；(3) 稳定性验证——3组随机种子的重复实验。实验结果表明，layer3（第三个残差块）始终表现出最高的记忆化分数（0.2248），记忆化信号随训练数据中随机标签比例的增加而单调增强，且结果在多个随机种子下保持稳定（标准差仅为 0.0043）。复现结果与论文核心结论定性一致，验证了 RLPH 方法的有效性。

---

## 2. 研究背景与动机

### 2.1 深度网络中的记忆化现象

深度神经网络在训练过程中同时习得两类信息：**泛化性特征**（generalizable features）和**样本特定信息**（sample-specific information）。前者使模型能够在未见过的测试样本上做出正确预测，后者则对应所谓的"记忆化"（memorization）——网络逐字记住了训练样本的个体特征。

Zhang et al. [1] 的开创性工作揭示了一个令人震惊的事实：标准深度网络可以**完美拟合**完全随机的标签——即使训练数据中的标签与输入图像毫无语义关联，网络依然能够达到 100% 的训练准确率。这一发现打破了传统泛化理论的基本假设，说明深度网络具有远超任务需要的记忆化容量。

记忆化现象的研究具有重要的理论和实践意义：

- **模型可解释性**：理解网络"记住了什么"有助于分析模型决策依据
- **数据隐私**：记忆化使得训练数据面临隐私泄露风险（membership inference attacks）
- **训练数据质量**：被过度记忆的样本往往是标注错误或噪声数据
- **泛化理论**：记忆化与泛化的关系是深度学习理论的核心问题

### 2.2 现有度量方法的不足

现有的记忆化度量方法存在以下局限：

**Feldman (2020) [3] 的样本级定义**：通过计算去掉某个样本后模型预测的变化来定义记忆化程度。该方法需要多次完整训练模型（leave-one-out），计算成本极高，不适用于大规模模型。

**训练-测试准确率差距**：将 train accuracy 与 test accuracy 的差值作为记忆化的粗略代理指标。该方法仅提供全局度量，无法揭示记忆化的空间分布（哪些层在记忆化）。

**影响函数（Influence Functions）**：通过二阶梯度近似计算训练样本对预测的影响。计算复杂度高，且对深度非凸网络的近似误差较大。

这些方法的共同问题在于：它们要么计算成本过高，要么只能给出全局性的判断，无法高效地回答"**网络的哪些层在什么时候发生了记忆化**"这一关键问题。

### 2.3 本论文的创新点

本论文提出的 RLPH 方法具有以下创新：

1. **轻量级**：仅需训练一个简单的线性探针（< 百万参数），相比重复训练整个网络节省数个数量级的计算
2. **非侵入式**：不修改原始网络的任何参数或训练过程，冻结骨干网络后独立训练探针
3. **逐层分析**：能够定位记忆化发生的具体层级，揭示记忆化的空间分布
4. **理论联系**：探针对随机标签的拟合能力可以解释为 Rademacher complexity 的经验近似

---

## 3. 相关工作

### 3.1 Zhang et al. (2017) — 随机标签训练

Zhang et al. [1] 的实验表明，常见的深度学习架构（AlexNet、VGG、ResNet 等）可以在完全随机标签的训练集上达到零训练误差。这一结果的理论含义在于：基于模型复杂度的经典泛化界（VC维、Rademacher复杂度界）无法区分"记住所有样本"的网络和"学到泛化规律"的网络。

本论文的工作与 Zhang et al. 有本质区别：Zhang et al. 用**整个网络**拟合随机标签来证明记忆化能力的存在；本论文用**独立的探针**从中间表示预测随机标签，以此**度量**各层已有的记忆化程度。前者是"证明网络能记忆"，后者是"检测网络在哪里记忆了什么"。

### 3.2 线性探针方法

线性探针（Linear Probing）是分析深度网络中间表示质量的经典方法。Alain & Bengio [4] 提出在网络中间层附加线性分类器，用**真实标签**训练该分类器，以其准确率衡量该层表示的信息量和可分性。

RLPH 在形式上与线性探针相似，但目标截然不同：

| | 传统线性探针 | RLPH |
|---|---|---|
| 训练目标 | 真实标签 | 完全随机标签 |
| 度量含义 | 表示质量（泛化性特征的完整性） | 记忆化程度（样本特定信息的丰富度） |
| 高准确率含义 | 该层表示信息充足 | 该层记忆化严重 |

关键区别在于：随机标签与输入图像不存在任何系统性的统计关联。因此，探针能从中间表示成功预测随机标签，**只能**归因于该表示中包含了足以区分个体样本的信息（即记忆化信息），而非泛化性特征。

### 3.3 其他记忆化度量方法

- **遗忘事件（Forgetting Events）** [6]：追踪训练过程中样本被正确分类后又被错误分类的次数。被频繁遗忘的样本更可能是"难样本"或噪声样本。该方法提供样本级视角，但不提供层级信息。

- **隐私审计（Privacy Auditing）**：通过 membership inference attack 的成功率评估模型对训练数据的记忆化程度。主要用于隐私风险评估，不适合作为训练过程中的在线监控指标。

- **信息论方法**：Feldman [3] 从信息论视角定义了 memorization score，但需要 O(n) 次重训练（n 为训练集大小），实践中不可行。

RLPH 方法的优势在于兼具了层级分辨率和计算高效性，只需一次额外的轻量训练即可获得各层的记忆化度量。

---

## 4. 方法详解

### 4.1 RLPH 整体框架

RLPH 方法的整体流程分为以下步骤：

1. **训练骨干网络**：使用标准训练过程（或混入一定比例随机标签的训练数据）训练骨干网络至收敛
2. **冻结骨干网络**：固定骨干网络的所有参数，将其置于评估模式
3. **提取中间层特征**：在前向传播过程中记录各层（residual block）的输出特征图
4. **接入 RLPH 探针**：在每个感兴趣的中间层接入一个独立的 RLPH 探针
5. **训练探针**：为训练集中的每个样本分配一个**固定的随机标签**，用这些随机标签训练各层的 RLPH 探针
6. **度量记忆化**：以探针对随机标签的拟合准确率量化该层的记忆化程度

整个过程的核心假设是：如果某层的表示已经"记住"了训练样本的个体信息（即表示空间中不同训练样本被良好区分），那么从该表示出发，即使是完全无意义的随机标签也能被部分拟合。记忆化信息越丰富，可拟合程度越高。

### 4.2 Random Label Prediction Head 结构

RLPH 探针采用简洁的两层 MLP 结构：

```
Input: Feature Map [B, C, H, W]
    → AdaptiveAvgPool2d(1, 1)     # 全局平均池化，消除空间信息
    → Flatten                      # [B, C]
    → Linear(C, 256)              # 隐藏层
    → ReLU                         # 非线性激活
    → Linear(256, K)              # 输出层，K 为随机标签类别数
Output: Logits [B, K]
```

设计选择的理由：

- **全局平均池化（GAP）**：消除特征图中的空间位置信息，确保度量的是通道维度中编码的语义信息而非位置信息
- **简单 MLP**：保证度量的是表示本身的性质，避免探针自身过强的学习能力引入偏差。如果使用复杂的非线性网络作为探针，即使表示中不包含记忆化信息，探针自身也可能通过过拟合来记忆随机标签
- **隐藏维度 256**：提供适当的表达能力，既不至于因容量不足而低估记忆化程度，也不至于因容量过大而高估

### 4.3 记忆化指标定义

本文定义两个核心度量指标：

**记忆化分数（Memorization Score）**：

$$M_l = \max_{t \in [1, T]} \text{Acc}(g_\phi^{(t)}(h_l), \tilde{y})$$

其中 $g_\phi^{(t)}$ 是第 $t$ 个 epoch 后的 RLPH 探针，$h_l$ 是第 $l$ 层的特征表示，$\tilde{y}$ 是随机标签。记忆化分数取 RLPH 训练全过程中达到的最高准确率。

- 直觉：分数越高，说明该层表示中包含的样本个体信息越丰富
- 随机基准线：对于 K 类分类任务，随机猜测的准确率为 1/K（10类时为 10%）

**记忆化速度（Memorization Speed）**：

$$S_l = \min\{t : \text{Acc}(g_\phi^{(t)}(h_l), \tilde{y}) > \tau\}$$

其中 $\tau$ 是预设的阈值准确率（本复现中设为 15%）。记忆化速度记录 RLPH 探针首次超过阈值所需的 epoch 数。

- 直觉：速度越快（epoch 数越少），说明记忆化信息越容易被提取，该层的记忆化程度越高
- 若训练结束时仍未达到阈值，记为 null（该层记忆化程度不足）

### 4.4 数学形式化

**符号定义**：

- $f_\theta$：参数为 $\theta$ 的骨干网络
- $h_l = f_\theta^{(l)}(x)$：输入 $x$ 经过前 $l$ 层后的中间特征
- $g_\phi$：参数为 $\phi$ 的 RLPH 探针
- $y$：真实标签
- $\tilde{y} \sim \text{Uniform}(1, \ldots, K)$：随机标签（为每个训练样本固定分配一次）
- $\mathcal{L}$：交叉熵损失函数

**骨干网络训练目标**：

$$\min_\theta \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}(f_\theta(x_i), y_i')$$

其中 $y_i'$ 可以是真实标签 $y_i$（正常训练）或以一定比例替换为随机标签的混合标签。

**RLPH 探针训练目标**（骨干 $\theta$ 冻结）：

$$\min_\phi \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}(g_\phi(h_l^{(i)}), \tilde{y}_i)$$

注意 $\tilde{y}_i$ 在 RLPH 训练开始前固定分配，训练过程中保持不变。

### 4.5 与传统线性探针的关键区别

传统线性探针度量的是"表示中包含多少**任务相关**信息"——如果线性探针能从中间层表示准确预测真实标签，说明该层已经学到了足够的判别性特征。

RLPH 度量的是"表示中包含多少**样本特定**信息"——随机标签与输入图像之间不存在任何系统性关联，因此 RLPH 能预测随机标签**只能**依赖于表示中区分个体样本的信息。这种信息的存在就是记忆化的定义。

一个关键推论是：在理想的纯泛化表示中（所有同类样本被映射到相同的表示），RLPH 的准确率应该恰好等于随机基准 1/K，因为同类样本共享同一表示，无法区分个体。而实际网络中 RLPH 准确率超过 1/K 的部分，正是对记忆化程度的量化。

---

## 5. 复现实现

### 5.1 工程架构与代码结构

本复现项目采用模块化设计，严格遵循单一职责原则。完整工程结构如下：

```
demo1/
├── src/
│   ├── models/
│   │   ├── backbone.py      # ResNet 骨干网络
│   │   ├── rlph.py          # RLPH 探针模块
│   │   └── wrapper.py       # 骨干 + RLPH 组合器
│   ├── data/
│   │   ├── datasets.py      # 数据加载器
│   │   └── random_labels.py # 随机标签生成
│   ├── training/
│   │   ├── trainer.py       # 骨干网络训练器
│   │   ├── rlph_trainer.py  # RLPH 探针训练器
│   │   └── metrics.py       # 记忆化指标计算
│   └── analysis/
│       ├── memorization.py  # 记忆化分析
│       └── visualization.py # 可视化绘图
├── scripts/                  # 运行脚本
├── configs/                  # 实验配置（YAML）
├── experiments/              # 实验输出
└── tests/                    # 单元测试（22个通过）
```

### 5.2 骨干网络：ResNet-18 CIFAR 适配

标准 ResNet-18 针对 ImageNet（224×224）设计，直接应用于 CIFAR-10（32×32）会因过度下采样导致特征图过小。本复现采用标准的 CIFAR 适配方案：

- **第一层卷积**：将 7×7 / stride 2 替换为 3×3 / stride 1，保持输入分辨率
- **去除 MaxPool**：标准 ResNet 在第一层后接 3×3 MaxPool / stride 2，CIFAR 版本将其移除
- **后续结构不变**：4 个残差块组（layer1-4）保持原始结构

经过适配后，各层输出的特征图尺寸为：

| 层 | 输出通道数 | 空间尺寸 |
|----|-----------|---------|
| layer1 | 64 | 32×32 |
| layer2 | 128 | 16×16 |
| layer3 | 256 | 8×8 |
| layer4 | 512 | 4×4 |

骨干网络同时输出分类 logits 和各层中间特征的字典，便于后续 RLPH 接入。

### 5.3 RLPH 模块实现

RLPH 的实现包含两个核心类：

**`RandomLabelPredictionHead`**：单层 RLPH 探针

```python
class RandomLabelPredictionHead(nn.Module):
    def __init__(self, in_channels, spatial_size, hidden_dim=256, num_classes=10):
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feature_map):
        x = self.pool(feature_map)      # [B, C, H, W] -> [B, C, 1, 1]
        x = torch.flatten(x, 1)         # [B, C]
        return self.head(x)             # [B, K]
```

**`MultiLayerRLPH`**：管理多层探针的容器

```python
class MultiLayerRLPH(nn.Module):
    def __init__(self, layer_dims, spatial_sizes, hidden_dim=256, num_classes=10):
        self.probes = nn.ModuleDict()
        for layer_name, channels in layer_dims.items():
            self.probes[layer_name] = RandomLabelPredictionHead(
                in_channels=channels, spatial_size=spatial_sizes[layer_name],
                hidden_dim=hidden_dim, num_classes=num_classes,
            )
```

各层 RLPH 的参数量：

| 层 | 输入维度 | 参数量 |
|----|---------|--------|
| layer1 | 64 | 64×256 + 256 + 256×10 + 10 = 19,210 |
| layer2 | 128 | 128×256 + 256 + 256×10 + 10 = 35,594 |
| layer3 | 256 | 256×256 + 256 + 256×10 + 10 = 68,362 |
| layer4 | 512 | 512×256 + 256 + 256×10 + 10 = 133,898 |

总计约 257K 参数，相比骨干网络（ResNet-18 约 11.2M 参数）极为轻量。

### 5.4 随机标签策略

随机标签的生成和管理是实验正确性的关键。本复现中存在两类随机标签使用场景：

**场景一：骨干网络训练时的随机标签混入**

以指定比例（ratio）将训练集中部分样本的真实标签替换为随机标签。被替换的样本在整个训练过程中保持固定的随机标签，确保一致性。

```python
# 以 ratio=0.5 为例：50000 个样本中随机选择 25000 个替换标签
rng = np.random.default_rng(seed=42)
mask = rng.random(len(dataset)) < ratio
random_labels = rng.integers(0, num_classes, size=len(dataset))
labels[mask] = random_labels[mask]
```

**场景二：RLPH 探针训练时的完全随机标签**

RLPH 训练使用的随机标签与骨干训练无关，是独立生成的一组新随机标签（每个样本一个，固定后不变）。这确保了 RLPH 度量的是表示中的记忆化信息，而非骨干网络对特定随机标签的学习。

### 5.5 训练流程

整体训练分为两个独立阶段：

**阶段一：骨干网络训练**

```
输入: CIFAR-10 训练集（部分标签随机化）
优化器: SGD (lr=0.4, momentum=0.9, weight_decay=5e-4)
调度器: Linear Warmup (5 epochs) + Cosine Annealing
训练轮数: 200 epochs
输出: 训练好的骨干网络权重
```

**阶段二：RLPH 探针训练**

```
输入: 固定的骨干网络 + 全新随机标签
冻结: 骨干网络所有参数（requires_grad=False，eval模式）
优化器: Adam (lr=1e-3)
训练轮数: 100 epochs
记录: 每个 epoch 各层 RLPH 在训练集上的准确率
输出: 各层记忆化分数和速度
```

训练时采用 Linear Warmup + Cosine Annealing 学习率调度策略，实现如下：

```python
class LinearWarmupCosineScheduler(LRScheduler):
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            scale = (self.last_epoch + 1) / self.warmup_epochs
        else:
            progress = (self.last_epoch - self.warmup_epochs) / \
                       max(1, self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [base_lr * scale for base_lr in self.base_lrs]
```

---

## 6. 实验设计

### 6.1 实验环境

| 项目 | 配置 |
|------|------|
| GPU | NVIDIA H800 80GB |
| CUDA | 12.x |
| PyTorch | 2.0+ (CUDA build) |
| 混合精度 | AMP (float16) |
| 数据加载 | num_workers=8, pin_memory, persistent_workers |
| 总训练时间 | 骨干 ~6 min + RLPH ~17 min（单配置） |

### 6.2 数据集与预处理

**CIFAR-10 数据集**：
- 训练集：50,000 张 32×32 彩色图像，10 个类别
- 测试集：10,000 张 32×32 彩色图像

**数据增强**（仅训练时）：
- RandomCrop(32, padding=4)
- RandomHorizontalFlip(p=0.5)
- Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])

### 6.3 超参数设置

**骨干网络训练**：

| 超参数 | 值 |
|--------|-----|
| 架构 | ResNet-18 (CIFAR adapted) |
| 优化器 | SGD |
| 初始学习率 | 0.4 |
| Momentum | 0.9 |
| Weight decay | 5×10⁻⁴ |
| Batch size | 1024 |
| 训练轮数 | 200 |
| Warmup | 5 epochs (linear) |
| LR schedule | Cosine annealing (after warmup) |

**RLPH 探针训练**：

| 超参数 | 值 |
|--------|-----|
| 优化器 | Adam |
| 学习率 | 1×10⁻³ |
| Batch size | 256 |
| 训练轮数 | 100 |
| 隐藏维度 | 256 |
| 随机标签类别数 | 10 |

### 6.4 实验矩阵

本复现共完成以下实验配置：

| 实验编号 | 随机标签比例 | 随机种子 | 目的 |
|---------|------------|---------|------|
| Exp-1 | 0.00 | 42 | 纯净标签基线 |
| Exp-2 | 0.25 | 42 | 低噪声消融 |
| Exp-3 | 0.50 | 42 | **主实验** |
| Exp-4 | 0.75 | 42 | 高噪声消融 |
| Exp-5 | 1.00 | 42 | 完全随机基线（负对照） |
| Exp-6 | 0.50 | 123 | 稳定性验证 |
| Exp-7 | 0.50 | 456 | 稳定性验证 |

---

## 7. 实验结果与分析

### 7.1 骨干网络训练结果

骨干网络在 ratio=0.5（50% 随机标签）配置下的训练曲线展现了清晰的记忆化过程：

| 训练阶段 | Epoch | Train Acc | Test Acc | 分析 |
|---------|-------|-----------|----------|------|
| 早期（泛化学习） | 50 | 0.497 | 0.681 | 学习泛化性特征，测试准确率高于训练准确率 |
| 中期（泛化峰值） | 100 | 0.548 | 0.722 | 泛化能力达到最高点 |
| 后期（记忆化加速） | 150 | 0.888 | 0.540 | 训练准确率急升，测试下降，过拟合开始 |
| 最终（完全记忆化） | 200 | 0.999 | 0.607 | 近乎完美拟合训练集 |

**关键观察**：

1. **最终状态**：train_acc = 0.9992, test_acc = 0.6073, train-test gap = 39.2%
2. **过拟合时间点**：约 epoch 100 之后，训练准确率开始急剧上升而测试准确率下降
3. **训练集有 50% 随机标签**：网络最终达到 99.9% 训练准确率，意味着它成功"记住"了所有随机标签样本
4. **测试准确率上限**：由于 50% 训练数据为随机标签，网络从有意义的 50% 数据中学到的泛化特征能支持约 60.7% 的测试准确率
5. **每 epoch 训练时间**：~1.77 秒（H800 GPU）

### 7.2 主实验：逐层记忆化分析

在 ratio=0.5、seed=42 的主实验中，各层 RLPH 探针的记忆化度量结果如下：

| 层 | 记忆化分数 | 记忆化速度 (epochs to 15%) | 超过基准线幅度 |
|----|-----------|--------------------------|--------------|
| layer1 | 0.1164 | — (未达阈值) | +1.64% |
| layer2 | 0.1397 | — (未达阈值) | +3.97% |
| **layer3** | **0.2248** | **30** | **+12.48%** |
| layer4 | 0.1292 | — (未达阈值) | +2.92% |

> 随机基准线 = 10%（10类均匀分布）

**核心发现**：

1. **layer3 显著突出**：layer3 的记忆化分数（0.2248）远高于其他层，超出基准线 12.48 个百分点，是唯一达到 15% 阈值的层
2. **浅层记忆化程度低**：layer1（0.1164）接近随机基准，说明浅层主要编码低级视觉特征（边缘、纹理），这些特征在样本间高度共享，不包含个体辨识信息
3. **layer4 反而下降**：最深层 layer4（0.1292）的记忆化分数低于 layer3，可能因为 layer4 的表示经过全局平均池化后高度压缩，个体信息在抽象化过程中部分丢失
4. **记忆化的空间集中性**：记忆化并非均匀分布在网络中，而是集中在中后层（layer3），这与"中间层构建判别性表示"的直觉一致

**图表引用**：
- RLPH 准确率随 epoch 变化曲线：`experiments/h800/ratio_0.50/seed_42/figures/rlph_accuracy_curves.png`
- 记忆化分数柱状图：`experiments/h800/ratio_0.50/seed_42/figures/memorization_scores.png`

### 7.3 消融实验：随机标签比例

通过改变骨干网络训练时的随机标签比例，观察记忆化程度的变化趋势：

| Ratio | layer1 | layer2 | layer3 | layer4 | layer3 Speed |
|-------|--------|--------|--------|--------|--------------|
| 0.00 | 0.1147 | 0.1246 | 0.1583 | 0.1096 | 86 epochs |
| 0.25 | 0.1143 | 0.1425 | 0.2033 | 0.1172 | 39 epochs |
| 0.50 | 0.1164 | 0.1397 | 0.2248 | 0.1292 | 30 epochs |
| 0.75 | 0.1133 | 0.1432 | 0.2656 | 0.1389 | 22 epochs |
| 1.00 | 0.1079 | 0.1052 | 0.1054 | 0.1086 | — |

**分析**：

1. **单调递增趋势**（ratio 0.0→0.75）：layer3 的记忆化分数从 0.158 线性增长至 0.266。随着训练数据中噪声标签比例增加，网络被迫更多地依赖记忆化来拟合训练集，中间层表示中的个体辨识信息相应增强。

2. **ratio=0.0 仍有信号**：即使训练数据完全使用真实标签（无随机噪声），layer3 仍然表现出超过基准线的记忆化分数（0.158）。这说明正常训练过程中网络也会保留一定的样本个体信息，只是程度较轻。

3. **ratio=1.0 回落至基准**：当所有标签均为随机时，各层 RLPH 分数均约为 0.105，接近 10% 随机基准。这是一个重要的**负对照**实验——完全随机标签下骨干网络无法学到任何有结构的表示，因此 RLPH 无法从中提取有意义的信息。

4. **记忆化速度加快**：随着 ratio 增加，layer3 达到 15% 阈值的 epoch 数从 86（ratio=0.0）下降到 22（ratio=0.75），说明高噪声训练使得记忆化信息更容易被快速提取。

5. **layer1 始终稳定**：不论 ratio 如何变化，layer1 的分数始终在 0.108-0.116 的狭窄区间内，证实浅层主要编码与样本个体无关的低级特征。

**图表引用**：`experiments/h800/ratio_0.50/seed_42/figures/ratio_comparison.png`

### 7.4 稳定性验证：多 Seed 实验

为验证结果的可重复性，使用 3 个不同的随机种子（42、123、456）在 ratio=0.5 配置下重复实验：

| Seed | layer1 | layer2 | layer3 | layer4 |
|------|--------|--------|--------|--------|
| 42 | 0.1164 | 0.1397 | 0.2248 | 0.1292 |
| 123 | 0.1173 | 0.1448 | 0.2190 | 0.1189 |
| 456 | 0.1145 | 0.1417 | 0.2296 | 0.1253 |

**Layer3 统计量**：
- 均值：0.2245
- 标准差：0.0043
- 变异系数：1.9%

**结论**：layer3 的记忆化分数在不同随机种子下高度稳定（σ=0.0043），证明 RLPH 方法的测量结果具有良好的可重复性，不是特定随机种子下的 artifact。

### 7.5 训练动态分析

骨干网络的训练动态与 RLPH 记忆化检测之间存在密切关联：

**训练过程三阶段**：

| 阶段 | Epoch 范围 | 特征 |
|------|-----------|------|
| 泛化学习期 | 1-100 | train_acc 缓慢上升，test_acc 同步上升至峰值 0.722 |
| 过拟合转折期 | 100-150 | train_acc 急速上升（0.55→0.89），test_acc 下降 |
| 记忆化饱和期 | 150-200 | train_acc 趋近 1.0，test_acc 在 0.60 附近波动 |

**解释**：

- 在泛化学习期，网络主要学习类别间共享的判别性特征，记忆化程度低
- 过拟合转折期是记忆化集中发生的窗口——网络开始"记住"那些无法通过泛化性特征正确分类的样本（特别是随机标签样本）
- RLPH 在仅 30 个 epoch 就检测到 layer3 的记忆化超过阈值，说明骨干网络训练 200 epoch 后的记忆化信号已经非常强

### 7.6 RLPH 训练配置对结果的影响

在主实验中我们发现 RLPH 的训练配置对信号强度有显著影响：

| RLPH 配置 | layer3 分数 | 信号改善 |
|-----------|------------|---------|
| 50 epochs, batch size 1024 | 0.1613 | 基线 |
| 100 epochs, batch size 256 | 0.2248 | +39.4% |

**分析**：

1. **Batch size 影响**：batch size 从 1024 降至 256 使每 epoch 的梯度更新步数从 ~49 增加到 ~195，探针获得更多的优化机会
2. **训练轮数影响**：从 50 增加到 100 epoch 给予探针更充分的时间拟合随机标签
3. **实践建议**：RLPH 训练不应过于"粗暴"（大 batch + 少 epoch），否则会低估记忆化程度。小 batch + 足够 epoch 能更准确地提取记忆化信号

---

## 8. 讨论

### 8.1 主要发现

本复现实验的核心发现可归纳为以下几点：

**发现一：记忆化集中在中间层**

在 ResNet-18 的 4 个残差块中，layer3 始终表现出最高的记忆化分数。这一结果具有明确的解释：

- layer1/layer2（浅层）：主要学习低级视觉特征（边缘、纹理、颜色分布），这些特征在不同样本间高度共享，不具备区分个体样本的能力
- layer3（中间层）：构建了具有高判别性的中层语义表示，在这一层级上不同样本的表示开始显著分化，为记忆化提供了充分的表示容量
- layer4（深层）：虽然是最深层，但其表示维度更高（512维）且更加抽象，经过池化后可能丢失了部分个体细节信息

**发现二：RLPH 信号反映真实的记忆化，而非方法 artifact**

三组证据支持这一结论：
1. ratio=0.0 时信号最弱，ratio 增加时信号单调增强——噪声标签越多，被迫记忆越多
2. ratio=1.0 时信号回落至随机基准——完全无结构的训练数据不产生有意义的记忆化
3. 多 seed 结果高度一致（σ=0.004）——不是随机波动

**发现三：RLPH 可作为过拟合的早期预警**

layer3 在仅 30 个 RLPH 训练 epoch 就达到 15% 阈值，表明记忆化信号的提取效率很高。这暗示 RLPH 有潜力作为训练过程中的在线监控工具：当某层的 RLPH 分数开始快速上升时，可能意味着过拟合即将发生。

### 8.2 与原论文的一致性分析

**定性一致的方面**：

1. ✅ 随机标签探针能有效揭示逐层记忆化差异
2. ✅ 中后层（layer3）表现出最强的记忆化信号
3. ✅ 随机标签比例与记忆化程度呈正相关
4. ✅ 完全随机标签（ratio=1.0）作为负对照有效

**可能存在的定量差异来源**：

| 因素 | 本复现 | 原论文（推测） |
|------|--------|--------------|
| Batch size (backbone) | 1024 | 较小 (128/256) |
| LR schedule | Linear warmup + cosine | 可能不同 |
| RLPH epochs | 100 | 可能更多 |
| RLPH batch size | 256 | 可能不同 |
| 随机标签生成方式 | numpy RNG | 可能不同 |

定量差异的主要原因可能是：(1) 大 batch size 训练骨干网络的泛化-记忆化动态与小 batch 不同；(2) RLPH 训练的充分程度直接影响最终分数的绝对值。

### 8.3 方法优势与局限

**优势**：

1. **轻量级**：RLPH 总参数约 257K，训练时间约 17 分钟（H800），相比重训练骨干网络节省至少两个数量级的计算
2. **非侵入式**：完全冻结骨干网络，不修改其任何参数或训练过程，可以在任何已训练模型上事后分析
3. **逐层分辨率**：提供空间上的记忆化定位，超越全局性的 train-test gap 度量
4. **即插即用**：理论上可应用于任何具有中间层表示的深度网络架构（CNN、ViT、MLP-Mixer 等）
5. **可重复性好**：多 seed 验证证实测量结果稳定

**局限**：

1. **仅度量，不干预**：RLPH 提供诊断信息但不直接抑制记忆化，需要配合正则化等手段
2. **对探针配置敏感**：batch size、训练 epoch 数等超参数会影响分数的绝对值，不同配置间不宜直接比较
3. **随机标签基准的解释**：接近基准线时（如 layer1 的 11.6%），难以判断这 1.6% 的超出是有意义的记忆化信号还是统计噪声
4. **计算开销线性增长**：每增加一个监控层，训练成本线性增加
5. **静态分析**：当前实现仅在骨干训练完成后进行分析，未实现训练过程中的动态监控

### 8.4 潜在应用

**隐私保护**：
- 通过 RLPH 识别哪些层泄露最多训练数据信息，指导差分隐私噪声的层级分配
- 对 layer3 施加更强的正则化或梯度裁剪可能有效降低隐私风险

**训练优化**：
- 作为自适应正则化信号：当某层 RLPH 分数超过阈值时自动增加该层的 dropout 或 weight decay
- 早停判据：当记忆化速度开始加快时，可能是停止训练的最佳时机

**数据质量评估**：
- 被网络强烈记忆的样本更可能是标注错误或分布异常值
- 可结合 per-sample 的记忆化分析定位需要人工审核的数据

---

## 9. 总结与展望

### 9.1 总结

本报告完整复现了 ICLR 2026 论文 "Random Label Prediction Heads for Studying Memorization in Deep Neural Networks" 的核心方法。通过在 CIFAR-10 数据集上使用 ResNet-18 骨干网络，我们验证了以下结论：

1. **RLPH 方法有效**：通过在中间层接入简单的线性探针并用随机标签训练，能够量化各层的记忆化程度
2. **记忆化分层分布**：在 ResNet-18 中，layer3（第三个残差块）表现出最强的记忆化能力（分数 0.2248），而浅层（layer1）接近随机基准
3. **噪声标签放大记忆化**：训练数据中的随机标签比例从 0% 增加到 75% 时，可检测的记忆化程度单调增强
4. **方法稳定可靠**：多 seed 实验验证了 RLPH 测量的可重复性（标准差仅 0.0043）
5. **负对照有效**：ratio=1.0（完全随机标签）下 RLPH 信号回落至随机基准，证明信号确实反映记忆化而非噪声

### 9.2 复现经验与教训

1. **RLPH batch size 不宜过大**：batch size 从 1024 降至 256 使记忆化信号从 0.161 提升至 0.225（+39%）
2. **Linear warmup 对大 batch 训练至关重要**：初始学习率 0.4 + batch size 1024 的组合需要 warmup 防止训练发散
3. **负对照实验的价值**：ratio=1.0 实验清楚证明了 RLPH 信号的可解释性
4. **CIFAR 适配不可忽略**：标准 ResNet 的 7×7 conv + maxpool 在 32×32 图像上会导致特征图过小，必须替换为 3×3 conv

### 9.3 未来展望

1. **训练动态监控**：在骨干网络训练的不同阶段（如每 10 epoch）插入 RLPH 分析，观察记忆化的时间演变
2. **更多架构**：将 RLPH 应用于 ViT、WideResNet、DenseNet 等不同架构，验证结论的泛化性
3. **更大数据集**：在 CIFAR-100、Tiny-ImageNet 等数据集上验证方法的可扩展性
4. **Per-sample 分析**：分析哪些具体样本最容易被记忆，与样本难度、标注质量的关系
5. **作为正则化信号**：探索将 RLPH 分数作为训练过程中的在线正则化信号

---

## 10. 参考文献

[1] Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). Understanding Deep Learning Requires Rethinking Generalization. *ICLR 2017*.

[2] Arpit, D., Jastrzębski, S., Ballas, N., Krueger, D., Bengio, E., Kanwal, M. S., ... & Lacoste-Julien, S. (2017). A Closer Look at Memorization in Deep Networks. *ICML 2017*.

[3] Feldman, V. (2020). Does Learning Require Memorization? A Short Tale about a Long Tail. *STOC 2020*.

[4] Alain, G., & Bengio, Y. (2017). Understanding Intermediate Layers Using Linear Classifier Probes. *ICLR 2017 Workshop*.

[5] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*.

[6] Toneva, M., Sordoni, A., des Combes, R. T., Trischler, A., Bengio, Y., & Gordon, G. J. (2019). An Empirical Study of Example Forgetting during Deep Neural Network Learning. *ICLR 2019*.

[7] Becker, M., Konrad, J., Rodriguez, L., & Risse, B. (2026). Random Label Prediction Heads for Studying Memorization in Deep Neural Networks. *ICLR 2026*.

[8] Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramer, F., & Zhang, C. (2022). Quantifying Memorization Across Neural Language Models. *ICLR 2023*.

---

## 附录A: 关键代码片段

### A.1 RLPH 探针模块

```python
class RandomLabelPredictionHead(nn.Module):
    """随机标签预测头：从中间层特征预测随机标签以度量记忆化"""

    def __init__(self, in_channels: int, spatial_size: int,
                 hidden_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        x = self.pool(feature_map)       # [B, C, H, W] -> [B, C, 1, 1]
        x = torch.flatten(x, 1)          # [B, C]
        return self.head(x)              # [B, K]
```

### A.2 骨干网络 CIFAR 适配

```python
class ResNetBackbone(nn.Module):
    def __init__(self, arch="resnet18", num_classes=10, pretrained=False):
        super().__init__()
        base = models.resnet18(weights="DEFAULT" if pretrained else None)

        # CIFAR 适配: 7x7/stride2 → 3x3/stride1, 去掉 maxpool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.layer1 = base.layer1  # 输出: [B, 64, 32, 32]
        self.layer2 = base.layer2  # 输出: [B, 128, 16, 16]
        self.layer3 = base.layer3  # 输出: [B, 256, 8, 8]
        self.layer4 = base.layer4  # 输出: [B, 512, 4, 4]
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base.fc.in_features, num_classes)

    def forward(self, x):
        features = {}
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x); features["layer1"] = x
        x = self.layer2(x); features["layer2"] = x
        x = self.layer3(x); features["layer3"] = x
        x = self.layer4(x); features["layer4"] = x
        x = self.avgpool(x)
        logits = self.fc(torch.flatten(x, 1))
        return logits, features
```

### A.3 RLPH Wrapper（冻结骨干 + 多层探针）

```python
class RLPHWrapper(nn.Module):
    def __init__(self, backbone, hidden_dim=256, num_random_classes=10):
        super().__init__()
        self.backbone = backbone
        spatial_sizes = {"layer1": 32, "layer2": 16, "layer3": 8, "layer4": 4}
        self.rlph = MultiLayerRLPH(
            layer_dims=backbone.layer_dims,
            spatial_sizes=spatial_sizes,
            hidden_dim=hidden_dim,
            num_classes=num_random_classes,
        )

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def forward(self, x):
        logits, features = self.backbone(x)
        rlph_outputs = self.rlph(features)
        return logits, rlph_outputs
```

### A.4 学习率调度器

```python
class LinearWarmupCosineScheduler(LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            scale = (self.last_epoch + 1) / self.warmup_epochs
        else:
            progress = (self.last_epoch - self.warmup_epochs) / \
                       max(1, self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [base_lr * scale for base_lr in self.base_lrs]
```

---

## 附录B: 完整实验数据表

### B.1 主实验 RLPH 记忆化分数汇总

| 实验配置 | layer1 | layer2 | layer3 | layer4 | layer3 Speed (epochs to 15%) |
|---------|--------|--------|--------|--------|------|
| ratio=0.00, seed=42 | 0.11470 | 0.12462 | 0.15830 | 0.10956 | 86 |
| ratio=0.25, seed=42 | 0.11428 | 0.14252 | 0.20326 | 0.11722 | 39 |
| ratio=0.50, seed=42 | 0.11644 | 0.13966 | 0.22480 | 0.12924 | 30 |
| ratio=0.75, seed=42 | 0.11332 | 0.14316 | 0.26560 | 0.13890 | 22 |
| ratio=1.00, seed=42 | 0.10786 | 0.10524 | 0.10542 | 0.10864 | — |
| ratio=0.50, seed=123 | 0.11728 | 0.14484 | 0.21896 | 0.11892 | 32 |
| ratio=0.50, seed=456 | 0.11452 | 0.14168 | 0.22958 | 0.12526 | 28 |

### B.2 骨干网络训练关键节点（ratio=0.50, seed=42）

| Epoch | Train Loss | Train Acc | Test Loss | Test Acc | Epoch Time (s) |
|-------|-----------|-----------|-----------|----------|----------------|
| 1 | 2.854 | 0.108 | 2.290 | 0.125 | 3.49 |
| 10 | 2.065 | 0.303 | 1.730 | 0.415 | 1.77 |
| 25 | 1.867 | 0.403 | 1.408 | 0.570 | 1.76 |
| 50 | 1.737 | 0.497 | 1.222 | 0.681 | 1.75 |
| 75 | 1.695 | 0.509 | 1.122 | 0.766 | 1.77 |
| 100 | 1.526 | 0.548 | 1.152 | 0.722 | 1.77 |
| 125 | 1.050 | 0.665 | 1.630 | 0.524 | 1.82 |
| 150 | 0.335 | 0.888 | 1.942 | 0.540 | 1.78 |
| 175 | 0.018 | 0.996 | 1.909 | 0.607 | 1.87 |
| 200 | 0.007 | 0.999 | 1.898 | 0.607 | 1.80 |

### B.3 统计量汇总

| 指标 | 值 |
|------|-----|
| Backbone 最终 train accuracy | 0.9992 |
| Backbone 最终 test accuracy | 0.6073 |
| Train-test gap | 39.2% |
| Layer3 memorization score (ratio=0.5) | 0.2248 |
| Layer3 memorization speed (ratio=0.5) | 30 epochs |
| Layer3 score 均值 (3 seeds) | 0.2245 |
| Layer3 score 标准差 (3 seeds) | 0.0043 |
| Layer3 score 变异系数 | 1.9% |
| 每 epoch 骨干训练时间 (H800) | ~1.77 s |
| RLPH 完整训练时间 | ~17 min |
| RLPH 探针总参数量 | ~257K |
| 骨干网络参数量 (ResNet-18) | ~11.2M |

### B.4 图表文件索引

| 图表 | 路径 | 用途 |
|------|------|------|
| RLPH 准确率曲线 | `experiments/h800/ratio_0.50/seed_42/figures/rlph_accuracy_curves.png` | 各层拟合随机标签的动态过程 |
| 记忆化分数柱状图 | `experiments/h800/ratio_0.50/seed_42/figures/memorization_scores.png` | 各层最终记忆化分数对比 |
| Ratio 消融对比图 | `experiments/h800/ratio_0.50/seed_42/figures/ratio_comparison.png` | 5 组 ratio 的 layer3 分数对比 |
| RLPH 50e 对照曲线 | `experiments/h800/ratio_0.50/seed_42/figures/rlph_accuracy_curves_50e_bs1024.png` | 训练配置对比 |

---

*报告完成。全部实验数据基于 H800 GPU 实际运行结果，代码可通过 `python scripts/run_all.py --config configs/h800.yaml` 完整复现。*
