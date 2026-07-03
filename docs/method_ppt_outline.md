# 方法复现 PPT 大纲
## Random Label Prediction Heads for Studying Memorization in DNNs

---

### 第1页: 封面
- 标题: Random Label Prediction Heads 方法复现
- 副标题: 基于随机标签预测头的深度网络记忆化研究
- 姓名 / 学号 / 日期

---

### 第2页: 复现目标
- 论文核心问题: 如何量化深度网络各层的记忆化行为？
- 复现范围:
  - RLPH 方法的完整实现
  - CIFAR-10 上的主实验
  - 不同随机标签比例的消融实验
- 预期产出: 各层记忆化分数对比图

---

### 第3页: 方法概述
- 核心思想图示（示意图）
  - 骨干网络 → 中间层特征 → RLPH 探针 → 随机标签预测
- 关键假设: 记忆化程度高的层表示包含更多样本特定信息
- 直觉: 如果一个层"记住"了样本，那么从它的表示出发可以预测任何标签

---

### 第4页: 算法流程
1. 训练骨干网络（正常训练或带有随机标签）
2. 冻结骨干网络参数
3. 在各中间层接入 RLPH（线性探针）
4. 用完全随机的标签训练 RLPH
5. 记录各层 RLPH 的拟合速度和最终准确率

---

### 第5页: 实现架构
- 代码结构图
- 三个核心模块:
  - `backbone.py`: ResNet-18 (CIFAR 适配版)
  - `rlph.py`: 随机标签预测头 (GAP + MLP)
  - `wrapper.py`: 骨干与 RLPH 的组合
- 数据流示意

---

### 第6页: RLPH 模块实现细节
- 结构: AdaptiveAvgPool2d → Linear(C, 256) → ReLU → Linear(256, K)
- 输入: 骨干网络中间层特征图 [B, C, H, W]
- 输出: 随机标签预测 logits [B, K]
- 设计选择: 为什么用简单线性探针而非复杂网络

---

### 第7页: 随机标签策略
- 两种随机标签场景:
  1. 骨干网络训练时部分使用随机标签（研究记忆化效应）
  2. RLPH 探针使用完全随机标签（度量记忆化程度）
- 实现细节:
  - 使用固定随机种子确保标签一致
  - 支持可配置的随机比例

---

### 第8页: 实验设置
- 数据集: CIFAR-10 (50000 train / 10000 test)
- 骨干网络: ResNet-18 (CIFAR 版本，首层 3x3 conv)
- 训练超参数:
  - H800: SGD, lr=0.4, momentum=0.9, weight_decay=5e-4
  - Linear warmup + cosine annealing, 200 epochs, batch size 1024
- RLPH 超参数:
  - Adam, lr=1e-3, 100 epochs, batch size 256
  - 冻结骨干网络

---

### 第9页: 实验结果 - 各层 RLPH 准确率曲线
- 图: 各层 RLPH 准确率 vs epoch
- 观察:
  - layer3 对随机标签的拟合最明显，最高准确率 0.2248
  - layer1/layer2 接近随机基准，layer4 提升有限
- 结论: 当前复现实验中，中后层的样本个体信息更容易被 RLPH 提取

---

### 第10页: 实验结果 - 记忆化分数对比
- 图: 柱状图对比各层的最高 RLPH 准确率
- 图: 达到阈值准确率所需 epoch 数
- 定量分析:
  - layer1: 0.11644
  - layer2: 0.13966
  - layer3: 0.22480（30 epoch 达到 15% 阈值）
  - layer4: 0.12924

---

### 第11页: 消融实验 - 随机标签比例的影响
- 图: 不同随机标签比例 (0%-100%) 下各层记忆化分数
- 已完成五组 ratio 消融:
  - ratio=0.0: layer3=0.15830，纯净标签下有轻微信号
  - ratio=0.25: layer3=0.20326，轻度噪声已增强记忆化信号
  - ratio=0.5: layer3=0.22480，中等噪声下记忆化信号最强
  - ratio=0.75: layer3=0.26560，高噪声下信号进一步增强
  - ratio=1.0: 各层约 0.105-0.109，接近随机基准
- Seed 稳定性: ratio=0.5 的 layer3 为 0.22480 / 0.21896 / 0.22958，均值 0.22445，标准差 0.00434
- 观察: RLPH 信号不是方法 artifact；它会随训练标签噪声模式发生变化，并在多个 seed 下稳定出现

---

### 第12页: 复现中的技术问题与解决
- CIFAR 适配: 7x7 conv → 3x3 conv, 去掉 maxpool
- 特征维度匹配: 各层输出通道数不同，RLPH 需要适配
- 训练稳定性: 冻结骨干时的梯度问题
- 随机种子管理: 确保随机标签在训练中保持一致

---

### 第13页: 总结与思考
- 复现结果与原论文的一致性分析
- 方法的优势: 简单、即插即用、可解释
- 方法的局限: 仅度量记忆化，不阻止记忆化
- 可能的扩展: 用于正则化、早停判据、隐私泄露检测

---

## 实验结果素材引用位置

- RLPH 准确率曲线: `experiments/h800/ratio_0.50/seed_42/figures/rlph_accuracy_curves.png`
- 记忆化分数柱状图: `experiments/h800/ratio_0.50/seed_42/figures/memorization_scores.png`
- 五组 ratio 对比图: `experiments/h800/ratio_0.50/seed_42/figures/ratio_comparison.png`
- 分析指标 JSON: `experiments/h800/ratio_0.50/seed_42/logs/analysis_results.json`
