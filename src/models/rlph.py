"""Random Label Prediction Head (RLPH) 模块"""
import torch
import torch.nn as nn


class RandomLabelPredictionHead(nn.Module):
    """
    随机标签预测头：接入骨干网络中间层，尝试预测随机分配的标签。
    如果某层的表示具有较高的记忆化程度，RLPH 将能更快地拟合随机标签。
    """

    def __init__(self, in_channels: int, spatial_size: int, hidden_dim: int = 256, num_classes: int = 10):
        """
        Args:
            in_channels: 输入特征图的通道数
            spatial_size: 输入特征图的空间尺寸（假设为正方形）
            hidden_dim: 隐藏层维度
            num_classes: 随机标签的类别数
        """
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map: 来自骨干网络中间层的特征图 [B, C, H, W]
        Returns:
            logits: 随机标签预测 [B, num_classes]
        """
        x = self.pool(feature_map)
        x = torch.flatten(x, 1)
        return self.head(x)


class MultiLayerRLPH(nn.Module):
    """管理多个层的 RLPH 探针"""

    def __init__(self, layer_dims: dict[str, int], spatial_sizes: dict[str, int],
                 hidden_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.probes = nn.ModuleDict()
        for layer_name, channels in layer_dims.items():
            spatial = spatial_sizes.get(layer_name, 1)
            self.probes[layer_name] = RandomLabelPredictionHead(
                in_channels=channels,
                spatial_size=spatial,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
            )

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Args:
            features: 各层特征图的字典
        Returns:
            各层 RLPH 输出的字典
        """
        outputs = {}
        for layer_name, probe in self.probes.items():
            if layer_name in features:
                outputs[layer_name] = probe(features[layer_name])
        return outputs
