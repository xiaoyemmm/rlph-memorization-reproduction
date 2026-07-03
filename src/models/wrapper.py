"""将 RLPH 接入骨干网络的包装器"""
import torch
import torch.nn as nn

from src.models.backbone import ResNetBackbone
from src.models.rlph import MultiLayerRLPH


class RLPHWrapper(nn.Module):
    """
    将骨干网络与 RLPH 组合。
    支持两种模式：
    1. 骨干网络训练模式：正常训练骨干网络
    2. RLPH 训练模式：冻结骨干网络，仅训练 RLPH
    """

    def __init__(self, backbone: ResNetBackbone, hidden_dim: int = 256, num_random_classes: int = 10):
        super().__init__()
        self.backbone = backbone

        # CIFAR 图像为 32x32，经过各层后的空间尺寸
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

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.backbone.train()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Returns:
            logits: 骨干网络的分类输出
            rlph_outputs: 各层 RLPH 的输出字典
        """
        logits, features = self.backbone(x)
        rlph_outputs = self.rlph(features)
        return logits, rlph_outputs

    def get_rlph_parameters(self):
        return self.rlph.parameters()

    def get_backbone_parameters(self):
        return self.backbone.parameters()
