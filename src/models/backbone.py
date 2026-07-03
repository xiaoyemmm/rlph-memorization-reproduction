"""骨干网络定义 - ResNet 系列"""
import torch
import torch.nn as nn
import torchvision.models as models


class ResNetBackbone(nn.Module):
    """ResNet 骨干网络，暴露中间层特征"""

    def __init__(self, arch: str = "resnet18", num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        factory = {
            "resnet18": models.resnet18,
            "resnet34": models.resnet34,
            "resnet50": models.resnet50,
        }
        if arch not in factory:
            raise ValueError(f"Unsupported architecture: {arch}")

        base = factory[arch](weights="DEFAULT" if pretrained else None)

        # CIFAR 适配: 替换第一层 conv（7x7 -> 3x3，去掉 maxpool）
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = base.bn1
        self.relu = base.relu

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base.fc.in_features, num_classes)

        # 记录各层输出维度（用于 RLPH 接入）
        self.layer_dims = self._get_layer_dims(arch)

    def _get_layer_dims(self, arch: str) -> dict[str, int]:
        dims = {
            "resnet18": {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512},
            "resnet34": {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512},
            "resnet50": {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048},
        }
        return dims[arch]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Returns:
            logits: 分类输出
            features: 各层中间特征的字典
        """
        features = {}

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        features["layer1"] = x

        x = self.layer2(x)
        features["layer2"] = x

        x = self.layer3(x)
        features["layer3"] = x

        x = self.layer4(x)
        features["layer4"] = x

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)

        return logits, features


def get_backbone(arch: str = "resnet18", num_classes: int = 10, pretrained: bool = False) -> ResNetBackbone:
    return ResNetBackbone(arch=arch, num_classes=num_classes, pretrained=pretrained)
