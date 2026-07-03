"""训练流程集成测试"""
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.backbone import get_backbone
from src.models.wrapper import RLPHWrapper


def test_backbone_forward():
    model = get_backbone("resnet18", num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    logits, features = model(x)

    assert logits.shape == (2, 10)
    assert "layer1" in features
    assert "layer4" in features
    assert features["layer1"].shape[1] == 64
    assert features["layer4"].shape[1] == 512


def test_wrapper_forward():
    backbone = get_backbone("resnet18", num_classes=10)
    wrapper = RLPHWrapper(backbone, hidden_dim=256, num_random_classes=10)

    x = torch.randn(2, 3, 32, 32)
    logits, rlph_outputs = wrapper(x)

    assert logits.shape == (2, 10)
    assert len(rlph_outputs) == 4
    for name in ["layer1", "layer2", "layer3", "layer4"]:
        assert rlph_outputs[name].shape == (2, 10)


def test_freeze_backbone():
    backbone = get_backbone("resnet18", num_classes=10)
    wrapper = RLPHWrapper(backbone, hidden_dim=256, num_random_classes=10)
    wrapper.freeze_backbone()

    for param in wrapper.backbone.parameters():
        assert not param.requires_grad

    for param in wrapper.rlph.parameters():
        assert param.requires_grad


if __name__ == "__main__":
    test_backbone_forward()
    test_wrapper_forward()
    test_freeze_backbone()
    print("All training tests passed!")
