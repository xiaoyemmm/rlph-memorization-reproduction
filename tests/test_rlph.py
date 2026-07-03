"""RLPH 模块单元测试"""
import torch
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.rlph import RandomLabelPredictionHead, MultiLayerRLPH


def test_rlph_output_shape():
    head = RandomLabelPredictionHead(in_channels=64, spatial_size=32, hidden_dim=256, num_classes=10)
    x = torch.randn(4, 64, 32, 32)
    out = head(x)
    assert out.shape == (4, 10)


def test_rlph_different_spatial_sizes():
    for spatial in [4, 8, 16, 32]:
        head = RandomLabelPredictionHead(in_channels=128, spatial_size=spatial, hidden_dim=128, num_classes=5)
        x = torch.randn(2, 128, spatial, spatial)
        out = head(x)
        assert out.shape == (2, 5)


def test_multi_layer_rlph():
    layer_dims = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}
    spatial_sizes = {"layer1": 32, "layer2": 16, "layer3": 8, "layer4": 4}

    multi_rlph = MultiLayerRLPH(layer_dims, spatial_sizes, hidden_dim=256, num_classes=10)

    features = {
        "layer1": torch.randn(2, 64, 32, 32),
        "layer2": torch.randn(2, 128, 16, 16),
        "layer3": torch.randn(2, 256, 8, 8),
        "layer4": torch.randn(2, 512, 4, 4),
    }

    outputs = multi_rlph(features)
    assert len(outputs) == 4
    for name in layer_dims:
        assert outputs[name].shape == (2, 10)


if __name__ == "__main__":
    test_rlph_output_shape()
    test_rlph_different_spatial_sizes()
    test_multi_layer_rlph()
    print("All RLPH tests passed!")
