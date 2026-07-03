import torch

from src.utils.config import load_config
from src.utils.runtime import RuntimeOptions


def test_h800_config_requests_gpu_optimizations():
    config = load_config("configs/h800.yaml")

    assert config["runtime"]["amp"] is True
    assert config["runtime"]["channels_last"] is True
    assert config["runtime"]["tf32"] is True
    assert config["runtime"]["cudnn_benchmark"] is True
    assert config["runtime"]["non_blocking"] is True
    assert config["runtime"]["deterministic"] is False


def test_h800_config_matches_final_rlph_run():
    config = load_config("configs/h800.yaml")

    assert config["rlph_training"]["epochs"] == 100
    assert config["rlph_training"]["batch_size"] == 256


def test_runtime_options_disable_cuda_only_features_on_cpu():
    config = {
        "runtime": {
            "amp": True,
            "channels_last": True,
            "tf32": True,
            "cudnn_benchmark": True,
            "non_blocking": True,
            "deterministic": False,
        }
    }

    options = RuntimeOptions.from_config(config, torch.device("cpu"))

    assert options.amp is False
    assert options.channels_last is False
    assert options.tf32 is False
    assert options.cudnn_benchmark is False
    assert options.non_blocking is False
    assert options.deterministic is True


def test_runtime_options_enable_requested_cuda_features():
    config = {
        "runtime": {
            "amp": True,
            "channels_last": True,
            "tf32": True,
            "cudnn_benchmark": True,
            "non_blocking": True,
            "deterministic": False,
        }
    }

    options = RuntimeOptions.from_config(config, torch.device("cuda"))

    assert options.amp is True
    assert options.channels_last is True
    assert options.tf32 is True
    assert options.cudnn_benchmark is True
    assert options.non_blocking is True
    assert options.deterministic is False
