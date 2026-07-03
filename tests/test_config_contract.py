from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def _load_config(name: str) -> dict:
    with open(ROOT / "configs" / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_default_config_is_cpu_and_project_local():
    config = _load_config("default.yaml")

    assert config["data"]["data_dir"] == "./data"
    assert config["data"]["num_workers"] == 0
    assert config["experiment"]["output_dir"] == "./experiments"
    assert config["backbone_training"]["batch_size"] <= 64
    assert config["rlph_training"]["batch_size"] <= 64
    assert config["backbone_training"]["epochs"] == 200
    assert config["rlph_training"]["epochs"] == 50


def test_smoke_config_is_fast_and_project_local():
    config = _load_config("smoke.yaml")

    assert config["data"]["data_dir"] == "./data"
    assert config["data"]["num_workers"] == 0
    assert config["experiment"]["output_dir"] == "./experiments/smoke"
    assert config["data"]["train_subset_size"] == 512
    assert config["data"]["test_subset_size"] == 256
    assert config["backbone_training"]["batch_size"] <= 64
    assert config["rlph_training"]["batch_size"] <= 64
    assert config["backbone_training"]["epochs"] == 5
    assert config["rlph_training"]["epochs"] == 2
