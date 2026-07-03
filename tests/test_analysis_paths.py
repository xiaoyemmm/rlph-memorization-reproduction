import json
from pathlib import Path

from src.analysis.memorization import compare_random_ratios


def _write_rlph_log(path: Path, layer4_acc: float) -> None:
    logs_dir = path / "logs"
    logs_dir.mkdir(parents=True)
    payload = [
        {
            "epoch": 1,
            "layer1/accuracy": 0.10,
            "layer2/accuracy": 0.12,
            "layer3/accuracy": 0.14,
            "layer4/accuracy": layer4_acc,
        }
    ]
    with open(logs_dir / "rlph_training.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)


def test_compare_random_ratios_uses_seed_nested_layout(tmp_path):
    _write_rlph_log(tmp_path / "ratio_0.00" / "seed_42", 0.20)
    _write_rlph_log(tmp_path / "ratio_0.50" / "seed_42", 0.40)

    results = compare_random_ratios(str(tmp_path), [0.0, 0.5], seed=42)

    assert sorted(results.keys()) == [0.0, 0.5]
    assert results[0.0]["memorization_scores"]["layer4"] == 0.20
    assert results[0.5]["memorization_scores"]["layer4"] == 0.40
