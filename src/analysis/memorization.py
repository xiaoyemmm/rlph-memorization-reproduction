"""记忆化分析模块"""
import json
import numpy as np
from pathlib import Path

from src.training.metrics import compute_memorization_score, compute_memorization_speed


def analyze_layer_memorization(experiment_dir: str) -> dict:
    """分析各层的记忆化特性"""
    exp_path = Path(experiment_dir)
    logs_dir = exp_path / "logs"

    # 加载 RLPH 训练日志
    rlph_log_file = logs_dir / "rlph_training.json"
    if not rlph_log_file.exists():
        raise FileNotFoundError(f"RLPH log not found: {rlph_log_file}")

    with open(rlph_log_file, "r", encoding="utf-8") as f:
        rlph_logs = json.load(f)

    # 提取各层的准确率曲线
    layer_accuracies = {}
    for entry in rlph_logs:
        for key, value in entry.items():
            if key.endswith("/accuracy"):
                layer_name = key.replace("/accuracy", "")
                if layer_name not in layer_accuracies:
                    layer_accuracies[layer_name] = []
                layer_accuracies[layer_name].append(value)

    # 计算记忆化指标
    scores = compute_memorization_score(layer_accuracies)
    speeds = compute_memorization_speed(layer_accuracies)

    return {
        "layer_accuracies": layer_accuracies,
        "memorization_scores": scores,
        "memorization_speeds": speeds,
    }


def compare_random_ratios(experiment_base_dir: str, ratios: list[float], seed: int) -> dict:
    """比较不同随机标签比例下的记忆化行为"""
    results = {}
    for ratio in ratios:
        ratio_dir = Path(experiment_base_dir) / f"ratio_{ratio:.2f}" / f"seed_{seed}"
        if ratio_dir.exists():
            try:
                results[ratio] = analyze_layer_memorization(str(ratio_dir))
            except FileNotFoundError:
                continue
    return results
