"""步骤3: 分析记忆化结果并生成图表"""
import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.memorization import analyze_layer_memorization, compare_random_ratios
from src.analysis.visualization import (
    plot_rlph_accuracy_curves,
    plot_memorization_scores,
    plot_ratio_comparison,
)
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Analyze memorization results")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-ratio", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed or config["experiment"]["seed"]
    random_ratio = args.random_ratio if args.random_ratio is not None else config["data"]["random_label_ratio"]

    experiment_dir = Path(config["experiment"]["output_dir"]) / f"ratio_{random_ratio:.2f}" / f"seed_{seed}"
    figures_dir = experiment_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Analyzing experiment: {experiment_dir}")

    # 分析单个实验
    results = analyze_layer_memorization(str(experiment_dir))

    # 绘制 RLPH 准确率曲线
    plot_rlph_accuracy_curves(
        results["layer_accuracies"],
        save_path=str(figures_dir / "rlph_accuracy_curves.png"),
        title=f"RLPH Accuracy (random ratio={random_ratio:.0%})",
    )

    # 绘制记忆化分数
    plot_memorization_scores(
        results["memorization_scores"],
        save_path=str(figures_dir / "memorization_scores.png"),
    )

    # 输出结果
    print("\n=== Memorization Analysis ===")
    print(f"Random label ratio: {random_ratio:.0%}")
    print(f"\nMemorization Scores (max RLPH accuracy per layer):")
    for layer, score in results["memorization_scores"].items():
        print(f"  {layer}: {score:.4f}")
    print(f"\nMemorization Speed (epochs to 15% accuracy):")
    for layer, speed in results["memorization_speeds"].items():
        if speed is None:
            print(f"  {layer}: not reached")
        else:
            print(f"  {layer}: {speed} epochs")

    # 保存分析结果
    with open(experiment_dir / "logs" / "analysis_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "memorization_scores": results["memorization_scores"],
            "memorization_speeds": results["memorization_speeds"],
        }, f, indent=2)

    # 如果有多个 ratio 的结果，做比较
    base_dir = Path(config["experiment"]["output_dir"])
    ratios = config.get("ablation", {}).get("random_label_ratios", [])
    if ratios:
        ratio_dirs = {r: str(base_dir / f"ratio_{r:.2f}" / f"seed_{seed}") for r in ratios}
        existing_ratios = [r for r, d in ratio_dirs.items() if Path(d).exists()]
        if len(existing_ratios) > 1:
            ratio_results = compare_random_ratios(str(base_dir), existing_ratios, seed=seed)
            if ratio_results:
                plot_ratio_comparison(
                    ratio_results,
                    save_path=str(figures_dir / "ratio_comparison.png"),
                )
                print(f"\nRatio comparison plot saved.")

    print(f"\nFigures saved to: {figures_dir}")


if __name__ == "__main__":
    main()
