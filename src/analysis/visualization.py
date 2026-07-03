"""可视化模块"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path


def plot_rlph_accuracy_curves(layer_accuracies: dict[str, list[float]],
                               save_path: str = None, title: str = "RLPH Accuracy per Layer"):
    """绘制各层 RLPH 准确率随 epoch 的变化曲线"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    colors = sns.color_palette("husl", n_colors=len(layer_accuracies))
    for (layer_name, accs), color in zip(layer_accuracies.items(), colors):
        epochs = range(1, len(accs) + 1)
        ax.plot(epochs, accs, label=layer_name, color=color, linewidth=2)

    ax.axhline(y=0.1, color="gray", linestyle="--", alpha=0.5, label="Random chance (10%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy on Random Labels")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_memorization_scores(scores: dict[str, float], save_path: str = None):
    """绘制各层记忆化分数的柱状图"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    layers = list(scores.keys())
    values = list(scores.values())
    colors = sns.color_palette("Blues_d", n_colors=len(layers))

    bars = ax.bar(layers, values, color=colors)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Memorization Score")
    ax.set_title("Memorization Score by Layer")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_ratio_comparison(ratio_results: dict, save_path: str = None):
    """比较不同随机标签比例下各层的记忆化分数"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    ratios = sorted(ratio_results.keys())
    layers = list(next(iter(ratio_results.values()))["memorization_scores"].keys())
    x = np.arange(len(ratios))
    width = 0.8 / len(layers)

    for i, layer in enumerate(layers):
        scores = [ratio_results[r]["memorization_scores"].get(layer, 0) for r in ratios]
        offset = (i - len(layers) / 2 + 0.5) * width
        ax.bar(x + offset, scores, width, label=layer)

    ax.set_xlabel("Random Label Ratio")
    ax.set_ylabel("Memorization Score")
    ax.set_title("Memorization Score vs. Random Label Ratio")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:.0%}" for r in ratios])
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
