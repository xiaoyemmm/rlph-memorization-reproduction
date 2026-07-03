"""评估指标"""
import torch


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def compute_memorization_score(rlph_accuracies: dict[str, list[float]]) -> dict[str, float]:
    """
    计算各层的记忆化分数。
    记忆化分数 = RLPH 在随机标签上能达到的最高准确率。
    高分意味着该层的表示包含了更多样本特定信息（记忆化）。
    """
    scores = {}
    for layer_name, acc_history in rlph_accuracies.items():
        scores[layer_name] = max(acc_history) if acc_history else 0.0
    return scores


def compute_memorization_speed(rlph_accuracies: dict[str, list[float]],
                                threshold: float = 0.15) -> dict[str, int | None]:
    """
    计算各层达到指定准确率阈值所需的 epoch 数。
    越快达到阈值说明记忆化程度越高。
    若未达到阈值则返回 None，避免和“最后一个 epoch 刚好达到”混淆。
    """
    speeds = {}
    for layer_name, acc_history in rlph_accuracies.items():
        speed = None
        for epoch, acc in enumerate(acc_history):
            if acc >= threshold:
                speed = epoch + 1
                break
        speeds[layer_name] = speed
    return speeds
