"""RLPH 探针训练器"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.wrapper import RLPHWrapper
from src.utils.runtime import (
    RuntimeOptions,
    apply_model_memory_format,
    configure_torch_runtime,
    move_batch_tensor,
)


class RLPHTrainer:
    """训练 RLPH 探针（冻结骨干网络）"""

    def __init__(self, wrapper: RLPHWrapper, config: dict, device: torch.device):
        self.wrapper = wrapper.to(device)
        self.device = device
        self.config = config
        self.criterion = nn.CrossEntropyLoss()
        self.runtime = RuntimeOptions.from_config(config, device)
        configure_torch_runtime(self.runtime)
        self.wrapper = apply_model_memory_format(self.wrapper, self.runtime)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.runtime.use_grad_scaler)

        # 冻结骨干网络
        self.wrapper.freeze_backbone()

        cfg = config["rlph_training"]
        self.optimizer = optim.Adam(
            self.wrapper.get_rlph_parameters(),
            lr=cfg["lr"], weight_decay=cfg["weight_decay"],
        )

    def train_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        """训练一个 epoch，返回各层的损失和准确率"""
        self.wrapper.rlph.train()
        layer_losses = {}
        layer_correct = {}
        layer_total = {}

        for images, random_labels in tqdm(dataloader, desc="RLPH Training", leave=False):
            images = move_batch_tensor(images, self.device, self.runtime)
            random_labels = random_labels.to(self.device, non_blocking=self.runtime.non_blocking)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=self.runtime.amp_dtype, enabled=self.runtime.amp):
                _, rlph_outputs = self.wrapper(images)

                total_loss = torch.tensor(0.0, device=self.device)
                for layer_name, logits in rlph_outputs.items():
                    loss = self.criterion(logits, random_labels)
                    total_loss = total_loss + loss

                    if layer_name not in layer_losses:
                        layer_losses[layer_name] = 0.0
                        layer_correct[layer_name] = 0
                        layer_total[layer_name] = 0

                    layer_losses[layer_name] += loss.item() * images.size(0)
                    layer_correct[layer_name] += (logits.argmax(dim=1) == random_labels).sum().item()
                    layer_total[layer_name] += images.size(0)

            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        metrics = {}
        for layer_name in layer_losses:
            n = layer_total[layer_name]
            metrics[f"{layer_name}/loss"] = layer_losses[layer_name] / n
            metrics[f"{layer_name}/accuracy"] = layer_correct[layer_name] / n

        return metrics

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> dict[str, float]:
        self.wrapper.rlph.eval()
        layer_correct = {}
        layer_total = {}

        for images, random_labels in dataloader:
            images = move_batch_tensor(images, self.device, self.runtime)
            random_labels = random_labels.to(self.device, non_blocking=self.runtime.non_blocking)

            with torch.amp.autocast("cuda", dtype=self.runtime.amp_dtype, enabled=self.runtime.amp):
                _, rlph_outputs = self.wrapper(images)

            for layer_name, logits in rlph_outputs.items():
                if layer_name not in layer_correct:
                    layer_correct[layer_name] = 0
                    layer_total[layer_name] = 0
                layer_correct[layer_name] += (logits.argmax(dim=1) == random_labels).sum().item()
                layer_total[layer_name] += images.size(0)

        return {
            f"{name}/accuracy": layer_correct[name] / layer_total[name]
            for name in layer_correct
        }
