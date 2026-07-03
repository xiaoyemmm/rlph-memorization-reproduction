"""骨干网络训练器"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.backbone import ResNetBackbone
from src.training.metrics import compute_accuracy
from src.utils.runtime import (
    RuntimeOptions,
    apply_model_memory_format,
    configure_torch_runtime,
    move_batch_tensor,
)


class LinearWarmupCosineScheduler(LRScheduler):
    """Warmup 线性升到 base_lr，再 cosine 衰减到 0。"""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        import math
        if self.last_epoch < self.warmup_epochs:
            scale = (self.last_epoch + 1) / self.warmup_epochs
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [base_lr * scale for base_lr in self.base_lrs]


class BackboneTrainer:
    def __init__(self, model: ResNetBackbone, config: dict, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.criterion = nn.CrossEntropyLoss()
        self.runtime = RuntimeOptions.from_config(config, device)
        configure_torch_runtime(self.runtime)
        self.model = apply_model_memory_format(self.model, self.runtime)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.runtime.use_grad_scaler)

        cfg = config["backbone_training"]
        if cfg["optimizer"] == "sgd":
            self.optimizer = optim.SGD(
                model.parameters(), lr=cfg["lr"],
                momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],
            )
        else:
            self.optimizer = optim.Adam(
                model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
            )

        scheduler_type = cfg.get("scheduler", "cosine")
        if scheduler_type == "cosine_warmup":
            self.scheduler = LinearWarmupCosineScheduler(
                self.optimizer,
                warmup_epochs=cfg.get("warmup_epochs", 5),
                total_epochs=cfg["epochs"],
            )
        elif scheduler_type == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg["epochs"],
            )
        else:
            self.scheduler = None

    def train_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(dataloader, desc="Training", leave=False):
            if len(batch) == 4:
                images, labels, _, _ = batch
            else:
                images, labels = batch

            images = move_batch_tensor(images, self.device, self.runtime)
            labels = labels.to(self.device, non_blocking=self.runtime.non_blocking)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=self.runtime.amp_dtype, enabled=self.runtime.amp):
                logits, _ = self.model(images)
                loss = self.criterion(logits, labels)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

        if self.scheduler:
            self.scheduler.step()

        return {"loss": total_loss / total, "accuracy": correct / total}

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in dataloader:
            if len(batch) == 4:
                images, labels, _, _ = batch
            else:
                images, labels = batch

            images = move_batch_tensor(images, self.device, self.runtime)
            labels = labels.to(self.device, non_blocking=self.runtime.non_blocking)
            with torch.amp.autocast("cuda", dtype=self.runtime.amp_dtype, enabled=self.runtime.amp):
                logits, _ = self.model(images)
                loss = self.criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

        return {"loss": total_loss / total, "accuracy": correct / total}
