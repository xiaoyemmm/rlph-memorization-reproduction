"""步骤1: 训练骨干网络"""
import argparse
import json
import math
import time
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.backbone import get_backbone
from src.data.datasets import get_dataset, get_dataloader, make_subset
from src.data.random_labels import RandomLabelDataset
from src.training.trainer import BackboneTrainer
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Train backbone network")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-ratio", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed or config["experiment"]["seed"]
    set_seed(seed)

    random_ratio = args.random_ratio if args.random_ratio is not None else config["data"]["random_label_ratio"]

    output_dir = Path(config["experiment"]["output_dir"]) / f"ratio_{random_ratio:.2f}" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    logger = setup_logger("backbone", str(output_dir / "logs"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}, Random ratio: {random_ratio}, Seed: {seed}")

    # 数据
    train_dataset = get_dataset(config["data"]["dataset"], config["data"]["data_dir"], train=True)
    test_dataset = get_dataset(config["data"]["dataset"], config["data"]["data_dir"], train=False)
    train_dataset = make_subset(train_dataset, config["data"].get("train_subset_size"), seed=seed)
    test_dataset = make_subset(test_dataset, config["data"].get("test_subset_size"), seed=seed + 1)

    if random_ratio > 0:
        train_dataset = RandomLabelDataset(
            train_dataset, random_ratio=random_ratio,
            num_classes=config["model"]["num_classes"], seed=seed,
        )

    data_cfg = config["data"]
    loader_kwargs = dict(
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg.get("pin_memory"),
        persistent_workers=data_cfg.get("persistent_workers", False),
        prefetch_factor=data_cfg.get("prefetch_factor"),
    )

    train_loader = get_dataloader(train_dataset, config["backbone_training"]["batch_size"],
                                   shuffle=True, **loader_kwargs)
    test_loader = get_dataloader(test_dataset, config["backbone_training"]["batch_size"],
                                  shuffle=False, **loader_kwargs)

    # 模型
    model = get_backbone(config["model"]["backbone"], config["model"]["num_classes"])
    trainer = BackboneTrainer(model, config, device)
    logger.info(
        "Runtime | amp=%s, amp_dtype=%s, channels_last=%s, tf32=%s, cudnn_benchmark=%s, non_blocking=%s",
        trainer.runtime.amp,
        trainer.runtime.amp_dtype,
        trainer.runtime.channels_last,
        trainer.runtime.tf32,
        trainer.runtime.cudnn_benchmark,
        trainer.runtime.non_blocking,
    )

    # 训练
    history = []
    epochs = config["backbone_training"]["epochs"]
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = trainer.train_epoch(train_loader)
        test_metrics = trainer.evaluate(test_loader)
        epoch_seconds = time.perf_counter() - epoch_start

        if not math.isfinite(train_metrics["loss"]) or not math.isfinite(test_metrics["loss"]):
            raise RuntimeError(
                f"Non-finite loss detected at epoch {epoch}: "
                f"train_loss={train_metrics['loss']}, test_loss={test_metrics['loss']}"
            )

        entry = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
                 **{f"test_{k}": v for k, v in test_metrics.items()},
                 "epoch_seconds": epoch_seconds}
        history.append(entry)

        logger.info(f"Epoch {epoch}/{epochs} | "
                    f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f} | "
                    f"Test Loss: {test_metrics['loss']:.4f}, Acc: {test_metrics['accuracy']:.4f} | "
                    f"Time: {epoch_seconds:.2f}s")

        if epoch % config["experiment"]["save_frequency"] == 0:
            torch.save(model.state_dict(), output_dir / "checkpoints" / f"backbone_epoch_{epoch}.pt")
            torch.save(model.state_dict(), output_dir / "checkpoints" / "backbone_latest.pt")

    # 保存最终模型和日志
    torch.save(model.state_dict(), output_dir / "checkpoints" / "backbone_final.pt")
    torch.save(model.state_dict(), output_dir / "checkpoints" / "backbone_latest.pt")
    with open(output_dir / "logs" / "backbone_training.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    logger.info("Backbone training complete!")


if __name__ == "__main__":
    main()
