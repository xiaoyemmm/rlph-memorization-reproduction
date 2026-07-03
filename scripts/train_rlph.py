"""步骤2: 训练 RLPH 探针"""
import argparse
import json
import time
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.backbone import get_backbone
from src.models.wrapper import RLPHWrapper
from src.data.datasets import get_dataset, get_dataloader, make_subset
from src.data.random_labels import RLPHLabelDataset
from src.training.rlph_trainer import RLPHTrainer
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Train RLPH probes")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-ratio", type=float, default=None)
    parser.add_argument("--backbone-checkpoint", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed or config["experiment"]["seed"]
    set_seed(seed)

    random_ratio = args.random_ratio if args.random_ratio is not None else config["data"]["random_label_ratio"]

    output_dir = Path(config["experiment"]["output_dir"]) / f"ratio_{random_ratio:.2f}" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    logger = setup_logger("rlph", str(output_dir / "logs"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 加载骨干网络
    backbone = get_backbone(config["model"]["backbone"], config["model"]["num_classes"])
    checkpoint_path = args.backbone_checkpoint or str(output_dir / "checkpoints" / "backbone_final.pt")
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Backbone checkpoint not found: {checkpoint_path}. "
            "Run scripts/train_backbone.py first or pass --backbone-checkpoint."
        )
    backbone.load_state_dict(torch.load(checkpoint_path, map_location=device))
    logger.info(f"Loaded backbone from: {checkpoint_path}")

    # 创建 RLPH wrapper
    wrapper = RLPHWrapper(
        backbone, hidden_dim=config["rlph"]["hidden_dim"],
        num_random_classes=config["rlph"]["num_random_classes"],
    )

    # 数据 - 为 RLPH 生成完全随机的标签
    train_dataset = get_dataset(config["data"]["dataset"], config["data"]["data_dir"], train=True)
    train_dataset = make_subset(train_dataset, config["data"].get("train_subset_size"), seed=seed)
    rlph_dataset = RLPHLabelDataset(train_dataset, num_classes=config["rlph"]["num_random_classes"], seed=seed + 1000)

    data_cfg = config["data"]
    loader_kwargs = dict(
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg.get("pin_memory"),
        persistent_workers=data_cfg.get("persistent_workers", False),
        prefetch_factor=data_cfg.get("prefetch_factor"),
    )
    train_loader = get_dataloader(rlph_dataset, config["rlph_training"]["batch_size"],
                                   shuffle=True, **loader_kwargs)

    # 训练 RLPH
    trainer = RLPHTrainer(wrapper, config, device)
    logger.info(
        "Runtime | amp=%s, amp_dtype=%s, channels_last=%s, tf32=%s, cudnn_benchmark=%s, non_blocking=%s",
        trainer.runtime.amp,
        trainer.runtime.amp_dtype,
        trainer.runtime.channels_last,
        trainer.runtime.tf32,
        trainer.runtime.cudnn_benchmark,
        trainer.runtime.non_blocking,
    )
    history = []
    epochs = config["rlph_training"]["epochs"]

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        metrics = trainer.train_epoch(train_loader)
        epoch_seconds = time.perf_counter() - epoch_start
        for key, value in metrics.items():
            if "loss" in key and not torch.isfinite(torch.tensor(value)):
                raise RuntimeError(f"Non-finite RLPH metric detected at epoch {epoch}: {key}={value}")
        entry = {"epoch": epoch, **metrics, "epoch_seconds": epoch_seconds}
        history.append(entry)

        layer_info = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items() if "accuracy" in k])
        logger.info(f"Epoch {epoch}/{epochs} | {layer_info} | Time: {epoch_seconds:.2f}s")

    # 保存日志
    with open(output_dir / "logs" / "rlph_training.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # 保存 RLPH 权重
    torch.save(wrapper.rlph.state_dict(), output_dir / "checkpoints" / "rlph_final.pt")
    logger.info("RLPH training complete!")


if __name__ == "__main__":
    main()
