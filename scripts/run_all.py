"""一键运行全部实验"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config


ROOT = Path(__file__).resolve().parent.parent


def run_command(cmd: list[str]) -> None:
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        raise SystemExit(f"Command failed with return code {result.returncode}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run backbone, RLPH, and analysis steps")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-ratio", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config["experiment"]["seed"]
    ratio = args.random_ratio if args.random_ratio is not None else config["data"].get("random_label_ratio", 0.0)
    python = sys.executable
    common_args = ["--config", args.config, "--seed", str(seed), "--random-ratio", str(ratio)]

    run_command([python, "scripts/train_backbone.py", *common_args])
    run_command([python, "scripts/train_rlph.py", *common_args])
    run_command([python, "scripts/analyze.py", *common_args])

    print("\n" + "="*60)
    print("All experiments completed!")
    print("="*60)


if __name__ == "__main__":
    main()
