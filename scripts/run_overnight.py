"""过夜运行脚本 - 单个 ratio 的 CPU 过夜实验（骨干30e + RLPH15e）
预计耗时: ~15h (单 ratio)

用法:
  第一晚: python scripts/run_overnight.py --ratio 0.5
  第二晚: python scripts/run_overnight.py --ratio 0.0 --ratio 1.0
  第三晚: python scripts/run_overnight.py --ratio 0.25 --ratio 0.75
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> bool:
    print(f"\n{'='*60}")
    print(f"[{time.strftime('%H:%M:%S')}] Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"[FAILED] Return code {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratio", type=float, action="append", required=True,
                        help="Random label ratio(s) to run. Can specify multiple: --ratio 0.0 --ratio 0.5")
    parser.add_argument("--config", type=str, default="configs/cpu_overnight.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    python = sys.executable
    start_time = time.time()

    for ratio in args.ratio:
        print(f"\n{'#'*60}")
        print(f"# Starting experiment: ratio={ratio}, seed={args.seed}")
        print(f"# Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'#'*60}")

        common = ["--config", args.config, "--seed", str(args.seed), "--random-ratio", str(ratio)]

        if not run([python, "scripts/train_backbone.py", *common]):
            print(f"Backbone training failed for ratio={ratio}, skipping...")
            continue

        if not run([python, "scripts/train_rlph.py", *common]):
            print(f"RLPH training failed for ratio={ratio}, skipping...")
            continue

        run([python, "scripts/analyze.py", *common])

    elapsed = time.time() - start_time
    hours = elapsed / 3600
    print(f"\n{'='*60}")
    print(f"All done! Total time: {hours:.1f} hours")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
