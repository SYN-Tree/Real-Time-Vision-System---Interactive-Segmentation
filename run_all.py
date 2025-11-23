# ===== file: run_all.py =====
"""
Run-All Script for Interactive Segmentation Project
--------------------------------------------------
This script automates the entire project workflow:
1. Environment setup verification
2. Baseline inference
3. (Optional) Refinement model training
4. Refined inference
5. Evaluation of results

Usage:
    python run_all.py --input input.mp4 --output output.mp4 --data /path/to/dataset --train

If --train is provided, it trains the refinement model before inference.
Otherwise, it assumes `refiner.pth` exists.
"""

import os
import argparse
import subprocess
from src.pipeline import SegmentationPipeline


def run_command(cmd):
    print(f"\n>>> Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Error: Command failed -> {cmd}")
        exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to input video file')
    parser.add_argument('--output', required=True, help='Path to save output video file')
    parser.add_argument('--data', default=None, help='Path to training dataset (DAVIS format)')
    parser.add_argument('--train', action='store_true', help='Train refinement model before inference')
    parser.add_argument('--device', default='cuda', help='Device: cuda or cpu')
    parser.add_argument('--use-refinement', action='store_true',
                        help='Use ConvLSTM refinement during inference')
    args = parser.parse_args()

    # 1. Environment check
    print("\n[1/5] Checking environment...")

    required = {
        "torch": "torch",
        "torchvision": "torchvision",
        "opencv-python": "cv2",
        "mediapipe": "mediapipe",
    }

    for pkg, module_name in required.items():
        try:
            __import__(module_name)
            print(f" - {pkg} ✅")
        except ImportError:
            print(f" - {pkg} ❌  (installing...)")
            os.system(f"pip install {pkg}")

    # 2. Initialize and run the segmentation pipeline
    print("\n[2/5] Initializing segmentation pipeline...")
    pipeline = SegmentationPipeline(device=args.device)

    # 3. (Optional) Train refinement model if requested
    if args.train and args.data:
        print("\n[3/5] Training refinement model...")
        run_command(f"python train_refinement.py --data {args.data}")
    else:
        print("\n[3/5] Skipping refinement training...")

    # 4. Run inference
    print("\n[4/5] Running inference...")
    pipeline.process_video(args.input, args.output)

    # 5. Done
    print(f"\n[5/5] ✅ Done! Output saved to: {args.output}")


if __name__ == "__main__":
    main()
