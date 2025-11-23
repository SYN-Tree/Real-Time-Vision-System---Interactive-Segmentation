# ===== file: tools/benchmark_fps.py =====
"""
Simple FPS + latency + memory benchmark script.
Usage:
    python tools/benchmark_fps.py --video samples/input.mp4 --frames 200
    python tools/benchmark_fps.py --webcam 0 --frames 300
"""

import argparse
import time
import sys
import numpy as np
try:
    import psutil
except Exception:
    psutil = None

import cv2
from interactive_segmenter import InteractiveSegmenter

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--webcam", type=int, default=None)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()

def main():
    args = parse_args()
    seg = InteractiveSegmenter(device=args.device)
    cap = None
    if args.video:
        cap = cv2.VideoCapture(args.video)
    elif args.webcam is not None:
        cap = cv2.VideoCapture(args.webcam)
    else:
        print("Provide --video or --webcam")
        return

    times = []
    mems = []
    count = 0
    while count < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        # baseline + overlay (measure whole pipeline single frame)
        mask = seg.baseline_predict(frame)
        ov = seg.overlay_mask(frame, mask)
        # optionally run SAM overlay if available (comment/uncomment)
        # if seg.sam:
        #     seg.sam.set_image(frame); ov, _ = seg.sam.overlay_results(ov, show_heatmap=False)
        dt = time.time() - t0
        times.append(dt)
        if psutil:
            mems.append(psutil.Process().memory_info().rss / 1024**2)
        count += 1
        if count % 50 == 0:
            print(f"Processed {count} frames...")
    cap.release()
    print("Frames:", len(times))
    print("Avg latency: {:.3f}s | Avg FPS: {:.2f}".format(np.mean(times), 1.0 / np.mean(times)))
    if psutil and mems:
        print("Memory (MB): avg {:.1f} | max {:.1f}".format(np.mean(mems), max(mems)))

if __name__ == "__main__":
    main()
