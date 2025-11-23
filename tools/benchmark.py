# tools/benchmark.py
import time
import argparse
import numpy as np
import psutil
import os

def synthetic_benchmark(n_iters=50, img_shape=(480, 640, 3)):
    print("Running synthetic benchmark (no model required)...")
    arr = np.random.randint(0, 255, img_shape, dtype=np.uint8)
    t0 = time.time()
    for i in range(n_iters):
        # cheap op simulating model cost
        _ = arr.mean(axis=2)
    dt = (time.time() - t0) / n_iters
    mem = psutil.Process().memory_info().rss / (1024.0**2)
    print(f"Synthetic per-frame time: {dt*1000:.1f} ms ({1.0/dt:.2f} FPS), memory: {mem:.1f} MB")
    return dt

def pipeline_benchmark(seg, n=30):
    """seg is an instance of your InteractiveSegmenter with models loaded."""
    print("Running pipeline benchmark (baseline predict + overlay)...")
    import cv2
    frame = (np.random.rand(480,640,3)*255).astype('uint8')

    # warmup
    for _ in range(3):
        seg.model.predict(frame)

    # measure baseline
    t0 = time.time()
    for _ in range(n):
        m = seg.model.predict(frame)
    t1 = time.time()
    baseline_ms = (t1 - t0) / n * 1000.0

    # measure overlay time
    t0 = time.time()
    for _ in range(n):
        seg.overlay_mask(frame, m)
    t1 = time.time()
    overlay_ms = (t1 - t0) / n * 1000.0

    mem = psutil.Process().memory_info().rss / (1024.0**2)
    print(f"Baseline: {baseline_ms:.1f} ms | Overlay: {overlay_ms:.1f} ms | Total/frame: {(baseline_ms+overlay_ms):.1f} ms | Mem: {mem:.1f} MB")
    return baseline_ms, overlay_ms

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["synthetic", "pipeline"], default="synthetic")
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    if args.mode == "synthetic":
        synthetic_benchmark(n_iters=args.iters)
    else:
        try:
            from interactive_segmenter import InteractiveSegmenter
            seg = InteractiveSegmenter(device="cpu")
            pipeline_benchmark(seg, n=args.iters)
        except Exception as e:
            print("Pipeline benchmark failed:", e)
            print("Falling back to synthetic benchmark.")
            synthetic_benchmark(n_iters=args.iters)

if __name__ == "__main__":
    main()
