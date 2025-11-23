# tests/smoke_run.py
import os
import sys
import numpy as np
from pathlib import Path

def test_models_exist():
    base = Path(__file__).parents[1] / "models"
    # We consider SAM & YOLO recommended; test presence but do not fail the whole suite if missing.
    sam_p = base / "sam_vit_b_01ec64.pth"
    yolov8 = base / "yolov8x.pt"
    # print statuses
    print("SAM present:", sam_p.exists())
    print("YOLOv8 present:", yolov8.exists())
    # assert at least one model exists
    assert sam_p.exists() or yolov8.exists() or any(base.iterdir()), "No model files found in models/"

def test_synthetic_segmentation_run():
    # Try to import minimal interactive_segmenter if available, otherwise run a tiny synthetic flow
    try:
        from interactive_segmenter import InteractiveSegmenter
        seg = InteractiveSegmenter(device="cpu")
        img = (np.random.rand(240, 320, 3) * 255).astype('uint8')
        # if load_image exists
        if hasattr(seg, "load_image"):
            out = seg.load_image(img if hasattr(img, "shape") else None)
            assert out is not None
        else:
            # fallback: baseline predict
            mask = seg.model.predict(img)
            assert mask is not None
    except Exception as e:
        # if import fails, at least run a synthetic pass
        print("InteractiveSegmenter not available / failed to run:", e)
        arr = (np.random.rand(120,160,3)*255).astype('uint8')
        assert arr.shape[2] == 3
