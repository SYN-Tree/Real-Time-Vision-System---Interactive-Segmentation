# ===== tests/test_baseline.py =====
import numpy as np
from src.baseline import BaselineSegmenter

def test_baseline_predict():
    seg = BaselineSegmenter(device="cpu")
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    mask = seg.predict(img)
    assert mask.shape == (128, 128)
    assert mask.min() >= 0
    assert mask.max() <= 1
