# ===== tests/test_integration.py =====
import numpy as np
from interactive_segmenter import InteractiveSegmenter

def test_pipeline():
    seg = InteractiveSegmenter(device="cpu")
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    overlay = seg.overlay_mask(img, np.zeros((128,128)))
    assert overlay.shape == img.shape
