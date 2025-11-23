# ===== tests/test_auto_detector.py =====
import numpy as np
from src.auto_detector import proposals_from_yolo

def test_proposal_empty():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    out = proposals_from_yolo(img)
    assert isinstance(out, list)
