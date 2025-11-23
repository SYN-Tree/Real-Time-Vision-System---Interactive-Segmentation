# ===== tests/test_classifier.py =====
import numpy as np
from src.object_classifier import ObjectClassifier

def test_classifier_runs():
    cls = ObjectClassifier(device="cpu")
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[32:96, 32:96] = 1
    label = cls.classify(frame, mask)
    assert isinstance(label, str)
    assert len(label) > 0
