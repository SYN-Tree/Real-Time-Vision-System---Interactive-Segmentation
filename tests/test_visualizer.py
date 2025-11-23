# ===== tests/test_visualizer.py =====
import numpy as np
from src.visualizer import overlay_heatmap, build_legend_from_sam_objects

def test_heatmap():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    scores = np.random.rand(100, 100).astype(np.float32)
    out = overlay_heatmap(frame, scores)
    assert out.shape == frame.shape

def test_legend():
    objs = {
        1: {
            "label": "person",
            "confidence": 0.95,
            "avg_confidence": 0.94,
            "bbox": (10, 20, 50, 50),
            "color": (100, 150, 200),
            "area": 2000,
            "last_seen": "frame 10",
        }
    }
    legend = build_legend_from_sam_objects(objs)
    assert legend[1]["label"] == "person"
