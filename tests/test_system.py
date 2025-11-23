# tests/test_system.py
import numpy as np
from src.visualizer import overlay_heatmap, build_legend_from_sam_objects
from interactive_segmenter import InteractiveSegmenter

def test_heatmap_overlay():
    frame = np.zeros((256,256,3), dtype=np.uint8)
    scores = np.random.rand(256,256).astype(np.float32)
    out = overlay_heatmap(frame, scores)
    assert out.shape == frame.shape

def test_legend_builder():
    objects = {
        1: {"label":"person","confidence":0.9,"avg_confidence":0.88,"area":1234,"bbox":(10,20,100,120),"color":(100,150,200),"last_seen":"frame 10"}
    }
    legend = build_legend_from_sam_objects(objects)
    assert 1 in legend
    assert legend[1]["label"] == "person"
