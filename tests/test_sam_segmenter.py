# ===== tests/test_sam_segmenter.py =====
import pytest
import numpy as np
from src.sam_segmenter import SAMSegmenter

@pytest.mark.skip(reason="Requires SAM checkpoint")
def test_sam_point():
    seg = SAMSegmenter(device="cpu")
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    seg.set_image(img)
    mask = seg.segment_point(100, 100)
    assert mask is not None
