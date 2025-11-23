# ===== tests/test_temporal.py =====
import torch
from src.refinement import ConvLSTMRefiner

def test_convlstm_forward():
    model = ConvLSTMRefiner()
    seq = torch.randn(2, 3, 1, 64, 64)  # B,T,C,H,W
    out = model(seq)
    assert out.shape == (2, 1, 64, 64)
