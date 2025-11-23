# ===== file: src/temporal_refiner.py =====
"""
Temporal refiner wrapper (ConvLSTM) used at runtime to smooth masks over time.
This is a lightweight wrapper around the ConvLSTM refiner used in training.
"""

import torch
import torch.nn as nn
import numpy as np

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=padding)
        self.hidden_dim = hidden_dim

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        conv_out = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_out, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMRefiner(nn.Module):
    """Small ConvLSTM refiner with encoder/decoder used for inference smoothing."""
    def __init__(self, in_channels=1, hidden_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU()
        )
        self.cell = ConvLSTMCell(32, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1)
        )
        self.hidden_dim = hidden_dim

    def forward(self, seq):
        # seq: [B, T, C, H, W]
        B, T, C, H, W = seq.shape
        h = torch.zeros(B, self.hidden_dim, H, W, device=seq.device)
        c = torch.zeros(B, self.hidden_dim, H, W, device=seq.device)

        for t in range(T):
            x_t = seq[:, t]
            enc = self.encoder(x_t)
            h, c = self.cell(enc, h, c)

        out = self.decoder(h)  # [B, hidden_dim, H, W] -> [B,1,H,W]
        return out


class RuntimeRefiner:
    """
    Helper that holds recent masks as a sliding window and calls ConvLSTMRefiner for smoothing.
    Usage:
        ref = RuntimeRefiner(device='cpu', window=4)
        ref.append_mask(mask)  # mask: HxW float32 (0..1)
        smooth = ref.get_refined()  # returns HxW refined mask
    """
    def __init__(self, device='cpu', window=4, model=None):
        self.device = torch.device('cuda' if (torch.cuda.is_available() and device == 'cuda') else 'cpu')
        self.window = max(1, window)
        self.queue = []
        if model is None:
            self.model = ConvLSTMRefiner(in_channels=1, hidden_dim=32).to(self.device)
            self.model.eval()
        else:
            self.model = model.to(self.device)
            self.model.eval()

    def append_mask(self, mask):
        """Append HxW numpy float32 mask (0..1)."""
        maskf = mask.astype(np.float32)
        self.queue.append(maskf)
        if len(self.queue) > self.window:
            self.queue.pop(0)

    def get_refined(self):
        """Return refined HxW mask (numpy float32). If not enough frames, returns last mask."""
        if len(self.queue) == 0:
            return None
        if len(self.queue) == 1:
            return self.queue[-1]
        # build tensor [1, T, 1, H, W]
        arr = np.stack(self.queue, axis=0)  # T,H,W
        T, H, W = arr.shape
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(2).to(self.device)  # [1,T,1,H,W]
        with torch.no_grad():
            out = self.model(tensor)  # [1,1,H,W]
            out_np = torch.sigmoid(out).squeeze().cpu().numpy()
        return out_np
