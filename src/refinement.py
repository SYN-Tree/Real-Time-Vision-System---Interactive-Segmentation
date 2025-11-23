# src/refinement.py
import torch
from torch import nn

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
    def __init__(self, in_channels=1, hidden_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU()
        )
        self.cell = ConvLSTMCell(32, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1)
        )

    def forward(self, seq):
        # seq: [B, T, C, H, W]
        B, T, C, H, W = seq.shape
        h = torch.zeros(B, self.cell.hidden_dim, H, W, device=seq.device)
        c = torch.zeros(B, self.cell.hidden_dim, H, W, device=seq.device)
        for t in range(T):
            x_t = seq[:, t]
            enc = self.encoder(x_t)
            h, c = self.cell(enc, h, c)
        out = self.decoder(h)
        return out
