"""Compact 2.5D U-Net (adjacent axial slices as input channels) with dropout for MC sampling."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, p_drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.InstanceNorm2d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.InstanceNorm2d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    def __init__(self, in_ch: int = 5, base: int = 24, depth: int = 4, p_drop: float = 0.1):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]
        self.enc = nn.ModuleList()
        c = in_ch
        for i, ch in enumerate(chs):
            # dropout only in the deeper half of the encoder and in the decoder
            self.enc.append(ConvBlock(c, ch, p_drop if i >= depth - 1 else 0.0))
            c = ch
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.up.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
            self.dec.append(ConvBlock(chs[i - 1] * 2, chs[i - 1], p_drop))
        self.head = nn.Conv2d(chs[0], 1, 1)
        self.depth = depth

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < self.depth:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            s = skips.pop()
            x = dec(torch.cat([x, s], 1))
        return self.head(x)


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode for normalisation layers but keep dropout stochastic."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
