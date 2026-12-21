"""Exact frozen C0 predictor through the read-only V1 NumPy engine."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import torch
from torch import nn

import mirage_core as mc

sys.path.insert(0, str(mc.V1))
import engine  # no training/evidence side effects


class LegacyC0(nn.Module):
    """CPU wrapper so the frozen V1 engine can be used by the generic decoder."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, p, d, g):
        q = p.detach().cpu().numpy()
        dd = d.detach().cpu().numpy()
        gg = g.detach().cpu().numpy()
        return torch.from_numpy(engine.predict(q, dd, gg))
