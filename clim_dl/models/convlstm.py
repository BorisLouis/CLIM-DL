"""Bidirectional ConvLSTM that pools over ALL time steps and trains with bounded memory.

`ConvLSTMCell` is the standard cell of the original CLIM-DL code (`models/conv_lstm.py`).
New here: bidirectional stacking, mean + max pooling over every step instead of the last hidden
state, gradient checkpointing over chunks of steps (memory of one chunk instead of the whole
sequence) and optional truncated back-propagation.
"""
from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=kernel_size // 2)
        with torch.no_grad():                                 # forget gate open at the start
            self.conv.bias[hidden_dim:2 * hidden_dim].fill_(1.0)

    def forward(self, x, h, c):
        i, f, o, g = torch.split(self.conv(torch.cat([x, h], 1)), self.hidden_dim, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


def _chunk_seq(cell, reverse, x, h, c):
    """x (B, m, C, H, W) -> hidden states (B, m, hid, H, W) in the original step order."""
    outs = []
    order = range(x.shape[1] - 1, -1, -1) if reverse else range(x.shape[1])
    for t in order:
        h, c = cell(x[:, t], h, c)
        outs.append(h)
    if reverse:
        outs = outs[::-1]
    return torch.stack(outs, 1), h, c


def _chunk_pool(cell, reverse, x, h, c, s, mx):
    """Same recursion, but only the running sum and maximum of the hidden states are kept."""
    order = range(x.shape[1] - 1, -1, -1) if reverse else range(x.shape[1])
    for t in order:
        h, c = cell(x[:, t], h, c)
        s = s + h
        mx = torch.maximum(mx, h)
    return h, c, s, mx


class BiConvLSTM(nn.Module):
    """Input (B, S, C, H, W) -> (B, 4 * hidden, H, W) = [mean_fwd, mean_bwd, max_fwd, max_bwd].

    chunk_steps    steps per gradient-checkpoint segment (memory ~ one segment)
    tbptt_chunks   detach the recurrent state every n segments (None = full back-propagation)
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 2, kernel_size: int = 3,
                 bidirectional: bool = True, chunk_steps: int = 8, tbptt_chunks: int | None = None):
        super().__init__()
        self.hidden_dim, self.num_layers = hidden_dim, num_layers
        self.dirs = 2 if bidirectional else 1
        self.chunk_steps, self.tbptt_chunks = chunk_steps, tbptt_chunks
        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            cin = input_dim if layer == 0 else hidden_dim * self.dirs
            self.cells.append(nn.ModuleList([ConvLSTMCell(cin, hidden_dim, kernel_size) for _ in range(self.dirs)]))
        self.out_channels = 2 * self.dirs * hidden_dim

    def _call(self, fn, *args):
        if self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _, H, W = x.shape
        starts = list(range(0, S, self.chunk_steps))
        for layer, cells in enumerate(self.cells):
            last = layer == self.num_layers - 1
            per_dir = []
            hid = self.hidden_dim
            # without gradients the next layer's input is written in place (half the peak memory)
            buf = None if (last or torch.is_grad_enabled()) else x.new_empty(B, S, self.dirs * hid, H, W)
            for d, cell in enumerate(cells):
                rev = d == 1
                h = x.new_zeros(B, self.hidden_dim, H, W)
                c = torch.zeros_like(h)
                s, mx = torch.zeros_like(h), torch.full_like(h, -1.0)       # |h| < 1, so -1 is a safe floor
                outs = {}
                for k, t0 in enumerate(reversed(starts) if rev else starts):
                    if self.tbptt_chunks and k and k % self.tbptt_chunks == 0:
                        h, c = h.detach(), c.detach()
                    xc = x[:, t0:t0 + self.chunk_steps]
                    if last:
                        h, c, s, mx = self._call(partial(_chunk_pool, cell, rev), xc, h, c, s, mx)
                    elif buf is not None:
                        o, h, c = _chunk_seq(cell, rev, xc, h, c)
                        buf[:, t0:t0 + o.shape[1], d * hid:(d + 1) * hid] = o
                    else:
                        outs[t0], h, c = self._call(partial(_chunk_seq, cell, rev), xc, h, c)
                if last:
                    per_dir.append((s / S, mx))
                elif buf is None:
                    per_dir.append(torch.cat([outs[t0] for t0 in starts], 1))
            if last:
                return torch.cat([p[0] for p in per_dir] + [p[1] for p in per_dir], 1)
            x = buf if buf is not None else torch.cat(per_dir, 2)
