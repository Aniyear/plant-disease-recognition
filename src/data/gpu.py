"""Cached uint8 data, a background-thread batch loader and batched GPU augmentation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLASSES = ROOT / "data/splits/classes.json"


class Source:
    """One dataset: images (memory-mapped), labels, split table and optional leaf masks."""

    def __init__(self, name: str):
        short = {"plantvillage": "pv", "plantdoc": "pd"}[name]
        self.table = pd.read_csv(ROOT / f"data/splits/{name}.csv")
        self.images = np.load(ROOT / f"data/processed/{short}_224.npy", mmap_mode="r")
        self.labels = self.table["label"].to_numpy(np.int64)
        mask_file = ROOT / f"data/processed/{short}_masks.npy"
        self.masks = np.load(mask_file) if mask_file.exists() else None

    def index(self, split: str, column: str = "split") -> np.ndarray:
        if split == "all":
            return np.arange(len(self.table))
        return np.flatnonzero(self.table[column] == split)

    def batches(self, idx, batch_size, shuffle=False, rng=None, drop_last=False, with_mask=False):
        idx = rng.permutation(idx) if shuffle else np.asarray(idx)
        chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
        if drop_last and len(chunks) > 1 and len(chunks[-1]) < batch_size:
            chunks.pop()

        def load(c):
            x = torch.from_numpy(np.stack([self.images[i] for i in c])).pin_memory()
            m = None
            if with_mask:
                m = torch.from_numpy(np.unpackbits(self.masks[c], axis=-1)).pin_memory()
            return x, m, torch.from_numpy(self.labels[c])

        with ThreadPoolExecutor(4) as ex:
            queue = [ex.submit(load, c) for c in chunks[:8]]
            for k in range(len(chunks)):
                x, m, y = queue.pop(0).result()
                if k + 8 < len(chunks):
                    queue.append(ex.submit(load, chunks[k + 8]))
                x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
                m = None if m is None else m.cuda(non_blocking=True)[:, None].float()
                yield x, m, y.cuda(non_blocking=True)


def normalize(x):
    mean = torch.tensor(MEAN, device=x.device)[None, :, None, None]
    std = torch.tensor(STD, device=x.device)[None, :, None, None]
    return (x - mean) / std


def _u(n, lo, hi, dev):
    return torch.rand(n, 1, 1, 1, device=dev) * (hi - lo) + lo


def random_affine(x, zoom, max_rot):
    """Random flips, rotation, zoom (crop < 1 < shrink) and shift; x may carry a mask channel."""
    n, dev = len(x), x.device
    s = torch.rand(n, device=dev) * (zoom[1] - zoom[0]) + zoom[0]
    a = (torch.rand(n, device=dev) * 2 - 1) * max_rot * torch.pi / 180
    fx, fy = (torch.randint(0, 2, (n,), device=dev) * 2 - 1 for _ in range(2))
    shift = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - s).abs()[:, None]
    theta = torch.stack([
        torch.stack([s * a.cos() * fx, -s * a.sin() * fy, shift[:, 0]], 1),
        torch.stack([s * a.sin() * fx, s * a.cos() * fy, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return grid


def color_jitter(x, b=0.4, c=0.4, s=0.4, tint=0.1):
    n, dev = len(x), x.device
    x = x * _u(n, 1 - b, 1 + b, dev)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * _u(n, 1 - c, 1 + c, dev) + mean
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * _u(n, 1 - s, 1 + s, dev) + gray
    return (x * (1 + (torch.rand(n, 3, 1, 1, device=dev) * 2 - 1) * tint)).clamp(0, 1)


def random_blur(x, p=0.3):
    sel = torch.rand(len(x), device=x.device) < p
    if sel.any():
        k = int(np.random.choice([3, 5, 7]))
        x = x.clone()
        x[sel] = F.avg_pool2d(F.pad(x[sel], [k // 2] * 4, mode="reflect"), k, 1)
    return x


def random_erase(x, p=0.3):
    n, _, h, w = x.shape
    eh, ew = (int(np.random.uniform(0.15, 0.4) * d) for d in (h, w))
    top = torch.randint(0, h - eh, (n, 1, 1), device=x.device)
    left = torch.randint(0, w - ew, (n, 1, 1), device=x.device)
    yy = torch.arange(h, device=x.device)[None, :, None]
    xx = torch.arange(w, device=x.device)[None, None, :]
    box = (yy >= top) & (yy < top + eh) & (xx >= left) & (xx < left + ew)
    box &= (torch.rand(n, 1, 1, device=x.device) < p)
    return x.masked_fill(box[:, None], 0.5)


def procedural_background(n, size, dev):
    """Multi-scale colour noise in random earthy/green/grey tones: no external images needed."""
    tone = torch.rand(n, 3, 1, 1, device=dev) * 0.6 + 0.2
    green = torch.tensor([0.35, 0.5, 0.25], device=dev)[None, :, None, None]
    tone = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.5, 0.5 * tone + 0.5 * green, tone)
    bg = tone.expand(n, 3, size, size).clone()
    for cells, amp in ((3, 0.35), (8, 0.3), (24, 0.25), (72, 0.15)):
        color = torch.rand(n, 3, cells, cells, device=dev) - 0.5
        luma = torch.rand(n, 1, cells, cells, device=dev) - 0.5
        bg += amp * F.interpolate(0.4 * color + luma, size=(size, size), mode="bicubic")
    return bg.clamp(0, 1)


def augment(x, mask, level: str, bg_prob: float = 0.0, zoom_out: float = 1.1):
    """level: none | basic | strong.  bg_prob: chance to paste the leaf on a random background.
    zoom_out: how far strong augmentation may shrink the image (always 1.6 with backgrounds)."""
    if level == "none":
        return normalize(x)
    strong = level == "strong"
    use_bg = bg_prob > 0 and mask is not None
    grid = random_affine(x, (0.45, 1.6 if use_bg else zoom_out) if strong else (0.75, 1.0),
                         35 if strong else 10)
    out = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    if use_bg:
        m = F.grid_sample(mask, grid, padding_mode="zeros", align_corners=False)
        m = F.avg_pool2d(m, 3, 1, 1)  # soften the cut-out edge
        has_mask = mask.mean((1, 2, 3)) > 0.03
        swap = (torch.rand(len(x), device=x.device) < bg_prob) & has_mask
        bg = procedural_background(len(x), x.shape[-1], x.device)
        out = torch.where(swap[:, None, None, None], out * m + bg * (1 - m), out)
    if strong:
        out = random_erase(random_blur(color_jitter(out)))
    return normalize(out)
