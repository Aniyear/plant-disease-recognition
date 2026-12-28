"""Leaf photo -> class probabilities and a Grad-CAM heat map. Used by the web app and by src/mvp_eval.py.

The answer is a weighted average over three EfficientNet-B0 pairs (one pair per seed): the network fine-tuned on
field photos and the same network before that step. The second one keeps the accuracy on laboratory photos.
WEIGHT and THRESHOLD are chosen in src/mvp_eval.py on photos that the test does not contain.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CLASSES = json.loads((ROOT / "data/splits/classes.json").read_text(encoding="utf-8"))
FIELD, LAB = "few_from_pv_f100", "ft_effb0_strong_bg"  # after and before fine-tuning on field photos
SEEDS = (0, 1, 2)
WEIGHT = 0.7      # share of the fine-tuned networks in the answer
THRESHOLD = 0.5   # below this probability the app says that it is not sure
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def load(name: str) -> torch.nn.Module:
    model = timm.create_model("efficientnet_b0", num_classes=len(CLASSES))
    model.load_state_dict(torch.load(ROOT / f"checkpoints/{name}.pt", map_location="cpu", weights_only=True))
    return model.eval()


class Predictor:
    def __init__(self):
        self.nets = [(load(f"{run}_s{s}"), w / len(SEEDS)) for s in SEEDS for run, w in ((FIELD, WEIGHT), (LAB, 1 - WEIGHT))]

    def __call__(self, image: Image.Image) -> tuple[np.ndarray, Image.Image]:
        """Return the 38 probabilities and the photo with the heat map on top."""
        image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos store the rotation in EXIF
        rgb = np.asarray(image.resize((224, 224), Image.BILINEAR), np.float32) / 255
        x = ((torch.from_numpy(rgb).permute(2, 0, 1) - MEAN) / STD)[None]
        maps, logits = [], []
        for net, _ in self.nets:
            with torch.no_grad():
                fmap = net.forward_features(x)
            maps.append(fmap.requires_grad_())
            logits.append(net.forward_head(fmap)[0])
        probs = sum(w * z.softmax(0) for z, (_, w) in zip(logits, self.nets)).detach()
        best = int(probs.argmax())
        grads = torch.autograd.grad(sum(z[best] for z in logits), maps)
        heat = 0
        for fmap, grad, (_, w) in zip(maps, grads, self.nets):
            cam = F.relu((grad.mean((2, 3), keepdim=True) * fmap).sum(1, keepdim=True)).detach()
            heat = heat + w * cam / cam.max().clamp_min(1e-8)
        side = 480 / max(image.size)
        size = (max(1, round(image.width * side)), max(1, round(image.height * side)))
        heat = F.interpolate(heat, size=size[::-1], mode="bilinear")[0, 0]
        colour = matplotlib.colormaps["inferno"]((heat / heat.max().clamp_min(1e-8)).numpy())[..., :3]
        photo = np.asarray(image.resize(size, Image.BILINEAR), np.float32) / 255
        return probs.numpy(), Image.fromarray(((0.55 * photo + 0.45 * colour) * 255).astype("uint8"))
