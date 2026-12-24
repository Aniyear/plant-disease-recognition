"""Gradio demo: leaf photo -> top-3 classes and a Grad-CAM heat map.

    pip install gradio
    python -m app.app
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = json.loads((ROOT / "data/splits/classes.json").read_text(encoding="utf-8"))
WEIGHTS = ROOT / "checkpoints/few_from_pv_f100_s0.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

model = timm.create_model("efficientnet_b0", num_classes=len(CLASSES))
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
model.eval()


def predict(image: Image.Image):
    if image is None:
        return {}, None
    image = image.convert("RGB").resize((224, 224), Image.BILINEAR)
    rgb = np.asarray(image, np.float32) / 255
    x = ((torch.from_numpy(rgb).permute(2, 0, 1) - MEAN) / STD)[None]
    fmap = model.forward_features(x)
    fmap.retain_grad()
    logits = model.forward_head(fmap)[0]
    logits.max().backward()
    cam = F.relu((fmap.grad.mean((2, 3), keepdim=True) * fmap).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear")[0, 0]
    heat = matplotlib.colormaps["inferno"]((cam / cam.max().clamp_min(1e-8)).numpy())[..., :3]
    probs = logits.softmax(0).detach()
    labels = {CLASSES[i].replace("___", ": ").replace("_", " "): float(probs[i]) for i in probs.topk(3).indices}
    return labels, Image.fromarray(((0.55 * rgb + 0.45 * heat) * 255).astype("uint8"))


if __name__ == "__main__":
    import gradio as gr

    gr.Interface(
        predict, gr.Image(type="pil", label="Leaf photo"),
        [gr.Label(label="Prediction"), gr.Image(label="Grad-CAM: where the model looked")],
        title="Plant disease recognition from leaf images",
        description="Course project demo. Field accuracy is limited (see the report); "
                    "do not use it to make treatment decisions.",
    ).launch()
