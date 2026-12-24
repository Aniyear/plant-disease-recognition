"""Grad-CAM: example figure and a quantitative 'does the model look at the leaf' score.

    python -m src.explain

For PlantVillage test images the leaf mask is known, so the share of Grad-CAM energy that
falls inside the leaf can be measured. It is compared with the leaf's share of the image
area: a ratio of 1.0 means attention is no better than uniform.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.gpu import CLASSES, ROOT, Source, normalize
from src.figures import pretty
from src.models.zoo import create

MODELS = {"ft_effb0_s0": "Basic augmentation", "ft_effb0_strong_bg_s0": "Strong aug. + random backgrounds"}


def load(name: str):
    model = create("efficientnet_b0", pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(ROOT / f"checkpoints/{name}.pt", weights_only=True))
    return model


def grad_cam(model, x):
    """Grad-CAM on the last convolutional feature map for the predicted class."""
    fmap = model.forward_features(normalize(x))
    fmap.retain_grad()
    logits = model.forward_head(fmap)
    top = logits.argmax(1)
    logits.gather(1, top[:, None]).sum().backward()
    weights = fmap.grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return cam / cam.amax((1, 2, 3), keepdim=True).clamp_min(1e-8), top, logits.softmax(1).amax(1).detach()


def leaf_focus(model, src, idx) -> dict:
    inside, area = [], []
    for x, m, _ in src.batches(idx, 32, with_mask=True):
        ok = m.mean((1, 2, 3)) > 0.03
        cam, _, _ = grad_cam(model, x[ok])
        inside.append(((cam * m[ok]).sum((1, 2, 3)) / cam.sum((1, 2, 3)).clamp_min(1e-8)).cpu())
        area.append(m[ok].mean((1, 2, 3)).cpu())
    inside, area = torch.cat(inside), torch.cat(area)
    return {"n": len(inside), "cam_inside_leaf": inside.mean().item(), "leaf_area": area.mean().item(),
            "ratio": (inside.mean() / area.mean()).item()}


def main() -> None:
    pv, pdoc = Source("plantvillage"), Source("plantdoc")
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    sample = rng.choice(pv.index("test"), 1500, replace=False)
    models = {k: load(k) for k in MODELS}
    focus = ROOT / "results/gradcam_focus.json"
    result = json.loads(focus.read_text()) if focus.exists() else {k[:-1] + str(s): leaf_focus(load(k[:-1] + str(s)), pv, sample) for k in MODELS for s in range(3)}
    print(json.dumps(result, indent=1))
    focus.write_text(json.dumps(result, indent=1))

    # Example figure: 2 lab + 4 field images from a fixed random order; one signed photo is skipped.
    picks = [(pv, i) for i in rng.choice(pv.index("test"), 3, replace=False)[:2]]
    picks += [(pdoc, i) for i in np.delete(rng.choice(pdoc.index("test"), 5, replace=False), 1)]
    fig, axes = plt.subplots(3, len(picks), figsize=(7.4, 4.5))
    short = lambda c: pretty(classes[c]).replace(": ", "\n")
    for col, (src, i) in enumerate(picks):
        x, _, y = next(src.batches([i], 1))
        img = x[0].permute(1, 2, 0).cpu().numpy()
        axes[0, col].imshow(img)
        axes[0, col].set_title(("Lab: " if src is pv else "Field: ") + short(int(y)), fontsize=7.5)
        for row, (name, m) in enumerate(models.items(), 1):
            cam, top, prob = grad_cam(m, x)
            axes[row, col].imshow(img)
            axes[row, col].imshow(cam[0, 0].cpu().numpy(), cmap="inferno", alpha=0.5)
            good = int(top) == int(y)
            axes[row, col].set_title(f"{short(int(top))} ({float(prob):.0%})", fontsize=7.5,
                                     color="#1a7f37" if good else "#b42318")
    for row, label in enumerate(["Input", *MODELS.values()]):
        axes[row, 0].set_ylabel(label.replace(" + ", "\n+ "), fontsize=7.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = ROOT / "results/figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "gradcam.png", dpi=220)


if __name__ == "__main__":
    main()
