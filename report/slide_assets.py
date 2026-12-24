"""Pictures for the slides: two example leaves and the equations. Run: python report/slide_assets.py"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.gpu import CLASSES, Source  # noqa: E402

OUT = ROOT / "report/assets"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"mathtext.fontset": "cm"})
EQUATIONS = {
    "eq_loss": r"$L=-\sum_{c=1}^{K} q_c\,\log p_c\qquad p_c=\frac{e^{z_c}}{\sum_k e^{z_k}}$",
    "eq_grad": r"$\frac{\partial L}{\partial z_c}=p_c-q_c$",
    "eq_bg": r"$x'=m\odot T(x)+(1-m)\odot b$",
}
for name, tex in EQUATIONS.items():
    fig = plt.figure()
    fig.text(0, 0, tex, fontsize=30, color="#1c2420")
    fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close(fig)

# One grape black rot leaf from each domain.
classes = json.loads(CLASSES.read_text(encoding="utf-8"))
pv, pdoc = Source("plantvillage"), Source("plantdoc")
Image.fromarray(np.asarray(pdoc.images[961])).save(OUT / "field.png")
lab = np.random.default_rng(1).choice(pv.index("test")[pv.labels[pv.index("test")] == classes.index("Grape___Black_rot")])
Image.fromarray(np.asarray(pv.images[lab])).save(OUT / "lab.png")
print([(f.name, Image.open(f).size) for f in OUT.glob("*.png")])
