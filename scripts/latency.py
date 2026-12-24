"""Single-image inference time on GPU and CPU: python scripts/latency.py -> results/latency.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.zoo import create  # noqa: E402

out = {}
for label, name, depth in [("scratch_d4", "scratch", 4), ("effb0", "efficientnet_b0", 4),
                           ("r50", "resnet50", 4), ("deit_s", "deit_small_patch16_224", 4)]:
    model = create(name, pretrained=False, depth=depth).eval()
    out[label] = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    for dev in ("cuda", "cpu"):
        m, x, t = model.to(dev), torch.randn(1, 3, 224, 224, device=dev), []
        with torch.inference_mode():
            for _ in range(60):
                t0 = time.perf_counter()
                m(x)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t.append(time.perf_counter() - t0)
        out[label][f"{dev}_ms"] = float(np.median(t[15:]) * 1000)
print(json.dumps(out, indent=1))
(ROOT / "results/latency.json").write_text(json.dumps(out, indent=1))
