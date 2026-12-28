"""Where do models fail on field photos? Reads saved predictions, writes results/field_errors.json.

    python -m src.errors
"""

from __future__ import annotations

import json

import numpy as np

from src.data.gpu import CLASSES, ROOT, Source
from src.figures import pretty

RUNS = {"scratch_d4": 1, "ft_effb0": 3, "ft_r50": 1, "ft_deit_s": 1}  # run -> number of seeds


def main() -> None:
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    crop = np.array([c.split("___")[0] for c in classes])
    y = Source("plantdoc").labels
    absent = ~np.isin(np.arange(len(classes)), y)  # classes without a single field photo
    result = {}
    for run, seeds in RUNS.items():
        pred = [np.load(ROOT / f"results/preds/{run}_s{s}.npz")["pd_all"].argmax(1) for s in range(seeds)]
        share = np.mean([np.bincount(p, minlength=len(classes)) / len(p) for p in pred], 0)
        result[run] = {
            "acc": float(np.mean([(p == y).mean() for p in pred])),
            "crop_acc": float(np.mean([(crop[p] == crop[y]).mean() for p in pred])),
            "share_absent_classes": float(share[absent].sum()),
            "top_predictions": {pretty(classes[k]): float(share[k]) for k in share.argsort()[::-1][:5]},
        }
    (ROOT / "results/field_errors.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
