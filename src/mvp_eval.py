"""Settings and quality of the web app model. Reads saved predictions, writes results/mvp.json.

    python -m src.mvp_eval

The blend weight and the confidence threshold are checked on data that the final test does not contain:
field photos - the half of PlantDoc train that the 50% runs did not see; laboratory photos - half of the leaves of
the PlantVillage test. The scores are then reported on the PlantDoc test and on the other half of the leaves.
Pictures without a leaf are the sample images of scikit-image.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import skimage.data
from PIL import Image

from app.predictor import FIELD, LAB, SEEDS, THRESHOLD, WEIGHT, Predictor
from src.data.gpu import ROOT, Source
from src.train import stratified_fraction

NOT_LEAF = ("astronaut camera chelsea coffee coins horse motorcycle_left page grass gravel brick rocket retina moon "
            "hubble_deep_field color text ihc").split()


def probs(run: str, split: str) -> np.ndarray:
    z = np.load(ROOT / f"results/preds/{run}.npz")[split].astype(np.float64)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def quality(p: np.ndarray, y: np.ndarray) -> dict:
    ok, sure = p.argmax(1) == y, p.max(1) >= THRESHOLD
    top3 = (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1)
    return {"images": len(y), "acc": float(ok.mean()), "top3": float(top3.mean()), "share_sure": float(sure.mean()),
            "acc_sure": float(ok[sure].mean()), "acc_unsure": float(ok[~sure].mean())}


def main() -> None:
    pdoc, pv = Source("plantdoc"), Source("plantvillage")
    y, train, test = pdoc.labels, pdoc.index("train"), pdoc.index("test")
    lab = pv.table.iloc[pv.index("test")]
    y_lab, groups = lab["label"].to_numpy(), lab["group"].to_numpy()
    tune = np.isin(groups, np.random.default_rng(0).permutation(np.unique(groups))[::2])

    def blend(field_run: str, seed: int, split: str, w: float) -> np.ndarray:
        return w * probs(f"{field_run}_s{seed}", split) + (1 - w) * probs(f"{LAB}_s{seed}", split)

    choice = {}
    for w in (1.0, 0.8, 0.7, 0.6, 0.5):
        rows = []
        for s in SEEDS:
            seen = stratified_fraction(train, y, 0.5, np.random.default_rng(s))  # same draw as in src/train.py
            unseen = np.setdiff1d(train, seen)
            rows.append((quality(blend("few_from_pv_f50", s, "pd_all", w)[unseen], y[unseen]),
                         quality(blend("few_from_pv_f50", s, "pv_test", w)[tune], y_lab[tune])["acc"]))
        choice[str(w)] = {"field_acc": float(np.mean([r[0]["acc"] for r in rows])), "lab_acc": float(np.mean([r[1] for r in rows])),
                          "field_share_sure": float(np.mean([r[0]["share_sure"] for r in rows])),
                          "field_acc_sure": float(np.mean([r[0]["acc_sure"] for r in rows]))}

    def final(split: str, w: float) -> np.ndarray:
        return sum(blend(FIELD, s, split, w) for s in SEEDS) / len(SEEDS)

    def before(split: str) -> np.ndarray:
        return sum(probs(f"ft_effb0_s{s}", split) for s in SEEDS) / len(SEEDS)

    result = {"weight": WEIGHT, "threshold": THRESHOLD, "choice": choice,
              "field_test": quality(final("pd_all", WEIGHT)[test], y[test]),
              "lab_test": quality(final("pv_test", WEIGHT)[~tune], y_lab[~tune]),
              "field_test_only_finetuned": quality(final("pd_all", 1.0)[test], y[test]),
              "lab_test_only_finetuned": quality(final("pv_test", 1.0)[~tune], y_lab[~tune]),
              "field_test_lab_model": quality(before("pd_all")[test], y[test])}
    predictor, folder = Predictor(), Path(skimage.data.__file__).parent
    top = [float(predictor(Image.open(next(folder.glob(f"{n}.*"))))[0].max()) for n in NOT_LEAF]
    result["not_leaf"] = {"images": len(top), "sure": sum(t >= THRESHOLD for t in top), "max_probability": max(top)}
    (ROOT / "results/mvp.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
