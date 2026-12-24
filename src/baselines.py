"""E1 linear baselines on hand-crafted features + the '8-pixel' dataset-bias probe.

    python -m src.baselines            # writes results/baselines.json

Features: HOG on 96x96 grey images + HSV histogram. Classifiers: logistic regression and
linear SVM; C is chosen on the validation split. The 8-pixel probe trains a random forest
on 8 border pixels only (after Noyan et al., 2022): anything it gets right cannot come
from the disease itself.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.data.gpu import ROOT, Source

CACHE = ROOT / "data/processed"


def features(args) -> np.ndarray:
    name, lo, hi = args
    imgs = np.load(CACHE / f"{name}_224.npy", mmap_mode="r")
    out = []
    for i in range(lo, min(hi, len(imgs))):
        im = Image.fromarray(imgs[i]).resize((96, 96), Image.BILINEAR)
        h = hog(np.asarray(im.convert("L")), orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)
        hsv = np.asarray(im.convert("HSV")).reshape(-1, 3)
        color = [np.histogram(hsv[:, c], 32, (0, 256))[0] / len(hsv) for c in range(3)]
        out.append(np.concatenate([h, *color]).astype(np.float32))
    return np.stack(out)


def feature_matrix(name: str) -> np.ndarray:
    f = CACHE / f"{name}_hog.npy"
    if not f.exists():
        n = len(np.load(CACHE / f"{name}_224.npy", mmap_mode="r"))
        with ProcessPoolExecutor(4) as ex:
            np.save(f, np.concatenate(list(ex.map(features, [(name, i, i + 500) for i in range(0, n, 500)]))))
    return np.load(f)


def score(y, p) -> dict:
    return {"acc": float((y == p).mean()),
            "macro_f1": float(f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0))}


def main() -> None:
    pv, pdoc = Source("plantvillage"), Source("plantdoc")
    res = {}
    X, Xd = feature_matrix("pv"), feature_matrix("pd")
    print("features", X.shape, flush=True)
    tr, va, te = (pv.index(s) for s in ("train", "val", "test"))
    sc = StandardScaler().fit(X[tr])
    X, Xd = np.clip(sc.transform(X), -8, 8), np.clip(sc.transform(Xd), -8, 8)
    y, dt = pv.labels, pdoc.index("test")
    grid = {"logreg": [(c, LogisticRegression(C=c, max_iter=150)) for c in (0.001, 0.01, 0.1)],
            "linsvm": [(c, LinearSVC(C=c, max_iter=300, tol=1e-2)) for c in (0.001, 0.01, 0.1)]}
    for name, options in grid.items():
        best = None
        for c, clf in options:
            t = time.time()
            clf.fit(X[tr], y[tr])
            acc = float((clf.predict(X[va]) == y[va]).mean())
            print(f"{name} C={c}: val {acc:.4f} ({time.time() - t:.0f}s)", flush=True)
            if best is None or acc > best[0]:
                best = (acc, c, clf)
        pred = best[2].predict(Xd)
        res[name] = {"C": best[1], "val_acc": best[0], "pv_test": score(y[te], best[2].predict(X[te])),
                     "pd_test": score(pdoc.labels[dt], pred[dt]), "pd_all": score(pdoc.labels, pred)}
        print(name, res[name], flush=True)

    # 8 border pixels: 4 corners + 4 edge midpoints
    n = pv.images.shape[1] - 1
    pts = [(0, 0), (0, n), (n, 0), (n, n), (0, n // 2), (n // 2, 0), (n, n // 2), (n // 2, n)]
    rows, cols = map(np.array, zip(*pts))
    P = np.stack([pv.images[i][rows, cols].reshape(-1) for i in range(len(pv.labels))])
    rf = RandomForestClassifier(300, n_jobs=4, random_state=0).fit(P[tr], y[tr])
    res["eight_pixels"] = {"pv_test": score(y[te], rf.predict(P[te]))}
    majority = np.bincount(y[tr]).argmax()
    res["majority"] = {"pv_test": score(y[te], np.full(len(te), majority))}
    print("8 pixels", res["eight_pixels"], "majority", res["majority"], flush=True)
    (ROOT / "results/baselines.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
