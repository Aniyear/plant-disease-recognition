"""Build every table and figure of the report from results/ (no number is typed by hand).

    python -m src.figures            # results/summary.csv, results/analysis.json, result figures
    python -m src.figures --data     # also redraw the two dataset figures (slow)
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.data.gpu import CLASSES, ROOT, Source

LAB, FIELD, THIRD, GREY = "#0e6b45", "#df6f1c", "#5b7fd9", "#a3a9a5"
INK, MUTED = "#1c2420", "#5c6661"
FIG = ROOT / "results/figures"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": "#cfd4d1", "axes.labelcolor": MUTED,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
    "savefig.bbox": "tight"})

NAMES = {
    "scratch_d3": "CNN from scratch, 3 blocks", "scratch_d4": "CNN from scratch, 4 blocks",
    "scratch_d5": "CNN from scratch, 5 blocks",
    "probe_effb0": "EfficientNet-B0, linear probe", "probe_r50": "ResNet-50, linear probe",
    "ft_effb0": "EfficientNet-B0, fine-tuned", "ft_r50": "ResNet-50, fine-tuned",
    "ft_deit_s": "DeiT-S, fine-tuned",
    "ft_effb0_strong": "EfficientNet-B0 + strong aug.",
    "ft_effb0_strong_zoom": "EfficientNet-B0 + strong aug., wide zoom",
    "ft_effb0_strong_bg": "EfficientNet-B0 + strong aug. + backgrounds",
    "ft_r50_strong_bg": "ResNet-50 + strong aug. + backgrounds",
    "ft_deit_s_strong_bg": "DeiT-S + strong aug. + backgrounds",
}


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "results/runs").glob("*.json")):
        r = json.loads(f.read_text())
        base, seed = re.match(r"(.*)_s(\d+)$", r["name"]).groups()
        row = {"run": base, "seed": int(seed), "n_train": r["n_train"], "params_m": r["params"] / 1e6,
               "minutes": r["train_seconds"] / 60, "fraction": r["config"]["fraction"]}
        for view, m in r["metrics"].items():
            row.update({f"{view}.{k}": v for k, v in m.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap(y, pred, n=2000) -> list[float]:
    rng = np.random.default_rng(0)
    ok = (y == pred).astype(float)
    return np.percentile(ok[rng.integers(0, len(ok), (n, len(ok)))].mean(1), [2.5, 97.5]).tolist()


def pretty(c: str) -> str:
    crop, dis = c.split("___")
    crop = {"Corn_(maize)": "Corn", "Pepper,_bell": "Pepper", "Cherry_(including_sour)": "Cherry"}.get(crop, crop)
    dis = {"Cercospora_leaf_spot Gray_leaf_spot": "gray leaf spot", "Spider_mites Two-spotted_spider_mite":
           "spider mites", "Tomato_Yellow_Leaf_Curl_Virus": "yellow leaf curl",
           "Tomato_mosaic_virus": "mosaic virus", "Haunglongbing_(Citrus_greening)": "greening",
           "Esca_(Black_Measles)": "esca", "Leaf_blight_(Isariopsis_Leaf_Spot)": "leaf blight"}.get(dis, dis)
    return f"{crop.replace('_', ' ')}: {dis.strip('_').replace('_', ' ').lower()}"


def lab_vs_field(mean: pd.DataFrame, base: dict) -> None:
    rows = [("HOG + colour, linear SVM", base["linsvm"]["pv_test"]["acc"], base["linsvm"]["pd_all"]["acc"]),
            ("HOG + colour, logistic regression", base["logreg"]["pv_test"]["acc"], base["logreg"]["pd_all"]["acc"])]
    order = ["scratch_d3", "scratch_d4", "scratch_d5", "probe_effb0", "probe_r50", "ft_effb0", "ft_r50", "ft_deit_s"]
    rows += [(NAMES[k], mean.loc[k, "pv_test.acc"], mean.loc[k, "pd_all.acc"]) for k in order if k in mean.index]
    rows = rows[::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.6, 0.4 * len(rows) + 0.9))
    lab, field = (np.array([r[i] for r in rows]) * 100 for i in (1, 2))
    ax.hlines(y, field, lab, color="#dfe3e0", lw=2, zorder=1)
    ax.scatter(lab, y, s=52, color=LAB, zorder=3, label="Lab photos (PlantVillage test)")
    ax.scatter(field, y, s=52, color=FIELD, zorder=3, label="Field photos (PlantDoc)")
    for i in range(len(rows)):
        ax.text(lab[i] + 2, i, f"{lab[i]:.1f}", va="center", fontsize=8.5)
        ax.text(field[i] - 2, i, f"{field[i]:.1f}", va="center", ha="right", fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-4, 108)
    ax.set_xlabel("Accuracy, %")
    ax.grid(axis="x", color="#eef0ee")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.savefig(FIG / "lab_vs_field.png")
    plt.close(fig)


def few_shot(df: pd.DataFrame) -> dict:
    fs = df[df.run.str.startswith("few_")].copy()
    if fs.empty:
        return {}
    fs["init"] = fs.run.str.extract(r"few_from_(\w+?)_f")[0]
    out = {}
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for init, color, label in (("pv", LAB, "Start: PlantVillage-trained"), ("imagenet", THIRD, "Start: ImageNet only")):
        g = fs[fs.init == init].groupby("fraction")
        m, s, n = g["pd_test.acc"].mean() * 100, g["pd_test.acc"].std() * 100, g["n_train"].first()
        x, ym, ys = n.to_list(), m.to_list(), s.to_list()
        if init == "pv":
            z = df[df.run == "ft_effb0_strong_bg"]["pd_test.acc"] * 100
            x, ym, ys = [0] + x, [z.mean()] + ym, [z.std()] + ys
        ax.errorbar(x, ym, ys, color=color, lw=2, marker="o", ms=7, capsize=3, label=label)
        ax.annotate(f"{ym[-1]:.1f}", (x[-1], ym[-1]), xytext=(9, -3), textcoords="offset points", fontsize=8.5)
        ax.annotate(f"{ym[0]:.1f}", (x[0], ym[0]), xytext=(4, -15), textcoords="offset points", fontsize=8.5)
        out[init] = {"n": x, "acc": ym, "std": ys,
                     "pv_after": (g["pv_test.acc"].mean() * 100).to_list(),
                     "f1": (g["pd_test.macro_f1"].mean() * 100).to_list()}
    ax.set_xlabel("Labelled field images used for training")
    ax.set_ylabel("PlantDoc test accuracy, %")
    ax.set_ylim(0)
    ax.grid(axis="y", color="#eef0ee")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "few_shot.png")
    plt.close(fig)
    return out


def remedies(df: pd.DataFrame) -> None:
    """Field accuracy of every lab-only recipe: small dots are seeds, the large dot is their mean."""
    rows = ["ft_effb0", "ft_effb0_strong", "ft_effb0_strong_zoom", "ft_effb0_strong_bg",
            "ft_r50", "ft_r50_strong_bg", "ft_deit_s", "ft_deit_s_strong_bg"]
    y = [9, 8, 7, 6, 4.4, 3.4, 1.8, 0.8]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for k, yy in zip(rows, y):
        v = df[df.run == k]["pd_all.acc"].to_numpy() * 100
        color = FIELD if k.endswith("_bg") else GREY
        ax.hlines(yy, 0, v.mean(), color=color, lw=2)
        ax.scatter(v.mean(), yy, s=58, color=color, zorder=3)
        if len(v) > 1:
            ax.scatter(v, [yy - 0.33] * len(v), s=9, color=color, zorder=3)
        ax.text(max(v.mean(), v.max()) + 0.7, yy, f"{v.mean():.1f}", va="center", fontsize=8.5)
    ax.set_yticks(y, [NAMES[k] for k in rows])
    ax.set_xlim(0, 33)
    ax.set_ylim(0, 9.6)
    ax.set_xlabel("Accuracy on all 2,558 PlantDoc images, %")
    ax.grid(axis="x", color="#eef0ee")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.savefig(FIG / "remedies.png")
    plt.close(fig)


def views(mean: pd.DataFrame) -> None:
    """The same lab test images, complete and with the background or the leaf blacked out."""
    rows = ["scratch_d4", "ft_effb0", "ft_effb0_strong", "ft_effb0_strong_zoom", "ft_effb0_strong_bg",
            "ft_r50", "ft_r50_strong_bg", "ft_deit_s", "ft_deit_s_strong_bg"][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    y = np.arange(len(rows))
    cols = (("pv_test.acc", LAB, "Complete image"), ("pv_test_leaf.acc", THIRD, "Leaf only"),
            ("pv_test_background.acc", GREY, "Background only"))
    ax.hlines(y, 0, 100, color="#eef0ee", lw=1, zorder=0)
    for c, color, label in cols:
        v = mean.loc[rows, c].to_numpy() * 100
        ax.scatter(v, y, s=52, color=color, label=label, zorder=3)
        if c != "pv_test.acc":
            for i, t in enumerate(v):
                ax.text(t - 2, i, f"{t:.0f}", va="center", ha="right", fontsize=8.5)
    ax.set_yticks(y, [NAMES[k] for k in rows])
    ax.set_xlim(0, 103)
    ax.set_xlabel("Accuracy on PlantVillage test images, %")
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=3)
    fig.savefig(FIG / "views.png")
    plt.close(fig)


def hits(run: str, pdoc: Source, idx) -> np.ndarray:
    """Seeds x images matrix: 1 where the prediction is correct."""
    files = sorted((ROOT / "results/preds").glob(f"{run}_s?.npz"))
    return np.stack([(np.load(f)["pd_all"][idx].argmax(1) == pdoc.labels[idx]) for f in files]).astype(float)


def comparisons(pdoc: Source, species, classes) -> dict:
    """Paired bootstrap over images of seed-averaged accuracy differences, in percentage points."""
    every, test = pdoc.index("all"), pdoc.index("test")
    pairs = [("ft_effb0", "ft_effb0_strong", every), ("ft_effb0_strong", "ft_effb0_strong_zoom", every),
             ("ft_effb0_strong_zoom", "ft_effb0_strong_bg", every), ("ft_effb0", "ft_effb0_strong_bg", every),
             ("ft_r50", "ft_r50_strong_bg", every), ("ft_deit_s", "ft_deit_s_strong_bg", every),
             ("ft_effb0", "ft_r50", every), ("ft_effb0", "ft_deit_s", every), ("probe_effb0", "ft_effb0", every),
             ("ft_effb0_strong_bg", "ft_deit_s_strong_bg", every), ("probe_r50", "ft_r50", every),
             ("ft_effb0_strong_bg", "few_from_pv_f10", test)]
    pairs += [(f"few_from_imagenet_f{f}", f"few_from_pv_f{f}", test) for f in (10, 25, 50, 100)]
    out = {}
    for a, b, idx in pairs:
        ha, hb = hits(a, pdoc, idx), hits(b, pdoc, idx)
        d = (hb.mean(0) - ha.mean(0)) * 100
        rng = np.random.default_rng(0)
        boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        out[f"{a} -> {b}"] = {"diff": d.mean(), "ci": np.percentile(boot, [2.5, 97.5]).tolist(), "n": len(idx),
                              "a_seeds": (ha.mean(1) * 100).tolist(), "b_seeds": (hb.mean(1) * 100).tolist()}
    healthy = np.array([c.endswith("healthy") for c in classes])
    out["coarse"] = {}
    for run in ("ft_effb0", "ft_effb0_strong_bg", "ft_r50_strong_bg", "ft_deit_s_strong_bg", "few_from_pv_f100"):
        idx = test if run.startswith("few") else every
        res = []
        for f in sorted((ROOT / "results/preds").glob(f"{run}_s?.npz")):
            pred, y = np.load(f)["pd_all"][idx].argmax(1), pdoc.labels[idx]
            sp = species[pred] == species[y]
            res.append([sp.mean(), (healthy[pred] == healthy[y]).mean(), (pred == y)[sp].mean()])
        out["coarse"][run] = dict(zip(("crop", "healthy_or_not", "class_given_crop"), np.mean(res, 0).tolist()))
    y = pdoc.labels
    out["coarse"]["always_diseased"] = float((~healthy[y]).mean())
    return out


def extras(pv: Source, pdoc: Source, classes) -> dict:
    """Seed-averaged facts quoted in the report text."""
    out, te, shared = {}, pv.index("test"), np.unique(pdoc.labels)
    seen = np.isin(pv.labels[te], shared)
    for run in ("ft_effb0_strong_bg", "few_from_pv_f10", "few_from_pv_f25", "few_from_pv_f50", "few_from_pv_f100"):
        ok = np.stack([np.load(f)["pv_test"].argmax(1) == pv.labels[te]
                       for f in sorted((ROOT / "results/preds").glob(f"{run}_s?.npz"))])
        out[f"lab_acc_{run}"] = {"shared_classes": float(ok[:, seen].mean()), "lab_only_classes": float(ok[:, ~seen].mean())}
    for run in ("ft_effb0", "ft_effb0_strong_bg"):
        preds = np.stack([np.load(f)["pd_all"].argmax(1) for f in sorted((ROOT / "results/preds").glob(f"{run}_s?.npz"))])
        recall = {pretty(classes[c]): float((preds[:, pdoc.labels == c] == c).mean()) for c in shared}
        scorch = classes.index("Strawberry___Leaf_scorch")
        out[run] = {"predicted_lab_only": float((~np.isin(preds, shared)).mean()),
                    "predicted_leaf_scorch": float((preds == scorch).mean()),
                    "recall": dict(sorted(recall.items(), key=lambda t: -t[1]))}
    return out


def curves() -> None:
    keys = [("scratch_d4_s0", "CNN from scratch", THIRD), ("ft_effb0_s0", "EfficientNet-B0", LAB),
            ("ft_effb0_strong_bg_s0", "EfficientNet-B0, strong aug. + backgrounds", FIELD)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for k, label, c in keys:
        f = ROOT / f"results/runs/{k}.json"
        if not f.exists():
            continue
        cv = pd.DataFrame(json.loads(f.read_text())["curves"])
        axes[0].plot(cv.epoch, cv.train_loss, color=c, lw=2, marker="o", ms=5, label=label)
        axes[1].plot(cv.epoch, cv.val_acc * 100, color=c, lw=2, marker="o", ms=5)
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation accuracy, %")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", color="#eef0ee")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png")
    plt.close(fig)


def confusions(y, pred, classes, k=8) -> list:
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    np.fill_diagonal(cm, 0)
    return [{"true": pretty(classes[i]), "pred": pretty(classes[j]), "n": int(cm[i, j]), "of": int((y == i).sum())}
            for i, j in (np.unravel_index(q, cm.shape) for q in np.argsort(-cm.ravel())[:k])]


def field_confusion_figure(y, pred, classes) -> None:
    present = np.unique(y)
    full = confusion_matrix(y, pred, labels=range(len(classes)))[present]
    # PlantVillage classes without field images are always wrong here; they share the last column.
    cm = np.column_stack([full[:, present], full.sum(1) - full[:, present].sum(1)])
    cm = cm / np.maximum(np.bincount(y, minlength=len(classes))[present][:, None], 1) * 100
    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=100)
    names = [pretty(classes[c]) for c in present]
    ax.axvline(len(names) - 0.5, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(names) + 1), names + ["11 lab-only classes"], rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(names)), names, fontsize=6.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    cb = fig.colorbar(im, fraction=0.04, pad=0.02)
    cb.set_label("% of the true class")
    fig.savefig(FIG / "confusion_field.png")
    plt.close(fig)


def eda(pv: Source, pdoc: Source, classes) -> None:
    a = pd.Series(pv.labels).value_counts()
    b = pd.Series(pdoc.labels).value_counts()
    order = a.index
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 6.2), sharey=True, gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(order))[::-1]
    for ax, s, c, t in ((axes[0], a, LAB, "PlantVillage (lab)"), (axes[1], b, FIELD, "PlantDoc (field)")):
        ax.barh(y, s.reindex(order).fillna(0), height=0.7, color=c)
        ax.set_title(t)
        ax.set_xlabel("Images")
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#eef0ee")
        ax.set_axisbelow(True)
        ax.set_ylim(-0.8, len(order) - 0.2)
    axes[0].set_yticks(y, [pretty(classes[i]) for i in order], fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "class_distribution.png")
    plt.close(fig)

    # Same class, both domains. Columns are the first image of a fixed random order.
    picks = ["Apple___Apple_scab", "Corn_(maize)___Common_rust_", "Grape___Black_rot", "Potato___Early_blight",
             "Squash___Powdery_mildew", "Tomato___Septoria_leaf_spot"]
    # Field photos carrying a watermark or a signature were replaced by hand.
    field = {"Apple___Apple_scab": 201, "Corn_(maize)___Common_rust_": 779, "Grape___Black_rot": 961}
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(2, len(picks), figsize=(6.8, 2.7))
    for col, name in enumerate(picks):
        c = classes.index(name)
        for row, src in enumerate((pv, pdoc)):
            i = rng.choice(np.flatnonzero(src.labels == c))
            axes[row, col].imshow(src.images[field.get(name, i) if src is pdoc else i])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(pretty(name).replace(": ", "\n"), fontsize=7.5, loc="center", fontweight="normal")
    axes[0, 0].set_ylabel("Lab")
    axes[1, 0].set_ylabel("Field")
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "lab_field_samples.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    pv, pdoc = Source("plantvillage"), Source("plantdoc")
    base = json.loads((ROOT / "results/baselines.json").read_text())
    df = load_runs()
    num = [c for c in df.columns if c not in ("run", "seed")]
    mean, std = df.groupby("run")[num].mean(), df.groupby("run")[num].std()
    summary = mean.join(
        std[[c for c in num if c.endswith(("acc", "macro_f1"))]].add_suffix("_std"))
    summary.insert(0, "seeds", df.groupby("run").size())
    summary.to_csv(ROOT / "results/summary.csv", float_format="%.5f")

    if "--data" in sys.argv:
        eda(pv, pdoc, classes)
    lab_vs_field(mean, base)
    curves()
    remedies(df)
    views(mean)
    out = {"few_shot": few_shot(df), "ci": {}, "confusions_lab": {}, "confusions_field": {}, "species": {}}
    te = pv.index("test")
    species = np.array([c.split("___")[0] for c in classes])
    for f in sorted((ROOT / "results/preds").glob("*_s0.npz")):
        k, p = f.stem, np.load(f)
        if k.startswith("few_"):
            d = pdoc.index("test")
            out["ci"][k] = bootstrap(pdoc.labels[d], p["pd_all"][d].argmax(1))
            continue
        pred = p["pd_all"].argmax(1)
        out["ci"][k] = bootstrap(pdoc.labels, pred)
        out["species"][k] = float((species[pred] == species[pdoc.labels]).mean())
        if k in ("ft_effb0_s0", "ft_effb0_strong_bg_s0"):
            out["confusions_lab"][k] = confusions(pv.labels[te], p["pv_test"].argmax(1), classes)
            out["confusions_field"][k] = confusions(pdoc.labels, pred, classes)
            out.setdefault("top_wrong_predictions", {})[k] = {
                pretty(classes[c]): int(n) for c, n in pd.Series(pred[pred != pdoc.labels]).value_counts().head(6).items()}
        if k == "ft_effb0_strong_bg_s0":
            field_confusion_figure(pdoc.labels, pred, classes)
            rec = {pretty(classes[c]): float((pred[pdoc.labels == c] == c).mean()) for c in np.unique(pdoc.labels)}
            out["field_recall"] = dict(sorted(rec.items(), key=lambda t: -t[1]))
    out["comparisons"] = comparisons(pdoc, species, classes)
    out["extras"] = extras(pv, pdoc, classes)
    (ROOT / "results/analysis.json").write_text(json.dumps(out, indent=1))
    cols = ["seeds", "pv_test.acc", "pv_test.macro_f1", "pd_test.acc", "pd_all.acc", "pd_all.macro_f1",
            "pd_all_27way.acc", "pv_test_leaf.acc", "pv_test_background.acc", "minutes"]
    print(summary[cols].round(4).to_string())


if __name__ == "__main__":
    main()
