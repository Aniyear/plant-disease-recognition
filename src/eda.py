"""Exploratory data analysis of PlantVillage and PlantDoc (the augmentation figure needs a GPU).

    python -m src.eda      # writes results/eda.json and results/figures/eda_*.png

File-level statistics use the raw images; pixel statistics use the 224x224 caches.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.gpu import CLASSES, ROOT, Source
from src.figures import FIELD, FIG, INK, LAB, pretty

RAW = {"plantvillage": ROOT / "data/raw/plantvillage/raw/color", "plantdoc": ROOT / "data/raw/plantdoc"}
N_PIXEL_SAMPLE = 2322 + 236  # PlantVillage sample of the same size as PlantDoc


def file_info(path):
    data = path.read_bytes()
    with Image.open(path) as im:
        return (*im.size, im.mode, len(data), hashlib.md5(data).hexdigest())


def files_table(name: str, table: pd.DataFrame) -> pd.DataFrame:
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(file_info, [RAW[name] / p for p in table.path]))
    info = pd.DataFrame(rows, columns=["w", "h", "mode", "bytes", "md5"])
    return pd.concat([table.reset_index(drop=True), info], axis=1)


def pixel_stats(src: Source, idx) -> pd.DataFrame:
    """Brightness, contrast, saturation and how uniform the image border is (all on a 0-1 scale)."""
    rows = []
    for i in idx:
        x = src.images[i].astype(np.float32) / 255
        luma = x @ np.array([0.299, 0.587, 0.114], np.float32)
        hi, lo = x.max(-1), x.min(-1)
        border = np.concatenate([luma[:12].ravel(), luma[-12:].ravel(),
                                 luma[12:-12, :12].ravel(), luma[12:-12, -12:].ravel()])
        rows.append((luma.mean(), luma.std(), ((hi - lo) / np.maximum(hi, 1e-6)).mean(), border.std()))
    return pd.DataFrame(rows, columns=["brightness", "contrast", "saturation", "border_std"])


def describe(s: pd.Series) -> dict:
    return {k: float(v) for k, v in s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).rename(str).items()} | {
        "mean": float(s.mean()), "min": float(s.min()), "max": float(s.max())}


def fig_pixels(a: pd.DataFrame, b: pd.DataFrame) -> None:
    titles = {"brightness": "Mean brightness", "contrast": "Contrast (std of luminance)",
              "saturation": "Mean saturation", "border_std": "Border variation (std of luminance)"}
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4))
    for ax, (k, t) in zip(axes.ravel(), titles.items()):
        bins = np.linspace(0, max(a[k].max(), b[k].max()), 40)
        for d, c, label in ((a, LAB, "PlantVillage (lab)"), (b, FIELD, "PlantDoc (field)")):
            ax.hist(d[k], bins, weights=np.full(len(d), 100 / len(d)), histtype="stepfilled", color=c, alpha=0.25)
            ax.hist(d[k], bins, weights=np.full(len(d), 100 / len(d)), histtype="step", color=c, lw=1.8, label=label)
        ax.set_title(t)
        ax.set_ylabel("% of images")
        ax.grid(axis="y", color="#eef0ee")
        ax.set_axisbelow(True)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    fig.savefig(FIG / "eda_pixels.png")
    plt.close(fig)


def fig_sizes(pdoc: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.scatter(pdoc.w, pdoc.h, s=8, color=FIELD, alpha=0.35, linewidths=0, label="PlantDoc image")
    ax.scatter([256], [256], s=70, color=LAB, zorder=3, label="PlantVillage (all 256×256)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [100, 250, 500, 1000, 2500, 5000]
    ax.set_xticks(ticks, ticks)
    ax.set_yticks(ticks, ticks)
    ax.minorticks_off()
    ax.set_xlabel("Width, px (log scale)")
    ax.set_ylabel("Height, px (log scale)")
    ax.grid(color="#eef0ee")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.savefig(FIG / "eda_sizes.png")
    plt.close(fig)


def fig_groups(sizes: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    n = sizes.clip(upper=20).value_counts().sort_index()
    ax.bar(n.index, n.values, width=0.75, color=LAB)
    ax.set_xticks([1, 5, 10, 15, 20], ["1", "5", "10", "15", "20+"])
    ax.set_xlabel("Photos of the same leaf (leaves listed in the authors' leaf map)")
    ax.set_ylabel("Number of leaves")
    ax.grid(axis="y", color="#eef0ee")
    ax.set_axisbelow(True)
    fig.savefig(FIG / "eda_leaf_groups.png")
    plt.close(fig)


def fig_mean_images(pv: Source, pdoc: Source, idx) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.4))
    for ax, src, ii, t in ((axes[0], pv, idx, "PlantVillage"), (axes[1], pdoc, range(len(pdoc.labels)), "PlantDoc")):
        acc = np.zeros((224, 224, 3))
        for i in ii:
            acc += src.images[i]
        ax.imshow(acc / len(ii) / 255)
        ax.set_title(t, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "eda_mean_images.png")
    plt.close(fig)


def fig_augmentation(pv: Source) -> None:
    """One training leaf per row: original, then random draws of the three augmentation levels (needs a GPU)."""
    import torch

    from src.data.gpu import MEAN, STD, augment
    torch.manual_seed(1)
    np.random.seed(1)
    rows = [int(np.flatnonzero((pv.table["class"] == c) & (pv.table.split == "train"))[7])
            for c in ("Grape___Black_rot", "Potato___Early_blight")]
    settings = [("Basic", "basic", 0.0), ("Strong", "strong", 0.0), ("Strong + backgrounds", "strong", 1.0)]
    fig, axes = plt.subplots(2, 7, figsize=(6.8, 2.35))
    for r, i in enumerate(rows):
        axes[r, 0].imshow(pv.images[i])
        x = torch.from_numpy(np.stack([pv.images[i]] * 2)).cuda().permute(0, 3, 1, 2).float() / 255
        m = torch.from_numpy(np.unpackbits(pv.masks[[i, i]], axis=-1)).cuda()[:, None].float()
        for s, (title, level, bg) in enumerate(settings):
            y = augment(x, m, level, bg).cpu().permute(0, 2, 3, 1).numpy() * STD + MEAN
            for k in range(2):
                axes[r, 1 + 2 * s + k].imshow(y[k].clip(0, 1))
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.93))
    for cols, title in (((0, 0), "Original"), ((1, 2), "Basic"), ((3, 4), "Strong"), ((5, 6), "Strong + backgrounds")):
        a, b = axes[0, cols[0]].get_position(), axes[0, cols[1]].get_position()
        fig.text((a.x0 + b.x1) / 2, a.y1 + 0.03, title, ha="center", fontsize=8.5)
    fig.savefig(FIG / "augmentation.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    pv, pdoc = Source("plantvillage"), Source("plantdoc")
    a, b = files_table("plantvillage", pv.table), files_table("plantdoc", pdoc.table)
    out: dict = {}

    for name, t in (("plantvillage", a), ("plantdoc", b)):
        n = t["class"].value_counts()
        species = t["class"].str.split("___").str[0]
        healthy = t["class"].str.endswith("healthy")
        out[name] = {
            "images": len(t), "classes": int(n.size), "species": int(species.nunique()),
            "healthy_images": int(healthy.sum()), "healthy_classes": int(t.loc[healthy, "class"].nunique()),
            "largest": [pretty(n.index[0]), int(n.iloc[0])], "smallest": [pretty(n.index[-1]), int(n.iloc[-1])],
            "imbalance": float(n.iloc[0] / n.iloc[-1]), "median_class": float(n.median()),
            "species_counts": species.value_counts().to_dict(),
            "tomato_share": float((species == "Tomato").mean()),
            "split": t.split.value_counts().to_dict(),
            "modes": t["mode"].value_counts().to_dict(),
            "sizes": (t.w.astype(str) + "x" + t.h.astype(str)).value_counts().head(5).to_dict(),
            "n_sizes": int((t.w.astype(str) + "x" + t.h.astype(str)).nunique()),
            "short_side": describe(t[["w", "h"]].min(axis=1)), "aspect": describe(t.w / t.h),
            "kb": describe(t.bytes / 1024), "gb": float(t.bytes.sum() / 2**30),
            "exact_duplicate_files": int(t.duplicated("md5").sum()),
            "md5_with_several_classes": int((t.groupby("md5")["class"].nunique() > 1).sum()),
        }
        dup = t[t.duplicated("md5", keep=False)]
        out[name]["duplicates_across_splits"] = int((dup.groupby("md5")["split"].nunique() > 1).sum())
    out["md5_shared_between_datasets"] = len(set(a.md5) & set(b.md5))

    per = pd.DataFrame({
        "train": pv.table[pv.table.split == "train"]["class"].value_counts(),
        "val": pv.table[pv.table.split == "val"]["class"].value_counts(),
        "test": pv.table[pv.table.split == "test"]["class"].value_counts(),
        "pd_train": pdoc.table[pdoc.table.split == "train"]["class"].value_counts(),
        "pd_test": pdoc.table[pdoc.table.split == "test"]["class"].value_counts(),
    }).reindex(classes).fillna(0).astype(int)
    per.insert(0, "name", [pretty(c) for c in classes])
    out["per_class"] = per.to_dict("records")

    g = pv.table
    leaf = g[g.group_source == "leaf_map"].groupby("group").size()
    out["groups"] = {"total": int(g.group.nunique()), "by_source": g.group_source.value_counts().to_dict(),
                     "leaves": len(leaf), "photos_per_leaf": describe(leaf),
                     "groups_by_source": g.groupby("group_source")["group"].nunique().to_dict()}
    te = g[g.random_split == "test"]
    out["groups"]["random_split_leak"] = float(te.group.isin(set(g[g.random_split == "train"].group)).mean())
    te = te[te.group_source == "leaf_map"]
    out["groups"]["random_split_leak_leaf_map_only"] = float(
        te.group.isin(set(g[g.random_split == "train"].group)).mean())

    cover = np.array([np.unpackbits(m).mean() for m in pv.masks])
    out["leaf_area"] = {"missing": int((cover == 0).sum()), **describe(pd.Series(cover[cover > 0]))}

    idx = np.sort(np.random.default_rng(0).choice(len(pv.labels), N_PIXEL_SAMPLE, replace=False))
    pa, pb = pixel_stats(pv, idx), pixel_stats(pdoc, range(len(pdoc.labels)))
    out["pixels"] = {n: {k: describe(d[k]) for k in d} for n, d in (("plantvillage", pa), ("plantdoc", pb))}
    out["pixels"]["share_brightness_above_0.7"] = {
        "plantvillage": float((pa.brightness > 0.7).mean()), "plantdoc": float((pb.brightness > 0.7).mean())}
    out["pixels"]["sample"] = {"plantvillage": len(pa), "plantdoc": len(pb)}

    fig_pixels(pa, pb)
    fig_sizes(b)
    fig_groups(leaf)
    fig_mean_images(pv, pdoc, idx)
    fig_augmentation(pv)
    (ROOT / "results/eda.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_class"}, indent=1))


if __name__ == "__main__":
    main()
