"""Data quality audit of the raw files and a before/after figure of preprocessing.

    python -m src.data.quality     # writes results/data_quality.json, results/figures/preprocessing.png
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.gpu import CLASSES, MEAN, ROOT, STD, Source, augment
from src.data.prepare import IMG_EXT, PLANTDOC_TO_PV, RAW
from src.figures import FIG, pretty

FOLDERS = {"plantvillage": [RAW / "plantvillage/raw/color"], "plantdoc": [RAW / "plantdoc/train", RAW / "plantdoc/test"]}


def check(path):
    """Decode one file completely; a damaged or truncated file raises an exception."""
    data = path.read_bytes()
    row = {"file": f"{path.parent.parent.name}/{path.parent.name}/{path.name}", "part": path.parent.parent.name,
           "folder": path.parent.name, "bytes": len(data), "md5": hashlib.md5(data).hexdigest()}
    try:
        with Image.open(path) as im:
            row |= {"format": im.format, "mode": im.mode, "w": im.width, "h": im.height,
                    "exif_rotated": im.getexif().get(274, 1) not in (0, 1)}
            small = np.asarray(im.convert("RGB").resize((32, 32)), np.float32)
        row |= {"std": float(small.std()), "error": ""}
    except Exception as ex:  # any decoding problem counts as a damaged file
        row["error"] = f"{type(ex).__name__}: {ex}"
    return row


def audit(name: str) -> dict:
    files = [f for root in FOLDERS[name] for d in sorted(root.iterdir()) if d.is_dir() for f in sorted(d.iterdir())]
    with ThreadPoolExecutor(12) as ex:
        t = pd.DataFrame(list(ex.map(check, [f for f in files if f.suffix.lower() in IMG_EXT])))
    known = set(json.loads(CLASSES.read_text(encoding="utf-8"))) if name == "plantvillage" else set(PLANTDOC_TO_PV)
    copies = t[t.duplicated("md5", keep=False)].groupby("md5")
    return {"files": len(files), "image_files": len(t), "other_files": len(files) - len(t),
            "empty_files": int((t.bytes == 0).sum()), "undecodable": int((t.error != "").sum()),
            "errors": t.loc[t.error != "", ["file", "error"]].values.tolist(),
            "without_label": int((~t.folder.isin(known)).sum()),
            "label_folders_outside_map": sorted(set(t.folder) - known),
            "single_colour": int((t["std"] < 2).sum()), "short_side_below_100": int((t[["w", "h"]].min(axis=1) < 100).sum()),
            "exif_rotated": int(t.exif_rotated.fillna(False).sum()), "formats": dict(Counter(t.format)), "modes": dict(Counter(t["mode"])),
            "duplicate_extra_files": int(t.duplicated("md5").sum()),
            "duplicates_with_different_labels": int((copies.folder.nunique() > 1).sum()),
            "megabytes": round(t.bytes.sum() / 2**20)}


def dhash(src: Source) -> np.ndarray:
    """64-bit difference hash: the sign of horizontal brightness steps on a 9x8 thumbnail."""
    out = []
    for i in range(0, len(src.images), 512):
        x = torch.from_numpy(np.array(src.images[i:i + 512])).cuda().permute(0, 3, 1, 2).float().mean(1, keepdim=True)
        s = torch.nn.functional.interpolate(x, (8, 9), mode="area")[:, 0]
        out.append((s[:, :, 1:] > s[:, :, :-1]).flatten(1).float())
    return torch.cat(out)


def near_duplicates(src: Source, limit: int = 4) -> dict:
    """Pairs of PlantDoc images whose hashes differ in at most `limit` of 64 bits."""
    h = dhash(src)
    dist = torch.triu(torch.cdist(h, h, p=1), 1) + torch.tril(torch.full((len(h),) * 2, 99.0, device="cuda"))
    a, b = (v.cpu().numpy() for v in torch.nonzero(dist <= limit, as_tuple=True))
    s, y = src.table.split.to_numpy(), src.labels
    cross = s[a] != s[b]
    return {"pairs": len(a), "pairs_train_test": int(cross.sum()), "pairs_with_different_labels": int((y[a] != y[b]).sum()),
            "test_images_with_a_train_twin": int(len(set(np.where(s[a] == "test", a, b)[cross].tolist()))),
            "twin_pairs": [[int(i), int(j)] for i, j in zip(a[cross], b[cross])]}


def cross_dataset_twins(pv: Source, pdoc: Source, limit: int = 4) -> int:
    """PlantDoc images with a near-identical PlantVillage image."""
    a, b = dhash(pdoc), dhash(pv)
    return int((torch.cat([torch.cdist(a, b[i:i + 4096], p=1).amin(1)[:, None] for i in range(0, len(b), 4096)], 1).amin(1) <= limit).sum())


def scores_without_twins(pdoc: Source, twins: list) -> dict:
    """Accuracy on the official PlantDoc test set with and without test images that have a train twin."""
    test = pdoc.index("test")
    keep = ~np.isin(test, np.array(twins).ravel())
    out = {}
    for run in ("few_from_pv_f10", "few_from_pv_f100", "few_from_imagenet_f100"):
        ok = np.stack([np.load(f)["pd_all"][test].argmax(1) == pdoc.labels[test]
                       for f in sorted((ROOT / "results/preds").glob(f"{run}_s?.npz"))])
        out[run] = {"all": float(ok.mean()), "without_twins": float(ok[:, keep].mean()), "n": int(keep.sum())}
    return out


def channel_stats(src: Source, idx) -> dict:
    x = np.concatenate([np.asarray(src.images[i])[::4, ::4].reshape(1, -1, 3) for i in idx]).reshape(-1, 3) / 255
    z = (x - np.array(MEAN)) / np.array(STD)
    return {"mean": x.mean(0).round(3).tolist(), "std": x.std(0).round(3).tolist(),
            "mean_after": z.mean(0).round(2).tolist(), "std_after": z.std(0).round(2).tolist()}


def figure(pv: Source, pdoc: Source) -> None:
    """One row per example: raw file, resized input, leaf mask, normalised values, three training views."""
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    pick = lambda c: int(np.flatnonzero((pv.labels == classes.index(c)) & (pv.table.split == "train"))[3])
    rows = [(pv, pick("Tomato___Early_blight")), (pv, pick("Grape___Black_rot")), (pdoc, 961), (pdoc, 201)]
    roots = {id(pv): RAW / "plantvillage/raw/color", id(pdoc): RAW / "plantdoc"}
    torch.manual_seed(1)
    np.random.seed(1)
    fig, axes = plt.subplots(len(rows), 6, figsize=(7.4, 5.2))
    heads = ["Raw file", "Resized 224×224", "Leaf mask", "Normalised", "Strong aug.", "Random background"]
    for r, (src, i) in enumerate(rows):
        raw = Image.open(roots[id(src)] / src.table.path[i]).convert("RGB")
        x = torch.from_numpy(np.asarray(src.images[i]).copy()).cuda().permute(2, 0, 1)[None].float() / 255
        m = None if src.masks is None else torch.from_numpy(np.unpackbits(src.masks[i], axis=-1)).cuda()[None, None].float()
        mean, std = (torch.tensor(v, device="cuda")[None, :, None, None] for v in (MEAN, STD))
        show = lambda t: (t * std + mean).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        z = ((x - mean) / std)[0].permute(1, 2, 0).cpu().numpy()
        panels = [np.asarray(raw), src.images[i], None if m is None else m[0, 0].cpu().numpy(), (z.mean(-1), "coolwarm"),
                  show(augment(x, None, "strong")), None if m is None else show(augment(x, m, "strong", 1.0))]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            if im is None:
                ax.text(0.5, 0.5, "not used", ha="center", va="center", fontsize=7.5, color="#5c6661", transform=ax.transAxes)
            elif isinstance(im, tuple):
                ax.imshow(im[0], cmap=im[1], vmin=-2.5, vmax=2.5)
            else:
                ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(heads[c], fontsize=8, loc="center")
        axes[r, 0].set_xlabel(f"{raw.width}×{raw.height}", fontsize=7.5, labelpad=2)
        axes[r, 0].set_ylabel(pretty(classes[src.labels[i]]).replace(": ", "\n"), fontsize=7.5)
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG / "preprocessing.png")
    plt.close(fig)


def main() -> None:
    pv, pdoc = Source("plantvillage"), Source("plantdoc")
    out = {k: audit(k) for k in FOLDERS}
    cover = np.unpackbits(pv.masks, axis=-1).mean((1, 2))
    out["plantvillage"]["missing_masks"] = int((cover == 0).sum())
    out["plantvillage"]["masks_below_3_percent"] = int((cover < 0.03).sum())
    out["plantdoc"]["near_duplicates"] = near_duplicates(pdoc)
    out["plantdoc"]["images_with_plantvillage_twin"] = cross_dataset_twins(pv, pdoc)
    if (ROOT / "results/preds").exists():
        out["few_shot_without_twins"] = scores_without_twins(pdoc, out["plantdoc"]["near_duplicates"]["twin_pairs"])
    rng = np.random.default_rng(0)
    out["channels"] = {"plantvillage": channel_stats(pv, rng.choice(pv.index("train"), 4000, replace=False)),
                       "plantdoc": channel_stats(pdoc, pdoc.index("train")), "imagenet": {"mean": MEAN, "std": STD}}
    (ROOT / "results/data_quality.json").write_text(json.dumps(out, indent=1))
    figure(pv, pdoc)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
