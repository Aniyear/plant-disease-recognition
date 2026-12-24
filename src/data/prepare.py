"""Build leaf-grouped splits, the PlantDoc->PlantVillage class map and uint8 caches.

Usage (from the repo root):  python -m src.data.prepare

PlantVillage holds many photos of the same physical leaf, so a random split leaks
leaves between train and test. Images are therefore split by leaf:
  * images listed in the authors' leaf-map.json are grouped by leaf id;
  * the rest are grouped by class + photographer prefix + block of 20 consecutive
    camera numbers (neighbouring shots are usually the same leaf).
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT, SPLITS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/splits"
SIZE, SEED = 224, 42
IMG_EXT = {".jpg", ".jpeg", ".png"}

PLANTDOC_TO_PV = {
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    # "Tomato two spotted spider mites leaf": 2 train images, 0 test -> excluded
}


def images(d: Path) -> list[Path]:
    return sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)


def plantvillage_table() -> pd.DataFrame:
    root = RAW / "plantvillage/raw/color"
    leaf_map = json.load(open(RAW / "plantvillage/leaf-map.json", encoding="utf-8"))
    leaf_map = {k.lower().strip(): v for k, v in leaf_map.items()}
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in images(d):
            key = f.stem.split("___")[-1].strip()
            leaf = [x for x in leaf_map.get(key.lower(), []) if x.split(":::")[0] == d.name]
            if len(leaf) == 1:
                group, source = leaf[0], "leaf_map"
            else:
                m = re.match(r"(.*?)(\d+)\D*$", key)
                prefix, num = (m[1], int(m[2])) if m else (key, 0)
                group, source = f"{d.name}|{prefix.strip()}|{num // 20}", "camera_block"
            rows.append((f"{d.name}/{f.name}", d.name, group, source))
    return pd.DataFrame(rows, columns=["path", "class", "group", "group_source"])


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df["split"] = "train"
    for _, part in df.groupby("class"):
        sizes = part.groupby("group").size()
        order = rng.permutation(sizes.index.to_numpy())
        filled = np.cumsum(sizes[order].to_numpy()) / len(part)
        label = np.where(filled <= 0.15, "test", np.where(filled <= 0.30, "val", "train"))
        df.loc[part.index, "split"] = part["group"].map(dict(zip(order, label)))
    # Naive random split, kept only to measure how much leaf leakage inflates scores.
    u = rng.random(len(df))
    df["random_split"] = np.where(u < 0.15, "test", np.where(u < 0.30, "val", "train"))
    return df


def plantdoc_table() -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        for d in sorted(p for p in (RAW / "plantdoc" / split).iterdir() if p.is_dir()):
            if d.name in PLANTDOC_TO_PV:
                for f in images(d):
                    md5 = hashlib.md5(f.read_bytes()).hexdigest()
                    rows.append((f"{split}/{d.name}/{f.name}", PLANTDOC_TO_PV[d.name], split, md5))
    df = pd.DataFrame(rows, columns=["path", "class", "split", "md5"])
    test_hashes = set(df.loc[df.split == "test", "md5"])
    leak = (df.split == "train") & df.md5.isin(test_hashes)
    dup = df.duplicated(["md5", "split"])
    print(f"PlantDoc: {len(df)} images; dropping {leak.sum()} train images that are also "
          f"in test and {(dup & ~leak).sum()} exact duplicates")
    return df[~leak & ~dup].drop(columns="md5").reset_index(drop=True)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))


def build_cache(paths: list[Path], out: Path) -> None:
    if out.exists():
        return
    tmp = out.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(paths), SIZE, SIZE, 3))
    with ThreadPoolExecutor(12) as ex:
        for i, im in enumerate(ex.map(load_rgb, paths)):
            arr[i] = im
    arr.flush()
    del arr
    tmp.rename(out)


def build_masks(df: pd.DataFrame, out: Path) -> None:
    """Leaf masks (bit-packed) from the authors' segmented copies (black background)."""
    if out.exists():
        return
    seg = RAW / "plantvillage/raw/segmented"
    files = {f"{d.name}/{f.name}": f for d in seg.iterdir() for f in d.iterdir()}
    # Corn common rust: only the segmented copies carry a UUID prefix -> index by short name too.
    for key in list(files):
        cls, name = key.split("/")
        files.setdefault(f"{cls}/{name.split('___')[-1]}", files[key])

    def one(rel: str) -> np.ndarray:
        f = files.get(f"{rel.rsplit('.', 1)[0]}_final_masked.jpg")
        if f is None:
            return np.zeros((SIZE, SIZE // 8), np.uint8)  # empty mask = missing
        return np.packbits(load_rgb(f).max(-1) > 20, axis=-1)

    with ThreadPoolExecutor(12) as ex:
        masks = np.stack(list(ex.map(one, df.path)))
    np.save(out, masks)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    pv, pd_ = assign_splits(plantvillage_table()), plantdoc_table()
    classes = sorted(pv["class"].unique())
    for df in (pv, pd_):
        df["label"] = df["class"].map({c: i for i, c in enumerate(classes)})
    assert pv.groupby("group")["split"].nunique().max() == 1, "a leaf spans two splits"
    pv.to_csv(SPLITS / "plantvillage.csv", index=False)
    pd_.to_csv(SPLITS / "plantdoc.csv", index=False)
    (SPLITS / "classes.json").write_text(json.dumps(classes, indent=1), encoding="utf-8")
    (SPLITS / "class_map.json").write_text(json.dumps(PLANTDOC_TO_PV, indent=1), encoding="utf-8")

    print(pv.split.value_counts().to_dict(), "groups:", pv.group.nunique())
    print("group source:", pv.group_source.value_counts().to_dict())
    print("min images per class/split:", pv.groupby(["class", "split"]).size().unstack().min().to_dict())
    test_groups = pv.loc[pv.random_split == "test", "group"]
    leaked = test_groups.isin(set(pv.loc[pv.random_split == "train", "group"])).mean()
    print(f"random split: {leaked:.1%} of test images share a leaf group with train")
    print("PlantDoc:", pd_.split.value_counts().to_dict(), "classes:", pd_["class"].nunique())

    build_cache([RAW / "plantvillage/raw/color" / p for p in pv.path], OUT / "pv_224.npy")
    build_cache([RAW / "plantdoc" / p for p in pd_.path], OUT / "pd_224.npy")
    build_masks(pv, OUT / "pv_masks.npy")
    masks = np.load(OUT / "pv_masks.npy")
    cover = np.unpackbits(masks, axis=-1).mean((1, 2))
    print(f"masks: {(cover == 0).sum()} missing, median leaf area {np.median(cover):.2f}")


if __name__ == "__main__":
    main()
