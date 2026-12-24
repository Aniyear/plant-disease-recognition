"""Download PlantVillage and PlantDoc from the authors' GitHub repositories.

PlantVillage: only raw/color (main experiments) and raw/segmented (background-removal
experiment E6b) are checked out; the grayscale copy is skipped.
PlantDoc: classification folders train/ and test/.

Usage (from the repo root):
    python scripts/download_data.py

Idempotent: datasets that are already present are not downloaded again.
Writes a per-class image count table to results/dataset_summary.csv.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMG_EXT = {".jpg", ".jpeg", ".png"}

PLANTVILLAGE_URL = "https://github.com/spMohanty/PlantVillage-Dataset"
PLANTDOC_URL = "https://github.com/pratikkayal/PlantDoc-Dataset"


def git(*args: str, cwd: Path | None = None) -> None:
    cmd = ["git", "-c", "core.longpaths=true", *args]
    shown = [a.replace(str(ROOT), ".") for a in cmd]
    print("$", " ".join(shown), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def download_plantvillage() -> Path:
    dest = RAW / "plantvillage"
    if (dest / "raw" / "color").is_dir():
        print("PlantVillage already present")
        return dest
    git("clone", "--depth", "1", "--filter=blob:none", "--sparse", PLANTVILLAGE_URL, str(dest))
    git("sparse-checkout", "set", "raw/color", "raw/segmented", cwd=dest)
    return dest


WINDOWS_INVALID = str.maketrans({c: "_" for c in '<>:"|?*'})


def export_tree_sanitized(repo: Path, dest: Path) -> int:
    """Write every file of HEAD to `dest`, replacing characters Windows forbids in names.

    PlantDoc contains names like 'IMG_1629.JPG?1507122477.jpg', which make a normal
    `git checkout` fail on Windows. Returns the number of renamed files.
    """
    listing = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "HEAD"], cwd=repo, check=True, capture_output=True
    ).stdout.decode("utf-8").split("\0")
    entries = []
    for line in filter(None, listing):
        meta, path = line.split("\t", 1)
        _mode, kind, sha = meta.split()
        if kind == "blob":
            entries.append((sha, path))

    renamed = 0
    batch = subprocess.Popen(
        ["git", "cat-file", "--batch"], cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    for sha, path in entries:
        batch.stdin.write(f"{sha}\n".encode())
        batch.stdin.flush()
        header = batch.stdout.readline().split()
        data = batch.stdout.read(int(header[2]))
        batch.stdout.read(1)  # trailing newline
        safe = path.translate(WINDOWS_INVALID)
        target = dest / safe
        if safe != path:
            renamed += 1
            stem, n = target, 1
            while target.exists():  # avoid collisions after sanitizing
                target = stem.with_name(f"{stem.stem}_{n}{stem.suffix}")
                n += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    batch.stdin.close()
    batch.wait()
    return renamed


def download_plantdoc() -> Path:
    dest = RAW / "plantdoc"
    if (dest / "train").is_dir():
        print("PlantDoc already present")
        return dest
    if not (dest / ".git").is_dir():
        git("clone", "--depth", "1", "--no-checkout", PLANTDOC_URL, str(dest))
    renamed = export_tree_sanitized(dest, dest)
    print(f"PlantDoc exported; {renamed} file names sanitized for Windows")
    return dest


def count_images(split_dir: Path) -> dict[str, int]:
    return {
        d.name: sum(1 for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        for d in sorted(split_dir.iterdir())
        if d.is_dir()
    }


def main() -> int:
    # The repo may live under a non-ASCII path (e.g. Cyrillic); avoid cp1252 console errors.
    sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    pv = download_plantvillage()
    pd = download_plantdoc()

    sources = {
        ("plantvillage", "color"): pv / "raw" / "color",
        ("plantvillage", "segmented"): pv / "raw" / "segmented",
        ("plantdoc", "train"): pd / "train",
        ("plantdoc", "test"): pd / "test",
    }

    rows = []
    for (dataset, subset), path in sources.items():
        counts = count_images(path)
        total = sum(counts.values())
        print(f"{dataset}/{subset}: {len(counts)} classes, {total} images")
        rows += [(dataset, subset, cls, n) for cls, n in counts.items()]

    out = ROOT / "results" / "dataset_summary.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "subset", "class", "n_images"])
        w.writerows(rows)
    print(f"Saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
