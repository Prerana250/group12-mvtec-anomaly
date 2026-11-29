"""Small helpers shared by the scripts: walking the MVTec folder tree, hashing, CSV/JSON IO."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def scan_category(data_root: Path, category: str) -> dict:
    """Return every file of one category in the standard MVTec layout:

    <root>/<category>/train/good/*.png
    <root>/<category>/test/<good|defect_type>/*.png
    <root>/<category>/ground_truth/<defect_type>/*_mask.png
    """
    base = data_root / category
    out = {"train_good": list_images(base / "train" / "good"), "test": {}, "masks": {}}
    test_dir = base / "test"
    if test_dir.is_dir():
        for d in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            out["test"][d.name] = list_images(d)
    gt_dir = base / "ground_truth"
    if gt_dir.is_dir():
        for d in sorted(p for p in gt_dir.iterdir() if p.is_dir()):
            out["masks"][d.name] = list_images(d)
    return out


def mask_for(image_path: Path, data_root: Path, category: str) -> Path:
    """MVTec convention: test/<type>/000.png -> ground_truth/<type>/000_mask.png"""
    defect = image_path.parent.name
    return data_root / category / "ground_truth" / defect / f"{image_path.stem}_mask.png"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def pixel_sha256(img: Image.Image) -> str:
    """Hash of the decoded pixels, so two files that differ only in PNG metadata still match."""
    return hashlib.sha256(np.asarray(img).tobytes()).hexdigest()


def texture_vector(img: Image.Image, size: int = 256, blur: float = 3.0) -> np.ndarray:
    """Unit-length high-pass texture vector: grayscale at size x size minus a Gaussian-blurred
    copy. Dot product of two vectors = correlation of their fine surface detail."""
    from PIL import ImageFilter
    g = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    a = np.asarray(g, np.float32) - np.asarray(g.filter(ImageFilter.GaussianBlur(blur)), np.float32)
    a = a.ravel() - a.mean()
    n = np.linalg.norm(a)
    return (a / n if n > 0 else a).astype(np.float32)


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    """64-bit difference hash: grayscale, shrink to 9x8, compare neighbouring pixels.
    Robust to small brightness and compression changes; used for near-duplicate detection."""
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def rel(path: Path, data_root: Path) -> str:
    """Paths in manifests are stored relative to the dataset root, with forward slashes,
    so every teammate's manifest is identical whatever their machine."""
    return path.relative_to(data_root).as_posix()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text())
