"""Synthetic defects for the VALIDATION set (dev pool only).

The dev pool holds only normal images, so image-level AUROC cannot be computed on it directly.
We paste three kinds of artificial defect onto each dev image, at 256x256, with a pixel mask:

  cutpaste  a rectangle copied from elsewhere in the same image, colour-jittered, pasted back
            (after Li et al., CutPaste, CVPR 2021) -- a structural misplacement
  scratch   a thin curved line in a random dark or bright colour -- a surface defect
  blotch    an elliptical region with shifted brightness and hue -- contamination / colour

Defects are placed inside the central part of the frame, where the part sits in both categories.
These are a proxy for model selection only. They are NOT the real MVTec defect types, and
validation numbers must never be reported as test performance.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance  # noqa: F401

TYPES = ["cutpaste", "scratch", "blotch"]


def _center_box(rng, size, lo=0.25, hi=0.75):
    return int(rng.uniform(lo, hi) * size), int(rng.uniform(lo, hi) * size)


def cutpaste(img: Image.Image, rng, hard=False) -> tuple[Image.Image, np.ndarray]:
    W = img.size[0]
    f = 0.5 if hard else 1.0  # hard: half the size
    pw, ph = int(rng.uniform(0.08, 0.18) * f * W), int(rng.uniform(0.04, 0.10) * f * W)
    if rng.random() < 0.5:
        pw, ph = ph, pw
    sx = int(rng.integers(int(0.15 * W), int(0.85 * W) - pw))
    sy = int(rng.integers(int(0.15 * W), int(0.85 * W) - ph))
    patch = img.crop((sx, sy, sx + pw, sy + ph))
    bj, cj = ((0.9, 1.1), (0.85, 1.15)) if hard else ((0.7, 1.3), (0.6, 1.4))  # hard: weaker jitter
    patch = ImageEnhance.Brightness(patch).enhance(rng.uniform(*bj))
    patch = ImageEnhance.Color(patch).enhance(rng.uniform(*cj))
    cx, cy = _center_box(rng, W)
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
    out = img.copy()
    out.paste(patch, (x0, y0))
    mask = np.zeros((W, W), np.uint8)
    mask[y0:y0 + ph, x0:x0 + pw] = 1
    return out, mask


def scratch(img: Image.Image, rng, hard=False) -> tuple[Image.Image, np.ndarray]:
    W = img.size[0]
    out = img.copy()
    m = Image.new("L", (W, W), 0)
    cx, cy = _center_box(rng, W)
    length = rng.uniform(0.15, 0.35) * W
    ang = rng.uniform(0, np.pi)
    bend = rng.uniform(-0.3, 0.3)
    t = np.linspace(-0.5, 0.5, 30)
    xs = cx + t * length * np.cos(ang) - bend * length * (t ** 2) * np.sin(ang)
    ys = cy + t * length * np.sin(ang) + bend * length * (t ** 2) * np.cos(ang)
    pts = list(zip(xs.tolist(), ys.tolist()))
    if hard:  # thin line whose colour is only slightly off the local mean
        width = int(rng.integers(1, 3))
        x0, y0 = int(np.clip(cx, 8, W - 9)), int(np.clip(cy, 8, W - 9))
        local = np.asarray(img, np.float32)[y0 - 8:y0 + 8, x0 - 8:x0 + 8].reshape(-1, 3).mean(0)
        colour = tuple(int(c) for c in np.clip(local + rng.choice([-1, 1]) * rng.uniform(25, 45), 0, 255))
    else:
        width = int(rng.integers(2, 5))
        colour = tuple(int(c) for c in (rng.integers(0, 50, 3) if rng.random() < 0.5 else rng.integers(200, 256, 3)))
    ImageDraw.Draw(out).line(pts, fill=colour, width=width, joint="curve")
    ImageDraw.Draw(m).line(pts, fill=1, width=width, joint="curve")
    return out, np.asarray(m, np.uint8)


def blotch(img: Image.Image, rng, hard=False) -> tuple[Image.Image, np.ndarray]:
    W = img.size[0]
    a = np.asarray(img, np.float32)
    cx, cy = _center_box(rng, W)
    lo, hi = (0.02, 0.05) if hard else (0.04, 0.10)  # hard: smaller
    rx, ry = rng.uniform(lo, hi) * W, rng.uniform(lo, hi) * W
    yy, xx = np.mgrid[0:W, 0:W]
    inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    if hard:  # weak shift, no extra hue push
        shift = rng.uniform(-25, 25, 3)
    else:
        shift = rng.uniform(-80, 80, 3)
        shift[rng.integers(0, 3)] += np.sign(shift.mean() or 1) * 40  # make the hue change visible
    a[inside] = np.clip(a[inside] + shift, 0, 255)
    return Image.fromarray(a.astype(np.uint8)), inside.astype(np.uint8)


MAKERS = {"cutpaste": cutpaste, "scratch": scratch, "blotch": blotch}


def make_validation_set(images: np.ndarray, paths: list[str], seed: int = 7, hard: bool = False) -> dict:
    """images: N x 256 x 256 x 3 uint8 normal dev images. Returns the N normals plus 3N
    defective copies (one of each type per image), with labels, types and masks.
    hard=True (E9): half-size cut-pastes with weak jitter, thin low-contrast scratches, small weak
    blotches. Used with a different seed so the defects are new draws, not shrunken copies."""
    rng = np.random.default_rng(seed)
    X, M, y, kind, src = [], [], [], [], []
    for img, p in zip(images, paths):
        X.append(img); M.append(np.zeros(img.shape[:2], np.uint8)); y.append(0); kind.append("good"); src.append(p)
        for t in TYPES:
            out, mask = MAKERS[t](Image.fromarray(img), rng, hard=hard)
            X.append(np.asarray(out)); M.append(mask); y.append(1); kind.append(t); src.append(p)
    return {"images": np.stack(X), "masks": np.stack(M), "labels": np.array(y),
            "types": np.array(kind), "source": np.array(src)}
