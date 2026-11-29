"""The one data loader every component uses. It reads ONLY the committed manifests, so nobody
can accidentally pull images from the wrong pool.

    from src.data import MVTecPool, MVTecTest
    fit = MVTecPool(root, "cable", pool="fit", seed=0, percent=20)  # nested 20% subset
    dev = MVTecPool(root, "cable", pool="dev")
    cal = MVTecPool(root, "cable", pool="calib")
    test = MVTecTest(root, "cable")                                  # use once, at the end
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import IMAGE_SIZE, MANIFEST_DIR
from .io_utils import read_csv, read_json

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(normalize: bool = True):
    """Whole image resized to 256x256 (no crop), as in the proposal. Same for every method.
    normalize=False gives [0,1] tensors, e.g. for the autoencoder's reconstruction target."""
    t = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
         transforms.ToTensor()]
    if normalize:
        t.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(t)


def load_split(category: str, manifest_dir: Path = MANIFEST_DIR) -> dict:
    return read_json(Path(manifest_dir) / f"splits_{category}.json")


class MVTecPool(Dataset):
    """Normal images from one of the frozen pools. For pool='fit', pass seed and percent
    (5, 20, 50 or 100) to get the nested subset. budget= takes the image count instead.
    With neither, you get the full pool."""

    def __init__(self, data_root, category, pool="fit", seed=None, percent=None, budget=None,
                 normalize=True, manifest_dir=MANIFEST_DIR):
        split = load_split(category, manifest_dir)
        if pool not in split["pools"]:
            raise ValueError(f"pool must be one of {list(split['pools'])}")
        if percent is not None:
            if budget is not None:
                raise ValueError("give percent or budget, not both")
            if str(percent) not in split["budget_percents"]:
                raise ValueError(f"percent must be one of {list(split['budget_percents'])}")
            budget = split["budget_percents"][str(percent)]
        if budget is not None:
            if pool != "fit" or seed is None:
                raise ValueError("budget subsets exist only for pool='fit' and need a seed")
            paths = split["subsets"][str(seed)][str(budget)]
        else:
            paths = split["pools"][pool]
        self.root = Path(data_root)
        self.paths = list(paths)
        self.tf = image_transform(normalize)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        return {"image": self.tf(img), "label": 0, "path": self.paths[i]}


class MVTecTest(Dataset):
    """Test split with image labels, defect type and (for defective images) the pixel mask."""

    def __init__(self, data_root, category, normalize=True, manifest_dir=MANIFEST_DIR):
        self.root = Path(data_root)
        self.rows = read_csv(Path(manifest_dir) / f"test_{category}.csv")
        self.tf = image_transform(normalize)
        self.mask_tf = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                                         interpolation=transforms.InterpolationMode.NEAREST)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r["path"]).convert("RGB")
        if r["mask"]:
            m = self.mask_tf(Image.open(self.root / r["mask"]).convert("L"))
            mask = torch.from_numpy((np.asarray(m) > 127).astype(np.float32))[None]
        else:
            mask = torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE)
        return {"image": self.tf(img), "label": int(r["label"]), "defect_type": r["defect_type"],
                "mask": mask, "path": r["path"]}
