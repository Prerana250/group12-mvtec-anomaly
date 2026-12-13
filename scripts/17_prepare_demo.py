"""Prepare the local app's full-pool, seed-0 models using fit and calibration normals."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES  # noqa: E402
from src.demo import ALPHA, BUDGET, CAPACITY, DEMO_DIR, SEED, WEIGHTS_NAME  # noqa: E402
from src.experiment_utils import CACHE, ae_checkpoint, ae_score, iter_pc_runs, load_category  # noqa: E402
from src.io_utils import sha256_file  # noqa: E402
from src.metrics import conformal_threshold  # noqa: E402
from src.patchcore_lite import descriptors, load_backbone, score  # noqa: E402


def prepare_category(category, backbone, staging, ae_dir):
    split, normals, indices = load_category(category)
    with normals:
        images = normals["images"]
    calibration_indices = [indices[path] for path in split["pools"]["calib"]]
    features = descriptors(backbone, images)
    _, _, _, _, _, bank = next(iter_pc_runs(
        features, indices, split, "cpu", [("coreset", CAPACITY, BUDGET)], [SEED]
    ))
    # Single-image scoring keeps the Gaussian map calculation bounded on CPU.
    calibration_scores = [score(bank, features[i:i + 1])[0][0] for i in calibration_indices]
    cutoff = conformal_threshold(calibration_scores, ALPHA)
    np.savez(staging / f"{category}_patchcore.npz", bank=bank, cutoff=cutoff)
    print(f"{category}: PatchCore cutoff {cutoff:.6f}", flush=True)

    if ae_dir is not None:
        model = ae_checkpoint(category, BUDGET, SEED, "cpu", ae_dir)
        scores, _ = ae_score(model, images[calibration_indices], "cpu")
        cutoff = conformal_threshold(scores, ALPHA)
        torch.save({"state_dict": model.state_dict(), "cutoff": cutoff}, staging / f"{category}_ae.pt")
        print(f"{category}: autoencoder cutoff {cutoff:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help=f"Path to {WEIGHTS_NAME}")
    parser.add_argument("--ae-dir", type=Path, help="Optional directory of extracted AE checkpoints")
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    args = parser.parse_args()

    for category in args.categories:
        if not (CACHE / f"{category}_normals.npz").is_file():
            parser.error(f"Missing {category} normal-image cache. Run scripts/05_prepare_cache.py first.")

    digest = sha256_file(args.weights)
    if digest != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
        parser.error(f"The SHA-256 does not match the project's {WEIGHTS_NAME} weights.")

    torch.set_num_threads(2)
    backbone = load_backbone(args.weights)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEMO_DIR) as temp:
        staging = Path(temp)
        shutil.copyfile(args.weights, staging / WEIGHTS_NAME)
        for category in args.categories:
            prepare_category(category, backbone, staging, args.ae_dir)
        for artifact in staging.iterdir():
            artifact.replace(DEMO_DIR / artifact.name)
    print(f"Demo assets ready in {DEMO_DIR}")


if __name__ == "__main__":
    main()
