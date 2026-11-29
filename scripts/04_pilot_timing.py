"""Step 4 (Week 1 pilot): measure what the GPU-hour estimate in Section F only guessed.

Runs the frozen ResNet-18 (ImageNet weights, eval mode, no gradients) over the fitting pool of
one category at batch size 8 and 256x256, and records:
  - images/second for feature extraction (warm-up batches excluded, CUDA synchronised)
  - peak GPU memory
  - shape of the layer2 / layer3 feature maps and the 384-d descriptor count per image

Uses DEVELOPMENT/FIT images only -- never the test set.

Usage:
    python scripts/04_pilot_timing.py --data-root /path/to/mvtec_ad --category cable
Result is appended to results/pilot_timing.csv with the GPU name.
"""
import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT  # noqa: E402
from src.data import MVTecPool  # noqa: E402


def build_backbone(pretrained: bool):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def descriptors(m, x):
    """layer2 (128 ch, 32x32) + layer3 (256 ch, 16x16 -> upsampled), 3x3 avg pool -> 384-d."""
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    f2 = m.layer2(m.layer1(x))
    f3 = m.layer3(f2)
    f2 = F.avg_pool2d(f2, 3, 1, 1)
    f3 = F.avg_pool2d(f3, 3, 1, 1)
    f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([f2, f3], 1)  # B x 384 x 32 x 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--category", default="cable")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-pretrained", action="store_true", help="random weights (only for offline testing)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "pilot_timing.csv")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_backbone(not args.no_pretrained).to(dev)
    ds = MVTecPool(args.data_root, args.category, pool="fit")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n_imgs, t_total, shape = 0, 0.0, None
    for i, batch in enumerate(dl):
        x = batch["image"].to(dev, non_blocking=True)
        sync()
        t0 = time.perf_counter()
        d = descriptors(model, x)
        sync()
        dt = time.perf_counter() - t0
        shape = tuple(d.shape[1:])
        if i >= args.warmup:
            n_imgs += x.shape[0]
            t_total += dt

    ips = n_imgs / t_total if t_total else float("nan")
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else f"CPU ({platform.processor() or 'unknown'})"
    patches = shape[1] * shape[2]
    print(f"device            {gpu}")
    print(f"images            {len(ds)} ({args.category}, fit pool), timed {n_imgs} after {args.warmup} warm-up batches")
    print(f"descriptor map    {shape}  -> {patches} patches x {shape[0]}-d per image")
    print(f"throughput        {ips:.1f} images/s (network forward only)")
    print(f"peak GPU memory   {peak:.0f} MiB")
    print(f"descriptors/pool  {patches * len(ds):,}  ({patches * len(ds) * shape[0] * 4 / 2**20:.0f} MiB float32 to cache)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["device", "category", "batch_size", "images_timed", "images_per_s",
                        "peak_mem_mib", "pretrained", "torch"])
        w.writerow([gpu, args.category, args.batch_size, n_imgs, f"{ips:.2f}", f"{peak:.0f}",
                    not args.no_pretrained, torch.__version__])
    print(f"appended to {args.out}")


if __name__ == "__main__":
    main()
