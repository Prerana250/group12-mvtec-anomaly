"""Strong baseline: PatchCore-style memory-bank detector on a frozen ImageNet ResNet-18.

Written by the team except the bank samplers, which are the unmodified reference samplers in
third_party/patchcore (ApproximateGreedyCoresetSampler, RandomSampler; Apache-2.0).

Descriptor: layer2 (128 ch, 32x32) and layer3 (256 ch, 16x16, bilinearly upsampled to 32x32),
each 3x3 average pooled (stride 1), concatenated -> 384-d per patch, 1,024 patches per image.
The backbone is in eval mode with frozen weights and batch-norm statistics.
Score: Euclidean distance from each test patch to its nearest bank entry; image score = max.
Anomaly map: the 32x32 patch distances, bilinearly upsampled to 256x256, Gaussian blur sigma 4.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_backbone(weights_path, device="cpu"):
    m = resnet18(weights=None)
    m.load_state_dict(torch.load(weights_path, map_location="cpu"))
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def descriptors(m, x_uint8: np.ndarray, bs=16) -> np.ndarray:
    """x_uint8: N x 256 x 256 x 3 -> N x 1024 x 384 float16 (on CPU, as numpy).
    Runs on whatever device the backbone m is on."""
    dev = next(m.parameters()).device
    mean, std = IMAGENET_MEAN.to(dev), IMAGENET_STD.to(dev)
    out = []
    for i in range(0, len(x_uint8), bs):
        x = torch.from_numpy(x_uint8[i:i + bs]).to(dev).permute(0, 3, 1, 2).float().div(255)
        x = (x - mean) / std
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        f2 = m.layer2(m.layer1(h))
        f3 = m.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear",
                           align_corners=False)
        d = torch.cat([f2, f3], 1)  # B x 384 x 32 x 32
        out.append(d.flatten(2).transpose(1, 2).half().cpu().numpy())
    return np.concatenate(out)


def build_bank(patches: np.ndarray, capacity: int, rule: str, seed: int, device="cpu") -> np.ndarray:
    """patches: P x 384 float32. Returns capacity x 384 bank using the reference samplers.
    The coreset's distance computations run on `device`."""
    from third_party.patchcore.sampler import ApproximateGreedyCoresetSampler, RandomSampler
    np.random.seed(seed)
    torch.manual_seed(seed)  # the coreset sampler's random projection and start points (CPU + GPU)
    if capacity >= len(patches):
        return patches
    pct = (capacity + 0.5) / len(patches)  # samplers take a fraction; int(N*pct) == capacity
    if rule == "coreset":
        s = ApproximateGreedyCoresetSampler(pct, torch.device(device))
        s_run = s.run
        import tqdm  # silence the sampler's progress bar
        _orig = tqdm.tqdm
        tqdm.tqdm = lambda it, **k: it
        try:
            bank = s_run(torch.from_numpy(patches))
        finally:
            tqdm.tqdm = _orig
        bank = bank.cpu().numpy() if isinstance(bank, torch.Tensor) else bank
    elif rule == "random":
        bank = RandomSampler(pct).run(patches)
    else:
        raise ValueError(rule)
    assert len(bank) == capacity, (len(bank), capacity)
    return np.asarray(bank, np.float32)


@torch.no_grad()
def score(bank: np.ndarray, desc: np.ndarray, chunk=8, device="cpu"):
    """desc: N x 1024 x 384. Returns image scores (N,) and anomaly maps (N x 256 x 256), as numpy."""
    B = torch.from_numpy(bank).float().to(device)
    dists = []
    for i in range(0, len(desc), chunk):
        q = torch.from_numpy(desc[i:i + chunk].astype(np.float32)).to(device)
        d = torch.cdist(q.reshape(-1, q.shape[-1]), B).min(1).values.view(q.shape[0], 32, 32)
        dists.append(d)
    d = torch.cat(dists)
    img = d.flatten(1).max(1).values
    maps = F.interpolate(d[:, None], size=(256, 256), mode="bilinear", align_corners=False)
    k = _gauss_kernel(4.0).to(maps.device)
    maps = F.conv2d(F.pad(maps, (k.shape[-1] // 2,) * 4, mode="reflect"), k)[:, 0]
    return img.cpu().numpy(), maps.cpu().numpy()


def _gauss_kernel(sigma):
    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]
