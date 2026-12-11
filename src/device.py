"""Pick the compute device once, the same way in every script.

--device auto (default) uses the GPU when PyTorch can see one, otherwise the CPU.
Results on GPU match CPU only up to floating-point noise (~1e-3 in AUROC at most), because
cuDNN kernels and the coreset's distance updates round differently.
"""
import torch


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but no GPU is visible to PyTorch")
        print(f"[device] GPU: {torch.cuda.get_device_name(dev)}", flush=True)
    else:
        print("[device] CPU (no GPU found or --device cpu)", flush=True)
    return dev


def sync(dev: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings are real."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def add_device_arg(ap) -> None:
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cuda, or cpu")
