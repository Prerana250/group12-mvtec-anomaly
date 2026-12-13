"""Settings shared by the local Streamlit app and its asset preparation script."""

from .config import ROOT

DEMO_DIR = ROOT / "cache" / "demo"
WEIGHTS_NAME = "resnet18-f37072fd.pth"
CAPACITY = 2048
BUDGET = 100
SEED = 0
ALPHA = 0.05
