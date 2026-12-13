"""Local Group 12 surface inspection demo. Run with `streamlit run app.py`."""

from html import escape
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from src.autoencoder import ConvAE
from src.config import IMAGE_SIZE, ROOT
from src.demo import BUDGET, CAPACITY, DEMO_DIR, SEED, WEIGHTS_NAME
from src.experiment_utils import CACHE, ae_score
from src.io_utils import read_json
from src.patchcore_lite import descriptors, load_backbone, score

CATEGORY_NAMES = {"cable": "Cable", "metal_nut": "Metal nut"}
SAMPLES = {
    "cable": {
        "Normal part": ("037.png", "good"),
        "Synthetic blotch": ("129.png", "blotch"),
        "Subtle cut-paste": ("097.png", "cutpaste"),
        "Bright normal part": ("034.png", "good"),
    },
    "metal_nut": {
        "Normal part": ("086.png", "good"),
        "Synthetic blotch": ("171.png", "blotch"),
        "Subtle cut-paste": ("131.png", "cutpaste"),
    },
}
FINAL_FIGURES = ROOT / "report_figures" / "final"
BENCHMARK = ROOT / "results" / "test" / "test_results.json"

STYLE = """
<style>
  .stMainBlockContainer {max-width: 76rem; padding-top: 2.5rem; padding-bottom: 2rem;}
  .inspection-header {
    padding: .95rem clamp(1.2rem, 3vw, 2rem);
    margin-bottom: .65rem;
    background: linear-gradient(115deg, #10243a 25%, #17484a 100%);
    border-radius: 1.15rem; color: #fff;
  }
  .inspection-header .project-name {
    color: #9fe6d9; font-size: .76rem; font-weight: 700; letter-spacing: .13em;
  }
  .inspection-header h1 {
    color: #fff; font-size: clamp(1.85rem, 4vw, 2.5rem); letter-spacing: -.045em;
    line-height: 1.06; margin: .35rem 0; padding: 0;
  }
  .inspection-header p {color: #dbe9ee; margin: 0; font-size: .96rem;}
  .st-key-inspection_controls, .st-key-inspection_output {background: #fff; border-radius: 1rem;}
  .inspection-result-title {
    display: flex; align-items: center; justify-content: space-between; gap: .8rem;
  }
  .inspection-result-title h2 {font-size: 1.4rem; margin: 0; padding: 0;}
  .inspection-result-title p {color: #44566a; margin: .15rem 0 .35rem; overflow-wrap: anywhere;}
  .st-key-inspection_output [data-testid="stMetric"] {padding: .5rem .7rem;}
  .st-key-inspection_output [data-testid="stMetricValue"] {font-size: 1.65rem;}
  .inspection-decision {
    display: inline-block; border-radius: .5rem; padding: .35rem .85rem;
    font-size: 1.07rem; font-weight: 750;
  }
  .inspection-pass {background: #e6f6ee; color: #126144;}
  .inspection-review {background: #ffeedb; color: #8b3a10;}
  .heatmap-legend {
    gap: .6rem; display: flex; align-items: center; color: #44566a; font-size: .76rem;
  }
  .heatmap-legend span {
    flex: 1; height: .46rem; border-radius: .3rem;
    background: linear-gradient(90deg, #130e34, #722181, #d7466c, #fc9f65, #fcfdbf);
  }
</style>
"""


@st.cache_resource
def patchcore_backbone(path: Path, modified_ns: int):
    return load_backbone(path)


@st.cache_resource
def patchcore_bank(path: Path, modified_ns: int):
    with np.load(path, allow_pickle=False) as data:
        return data["bank"], float(data["cutoff"])


@st.cache_resource
def autoencoder(path: Path, modified_ns: int):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = ConvAE()
    model.load_state_dict(bundle["state_dict"])
    return model.eval(), float(bundle["cutoff"])


@st.cache_data(show_spinner=False)
def validation_samples(category: str, path: Path, modified_ns: int):
    with np.load(path, allow_pickle=False) as cached:
        types, sources = cached["types"], cached["source"]
        images, masks = cached["images"], cached["masks"]
        samples = {}
        for name, (filename, kind) in SAMPLES[category].items():
            matches = np.flatnonzero((sources == f"{category}/train/good/{filename}") & (types == kind))
            if matches.size == 1:
                index = matches[0]
                samples[name] = images[index], masks[index] if kind != "good" else None
        return samples


def read_upload(upload):
    with Image.open(upload) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("Use a PNG or JPEG.")
        if source.width * source.height > 20_000_000:
            raise ValueError("Choose an image with at most 20 megapixels.")
        image = ImageOps.exif_transpose(source).convert("RGB")
        return np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))


def heatmap_overlay(image, anomaly_map):
    low, high = float(anomaly_map.min()), float(anomaly_map.max())
    if high <= low:
        return image
    strength = (anomaly_map - low) / (high - low)
    heat = colormaps["magma"](strength, bytes=True)[..., :3]
    alpha = 0.78 * strength[..., None]
    return np.rint(image * (1 - alpha) + heat * alpha).astype(np.uint8)


def outline_defect(image, mask):
    edges = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.FIND_EDGES)) > 0
    outlined = image.copy()
    outlined[edges] = (102, 255, 198)
    return outlined


def show_result(category, detector, image, mask, input_name):
    batch = image[None]
    if detector == "PatchCore":
        weights = DEMO_DIR / WEIGHTS_NAME
        path = DEMO_DIR / f"{category}_patchcore.npz"
        model = patchcore_backbone(weights, weights.stat().st_mtime_ns)
        bank, cutoff = patchcore_bank(path, path.stat().st_mtime_ns)
        started = perf_counter()
        scores, maps = score(bank, descriptors(model, batch))
        precision = 3
        score_name = "Nearest-patch distance"
    else:
        path = DEMO_DIR / f"{category}_ae.pt"
        model, cutoff = autoencoder(path, path.stat().st_mtime_ns)
        started = perf_counter()
        scores, maps = ae_score(model, batch, "cpu")
        precision = 6
        score_name = "Mean squared reconstruction error"
    elapsed_ms = (perf_counter() - started) * 1000
    image_score = float(scores[0])
    decision = "Review" if image_score > cutoff else "Pass"

    st.markdown(
        '<div class="inspection-result-title">'
        f'<div><h2>Inspection result</h2><p>{escape(input_name)}</p></div>'
        f'<div class="inspection-decision inspection-{decision.lower()}" aria-live="polite">{decision}</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    score_col, cutoff_col, time_col = st.columns(3)
    score_col.metric("Anomaly score", f"{image_score:.{precision}f}", help=score_name, border=True)
    cutoff_col.metric("Review cutoff", f"{cutoff:.{precision}f}", border=True)
    time_col.metric("CPU inference", f"{elapsed_ms:.0f} ms", border=True)
    input_col, map_col = st.columns(2, gap="medium")
    with input_col:
        st.markdown("**Model input**")
        st.image(outline_defect(image, mask) if mask is not None else image, width=280)
        st.caption("Mint outline marks the synthetic defect." if mask is not None else "RGB image resized to 256 × 256.")
    with map_col:
        st.markdown("**Anomaly overlay**")
        st.image(heatmap_overlay(image, maps[0]), width=280)
        st.markdown('<div class="heatmap-legend">Lower response<span></span>Higher response</div>', unsafe_allow_html=True)
        st.caption("Overlay colors are scaled within this image.")
    st.caption(f"{score_name}. Review when the score exceeds the cutoff from 60 held-out normal parts.")


def live_inspection():
    controls, result = st.columns([1, 2.55], gap="medium")
    with controls.container(border=True, key="inspection_controls"):
        st.subheader("Inspection setup", anchor=False)
        category = st.selectbox("Part category", list(CATEGORY_NAMES), format_func=CATEGORY_NAMES.get)
        detectors = []
        if (DEMO_DIR / WEIGHTS_NAME).is_file() and (DEMO_DIR / f"{category}_patchcore.npz").is_file():
            detectors.append("PatchCore")
        if (DEMO_DIR / f"{category}_ae.pt").is_file():
            detectors.append("Autoencoder")
        if not detectors:
            st.info("Prepare the local models with scripts/17_prepare_demo.py. The README has setup commands.")
            return

        detector = st.selectbox("Detector", detectors)
        st.caption(f"{BUDGET}% fit pool · Seed {SEED}" + (f" · {CAPACITY:,}-patch coreset" if detector == "PatchCore" else ""))
        path = CACHE / f"{category}_val.npz"
        samples = {}
        if path.is_file():
            try:
                samples = validation_samples(category, path, path.stat().st_mtime_ns)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                st.warning("The validation cache could not be read. Run scripts/05_prepare_cache.py to rebuild it.")
        source = st.radio("Image source", ["Validation sample", "Upload image"] if samples else ["Upload image"],
                          horizontal=True)
        mask = None
        if source == "Validation sample":
            input_name = st.selectbox("Sample", list(samples), key=f"sample-{category}")
            image, mask = samples[input_name]
        else:
            upload = st.file_uploader("Choose a PNG or JPEG", type=["png", "jpg", "jpeg"])
            if upload is None:
                result.info("Upload an image of the selected part category to run inspection.")
                return
            try:
                image = read_upload(upload)
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                st.error("Choose a readable PNG or JPEG with at most 20 megapixels.")
                return
            input_name = upload.name

    with result.container(border=True, key="inspection_output"):
        try:
            show_result(category, detector, image, mask, input_name)
        except (OSError, ValueError, KeyError, RuntimeError, EOFError, BadZipFile, UnpicklingError):
            st.error("Could not load or run the local model. Check the demo assets and rerun scripts/17_prepare_demo.py.")
        else:
            if source == "Validation sample":
                st.caption("Local MVTec AD validation image.")


def saved_benchmark():
    summary = read_json(BENCHMARK)
    st.header("Real-defect benchmark", anchor=False)
    st.caption("Frozen E12 results on the MVTec AD test split. Image AUROC is averaged over three seeds.")
    full = summary["category_mean"]["PC-c100"]
    differences = summary["differences"]
    half = differences["H1_c100_minus_c50"]["category_mean"]
    selection = differences["H2_c100_minus_r100"]["category_mean"]
    for column, (label, value, interval) in zip(st.columns(3), [
        ("Full-pool image AUROC", f"{full['auroc']:.3f}", full["ci95"]),
        ("Full vs half pool", f"{half['diff']:+.3f}", half["ci95"]),
        ("Coreset lift at full pool", f"{selection['diff']:+.3f}", selection["ci95"]),
    ]):
        column.metric(label, value, border=True)
        column.caption(f"95% CI {interval[0]:.3f} to {interval[1]:.3f}")

    budget, examples, table = st.tabs(["Budget sweep", "Real-defect examples", "Results table"])
    with budget:
        st.image(FINAL_FIGURES / "fig_test_budget_sweep.png", width="stretch")
    with examples:
        st.image(FINAL_FIGURES / "fig_test_examples.png", width="stretch")
        st.caption("Saved PatchCore maps from the frozen benchmark. Green outlines mark the ground-truth defect masks.")
    with table:
        st.markdown((FINAL_FIGURES / "test_results_table.md").read_text())


def main():
    st.set_page_config(page_title="Surface inspection · Group 12", page_icon="🔍", layout="wide")
    torch.set_num_threads(2)
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<div class="inspection-header"><div class="project-name">GROUP 12 / MVTEC AD</div>'
        '<h1>Surface inspection</h1><p>Anomaly detection for cable and metal nut images</p></div>',
        unsafe_allow_html=True,
    )
    page = st.segmented_control("Demo view", ["Live inspection", "Saved benchmark"],
                                default="Live inspection", key="demo_view", label_visibility="collapsed")
    if page == "Saved benchmark":
        saved_benchmark()
    else:
        live_inspection()


if __name__ == "__main__":
    main()
