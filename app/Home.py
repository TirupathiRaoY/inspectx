"""InspectX Page 1: Home — Project overview, model architecture, and workspace status."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui_helpers import get_app_context, inject_industrial_css, load_csv_cached

st.set_page_config(
    page_title="InspectX | Industrial Anomaly Detection",
    page_icon="🔍",
    layout="wide",
)
inject_industrial_css()

ctx = get_app_context()
results_dir = Path(ctx["results_dir"])
mvtec_root = Path(ctx["dataset_paths"]["mvtec"])
visa_root = Path(ctx["dataset_paths"]["visa"])

st.title("InspectX — Few-Shot Industrial Defect Detection")
st.caption("Explainable computer vision for manufacturing quality control (MVTec AD, VisA, and custom ~50-shot parts)")

st.markdown(
    """
    <div class="ix-card">
        <span class="ix-accent">InspectX</span> combines full-dataset multi-class vision transformer reconstruction
        (<b>Dinomaly</b>) with gradient-free few-shot memory-bank detectors (<b>PatchCore</b>, <b>PaDiM</b>, and
        the proposed <b>AnomalyDINO</b> enhancement using DINOv2 patch features, PCA foreground masking, and rotation
        augmentation). Every prediction outputs an anomaly score calibrated to normal tolerances alongside a pixel-level
        heatmap overlay and defect bounding boxes.
    </div>
    """,
    unsafe_allow_html=True,
)

# Status overview
large_df = load_csv_cached(str(results_dir / "large" / "metrics.csv"))
fewshot_df = load_csv_cached(str(results_dir / "fewshot" / "metrics.csv"))
custom_models = sorted((results_dir / "custom_models").glob("*.pt")) if (results_dir / "custom_models").is_dir() else []

c1, c2, c3, c4 = st.columns(4)
c1.metric("MVTec AD Dataset", "Ready" if mvtec_root.is_dir() else "Missing")
c2.metric("VisA Dataset", "Ready" if visa_root.is_dir() else "Missing")
c3.metric("Large-Dataset Rows", len(large_df) if large_df is not None else 0)
c4.metric("Few-Shot Runs / Custom Models", f"{len(fewshot_df) if fewshot_df is not None else 0} / {len(custom_models)}")

st.subheader("Model Suite Overview")
col_a, col_b = st.columns(2)

with col_a:
    st.markdown(
        """
        <div class="ix-card">
            <h4>Track A — Large-Dataset Baseline</h4>
            <ul>
                <li><b>Dinomaly (Multi-Class):</b> DINOv2 ViT-B/14 encoder + bottleneck MLP + ViT feature decoder with context-aware recentering across all categories.</li>
                <li><b>EfficientAD (Fallback):</b> Student-teacher + autoencoder distillation for constrained GPUs (&lt; 8 GB VRAM).</li>
                <li><b>Use case:</b> Maximum accuracy when large labeled-good industrial datasets are available.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_b:
    st.markdown(
        """
        <div class="ix-card">
            <h4>Track B — Few-Shot Memory-Bank Models (No Gradient Training)</h4>
            <ul>
                <li><b>PatchCore:</b> WideResNet-50 (layer2+3) patch bank + 10% greedy coreset + nearest-neighbor scoring.</li>
                <li><b>PaDiM:</b> WideResNet-50 (layer1+2+3) per-position multivariate Gaussian + Mahalanobis distance.</li>
                <li><b>AnomalyDINO (Proposed Enhancement):</b> Frozen DINOv2 ViT-S/14 patch memory bank with PCA foreground masking &amp; 90° rotation augmentation.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Workflow Pages")
st.markdown(
    """
    1. **Large-Dataset Results:** Inspect Dinomaly / EfficientAD per-category AUROC, PRO, F1, latency scatter, and defect heatmap gallery.
    2. **Few-Shot Evaluation:** Compare PatchCore, PaDiM, and AnomalyDINO across `k ∈ {1, 5, 10, 20, 50}` and 3 seeds against the Dinomaly reference.
    3. **Build From Your Images:** Upload ~1–50 normal product images, fit a detector in seconds with optional holdout calibration, and save it.
    4. **Test Any Image:** Run live PASS/FAIL inspection with a unified threshold slider, heatmap overlay, binary mask, bounding boxes, and score distribution.
    """
)
