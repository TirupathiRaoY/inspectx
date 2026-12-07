"""InspectX Page 5: Test Any Image with explainable overlays and calibrated PASS/FAIL."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from core.inference import (
    discover_large_checkpoints,
    inspect_with_fewshot_model,
    list_custom_models,
)
from core.plots import plot_calibration_distribution
from core.utils import MVTEC_CATEGORIES, VISA_CATEGORIES
from ui_helpers import (
    get_app_context,
    inject_industrial_css,
    load_checkpoint_runner_cached,
    load_custom_model_cached,
)

st.set_page_config(page_title="Test Any Image | InspectX", page_icon="🧪", layout="wide")
inject_industrial_css()

ctx = get_app_context()
results_dir = Path(ctx["results_dir"])

st.title("Test Any Image")
st.caption("Run live defect localization, bounding-box extraction, and calibrated PASS/FAIL classification.")

source_mode = st.radio(
    "Model Source",
    ["Custom Product Model (Page 4 / Saved)", "Large-Dataset Checkpoint (Dinomaly / EfficientAD)"],
    horizontal=True,
)

active_fewshot = None
active_ckpt_runner = None
selected_category_label = "custom"
calibration_data = None

if source_mode.startswith("Custom"):
    custom_files = list_custom_models(results_dir)
    options: list[str] = []
    if "active_custom_model" in st.session_state:
        meta = st.session_state.get("active_custom_meta", {})
        options.append(
            f"[Session] {meta.get('product_name', 'custom')} ({meta.get('model_name', 'Model')})"
        )
    options.extend(str(p) for p in custom_files)

    if not options:
        st.warning(
            "No custom model is active or saved yet. Build one on **Build From Your Images** first."
        )
    else:
        chosen = st.selectbox("Select Custom Model", options)
        if chosen.startswith("[Session]"):
            active_fewshot = st.session_state["active_custom_model"]
            selected_category_label = st.session_state.get("active_custom_meta", {}).get("product_name", "custom")
        else:
            active_fewshot, meta = load_custom_model_cached(chosen)
            selected_category_label = meta.get("product_name", Path(chosen).stem)
        calibration_data = getattr(active_fewshot, "calibration", None)
else:
    ckpts = discover_large_checkpoints(results_dir)
    if not ckpts:
        st.warning(
            "No large-dataset checkpoints found under `results/large/checkpoints/`. "
            "Run `python train_large.py` first."
        )
    else:
        c1, c2 = st.columns(2)
        ckpt_idx = c1.selectbox(
            "Checkpoint",
            range(len(ckpts)),
            format_func=lambda i: ckpts[i]["label"],
        )
        chosen_ckpt = ckpts[ckpt_idx]
        ds_cats = list(MVTEC_CATEGORIES if chosen_ckpt["dataset"] == "mvtec" else VISA_CATEGORIES)
        selected_category_label = c2.selectbox("Category Label", ds_cats)
        active_ckpt_runner = load_checkpoint_runner_cached(
            str(chosen_ckpt["path"]), chosen_ckpt["model_type"]
        )
        calibration_data = active_ckpt_runner.calibration

threshold = st.slider(
    "Defect Decision Threshold (0.50 = calibrated normal 99th percentile)",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.01,
)

uploaded_tests = st.file_uploader(
    "Upload Image(s) to Inspect",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    accept_multiple_files=True,
)

model_ready = active_fewshot is not None or active_ckpt_runner is not None
if not model_ready:
    st.stop()

if not uploaded_tests:
    st.info("Upload one or more test images above to run inspection.")
    st.stop()

summary_rows: list[dict] = []

for idx, file in enumerate(uploaded_tests):
    pil_img = Image.open(file)
    if active_fewshot is not None:
        res = inspect_with_fewshot_model(active_fewshot, pil_img, threshold=threshold)
    else:
        res = active_ckpt_runner.inspect(pil_img, threshold=threshold)

    badge_html = (
        '<span class="ix-badge-pass">PASS</span>'
        if res.passed
        else '<span class="ix-badge-fail">FAIL</span>'
    )
    st.markdown(f"### {file.name} &nbsp; {badge_html}", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Normalized Score", f"{res.normalized_score:.4f}")
    m2.metric("Raw Anomaly Score", f"{res.raw_score:.4f}")
    m3.metric("Defect Regions", len(res.bboxes))
    m4.metric("Inference Time", f"{res.inference_ms:.1f} ms")

    v1, v2, v3, v4 = st.columns(4)
    v1.image(res.original_rgb, caption="Original", use_container_width=True)
    v2.image(res.heatmap_overlay, caption="Heatmap Overlay", use_container_width=True)
    v3.image(res.binary_mask, caption="Binary Defect Mask", use_container_width=True)
    v4.image(res.annotated_image, caption="Bounding Box Localization", use_container_width=True)

    st.plotly_chart(
        plot_calibration_distribution(calibration_data, res.normalized_score, threshold),
        use_container_width=True,
    )

    buf = io.BytesIO()
    Image.fromarray(res.annotated_image).save(buf, format="PNG")
    st.download_button(
        f"Download Annotated Result ({file.name})",
        data=buf.getvalue(),
        file_name=f"inspectx_{Path(file.name).stem}_result.png",
        mime="image/png",
        key=f"dl_img_{idx}_{file.name}",
    )

    summary_rows.append(
        {
            "filename": file.name,
            "category": selected_category_label,
            "model": res.model_label,
            "status": "PASS" if res.passed else "FAIL",
            "normalized_score": round(res.normalized_score, 6),
            "raw_score": round(res.raw_score, 6),
            "threshold": round(res.threshold, 3),
            "defect_regions": len(res.bboxes),
            "bboxes": str(res.bboxes),
            "inference_ms": round(res.inference_ms, 2),
        }
    )
    st.divider()

if summary_rows:
    st.subheader("Batch Inspection Summary")
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True)
    st.download_button(
        "Download Inspection Report CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="inspectx_inspection_report.csv",
        mime="text/csv",
    )
