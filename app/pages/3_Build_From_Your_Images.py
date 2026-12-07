"""InspectX Page 4: Build From Your Own Images (~1 to 50 normal samples)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from core.inference import list_custom_models, save_custom_model
from core.models import build_fewshot_model
from core.utils import get_device, load_rgb_image
from ui_helpers import get_app_context, inject_industrial_css

st.set_page_config(page_title="Build Custom Model | InspectX", page_icon="🛠️", layout="wide")
inject_industrial_css()

ctx = get_app_context()
config = ctx["config"]
results_dir = Path(ctx["results_dir"])

st.title("Build From Your Own Images")
st.caption("Fit a gradient-free memory-bank detector on ~50 normal product images (minimum 1).")

col_cfg1, col_cfg2 = st.columns([2, 1])
product_name = col_cfg1.text_input("Product / Part Name", value="custom_part")
model_choice = col_cfg2.selectbox("Model Architecture", ["AnomalyDINO", "PatchCore", "PaDiM"])

dino_masking = True
dino_rot = True
if model_choice == "AnomalyDINO":
    c_opt1, c_opt2 = st.columns(2)
    dino_masking = c_opt1.checkbox("Foreground PCA Masking", value=True)
    dino_rot = c_opt2.checkbox("90° Rotation Augmentation", value=True)

uploaded_train = st.file_uploader(
    "Upload Normal Reference Images (~50 recommended, min 1)",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    accept_multiple_files=True,
)

if uploaded_train:
    n_imgs = len(uploaded_train)
    if n_imgs < 10:
        st.warning(
            f"Only {n_imgs} normal image(s) uploaded. Fewer than 10 normal samples can increase false positives; "
            "~20–50 images is recommended for stable production calibration."
        )
    else:
        st.success(f"{n_imgs} normal training image(s) loaded.")

    with st.expander("Preview Uploaded Normal Samples", expanded=False):
        prev_cols = st.columns(min(5, n_imgs))
        for idx, file in enumerate(uploaded_train[:5]):
            prev_cols[idx].image(Image.open(file), caption=file.name, use_container_width=True)

uploaded_holdout = st.file_uploader(
    "Optional: Upload Known-Good Holdout Images for Threshold Calibration (99th percentile)",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    accept_multiple_files=True,
)

build_clicked = st.button("Build", type="primary", disabled=not bool(uploaded_train))

if build_clicked and uploaded_train:
    progress_bar = st.progress(0.0, text="Initializing feature extractor...")
    status_box = st.empty()

    def _on_progress(frac: float, msg: str) -> None:
        progress_bar.progress(min(max(float(frac), 0.0), 1.0), text=msg)
        status_box.caption(msg)

    try:
        train_arrays = [load_rgb_image(Image.open(f)) for f in uploaded_train]
        holdout_arrays = (
            [load_rgb_image(Image.open(f)) for f in uploaded_holdout] if uploaded_holdout else None
        )
        device = get_device()
        model = build_fewshot_model(
            model_choice,
            config,
            seed=int(config.get("seed", 42)),
            device=device,
            masking=dino_masking,
            rotation_augmentation=dino_rot,
        )
        model.fit(train_arrays, holdout_images=holdout_arrays, progress_cb=_on_progress)

        saved_path = save_custom_model(
            model=model,
            results_dir=results_dir,
            product_name=product_name,
            n_train=len(train_arrays),
            n_holdout=len(holdout_arrays) if holdout_arrays else 0,
        )

        st.session_state["active_custom_model"] = model
        st.session_state["active_custom_path"] = str(saved_path)
        st.session_state["active_custom_meta"] = {
            "product_name": product_name.strip() or "custom_part",
            "model_name": model.model_name,
            "n_train": len(train_arrays),
            "n_holdout": len(holdout_arrays) if holdout_arrays else 0,
        }

        cal = model.calibration or {}
        st.success(f"Built and saved `{saved_path.name}` on `{device}`.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Calibration Source", "Holdout" if holdout_arrays else "Leave-One-Out / Self")
        m2.metric("Raw 99th Percentile (p99)", f"{cal.get('p99', 0.0):.4f}")
        m3.metric("Normalized Threshold", "0.50 (calibrated to p99)")
        st.info("Head to **Test Any Image** in the sidebar to inspect test parts with this model.")
    except Exception as exc:
        st.error(f"Model build failed: {type(exc).__name__}: {exc}")

saved_list = list_custom_models(results_dir)
if saved_list:
    st.subheader("Saved Custom Product Models")
    for p in saved_list:
        st.code(str(p), language=None)
