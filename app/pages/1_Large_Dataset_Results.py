"""InspectX Page 2: Large-Dataset Results (Dinomaly / EfficientAD)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from core.plots import plot_large_auroc_vs_speed, plot_large_metric_bar
from ui_helpers import get_app_context, inject_industrial_css, load_csv_cached

st.set_page_config(page_title="Large-Dataset Results | InspectX", page_icon="📊", layout="wide")
inject_industrial_css()

ctx = get_app_context()
results_dir = Path(ctx["results_dir"])
metrics_path = results_dir / "large" / "metrics.csv"
gallery_path = results_dir / "large" / "gallery" / "gallery.csv"

st.title("Large-Dataset Results")
st.caption("Pipeline 1 evaluation metrics and explainability gallery from `train_large.py`.")

df = load_csv_cached(str(metrics_path))
if df is None:
    st.warning(
        f"No results found at `{metrics_path}`. Run `python train_large.py` (recommended on Kaggle/Colab GPU) "
        "and place the resulting `results/large/metrics.csv` and checkpoints here."
    )
    st.stop()

dataset_options = sorted(df["dataset"].unique().tolist())
col_f1, col_f2 = st.columns(2)
selected_dataset = col_f1.selectbox(
    "Dataset",
    dataset_options,
    format_func=lambda d: "MVTec AD" if d == "mvtec" else ("VisA" if d == "visa" else d.upper()),
)
metric_choices = [c for c in ["image_auroc", "pixel_auroc", "pixel_aupro", "image_f1", "pixel_f1", "inference_ms"] if c in df.columns]
selected_metric = col_f2.selectbox("Metric", metric_choices, index=0)

sub = df[df["dataset"] == selected_dataset].copy()
ds_label = "MVTec AD" if selected_dataset == "mvtec" else "VisA"

# Summary KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Categories", len(sub))
k2.metric("Mean Image-AUROC", f"{sub['image_auroc'].mean():.4f}" if "image_auroc" in sub else "N/A")
k3.metric("Mean Pixel-AUROC", f"{sub['pixel_auroc'].mean():.4f}" if "pixel_auroc" in sub else "N/A")
k4.metric("Mean Latency (ms/img)", f"{sub['inference_ms'].mean():.1f}" if "inference_ms" in sub else "N/A")

c_left, c_right = st.columns(2)
with c_left:
    st.plotly_chart(plot_large_metric_bar(sub, selected_metric, ds_label), use_container_width=True)
with c_right:
    if "pixel_auroc" in sub.columns:
        st.plotly_chart(plot_large_metric_bar(sub, "pixel_auroc", ds_label), use_container_width=True)

if {"image_auroc", "inference_ms"}.issubset(sub.columns):
    st.plotly_chart(plot_large_auroc_vs_speed(sub, ds_label), use_container_width=True)

st.subheader("Per-Category Results Table")
st.dataframe(sub, use_container_width=True)
st.download_button(
    "Download Results CSV",
    data=sub.to_csv(index=False).encode("utf-8"),
    file_name=f"inspectx_large_{selected_dataset}_metrics.csv",
    mime="text/csv",
)

st.subheader("Heatmap Gallery (Original | Ground Truth | Predicted Anomaly Map)")
gal_df = load_csv_cached(str(gallery_path))
if gal_df is None or gal_df[gal_df["dataset"] == selected_dataset].empty:
    st.info("No saved gallery triplets found for this dataset yet. `train_large.py` populates `results/large/gallery/`.")
else:
    gal_sub = gal_df[gal_df["dataset"] == selected_dataset]
    cats = sorted(gal_sub["category"].unique().tolist())
    gal_cat = st.selectbox("Gallery Category", cats)
    samples = gal_sub[gal_sub["category"] == gal_cat]
    for _, row in samples.iterrows():
        st.markdown(f"**Sample {int(row['sample_id']) + 1}** — raw pred score: `{float(row['pred_score']):.4f}`")
        g1, g2, g3 = st.columns(3)
        if Path(str(row["orig_path"])).is_file():
            g1.image(str(row["orig_path"]), caption="Original", use_container_width=True)
        if str(row.get("gt_path", "")) and Path(str(row["gt_path"])).is_file():
            g2.image(str(row["gt_path"]), caption="Ground Truth Mask", use_container_width=True)
        else:
            g2.info("No ground-truth mask")
        if Path(str(row["pred_path"])).is_file():
            g3.image(str(row["pred_path"]), caption="Predicted Anomaly Map", use_container_width=True)
