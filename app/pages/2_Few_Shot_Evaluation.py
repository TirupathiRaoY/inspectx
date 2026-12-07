"""InspectX Page 3: Few-Shot Evaluation (PatchCore vs PaDiM vs AnomalyDINO)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from core.plots import (
    plot_fewshot_category_heatmap,
    plot_fewshot_curve,
    plot_fewshot_timing,
    plot_roc_curves,
)
from ui_helpers import get_app_context, inject_industrial_css, load_csv_cached

st.set_page_config(page_title="Few-Shot Evaluation | InspectX", page_icon="📈", layout="wide")
inject_industrial_css()

ctx = get_app_context()
results_dir = Path(ctx["results_dir"])
metrics_path = results_dir / "fewshot" / "metrics.csv"
large_path = results_dir / "large" / "metrics.csv"
roc_npz_path = results_dir / "fewshot" / "roc_curves.npz"

st.title("Few-Shot Evaluation")
st.caption("Comparison of PatchCore, PaDiM, and AnomalyDINO across k ∈ {1, 5, 10, 20, 50} and 3 seeds.")

df = load_csv_cached(str(metrics_path))
if df is None:
    st.warning(
        f"No few-shot metrics found at `{metrics_path}`. Run `python fewshot_eval.py` to generate real benchmark runs."
    )
    st.stop()

large_df = load_csv_cached(str(large_path))

col1, col2 = st.columns(2)
datasets = sorted(df["dataset"].unique().tolist())
selected_ds = col1.selectbox(
    "Dataset",
    datasets,
    format_func=lambda d: "MVTec AD" if d == "mvtec" else ("VisA" if d == "visa" else d.upper()),
)
sub_ds = df[df["dataset"] == selected_ds].copy()
categories = ["All Categories"] + sorted(sub_ds["category"].unique().tolist())
selected_cat = col2.selectbox("Category Scope", categories)

plot_df = sub_ds if selected_cat == "All Categories" else sub_ds[sub_ds["category"] == selected_cat]

# Dinomaly reference line (image-AUROC and pixel-AUROC)
ref_img_auroc = None
ref_pix_auroc = None
if large_df is not None:
    ref_sub = large_df[large_df["dataset"] == selected_ds]
    if selected_cat != "All Categories":
        ref_sub = ref_sub[ref_sub["category"] == selected_cat]
    if not ref_sub.empty:
        ref_img_auroc = float(ref_sub["image_auroc"].mean())
        if "pixel_auroc" in ref_sub.columns:
            ref_pix_auroc = float(ref_sub["pixel_auroc"].mean())
elif "dinomaly_ref_auroc" in plot_df.columns and plot_df["dinomaly_ref_auroc"].notna().any():
    ref_img_auroc = float(plot_df["dinomaly_ref_auroc"].dropna().mean())

c_a, c_b = st.columns(2)
with c_a:
    st.plotly_chart(
        plot_fewshot_curve(
            plot_df,
            "image_auroc",
            f"{selected_cat} — Image-AUROC vs Normal Shots (k)",
            reference_value=ref_img_auroc,
        ),
        use_container_width=True,
    )
with c_b:
    st.plotly_chart(
        plot_fewshot_curve(
            plot_df,
            "pixel_auroc",
            f"{selected_cat} — Pixel-AUROC vs Normal Shots (k)",
            reference_value=ref_pix_auroc,
        ),
        use_container_width=True,
    )

c_t1, c_t2 = st.columns(2)
with c_t1:
    st.plotly_chart(
        plot_fewshot_timing(plot_df, "fit_time_s", "Memory-Bank Fit Time vs k", "Fit Time (seconds)"),
        use_container_width=True,
    )
with c_t2:
    st.plotly_chart(
        plot_fewshot_timing(plot_df, "inference_ms", "Inference Latency vs k", "Inference (ms / image)"),
        use_container_width=True,
    )

st.subheader("Per-Category Heatmap & ROC Curves")
cat_list = sorted(sub_ds["category"].unique().tolist())
k_list = sorted(sub_ds["k"].unique().tolist())
hc1, hc2 = st.columns(2)
heat_cat = hc1.selectbox("Category for Heatmap & ROC", cat_list, index=0)
roc_k = hc2.selectbox("k Shots for ROC Curve", k_list, index=min(1, len(k_list) - 1))

col_hm, col_roc = st.columns(2)
with col_hm:
    st.plotly_chart(plot_fewshot_category_heatmap(sub_ds, heat_cat, "image_auroc"), use_container_width=True)

with col_roc:
    if roc_npz_path.is_file():
        with np.load(roc_npz_path, allow_pickle=False) as loaded:
            entries = []
            for model_name in sorted(sub_ds["model"].unique().tolist()):
                prefix = f"{selected_ds}__{heat_cat}__{model_name}__k{int(roc_k)}"
                if f"{prefix}__fpr" in loaded.files:
                    entries.append(
                        {
                            "model": model_name,
                            "fpr": loaded[f"{prefix}__fpr"],
                            "tpr": loaded[f"{prefix}__tpr"],
                            "auroc": float(loaded[f"{prefix}__auroc"][0]),
                        }
                    )
        if entries:
            fig_roc = plot_roc_curves(entries, f"ROC Curves — {heat_cat} (k={roc_k})")
            st.pyplot(fig_roc, use_container_width=True)
        else:
            st.info("ROC curve arrays for this (category, k) combination were not recorded.")
    else:
        st.info("`results/fewshot/roc_curves.npz` not found yet.")

st.subheader("Few-Shot Evaluation Table")
st.dataframe(plot_df, use_container_width=True)
st.download_button(
    "Download Few-Shot CSV",
    data=plot_df.to_csv(index=False).encode("utf-8"),
    file_name=f"inspectx_fewshot_{selected_ds}.csv",
    mime="text/csv",
)
