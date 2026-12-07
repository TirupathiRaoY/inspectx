"""Shared Streamlit styling, path bootstrap, and cached resource/data loaders."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.inference import AnomalibCheckpointRunner, load_custom_model
from core.utils import (
    configure_cache_env,
    detect_environment,
    get_device,
    load_config,
    resolve_dataset_paths,
    resolve_results_dir,
)


def inject_industrial_css() -> None:
    """Apply clean dark industrial styling across all InspectX pages."""
    st.markdown(
        """
        <style>
        .ix-card {
            background: #161B22;
            border: 1px solid #262E3D;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .ix-badge-pass {
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            color: #10B981;
            border: 1px solid #10B981;
            border-radius: 6px;
            padding: 0.2rem 0.65rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .ix-badge-fail {
            display: inline-block;
            background: rgba(239, 68, 68, 0.16);
            color: #EF4444;
            border: 1px solid #EF4444;
            border-radius: 6px;
            padding: 0.2rem 0.65rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .ix-accent {
            color: #F59E0B;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=15)
def get_app_context() -> dict:
    """Load config, resolved paths, and active environment."""
    config = load_config(PROJECT_ROOT / "config.yaml")
    configure_cache_env(config)
    env = detect_environment(config.get("environment", "auto"))
    dataset_paths = resolve_dataset_paths(config, env)
    results_dir = resolve_results_dir(config)
    return {
        "config": config,
        "env": env,
        "dataset_paths": {k: str(v) for k, v in dataset_paths.items()},
        "results_dir": str(results_dir),
    }


@st.cache_data(ttl=10)
def load_csv_cached(csv_path: str) -> pd.DataFrame | None:
    """Read a CSV artifact safely; return None if missing or empty."""
    path = Path(csv_path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path)
    return None if df.empty else df


@st.cache_resource
def load_custom_model_cached(model_path: str):
    """Cache fitted custom product memory-bank models across interactions."""
    return load_custom_model(model_path, device=get_device())


@st.cache_resource
def load_checkpoint_runner_cached(ckpt_path: str, model_type: str):
    """Cache large Anomalib checkpoint runners across single-image inspections."""
    return AnomalibCheckpointRunner(Path(ckpt_path), model_type=model_type, device=get_device())
