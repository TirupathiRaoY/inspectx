"""InspectX core package for industrial few-shot and large-scale anomaly detection."""

from core.utils import (
    MVTEC_CATEGORIES,
    VISA_CATEGORIES,
    configure_cache_env,
    detect_environment,
    get_device,
    load_config,
    resolve_dataset_paths,
    resolve_results_dir,
)

# Ensure HF_HOME / TORCH_HOME are set before any downstream module imports timm/huggingface_hub.
configure_cache_env()

__all__ = [
    "MVTEC_CATEGORIES",
    "VISA_CATEGORIES",
    "configure_cache_env",
    "detect_environment",
    "get_device",
    "load_config",
    "resolve_dataset_paths",
    "resolve_results_dir",
]
