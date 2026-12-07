"""Shared configuration, environment, image preprocessing, and calibration utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

VISA_CATEGORIES: tuple[str, ...] = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def detect_environment(configured: str = "auto") -> str:
    """Return 'kaggle', 'colab', or 'local'."""
    if configured != "auto":
        return configured
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/input").is_dir():
        return "kaggle"
    if os.getenv("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab"
    return "local"


def resolve_path(value: str | Path, relative_to: Path = PROJECT_DIR) -> Path:
    """Resolve an absolute or project-relative path."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (relative_to / path).resolve()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load InspectX configuration from YAML."""
    cfg_path = resolve_path(path or (PROJECT_DIR / "config.yaml"))
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return config


def configure_cache_env(config: dict[str, Any] | None = None) -> Path | None:
    """Direct Torch/HuggingFace caches away from low-space C: drive when available."""
    explicit = (config or {}).get("cache_dir")
    cache_root: Path | None = None
    if explicit:
        cache_root = resolve_path(explicit)
    elif Path("D:/inspectx").is_dir():
        cache_root = Path("D:/inspectx/cache")

    if cache_root is not None:
        hf_dir = cache_root / "huggingface"
        torch_dir = cache_root / "torch"
        try:
            hf_dir.mkdir(parents=True, exist_ok=True)
            torch_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(hf_dir))
            os.environ.setdefault("TORCH_HOME", str(torch_dir))
        except OSError:
            pass
    return cache_root


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA, MPS, or CPU automatically."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_gpu_vram_gb() -> float:
    """Return available CUDA device VRAM in GB, or 0.0 on CPU."""
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory) / (1024.0**3)


def set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _looks_like_mvtec(root: Path) -> bool:
    return any((root / cat / "train" / "good").is_dir() for cat in MVTEC_CATEGORIES)


def _looks_like_visa(root: Path) -> bool:
    processed = root / "visa_pytorch"
    if any((processed / cat / "train" / "good").is_dir() for cat in VISA_CATEGORIES):
        return True
    return (root / "split_csv" / "1cls.csv").is_file() and any(
        (root / cat).is_dir() for cat in VISA_CATEGORIES
    )


def _candidate_roots(parent: Path) -> list[Path]:
    if not parent.is_dir():
        return []
    candidates = [parent]
    try:
        children = [entry for entry in parent.iterdir() if entry.is_dir()]
    except OSError:
        return candidates
    candidates.extend(children)
    for child in children:
        try:
            candidates.extend(entry for entry in child.iterdir() if entry.is_dir())
        except OSError:
            continue
    return list(dict.fromkeys(candidates))


def _discover_input(dataset: str, env: str, preferred_root: Path) -> Path | None:
    looks_like = _looks_like_mvtec if dataset == "mvtec" else _looks_like_visa
    for candidate in _candidate_roots(preferred_root):
        if looks_like(candidate):
            return candidate.resolve()
    search_roots = (
        [Path("/kaggle/input")]
        if env == "kaggle"
        else ([Path("/content/datasets"), Path("/content")] if env == "colab" else [])
    )
    for search_root in search_roots:
        for candidate in _candidate_roots(search_root):
            if looks_like(candidate):
                return candidate.resolve()
    return None


def resolve_dataset_paths(config: dict[str, Any], env: str | None = None) -> dict[str, Path]:
    """Resolve MVTec AD and VisA roots across local, Kaggle, and Colab environments."""
    active_env = env or detect_environment(config.get("environment", "auto"))
    project_root = resolve_path(config.get("project_root", "."))
    configured_root = config.get("dataset_root")
    if configured_root:
        dataset_root = resolve_path(configured_root, project_root)
    elif active_env == "kaggle":
        dataset_root = Path("/kaggle/working/inspectx/datasets")
    elif active_env == "colab":
        dataset_root = Path("/content/inspectx/datasets")
    else:
        dataset_root = project_root / "datasets"

    paths: dict[str, Path] = {}
    for name, default_folder in (("mvtec", "MVTec"), ("visa", "Visa")):
        section = config.get("datasets", {}).get(name, {})
        explicit = section.get("path")
        if explicit:
            paths[name] = resolve_path(explicit, project_root)
            continue
        folder = section.get("folder", default_folder)
        direct_dataset_root = bool(configured_root) and (
            _looks_like_mvtec(dataset_root) if name == "mvtec" else _looks_like_visa(dataset_root)
        )
        default_path = dataset_root if direct_dataset_root else (dataset_root / folder).resolve()
        paths[name] = _discover_input(name, active_env, default_path) or default_path
    return paths


def resolve_results_dir(config: dict[str, Any]) -> Path:
    """Resolve the output directory for checkpoints, metrics, and saved custom models."""
    project_root = resolve_path(config.get("project_root", "."))
    return resolve_path(config.get("results_dir", "results"), project_root)


def get_categories(dataset: str) -> tuple[str, ...]:
    """Return canonical category tuple for 'mvtec' or 'visa'."""
    key = dataset.lower()
    if key == "mvtec":
        return MVTEC_CATEGORIES
    if key == "visa":
        return VISA_CATEGORIES
    raise ValueError(f"Unsupported dataset '{dataset}'. Expected 'mvtec' or 'visa'.")


def load_rgb_image(source: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image into an RGB uint8 NumPy array of shape (H, W, 3)."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return arr.astype(np.uint8)
    if isinstance(source, Image.Image):
        return np.asarray(source.convert("RGB"), dtype=np.uint8)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def preprocess_image_tensor(
    image_rgb: np.ndarray,
    image_size: int | tuple[int, int] = 256,
) -> torch.Tensor:
    """Resize an RGB uint8 image and convert to ImageNet-normalized tensor (1, 3, H, W)."""
    target = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
    resized = cv2.resize(image_rgb, (target[1], target[0]), interpolation=cv2.INTER_CUBIC)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def fit_calibration(normal_scores: np.ndarray | list[float]) -> dict[str, Any]:
    """Compute normal score statistics so a single threshold slider works across models."""
    scores = np.asarray(normal_scores, dtype=np.float64).ravel()
    if scores.size == 0:
        raise ValueError("Cannot calibrate with zero normal scores.")
    p50 = float(np.percentile(scores, 50))
    p95 = float(np.percentile(scores, 95))
    p99 = float(np.percentile(scores, 99))
    std = float(np.std(scores))
    mean = float(np.mean(scores))
    scale = max(p99 - p50, std, abs(p50) * 0.05, 1e-4)
    return {
        "mean": mean,
        "std": std,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "scale": float(scale),
        "samples": scores.astype(np.float32).tolist(),
    }


def normalize_score(raw_score: float, calibration: dict[str, Any] | None) -> float:
    """Map raw anomaly score into [0, 1] where the calibrated 99th percentile equals 0.50."""
    if not calibration:
        return float(1.0 / (1.0 + np.exp(-float(raw_score))))
    p99 = float(calibration["p99"])
    scale = max(float(calibration.get("scale", 1.0)), 1e-4)
    z = np.clip((float(raw_score) - p99) / scale, -20.0, 20.0)
    return float(1.0 / (1.0 + np.exp(-z)))


def normalize_map(anomaly_map: np.ndarray, calibration: dict[str, Any] | None) -> np.ndarray:
    """Normalize a 2D pixel anomaly map into [0, 1] consistently with image calibration."""
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if not calibration:
        lo, hi = float(amap.min()), float(amap.max())
        return (amap - lo) / (hi - lo + 1e-6)
    p99 = float(calibration["p99"])
    scale = max(float(calibration.get("scale", 1.0)), 1e-4)
    z = np.clip((amap - p99) / scale, -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def build_category_datamodule(
    dataset: str,
    root: Path,
    category: str,
    config: dict[str, Any],
    train_augmentations=None,
    eval_augmentations=None,
):
    """Instantiate an Anomalib v2.8 datamodule for MVTec AD or VisA."""
    from anomalib.data import MVTecAD, Visa

    kwargs = {
        "root": str(root),
        "category": category,
        "train_batch_size": int(config.get("train_batch_size", 32)),
        "eval_batch_size": int(config.get("eval_batch_size", 32)),
        "num_workers": int(config.get("num_workers", 4)),
        "seed": int(config.get("seed", 42)),
        "train_augmentations": train_augmentations,
        "val_augmentations": eval_augmentations,
        "test_augmentations": eval_augmentations,
    }
    key = dataset.lower()
    if key == "mvtec":
        return MVTecAD(**kwargs)
    if key == "visa":
        return Visa(**kwargs)
    raise ValueError(f"Unsupported dataset '{dataset}'.")
