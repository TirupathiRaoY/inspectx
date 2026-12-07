"""Prepare and verify MVTec AD and VisA using the installed Anomalib v2 API.

Run from any working directory with ``python prepare_data.py``. The first
successful preparation can download several gigabytes of data.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import yaml


PROJECT_DIR = Path(__file__).resolve().parent
MVTEC_CATEGORIES = (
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
VISA_CATEGORIES = (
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

MVTEC_URL = "https://www.mvtec.com/company/research/datasets/mvtec-ad"
VISA_URL = "https://github.com/amazon-science/spot-diff"


class PreparationError(RuntimeError):
    """Raised when a dataset cannot be prepared or verified."""


def detect_environment(configured: str = "auto") -> str:
    """Return ``kaggle``, ``colab``, or ``local``."""
    if configured != "auto":
        return configured
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/input").is_dir():
        return "kaggle"
    if os.getenv("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab"
    return "local"


def _resolve_path(value: str | Path, relative_to: Path = PROJECT_DIR) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (relative_to / path).resolve()


def _looks_like_mvtec(root: Path) -> bool:
    return any((root / category / "train" / "good").is_dir() for category in MVTEC_CATEGORIES)


def _looks_like_visa(root: Path) -> bool:
    processed = root / "visa_pytorch"
    if any((processed / category / "train" / "good").is_dir() for category in VISA_CATEGORIES):
        return True
    # The raw official archive contains split_csv/1cls.csv and category folders.
    return (root / "split_csv" / "1cls.csv").is_file() and any(
        (root / category).is_dir() for category in VISA_CATEGORIES
    )


def _candidate_roots(parent: Path) -> list[Path]:
    """Inspect a small, predictable number of levels in an input mount."""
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
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(candidates))


def _discover_input(dataset: str, env: str, preferred_root: Path) -> Path | None:
    looks_like = _looks_like_mvtec if dataset == "mvtec" else _looks_like_visa
    for candidate in _candidate_roots(preferred_root):
        if looks_like(candidate):
            return candidate.resolve()
    if env == "kaggle":
        search_roots = [Path("/kaggle/input")]
    elif env == "colab":
        search_roots = [Path("/content/datasets"), Path("/content")]
    else:
        search_roots = []
    for search_root in search_roots:
        for candidate in _candidate_roots(search_root):
            if looks_like(candidate):
                return candidate.resolve()
    return None


def resolve_dataset_paths(config: dict[str, Any], env: str) -> dict[str, Path]:
    """Resolve writable download defaults and optional read-only input paths."""
    configured_project = _resolve_path(config.get("project_root", "."))
    configured_root = config.get("dataset_root")
    if configured_root:
        dataset_root = _resolve_path(configured_root, configured_project)
    elif env == "kaggle":
        dataset_root = Path("/kaggle/working/inspectx/datasets")
    elif env == "colab":
        dataset_root = Path("/content/inspectx/datasets")
    else:
        dataset_root = configured_project / "datasets"

    paths: dict[str, Path] = {}
    for name, default_folder in (("mvtec", "MVTec"), ("visa", "Visa")):
        section = config.get("datasets", {}).get(name, {})
        explicit = section.get("path")
        if explicit:
            paths[name] = _resolve_path(explicit, configured_project)
            continue
        folder = section.get("folder", default_folder)
        direct_dataset_root = (
            bool(configured_root)
            and (
                (_looks_like_mvtec(dataset_root) if name == "mvtec" else _looks_like_visa(dataset_root))
            )
        )
        default_path = dataset_root if direct_dataset_root else (dataset_root / folder).resolve()
        paths[name] = _discover_input(name, env, default_path) or default_path
    return paths


def load_config(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
    except OSError as exc:
        raise PreparationError(f"Could not read config file: {path}\n{exc}") from exc
    if not isinstance(config, dict):
        raise PreparationError(f"Expected a YAML mapping in {path}.")
    return config


def _has_dataset_material(name: str, root: Path) -> bool:
    """Recognize extracted data so preparation never overwrites an existing set."""
    if name == "mvtec":
        return any((root / category).is_dir() for category in MVTEC_CATEGORIES)
    return (
        (root / "visa_pytorch").is_dir()
        or (root / "split_csv" / "1cls.csv").is_file()
        or any((root / category).is_dir() for category in VISA_CATEGORIES)
    )


def _manual_instructions(name: str, root: Path, reason: str) -> str:
    if name == "mvtec":
        source = (
            "MVTec AD: "
            f"{MVTEC_URL}\n"
            "Kaggle: use Add Data and point datasets.mvtec.path to the extracted "
            "dataset root under /kaggle/input."
        )
        layout = (
            "Expected root layout: <root>/<category>/{train/good, test/good, "
            "test/<defect>, ground_truth/<defect>}."
        )
    else:
        source = (
            "VisA: Amazon Science spot-diff repository and dataset instructions: "
            f"{VISA_URL}\n"
            "Kaggle: use Add Data and point datasets.visa.path to a prepared "
            "VisA root under /kaggle/input."
        )
        layout = (
            "Expected root layout: <root>/visa_pytorch/<category>/{train/good, "
            "test/good, test/bad, ground_truth/bad}; Anomalib can also process "
            "the official raw archive when it is writable."
        )
    return (
        f"\n{reason}\n{source}\n{layout}\n"
        f"Set datasets.{name}.path in config.yaml to the dataset root, or set "
        "dataset_root to a folder containing the configured MVTec and Visa folders."
    )


def _make_datamodule(name: str, root: Path, category: str, config: dict[str, Any]):
    # Public v2 API names in the installed Anomalib version (verified locally).
    from anomalib.data import MVTecAD, Visa

    common = {
        "root": str(root),
        "category": category,
        "train_batch_size": int(config.get("train_batch_size", 32)),
        "eval_batch_size": int(config.get("eval_batch_size", 32)),
        "num_workers": int(config.get("num_workers", 4)),
        "seed": int(config.get("seed", 42)),
    }
    return MVTecAD(**common) if name == "mvtec" else Visa(**common)


def _verify_category(name: str, root: Path, category: str, config: dict[str, Any]) -> tuple[int, int]:
    datamodule = _make_datamodule(name, root, category, config)
    datamodule.setup()
    train = datamodule.train_data.samples
    test = datamodule.test_data.samples

    train_count = len(train)
    test_count = len(test)
    if not train_count:
        raise PreparationError(f"{name}/{category}: no training images were found.")
    if not test_count:
        raise PreparationError(f"{name}/{category}: no test images were found.")

    if "label_index" not in train or "label_index" not in test:
        raise PreparationError(f"{name}/{category}: Anomalib did not return image labels.")
    if not (train["label_index"] == 0).all():
        raise PreparationError(
            f"{name}/{category}: training data must contain only train/good images."
        )

    anomalous = test[test["label_index"] == 1]
    normal = test[test["label_index"] == 0]
    if anomalous.empty or normal.empty:
        raise PreparationError(
            f"{name}/{category}: expected test/good and at least one test defect image; "
            f"found good={len(normal)}, defect={len(anomalous)}."
        )
    if "mask_path" not in anomalous:
        raise PreparationError(f"{name}/{category}: defect samples have no mask_path column.")

    missing_masks = [
        str(image_path)
        for image_path, mask_path in zip(anomalous["image_path"], anomalous["mask_path"], strict=True)
        if mask_path is None or str(mask_path).strip().lower() in {"", "none", "nan"}
        or not Path(str(mask_path)).is_file()
    ]
    if missing_masks:
        sample = "\n  ".join(missing_masks[:5])
        raise PreparationError(
            f"{name}/{category}: {len(missing_masks)} defect image(s) have missing ground-truth "
            f"masks. Example image paths:\n  {sample}"
        )
    return train_count, test_count


def prepare_and_verify(config: dict[str, Any], env: str, paths: dict[str, Path]) -> None:
    datasets = (("mvtec", MVTEC_CATEGORIES), ("visa", VISA_CATEGORIES))
    for name, categories in datasets:
        root = paths[name]
        print(f"\n=== {name.upper()} ===\nDataset root: {root}")
        already_present = _has_dataset_material(name, root)
        if already_present:
            print("Existing dataset files detected; skipping Anomalib download.")
        else:
            try:
                root.mkdir(parents=True, exist_ok=True)
                # prepare_data() performs the download/extraction (and VisA's
                # official train/test conversion) only when files are absent.
                _make_datamodule(name, root, categories[0], config).prepare_data()
            except Exception as exc:  # upstream downloaders expose several exception types
                raise PreparationError(
                    _manual_instructions(
                        name,
                        root,
                        f"Anomalib {get_anomalib_version()} could not prepare the dataset: "
                        f"{type(exc).__name__}: {exc}",
                    )
                ) from exc

        failures: list[str] = []
        for category in categories:
            try:
                train_count, test_count = _verify_category(name, root, category, config)
                print(f"{category:12s} train={train_count:5d}  test={test_count:5d}  masks=OK")
            except Exception as exc:
                failures.append(f"{category}: {exc}")
        if failures:
            details = "\n".join(f"  - {failure}" for failure in failures)
            raise PreparationError(
                f"{name.upper()} verification failed for {len(failures)} of {len(categories)} "
                f"categories:\n{details}"
                + _manual_instructions(name, root, "Correct the dataset layout or mask files, then rerun.")
            )


def get_anomalib_version() -> str:
    try:
        import anomalib

        return anomalib.__version__
    except (ImportError, AttributeError):
        return "unknown Anomalib v2.x"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_DIR / "config.yaml",
        help="Path to config.yaml (default: beside this script).",
    )
    parser.add_argument(
        "--environment",
        choices=("auto", "kaggle", "colab", "local"),
        help="Override environment detection for this run.",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config.resolve())
        env = detect_environment(args.environment or config.get("environment", "auto"))
        paths = resolve_dataset_paths(config, env)
        print(f"InspectX data setup | Anomalib {get_anomalib_version()} | environment={env}")
        prepare_and_verify(config, env, paths)
    except PreparationError as exc:
        print(f"\nDATA PREPARATION FAILED\n{exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(
            "Anomalib is unavailable. Activate the InspectX environment and install "
            "requirements.txt before preparing data.\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        return 2
    print("\nBoth datasets passed category, split, and mask verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
