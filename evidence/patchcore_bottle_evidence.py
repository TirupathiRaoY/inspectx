"""Fit, save, reload, and demonstrate a CPU PatchCore model on MVTec bottles."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.inference import InspectionResult, inspect_with_fewshot_model
from core.models import PatchCoreBank, load_saved_fewshot_model
from core.utils import load_rgb_image, set_seed

DATA_ROOT = ROOT / "datasets" / "MVTec" / "bottle"
EVIDENCE_DIR = ROOT / "evidence"
CHECKPOINT = ROOT / "results" / "evidence" / "PatchCore_bottle_cpu.pt"
IMAGE_SIZE = 256
TRAIN_COUNT = 20
HOLDOUT_COUNT = 5
SEED = 42
THRESHOLD = 0.50


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _write_comparison(path: Path, result: InspectionResult, title: str, source: Path) -> None:
    original = result.original_rgb
    heatmap = cv2.applyColorMap(
        np.clip(result.anomaly_map_norm * 255.0, 0, 255).astype(np.uint8),
        cv2.COLORMAP_INFERNO,
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    height, width = original.shape[:2]
    header_height = 92
    canvas = np.zeros((height + header_height, width * 2, 3), dtype=np.uint8)
    canvas[header_height:, :width] = original
    canvas[header_height:, width:] = heatmap
    cv2.putText(canvas, "Original", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(
        canvas,
        "Calibrated anomaly heatmap",
        (width + 16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        canvas,
        f"{title} | raw score: {result.raw_score:.6f} | normalized: "
        f"{result.normalized_score:.4f} | {'PASS' if result.passed else 'FAIL'}",
        (16, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write evidence image: {path}")
    print(f"Evidence image: {_relative(path)}")
    print(f"  input: {_relative(source)}")


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")

    train_paths = sorted((DATA_ROOT / "train" / "good").glob("*.png"))
    if len(train_paths) < TRAIN_COUNT + HOLDOUT_COUNT:
        raise FileNotFoundError(
            f"Need at least {TRAIN_COUNT + HOLDOUT_COUNT} images in "
            f"{DATA_ROOT / 'train' / 'good'}; found {len(train_paths)}."
        )
    fit_paths = train_paths[:TRAIN_COUNT]
    holdout_paths = train_paths[TRAIN_COUNT : TRAIN_COUNT + HOLDOUT_COUNT]
    test_paths = {
        "good": DATA_ROOT / "test" / "good" / "000.png",
        "defective": DATA_ROOT / "test" / "broken_large" / "000.png",
    }
    for path in test_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required bottle test image not found: {path}")

    print("InspectX PatchCore bottle evidence")
    print(f"Runtime: Python {sys.version.split()[0]}, PyTorch {torch.__version__}")
    print(f"Device: {device}; CPU threads: {torch.get_num_threads()}")
    print(
        f"Fit images: {len(fit_paths)} from MVTec bottle/train/good "
        f"({fit_paths[0].name}..{fit_paths[-1].name})"
    )
    print(
        f"Calibration holdout: {len(holdout_paths)} from bottle/train/good "
        f"({holdout_paths[0].name}..{holdout_paths[-1].name})"
    )
    print(
        f"Config: image_size={IMAGE_SIZE}, coreset_ratio=0.1, "
        f"num_neighbors=9, seed={SEED}, threshold={THRESHOLD:.2f}"
    )
    model = PatchCoreBank(
        image_size=IMAGE_SIZE,
        coreset_ratio=0.1,
        num_neighbors=9,
        seed=SEED,
        device=device,
    )

    def report_progress(fraction: float, message: str) -> None:
        print(f"  {message}")

    model.fit(
        [load_rgb_image(path) for path in fit_paths],
        holdout_images=[load_rgb_image(path) for path in holdout_paths],
        progress_cb=report_progress,
    )
    metadata = {
        "dataset": "MVTec AD bottle",
        "device": "cpu",
        "train_split": "train/good",
        "train_files": [_relative(path) for path in fit_paths],
        "holdout_files": [_relative(path) for path in holdout_paths],
    }
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    model.save(CHECKPOINT, metadata=metadata)
    print(f"Saved checkpoint: {_relative(CHECKPOINT)} ({CHECKPOINT.stat().st_size:,} bytes)")
    print(f"Memory bank: {tuple(model.memory_bank.shape)}")

    restored, restored_metadata = load_saved_fewshot_model(CHECKPOINT, device=device)
    if not isinstance(restored, PatchCoreBank):
        raise TypeError("Saved checkpoint did not reload as a PatchCoreBank.")
    if restored.calibration is None:
        raise RuntimeError("Reloaded PatchCore checkpoint has no calibration data.")
    print(f"Normal holdout calibration p99: {restored.calibration['p99']:.6f}")
    print(
        f"Reloaded checkpoint: {_relative(CHECKPOINT)} "
        f"(training images: {len(restored_metadata['train_files'])})"
    )

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    outcomes: dict[str, dict[str, Any]] = {}
    for label, image_path in test_paths.items():
        result = inspect_with_fewshot_model(restored, image_path, threshold=THRESHOLD)
        comparison_path = EVIDENCE_DIR / f"patchcore_bottle_{label}.png"
        _write_comparison(comparison_path, result, label.title(), image_path)
        outcomes[label] = {
            "input": _relative(image_path),
            "comparison": _relative(comparison_path),
            "raw_anomaly_score": result.raw_score,
            "normalized_score": result.normalized_score,
            "threshold": result.threshold,
            "decision": "PASS" if result.passed else "FAIL",
            "inference_ms": result.inference_ms,
            "bounding_boxes": result.bboxes,
        }
        print(
            f"{label.upper()}: raw_score={result.raw_score:.6f}, "
            f"normalized_score={result.normalized_score:.6f}, "
            f"decision={outcomes[label]['decision']}, "
            f"inference_ms={result.inference_ms:.1f}"
        )

    report = {
        "model": "PatchCore",
        "checkpoint": _relative(CHECKPOINT),
        "device": "cpu",
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "image_size": IMAGE_SIZE,
        "coreset_ratio": 0.1,
        "num_neighbors": 9,
        "seed": SEED,
        "train_files": metadata["train_files"],
        "holdout_files": metadata["holdout_files"],
        "calibration": {
            key: restored.calibration[key]
            for key in ("p50", "p95", "p99", "scale")
        },
        "results": outcomes,
    }
    report_path = EVIDENCE_DIR / "patchcore_bottle_run.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Run report: {_relative(report_path)}")


if __name__ == "__main__":
    main()
