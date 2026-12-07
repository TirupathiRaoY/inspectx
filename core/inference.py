"""Unified inference, heatmap overlay, bounding-box extraction, and checkpoint helpers."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from core.models import load_saved_fewshot_model
from core.utils import (
    get_device,
    load_rgb_image,
    normalize_map,
    normalize_score,
    preprocess_image_tensor,
)


@dataclass
class InspectionResult:
    """Structured output for single-image defect inspection."""

    model_label: str
    raw_score: float
    normalized_score: float
    threshold: float
    passed: bool
    inference_ms: float
    original_rgb: np.ndarray
    anomaly_map_norm: np.ndarray
    heatmap_overlay: np.ndarray
    binary_mask: np.ndarray
    annotated_image: np.ndarray
    bboxes: list[tuple[int, int, int, int]]


def render_explainability(
    image_rgb: np.ndarray,
    raw_score: float,
    anomaly_map: np.ndarray,
    calibration: dict[str, Any] | None,
    threshold: float,
    model_label: str,
    inference_ms: float,
) -> InspectionResult:
    """Normalize scores, build heatmap overlay, threshold binary mask, and draw bounding boxes."""
    h, w = image_rgb.shape[:2]
    amap_resized = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    norm_score = normalize_score(raw_score, calibration)
    norm_map = normalize_map(amap_resized, calibration)

    # Heatmap overlay using perceptually clear INFERNO colormap.
    heat_u8 = np.clip(norm_map * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 0.55, heat_rgb, 0.45, 0.0)

    # Binary defect mask + morphological cleanup + bounding boxes.
    mask = (norm_map >= float(threshold)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(16, int(0.0005 * h * w))
    bboxes: list[tuple[int, int, int, int]] = []
    annotated = overlay.copy()
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        bboxes.append((int(x), int(y), int(bw), int(bh)))
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (255, 68, 68), 2)

    passed = norm_score < float(threshold)
    status_text = f"{'PASS' if passed else 'FAIL'}  score={norm_score:.3f}"
    badge_color = (16, 185, 129) if passed else (239, 68, 68)
    cv2.rectangle(annotated, (8, 8), (min(w - 8, 250), 38), (15, 23, 42), -1)
    cv2.rectangle(annotated, (8, 8), (min(w - 8, 250), 38), badge_color, 2)
    cv2.putText(
        annotated,
        status_text,
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        badge_color,
        2,
        cv2.LINE_AA,
    )

    return InspectionResult(
        model_label=model_label,
        raw_score=float(raw_score),
        normalized_score=float(norm_score),
        threshold=float(threshold),
        passed=bool(passed),
        inference_ms=float(inference_ms),
        original_rgb=image_rgb,
        anomaly_map_norm=norm_map,
        heatmap_overlay=overlay,
        binary_mask=mask,
        annotated_image=annotated,
        bboxes=bboxes,
    )


def inspect_with_fewshot_model(
    model,
    image_source,
    threshold: float = 0.50,
) -> InspectionResult:
    """Run timed inference with a fitted PatchCoreBank, PaDiMBank, or AnomalyDINOBank."""
    image_rgb = load_rgb_image(image_source)
    t0 = time.perf_counter()
    raw_score, amap = model.predict_raw(image_rgb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return render_explainability(
        image_rgb=image_rgb,
        raw_score=raw_score,
        anomaly_map=amap,
        calibration=getattr(model, "calibration", None),
        threshold=threshold,
        model_label=getattr(model, "model_name", "FewShotModel"),
        inference_ms=elapsed_ms,
    )


class AnomalibCheckpointRunner:
    """Thin wrapper for running single-image inference from a saved Dinomaly/EfficientAd checkpoint."""

    def __init__(self, ckpt_path: Path, model_type: str = "dinomaly", device: torch.device | None = None):
        from anomalib.models import Dinomaly, EfficientAd

        self.ckpt_path = Path(ckpt_path)
        self.model_type = model_type.lower()
        self.device = device or get_device()
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_path}")

        cls = Dinomaly if self.model_type == "dinomaly" else EfficientAd
        self.module = cls.load_from_checkpoint(str(self.ckpt_path), map_location=self.device)
        self.module.eval().to(self.device)

        cal_path = self.ckpt_path.with_suffix(".calibration.json")
        self.calibration: dict[str, Any] | None = None
        if cal_path.is_file():
            with cal_path.open(encoding="utf-8") as stream:
                self.calibration = json.load(stream)

    @torch.inference_mode()
    def predict_raw(self, image_rgb: np.ndarray) -> tuple[float, np.ndarray]:
        img_float = torch.from_numpy(image_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        img_float = img_float.to(self.device)
        if getattr(self.module, "pre_processor", None) is not None:
            processed = self.module.pre_processor(img_float)
        else:
            processed = preprocess_image_tensor(image_rgb, 392 if self.model_type == "dinomaly" else 256).to(
                self.device
            )
        out = self.module.model(processed)
        amap_tensor = getattr(out, "anomaly_map", None)
        if amap_tensor is None and isinstance(out, dict):
            amap_tensor = out.get("anomaly_map")
        if amap_tensor is None:
            raise RuntimeError("Loaded Anomalib checkpoint did not return an anomaly_map tensor.")
        amap_up = F.interpolate(
            amap_tensor.float(),
            size=image_rgb.shape[:2],
            mode="bilinear",
            align_corners=False,
        )
        amap = amap_up.squeeze().detach().cpu().numpy()
        pred_score = getattr(out, "pred_score", None)
        if pred_score is None and isinstance(out, dict):
            pred_score = out.get("pred_score")
        raw_score = float(pred_score.squeeze().detach().cpu().item()) if pred_score is not None else float(np.max(amap))
        return raw_score, amap

    def inspect(self, image_source, threshold: float = 0.50) -> InspectionResult:
        image_rgb = load_rgb_image(image_source)
        t0 = time.perf_counter()
        raw_score, amap = self.predict_raw(image_rgb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return render_explainability(
            image_rgb=image_rgb,
            raw_score=raw_score,
            anomaly_map=amap,
            calibration=self.calibration,
            threshold=threshold,
            model_label=self.model_type.upper(),
            inference_ms=elapsed_ms,
        )


def custom_models_dir(results_dir: Path) -> Path:
    path = results_dir / "custom_models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_product_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "custom_product"


def save_custom_model(
    model,
    results_dir: Path,
    product_name: str,
    n_train: int,
    n_holdout: int,
) -> Path:
    """Persist a custom product memory-bank model and return its file path."""
    safe_name = sanitize_product_name(product_name)
    out_path = custom_models_dir(results_dir) / f"{safe_name}__{model.model_name.lower()}.pt"
    metadata = {
        "product_name": product_name.strip() or safe_name,
        "model_name": model.model_name,
        "n_train": int(n_train),
        "n_holdout": int(n_holdout),
    }
    return model.save(out_path, metadata=metadata)


def list_custom_models(results_dir: Path) -> list[Path]:
    directory = custom_models_dir(results_dir)
    return sorted(directory.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def load_custom_model(path: str | Path, device: torch.device | None = None):
    return load_saved_fewshot_model(path, device=device)


def discover_large_checkpoints(results_dir: Path) -> list[dict[str, Any]]:
    """Find saved Dinomaly / EfficientAd checkpoints under results/large/checkpoints."""
    ckpt_root = results_dir / "large" / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for ckpt in sorted(ckpt_root.rglob("*.ckpt")):
        parts = ckpt.relative_to(ckpt_root).parts
        dataset = parts[0] if len(parts) >= 2 else "unknown"
        model_type = "efficientad" if "efficientad" in ckpt.stem.lower() else "dinomaly"
        found.append(
            {
                "dataset": dataset,
                "model_type": model_type,
                "path": ckpt,
                "label": f"{dataset.upper()} ({model_type.title()}) - {ckpt.name}",
            }
        )
    return found
