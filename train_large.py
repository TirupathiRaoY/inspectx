"""Pipeline 1: Large-dataset training (multi-class Dinomaly with EfficientAD fallback)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from core.utils import (
    build_category_datamodule,
    configure_cache_env,
    detect_environment,
    fit_calibration,
    get_categories,
    get_device,
    get_gpu_vram_gb,
    load_config,
    resolve_dataset_paths,
    resolve_results_dir,
    set_seed,
)


def _select_model_type(requested: str, min_vram_gb: float) -> str:
    req = requested.strip().lower()
    if req in {"dinomaly", "efficientad"}:
        return req
    if torch.cuda.is_available():
        vram = get_gpu_vram_gb()
        if vram < min_vram_gb:
            print(f"[train_large] GPU VRAM ({vram:.1f} GB) < {min_vram_gb:.1f} GB; falling back to EfficientAD.")
            return "efficientad"
    return "dinomaly"


def _build_evaluator():
    from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score

    return Evaluator(
        test_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
            AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_", strict=False),
        ],
        compute_on_cpu=True,
    )


def _build_multiclass_datamodule(
    dataset: str,
    root: Path,
    categories: list[str],
    config: dict[str, Any],
):
    from anomalib.data.datamodules.base.image import AnomalibDataModule

    per_cat_dms: dict[str, Any] = {}
    train_frames: list[pd.DataFrame] = []
    val_frames: list[pd.DataFrame] = []

    for cat in categories:
        dm = build_category_datamodule(dataset, root, cat, config)
        dm.setup()
        per_cat_dms[cat] = dm
        train_frames.append(dm.train_data.samples)
        val_frames.append(dm.val_data.samples)

    first_dm = per_cat_dms[categories[0]]
    combined_train = copy.deepcopy(first_dm.train_data)
    combined_train.samples = pd.concat(train_frames, ignore_index=True)

    combined_val = copy.deepcopy(first_dm.val_data)
    combined_val.samples = pd.concat(val_frames, ignore_index=True)

    class _MultiCatDataModule(AnomalibDataModule):
        def _setup(self, _stage=None) -> None:
            return None

    multi_dm = _MultiCatDataModule(
        train_batch_size=int(config.get("train_batch_size", 32)),
        eval_batch_size=int(config.get("eval_batch_size", 32)),
        num_workers=int(config.get("num_workers", 4)),
        seed=int(config.get("seed", 42)),
    )
    multi_dm.train_data = combined_train
    multi_dm.val_data = combined_val
    multi_dm.test_data = combined_val
    multi_dm._is_setup = True
    return multi_dm, per_cat_dms


def _instantiate_dinomaly(config: dict[str, Any]):
    from anomalib.models import Dinomaly

    lt = config.get("large_training", {})
    img_sz = int(lt.get("dinomaly_image_size", 448))
    crop_sz = int(lt.get("dinomaly_crop_size", 392))
    pre_proc = Dinomaly.configure_pre_processor(image_size=(img_sz, img_sz), crop_size=crop_sz)
    return Dinomaly(
        encoder_name=str(lt.get("dinomaly_encoder", "vit_base_patch14_reg4_dinov2")),
        bottleneck_dropout=float(lt.get("dinomaly_bottleneck_dropout", 0.2)),
        decoder_depth=int(lt.get("dinomaly_decoder_depth", 8)),
        use_context_recentering=bool(lt.get("use_context_recentering", True)),
        pre_processor=pre_proc,
        evaluator=_build_evaluator(),
        visualizer=False,
    )


def _instantiate_efficientad(config: dict[str, Any]):
    from anomalib.models import EfficientAd

    lt = config.get("large_training", {})
    return EfficientAd(
        model_size=str(lt.get("efficientad_model_size", "small")),
        evaluator=_build_evaluator(),
        visualizer=False,
    )


def _save_gallery_samples(
    model,
    cat_dm,
    dataset: str,
    category: str,
    gallery_root: Path,
    device: torch.device,
    max_samples: int = 2,
) -> list[dict[str, Any]]:
    """Save original, ground-truth mask, and predicted anomaly map triplets for Streamlit Page 2."""
    samples_df = cat_dm.test_data.samples
    anomalous = samples_df[samples_df["label_index"] == 1].head(max_samples)
    if anomalous.empty:
        return []

    out_dir = gallery_root / dataset / category
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_rows: list[dict[str, Any]] = []

    model.eval().to(device)
    with torch.inference_mode():
        for idx, (_, row) in enumerate(anomalous.iterrows()):
            img_path = Path(str(row["image_path"]))
            mask_path = Path(str(row["mask_path"])) if pd.notna(row.get("mask_path")) else None

            orig_bgr = cv2.imread(str(img_path))
            if orig_bgr is None:
                continue
            orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
            h, w = orig_rgb.shape[:2]
            tensor = torch.from_numpy(orig_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            proc = model.pre_processor(tensor) if getattr(model, "pre_processor", None) else tensor
            out = model.model(proc)
            amap_t = out.anomaly_map if hasattr(out, "anomaly_map") else out["anomaly_map"]
            amap_up = F.interpolate(amap_t.float(), size=(h, w), mode="bilinear", align_corners=False)
            amap = amap_up.squeeze().detach().cpu().numpy()

            lo, hi = float(np.min(amap)), float(np.max(amap))
            amap_norm = (amap - lo) / (hi - lo + 1e-6)
            pred_score = float(out.pred_score.squeeze().item()) if hasattr(out, "pred_score") else float(hi)

            orig_out = out_dir / f"sample_{idx}_orig.png"
            gt_out = out_dir / f"sample_{idx}_gt.png"
            pred_out = out_dir / f"sample_{idx}_pred.png"

            cv2.imwrite(str(orig_out), orig_bgr)
            if mask_path and mask_path.is_file():
                gt_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if gt_img is not None:
                    cv2.imwrite(str(gt_out), gt_img)
            heat_u8 = np.clip(amap_norm * 255.0, 0, 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
            overlay_bgr = cv2.addWeighted(orig_bgr, 0.5, heat_bgr, 0.5, 0.0)
            cv2.imwrite(str(pred_out), overlay_bgr)

            saved_rows.append(
                {
                    "dataset": dataset,
                    "category": category,
                    "sample_id": idx,
                    "pred_score": pred_score,
                    "orig_path": str(orig_out),
                    "gt_path": str(gt_out) if gt_out.is_file() else "",
                    "pred_path": str(pred_out),
                }
            )
    return saved_rows


def _measure_inference_and_calibration(
    model,
    cat_dm,
    device: torch.device,
) -> tuple[float, list[float]]:
    """Measure per-image inference latency (ms) and collect normal calibration scores."""
    model.eval().to(device)
    loader = cat_dm.test_dataloader()
    total_images = 0
    elapsed_s = 0.0
    normal_scores: list[float] = []

    with torch.inference_mode():
        for batch in loader:
            imgs = batch.image.to(device)
            t0 = time.perf_counter()
            if getattr(model, "pre_processor", None) is not None:
                proc = model.pre_processor(imgs)
            else:
                proc = imgs
            out = model.model(proc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_s += time.perf_counter() - t0
            total_images += imgs.shape[0]

            scores = out.pred_score if hasattr(out, "pred_score") else out["pred_score"]
            labels = batch.gt_label.cpu().numpy().ravel()
            for sc, lbl in zip(scores.detach().cpu().numpy().ravel(), labels):
                if int(lbl) == 0:
                    normal_scores.append(float(sc))

    ms_per_image = (elapsed_s / max(total_images, 1)) * 1000.0
    return ms_per_image, normal_scores


def train_and_evaluate_dataset(
    dataset: str,
    root: Path,
    categories: list[str],
    config: dict[str, Any],
    results_dir: Path,
    model_choice: str,
    max_steps_override: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from anomalib.engine import Engine

    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root for '{dataset}' not found: {root}. Run `python prepare_data.py` first."
        )

    device = get_device()
    lt = config.get("large_training", {})
    ckpt_dir = results_dir / "large" / "checkpoints" / dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir = results_dir / "large" / "gallery"
    gallery_samples = int(lt.get("gallery_samples_per_category", 2))

    selected_model = _select_model_type(model_choice, float(lt.get("min_vram_gb_for_dinomaly", 8.0)))
    metric_rows: list[dict[str, Any]] = []
    gallery_rows: list[dict[str, Any]] = []

    if selected_model == "dinomaly":
        try:
            multi_dm, per_cat_dms = _build_multiclass_datamodule(dataset, root, categories, config)
            model = _instantiate_dinomaly(config)
            max_steps = max_steps_override or int(lt.get("dinomaly_max_steps", 5000))
            engine = Engine(
                default_root_dir=ckpt_dir,
                max_steps=max_steps,
                accelerator="gpu" if device.type == "cuda" else "cpu",
                devices=1,
            )
            print(f"[train_large] Training multi-class Dinomaly on {dataset.upper()} ({len(categories)} categories, max_steps={max_steps})...")
            engine.fit(model=model, datamodule=multi_dm)

            ckpt_path = ckpt_dir / f"{dataset}_dinomaly_multiclass.ckpt"
            engine.trainer.save_checkpoint(str(ckpt_path))
            print(f"[train_large] Saved checkpoint: {ckpt_path}")

            all_normal_scores: list[float] = []
            for cat in categories:
                cat_dm = per_cat_dms[cat]
                test_res = engine.test(model=model, datamodule=cat_dm, verbose=False)
                metrics_dict = test_res[0] if test_res else {}
                ms_per_img, normal_scores = _measure_inference_and_calibration(model, cat_dm, device)
                all_normal_scores.extend(normal_scores)
                gallery_rows.extend(
                    _save_gallery_samples(model, cat_dm, dataset, cat, gallery_dir, device, gallery_samples)
                )
                row = {
                    "dataset": dataset,
                    "category": cat,
                    "model": "Dinomaly",
                    "image_auroc": float(metrics_dict.get("image_AUROC", np.nan)),
                    "pixel_auroc": float(metrics_dict.get("pixel_AUROC", np.nan)),
                    "pixel_aupro": float(metrics_dict.get("pixel_AUPRO", np.nan)),
                    "image_f1": float(metrics_dict.get("image_F1Score", np.nan)),
                    "pixel_f1": float(metrics_dict.get("pixel_F1Score", np.nan)),
                    "inference_ms": float(ms_per_img),
                    "checkpoint": str(ckpt_path),
                }
                metric_rows.append(row)
                print(
                    f"  {cat:12s} | img_AUROC={row['image_auroc']:.4f} | pix_AUROC={row['pixel_auroc']:.4f} "
                    f"| PRO={row['pixel_aupro']:.4f} | {row['inference_ms']:.1f} ms/img"
                )

            if all_normal_scores:
                cal = fit_calibration(all_normal_scores)
                cal_path = ckpt_path.with_suffix(".calibration.json")
                with cal_path.open("w", encoding="utf-8") as stream:
                    json.dump(cal, stream, indent=2)
            return metric_rows, gallery_rows
        except Exception as exc:
            if model_choice.lower() == "dinomaly":
                raise
            print(f"[train_large] Dinomaly failed ({type(exc).__name__}: {exc}); falling back to EfficientAD.")
            selected_model = "efficientad"

    # EfficientAD fallback (trained per category cleanly).
    max_epochs = int(lt.get("efficientad_max_epochs", 70))
    if max_steps_override is not None:
        max_steps_arg = {"max_steps": max_steps_override}
    else:
        max_steps_arg = {"max_epochs": max_epochs}

    for cat in categories:
        cat_dm = build_category_datamodule(dataset, root, cat, config)
        cat_dm.setup()
        model = _instantiate_efficientad(config)
        cat_ckpt_dir = ckpt_dir / cat
        cat_ckpt_dir.mkdir(parents=True, exist_ok=True)
        engine = Engine(
            default_root_dir=cat_ckpt_dir,
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=1,
            **max_steps_arg,
        )
        print(f"[train_large] Training EfficientAD on {dataset.upper()}/{cat}...")
        engine.fit(model=model, datamodule=cat_dm)
        ckpt_path = cat_ckpt_dir / f"{dataset}_{cat}_efficientad.ckpt"
        engine.trainer.save_checkpoint(str(ckpt_path))

        test_res = engine.test(model=model, datamodule=cat_dm, verbose=False)
        metrics_dict = test_res[0] if test_res else {}
        ms_per_img, normal_scores = _measure_inference_and_calibration(model, cat_dm, device)
        if normal_scores:
            cal_path = ckpt_path.with_suffix(".calibration.json")
            with cal_path.open("w", encoding="utf-8") as stream:
                json.dump(fit_calibration(normal_scores), stream, indent=2)

        gallery_rows.extend(
            _save_gallery_samples(model, cat_dm, dataset, cat, gallery_dir, device, gallery_samples)
        )
        row = {
            "dataset": dataset,
            "category": cat,
            "model": "EfficientAd",
            "image_auroc": float(metrics_dict.get("image_AUROC", np.nan)),
            "pixel_auroc": float(metrics_dict.get("pixel_AUROC", np.nan)),
            "pixel_aupro": float(metrics_dict.get("pixel_AUPRO", np.nan)),
            "image_f1": float(metrics_dict.get("image_F1Score", np.nan)),
            "pixel_f1": float(metrics_dict.get("pixel_F1Score", np.nan)),
            "inference_ms": float(ms_per_img),
            "checkpoint": str(ckpt_path),
        }
        metric_rows.append(row)
        print(
            f"  {cat:12s} | img_AUROC={row['image_auroc']:.4f} | pix_AUROC={row['pixel_auroc']:.4f} "
            f"| PRO={row['pixel_aupro']:.4f} | {row['inference_ms']:.1f} ms/img"
        )

    return metric_rows, gallery_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="InspectX Pipeline 1: Large-dataset training")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--datasets", nargs="+", choices=("mvtec", "visa"), default=["mvtec", "visa"])
    parser.add_argument("--categories", nargs="+", help="Optional category subset for quick testing.")
    parser.add_argument("--model", choices=("auto", "dinomaly", "efficientad"), default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Override training max_steps.")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_cache_env(config)
    set_seed(int(config.get("seed", 42)))
    env = detect_environment(config.get("environment", "auto"))
    dataset_paths = resolve_dataset_paths(config, env)
    results_dir = resolve_results_dir(config)
    large_dir = results_dir / "large"
    large_dir.mkdir(parents=True, exist_ok=True)

    model_choice = args.model or str(config.get("large_training", {}).get("model", "auto"))
    all_metrics: list[dict[str, Any]] = []
    all_gallery: list[dict[str, Any]] = []

    for ds in args.datasets:
        cats = list(args.categories) if args.categories else list(get_categories(ds))
        rows, g_rows = train_and_evaluate_dataset(
            dataset=ds,
            root=dataset_paths[ds],
            categories=cats,
            config=config,
            results_dir=results_dir,
            model_choice=model_choice,
            max_steps_override=args.max_steps,
        )
        all_metrics.extend(rows)
        all_gallery.extend(g_rows)

    metrics_csv = large_dir / "metrics.csv"
    pd.DataFrame(all_metrics).to_csv(metrics_csv, index=False)
    print(f"\nSaved large-dataset metrics to {metrics_csv}")

    if all_gallery:
        gallery_csv = large_dir / "gallery" / "gallery.csv"
        gallery_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_gallery).to_csv(gallery_csv, index=False)
        print(f"Saved heatmap gallery index to {gallery_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
