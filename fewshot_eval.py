"""Pipeline 2: Few-shot evaluation across PatchCore, PaDiM, and AnomalyDINO."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from core.models import build_fewshot_model
from core.utils import (
    build_category_datamodule,
    configure_cache_env,
    detect_environment,
    get_categories,
    get_device,
    load_config,
    load_rgb_image,
    resolve_dataset_paths,
    resolve_results_dir,
    set_seed,
)


def _compute_pixel_auroc(
    amaps: list[np.ndarray],
    gt_masks: list[np.ndarray],
    eval_size: int = 128,
) -> float:
    """Compute exact pixel-level AUROC across a category's test masks at consistent resolution."""
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for amap, mask in zip(amaps, gt_masks):
        m_resized = cv2.resize(mask.astype(np.uint8), (eval_size, eval_size), interpolation=cv2.INTER_NEAREST)
        a_resized = cv2.resize(amap.astype(np.float32), (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
        preds.append(a_resized.ravel())
        targets.append((m_resized > 0).astype(np.uint8).ravel())

    y_true = np.concatenate(targets)
    y_score = np.concatenate(preds)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _load_test_items(test_samples: pd.DataFrame) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []

    for _, row in test_samples.iterrows():
        img = load_rgb_image(str(row["image_path"]))
        h, w = img.shape[:2]
        lbl = int(row["label_index"])
        mask_path = row.get("mask_path")
        if lbl == 1 and pd.notna(mask_path) and str(mask_path).strip().lower() not in {"", "none", "nan"}:
            gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if gt is None:
                gt = np.zeros((h, w), dtype=np.uint8)
        else:
            gt = np.zeros((h, w), dtype=np.uint8)
        images.append(img)
        labels.append(lbl)
        masks.append(gt)

    return images, np.asarray(labels, dtype=np.int64), masks


def _resolve_categories(dataset: str, config: dict[str, Any], all_categories: bool, cli_cats: list[str] | None) -> list[str]:
    if cli_cats:
        return cli_cats
    if all_categories:
        return list(get_categories(dataset))
    fs = config.get("fewshot", {})
    key = "mvtec_categories" if dataset == "mvtec" else "visa_categories"
    configured = fs.get(key)
    return list(configured) if configured else list(get_categories(dataset)[:6])


def _load_dinomaly_reference(results_dir: Path) -> pd.DataFrame | None:
    large_csv = results_dir / "large" / "metrics.csv"
    if not large_csv.is_file() or large_csv.stat().st_size == 0:
        return None
    df = pd.read_csv(large_csv)
    if df.empty or "dataset" not in df.columns:
        return None
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="InspectX Pipeline 2: Few-shot evaluation")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--datasets", nargs="+", choices=("mvtec", "visa"), default=["mvtec", "visa"])
    parser.add_argument("--categories", nargs="+", help="Optional subset of categories.")
    parser.add_argument("--all-categories", action="store_true", help="Evaluate all categories in each dataset.")
    parser.add_argument("--models", nargs="+", choices=("PatchCore", "PaDiM", "AnomalyDINO"), default=None)
    parser.add_argument("--k-values", nargs="+", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Skip already recorded rows in metrics.csv.")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_cache_env(config)
    env = detect_environment(config.get("environment", "auto"))
    dataset_paths = resolve_dataset_paths(config, env)
    results_dir = resolve_results_dir(config)
    fewshot_dir = results_dir / "fewshot"
    fewshot_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = fewshot_dir / "metrics.csv"
    roc_npz = fewshot_dir / "roc_curves.npz"

    device = get_device()
    models = args.models or list(config.get("fewshot", {}).get("models", ["PatchCore", "PaDiM", "AnomalyDINO"]))
    k_values = args.k_values or [int(k) for k in config.get("k_values", [1, 5, 10, 20, 50])]
    seeds = args.seeds or [int(s) for s in config.get("seeds", [42, 123, 2025])]

    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, str, int, int]] = set()
    if args.resume and metrics_csv.is_file() and metrics_csv.stat().st_size > 0:
        existing_df = pd.read_csv(metrics_csv)
        rows = existing_df.to_dict(orient="records")
        for r in rows:
            done_keys.add((str(r["dataset"]), str(r["category"]), str(r["model"]), int(r["k"]), int(r["seed"])))

    roc_store: dict[str, np.ndarray] = {}
    if args.resume and roc_npz.is_file():
        with np.load(roc_npz, allow_pickle=False) as loaded:
            roc_store = {k: loaded[k] for k in loaded.files}

    large_ref_df = _load_dinomaly_reference(results_dir)
    if large_ref_df is not None:
        ref_summary = large_ref_df.groupby("dataset")["image_auroc"].mean().to_dict()
        print(f"[fewshot_eval] Loaded Dinomaly full-data reference: {ref_summary}")
    else:
        print("[fewshot_eval] Note: results/large/metrics.csv not found yet; Dinomaly reference line will populate once train_large.py runs.")

    extractor_cache: dict[str, Any] = {}

    for ds in args.datasets:
        root = dataset_paths[ds]
        if not root.is_dir():
            raise FileNotFoundError(
                f"Dataset root for '{ds}' not found: {root}. Run `python prepare_data.py` first."
            )
        categories = _resolve_categories(ds, config, args.all_categories, args.categories)
        print(f"\n=== Few-Shot Evaluation: {ds.upper()} ({len(categories)} categories) | device={device} ===")

        for cat in categories:
            dm = build_category_datamodule(ds, root, cat, config)
            dm.setup()
            train_paths = [str(p) for p in dm.train_data.samples["image_path"].tolist()]
            test_images, test_labels, test_masks = _load_test_items(dm.test_data.samples)

            ref_cat_auroc = float("nan")
            if large_ref_df is not None:
                match = large_ref_df[(large_ref_df["dataset"] == ds) & (large_ref_df["category"] == cat)]
                if not match.empty:
                    ref_cat_auroc = float(match["image_auroc"].iloc[0])

            for seed in seeds:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(train_paths))

                for k in k_values:
                    k_eff = min(int(k), len(train_paths))
                    sub_images = [load_rgb_image(train_paths[idx]) for idx in perm[:k_eff]]

                    for model_name in models:
                        run_key = (ds, cat, model_name, int(k), int(seed))
                        if run_key in done_keys:
                            continue

                        set_seed(seed)
                        model = build_fewshot_model(model_name, config, seed=seed, device=device)
                        if model_name in extractor_cache:
                            model._extractor = extractor_cache[model_name]
                        else:
                            extractor_cache[model_name] = model.extractor

                        t_fit0 = time.perf_counter()
                        model.fit(sub_images, calibrate=False)
                        fit_time_s = time.perf_counter() - t_fit0

                        pred_scores: list[float] = []
                        pred_maps: list[np.ndarray] = []
                        t_inf0 = time.perf_counter()
                        for img in test_images:
                            sc, amap = model.predict_raw(img)
                            pred_scores.append(sc)
                            pred_maps.append(amap)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        inf_ms = ((time.perf_counter() - t_inf0) / max(len(test_images), 1)) * 1000.0

                        y_score = np.asarray(pred_scores, dtype=np.float64)
                        img_auroc = (
                            float(roc_auc_score(test_labels, y_score))
                            if np.unique(test_labels).size > 1
                            else float("nan")
                        )
                        pix_auroc = _compute_pixel_auroc(pred_maps, test_masks)

                        if seed == seeds[0] and np.unique(test_labels).size > 1:
                            fpr, tpr, _ = roc_curve(test_labels, y_score)
                            prefix = f"{ds}__{cat}__{model_name}__k{k}"
                            roc_store[f"{prefix}__fpr"] = fpr.astype(np.float32)
                            roc_store[f"{prefix}__tpr"] = tpr.astype(np.float32)
                            roc_store[f"{prefix}__auroc"] = np.array([img_auroc], dtype=np.float32)

                        row = {
                            "dataset": ds,
                            "category": cat,
                            "model": model_name,
                            "k": int(k),
                            "k_effective": int(k_eff),
                            "seed": int(seed),
                            "image_auroc": img_auroc,
                            "pixel_auroc": pix_auroc,
                            "fit_time_s": float(fit_time_s),
                            "inference_ms": float(inf_ms),
                            "dinomaly_ref_auroc": ref_cat_auroc,
                        }
                        rows.append(row)
                        done_keys.add(run_key)
                        print(
                            f"  {cat:12s} | k={k:2d} | seed={seed} | {model_name:11s} | "
                            f"img={img_auroc:.4f} | pix={pix_auroc:.4f} | "
                            f"fit={fit_time_s:.2f}s | inf={inf_ms:.1f}ms"
                        )

                        # Persist incrementally so long runs survive interruption.
                        pd.DataFrame(rows).to_csv(metrics_csv, index=False)
                        if roc_store:
                            np.savez_compressed(roc_npz, **roc_store)

    print(f"\nSaved few-shot evaluation metrics to {metrics_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
