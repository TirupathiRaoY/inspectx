# InspectX — Few-Shot Industrial Defect Detection with Explainable Computer Vision

InspectX is a modular industrial visual inspection system comparing **full-dataset Vision Transformer reconstruction** (**Dinomaly**, with **EfficientAD** fallback) against **gradient-free few-shot memory-bank detectors** (**PatchCore**, **PaDiM**, and the proposed **AnomalyDINO** enhancement using DINOv2 patch features, PCA foreground masking, and 90° rotation augmentation).

Every inspection produces calibrated PASS/FAIL decisions, pixel-level anomaly heatmaps, binary defect masks, and bounding-box localizations inside a 5-page dark industrial Streamlit application.

---

## Folder Structure

```text
D:\inspectx/
├── .streamlit/
│   └── config.toml                 # Dark industrial UI theme
├── .venv/                          # Python virtual environment (Anomalib 2.8+)
├── app/
│   ├── Home.py                     # Page 1: Overview & workspace status
│   ├── ui_helpers.py               # Shared CSS & Streamlit cached loaders
│   └── pages/
│       ├── 1_Large_Dataset_Results.py  # Page 2: Dinomaly/EfficientAD results & gallery
│       ├── 2_Few_Shot_Evaluation.py    # Page 3: Few-shot curves, heatmaps, ROC
│       ├── 3_Build_From_Your_Images.py # Page 4: ~50-shot custom product builder
│       └── 4_Test_Any_Image.py         # Page 5: Live inspection & report export
├── cache/                          # HuggingFace & Torch weight cache
├── core/
│   ├── __init__.py
│   ├── utils.py                    # Config, device, preprocessing, calibration
│   ├── dino_bank.py                # AnomalyDINO bank (masking + rotation aug)
│   ├── models.py                   # PatchCore, PaDiM, and AnomalyDINO wrappers
│   ├── inference.py                # Explainability overlays, bboxes, checkpoints
│   └── plots.py                    # Plotly & Matplotlib dark-theme figures
├── datasets/
│   ├── MVTec/                      # 15 MVTec AD categories
│   └── Visa/                       # 12 VisA categories
├── results/
│   ├── large/                      # Pipeline 1 metrics.csv, checkpoints/, gallery/
│   ├── fewshot/                    # Pipeline 2 metrics.csv, roc_curves.npz
│   └── custom_models/              # Saved Page 4 custom product .pt banks
├── config.yaml                     # Paths, image_size, seeds, k_values, model params
├── requirements.txt                # Anomalib 2.8+, PyTorch, timm, Streamlit, Plotly
├── prepare_data.py                 # Automated MVTec AD + VisA download & check
├── train_large.py                  # Pipeline 1: Multi-class Dinomaly / EfficientAD
├── fewshot_eval.py                 # Pipeline 2: Few-shot benchmark across k & seeds
└── README.md
```

---

## Dataset Citations & Non-Commercial Research Licenses

InspectX evaluates on two standard industrial anomaly detection benchmarks. Both datasets are provided strictly under **non-commercial academic/research licenses**—verify license terms before any commercial use:

1. **MVTec AD (15 categories)** — Bergmann et al., *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*, CVPR 2019.
   - Official site: https://www.mvtec.com/company/research/datasets/mvtec-ad
   - License: MVTec AD Non-Commercial Research License (attribution required; commercial use prohibited without separate license).
2. **VisA (12 categories)** — Zou et al., *"SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation"*, ECCV 2022.
   - Official repository: https://github.com/amazon-science/spot-diff
   - License: Creative Commons Attribution-NonCommercial-ShareAlike / Amazon Science VisA research license (non-commercial research use only).

---

## Research Papers

The following links point to publisher records or author-hosted preprints; paper PDFs are not included in this repository.

1. Bergmann et al. (2021), *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. [Publisher (DOI)](https://doi.org/10.1007/s11263-020-01400-4)
2. Roth et al. (2022), *Towards Total Recall in Industrial Anomaly Detection* (PatchCore). [Publisher (DOI)](https://doi.org/10.1109/cvpr52688.2022.01392) · [arXiv](https://arxiv.org/abs/2106.08265)
3. Defard et al. (2020), *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*. [Publisher (DOI)](https://doi.org/10.1007/978-3-030-68799-1_35) · [arXiv](https://arxiv.org/abs/2011.08785)
4. Zou et al. (2022), *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (VisA). [Publisher (DOI)](https://doi.org/10.1007/978-3-031-20056-4_23) · [arXiv](https://arxiv.org/abs/2207.14315)

---

## Setup & Run Instructions

### A. Local Setup (Windows / Linux / macOS)

> **Storage note:** The complete project, virtual environment (`.venv`), model cache (`cache/`), and datasets (`datasets/MVTec`, `datasets/Visa`) reside in `D:\inspectx` so `dataset_root: null` in `config.yaml` resolves directly to `D:\inspectx\datasets`.

1. Open `D:\inspectx` in VS Code and activate the environment:
   ```powershell
   cd D:\inspectx
   .\.venv\Scripts\Activate.ps1
   ```
2. Download and verify both datasets (skips download automatically if already extracted):
   ```powershell
   python prepare_data.py
   ```
3. Launch the Streamlit application locally:
   ```powershell
   streamlit run app/Home.py
   ```

### B. Training & Heavy Evaluation on Kaggle / Colab GPU

Full-dataset **Dinomaly** training (`train_large.py`) and large few-shot sweeps (`fewshot_eval.py`) require a CUDA GPU for practical turnaround:

1. Upload the project folder (or clone your repository) into `/kaggle/working/inspectx` (Kaggle) or `/content/inspectx` (Colab).
2. Set `dataset_root: null` in `config.yaml` (or attach MVTec AD / VisA via Kaggle **Add Data** and set `datasets.mvtec.path` / `datasets.visa.path` to `/kaggle/input/...`).
3. Install dependencies and verify data:
   ```bash
   pip install -r requirements.txt
   python prepare_data.py
   ```
4. Run **Pipeline 1** (Large-Dataset Training):
   ```bash
   python train_large.py
   ```
5. Run **Pipeline 2** (Few-Shot Evaluation):
   ```bash
   python fewshot_eval.py --resume
   ```
6. Copy `results/large/` and `results/fewshot/` back to your local workspace and launch `streamlit run app/Home.py` to explore all interactive charts and run live inference.

---

## Step-by-Step Execution Checklist

- [x] Install `anomalib>=2.8,<3` and dependencies into `D:\inspectx\.venv`
- [x] Configure `config.yaml` (`dataset_root`, `seeds`, `k_values`, `image_size`)
- [x] Run `python prepare_data.py` and verify all 15 MVTec AD + 12 VisA categories & ground-truth masks
- [ ] Run `python train_large.py` on Kaggle/Colab GPU to populate `results/large/metrics.csv`, checkpoints, and heatmap gallery
- [ ] Run `python fewshot_eval.py` across `k ∈ [1, 5, 10, 20, 50]` and 3 seeds to populate `results/fewshot/metrics.csv`
- [ ] Launch `streamlit run app/Home.py` and inspect Pages 1–5
- [ ] Build a custom ~50-shot product model on Page 4 and test parts on Page 5

---

## Experiment Protocol (For Paper / Report)

- **Data Split Protocol:** Training uses strictly defect-free `train/good` images. Evaluation uses the full official `test/good` and `test/<defect>` sets with pixel-level ground-truth masks (`ground_truth/<defect>`).
- **Large-Dataset Baseline (Pipeline 1):** Multi-class **Dinomaly** (`vit_base_patch14_reg4_dinov2`, `392x392` crop from `448x448`, `use_context_recentering=True`, 5,000 steps) trained jointly across all categories per dataset; **EfficientAD-S** serves as automatic fallback on `< 8 GB` VRAM GPUs. Metrics: Image-AUROC, Pixel-AUROC, Pixel-AUPRO, Image-F1, and latency (ms/image).
- **Few-Shot Benchmark (Pipeline 2):** Gradient-free memory banks evaluated for `k ∈ {1, 5, 10, 20, 50}` normal shots across `3` deterministic seeds (`42, 123, 2025`):
  1. **PatchCore:** `wide_resnet50_2` (`layer2`, `layer3`), neighborhood `AvgPool2d(3)`, 10% greedy k-center coreset, `k_nn=9`.
  2. **PaDiM:** `wide_resnet50_2` (`layer1`, `layer2`, `layer3`), random projection (`d=256`), per-position regularized Gaussian (`cov + 0.01 I`) and Mahalanobis distance.
  3. **AnomalyDINO (Proposed Enhancement):** Frozen `vit_small_patch14_dinov2` patch tokens, 1-component PCA foreground masking (filtering background clutter while falling back safely on uniform textures), and `0°/90°/180°/270°` rotation augmentation for orientation-robust few-shot recall.
- **Score Calibration & Normalization:** Anomaly map values are Gaussian-smoothed (`σ=4.0`), image score equals `max(anomaly_map)`, and raw scores are calibrated against normal holdout / leave-one-out scores via logistic mapping anchored at the 99th percentile (`p99 → 0.50`), enabling a single unified threshold slider across all models.

---

## Viva Q&A (10 Questions)

1. **Why focus on few-shot industrial defect detection instead of standard supervised classification?**
   Industrial lines rarely have large, balanced collections of every possible defect type before launch, and new defects appear unpredictably. Anomaly detection learns only from normal (`good`) parts, and few-shot memory banks require just 1–50 normal samples with zero gradient training.
2. **How does AnomalyDINO improve over CNN-based PatchCore in low-shot (`k ≤ 10`) regimes?**
   Self-supervised DINOv2 patch tokens capture stronger semantic and part-level structure than ImageNet-supervised ResNet features. Adding PCA foreground masking removes irrelevant conveyor/table background patches, and 90° rotation augmentation covers part orientation variations without collecting more photos.
3. **Why does PaDiM struggle when `k` is very small (e.g. `k = 1` or `5`), and how did you handle it?**
   Estimating a `D × D` covariance matrix per spatial position from `k < D` samples makes the empirical covariance singular. We add Tikhonov shrinkage (`+ 0.01 I`) so matrix inversion remains stable even at `k = 1`, where PaDiM gracefully reduces to regularized Euclidean/isotropic distance.
4. **Why is Dinomaly trained multi-class across all categories, and what is `use_context_recentering`?**
   Training a single unified Dinomaly model across all categories avoids maintaining 15–27 separate deep checkpoints. Context-aware recentering subtracts the global CLS token from patch tokens before reconstruction, reducing inter-class interference across diverse object types.
5. **Why include EfficientAD as a fallback in `train_large.py`?**
   ViT-B/14 Dinomaly at `392×392` requires substantial GPU memory. On smaller GPUs (`< 8 GB` VRAM), EfficientAD provides a lightweight student-teacher + autoencoder alternative with fast inference.
6. **How are pixel-level anomaly maps turned into image-level scores and bounding boxes?**
   Patch distances are reshaped to the feature grid, bilinearly upsampled to image resolution, and Gaussian-smoothed (`σ=4.0`). The image score is the spatial maximum of the smoothed map. Thresholding the normalized map yields a binary mask, from which `cv2.findContours` extracts defect bounding boxes.
7. **How does a single threshold slider (`0.05–0.95`, default `0.50`) work across completely different score scales (Mahalanobis vs cosine vs L2)?**
   During `fit()` (or via holdout normal images on Page 4), we measure the normal score distribution's median (`p50`), standard deviation, and 99th percentile (`p99`). Test scores are mapped through a sigmoid centered at `p99` scaled by `max(p99 - p50, std)`, so `0.50` always represents the 99th percentile of normal parts.
8. **Why use leave-one-out calibration when holdout images are not uploaded?**
   Scoring a normal training image against a memory bank containing its own exact patches yields near-zero distance and underestimates normal variation. Excluding image `i`'s patches when scoring image `i` yields a realistic normal score distribution.
9. **What is greedy k-center coreset subsampling in PatchCore, and why use 10%?**
   Patch banks grow linearly with image count (`N × H_p × W_p`), slowing nearest-neighbor search. Greedy k-center selects the most geometrically diverse 10% of patches, preserving boundary coverage while cutting memory and inference latency ~10×.
10. **What are the main limitations of memory-bank few-shot methods?**
    They assume test illumination/viewpoint resembles the enrolled normal samples (unless augmented), and inference time grows with memory-bank size if coreset subsampling is disabled. Additionally, aligned positional methods like PaDiM degrade if parts shift or rotate significantly at test time.

---

## Final-Year Project Documentation Outline

1. **Chapter 1 — Introduction:** Problem statement, industrial QA motivation, limitations of supervised defect detection, objectives of InspectX.
2. **Chapter 2 — Literature Review:** Reconstruction methods (Dinomaly), knowledge distillation (EfficientAD), memory-bank & distribution methods (PatchCore, PaDiM), Vision Transformers & DINOv2 (AnomalyDINO).
3. **Chapter 3 — Datasets & Experimental Protocol:** MVTec AD & VisA specifications, non-commercial licenses, directory structure, `prepare_data.py` verification, evaluation metrics (Image/Pixel AUROC, AUPRO, F1, latency).
4. **Chapter 4 — System Architecture & Methodology:** Multi-class Dinomaly pipeline, PatchCore/PaDiM/AnomalyDINO formulations, PCA foreground masking, rotation augmentation, score calibration, explainable mask/bounding-box generation.
5. **Chapter 5 — Implementation:** Configuration (`config.yaml`), `core/` modules, `train_large.py`, `fewshot_eval.py`, 5-page Streamlit application & session/cache design.
6. **Chapter 6 — Results & Ablation Analysis:** Large-dataset Dinomaly baseline tables, few-shot `k ∈ {1..50}` learning curves across 3 seeds, speed-vs-accuracy trade-offs, qualitative heatmap galleries, custom 50-shot product case study.
7. **Chapter 7 — Conclusion & Future Work:** Key findings, deployment limitations, future directions (ONNX/TensorRT export, active human-in-the-loop calibration).
