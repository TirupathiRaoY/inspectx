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

