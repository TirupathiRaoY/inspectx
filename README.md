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

## PatchCore Bottle Evidence

The CPU evidence script fits PatchCore on normal bottle images, saves and reloads the checkpoint, then inspects one good and one defective bottle:

```powershell
.\.venv\Scripts\python.exe evidence\patchcore_bottle_evidence.py
```

### Evidence 1 — Fit and save

- Runtime: Python 3.14.3, PyTorch 2.15.0+cpu, CPU with 4 threads.
- Fit set: first 20 alphabetically sorted images (`000.png`–`019.png`) from `datasets/MVTec/bottle/train/good`.
- Calibration holdout: next 5 normal images (`020.png`–`024.png`) from the same training split.
- Parameters: image size 256, `wide_resnet50_2` ImageNet weights, layer2/layer3 features, 3×3 average pooling, 10% greedy coreset, 9 nearest neighbors, seed 42, threshold 0.50.
- Output: `results/evidence/PatchCore_bottle_cpu.pt` (6,294,852 bytes; memory bank shape 2,048 × 1,536). The script reloads this checkpoint before testing.
- Normal holdout calibration p99: `25.428444`.

Run output:

```text
Runtime: Python 3.14.3, PyTorch 2.15.0+cpu
Device: cpu; CPU threads: 4
Fit images: 20 from MVTec bottle/train/good (000.png..019.png)
Calibration holdout: 5 from bottle/train/good (020.png..024.png)
Config: image_size=256, coreset_ratio=0.1, num_neighbors=9, seed=42, threshold=0.50
Running greedy 10% coreset subsampling...
Calibrating normal score distribution...
PatchCore memory bank ready.
Normal holdout calibration p99: 25.428444
Saved checkpoint: results/evidence/PatchCore_bottle_cpu.pt (6,294,852 bytes)
Memory bank: (2048, 1536)
Reloaded checkpoint: results/evidence/PatchCore_bottle_cpu.pt (training images: 20)
GOOD: raw_score=22.097946, normalized_score=0.220167, decision=PASS, inference_ms=2304.6
DEFECTIVE: raw_score=47.842445, normalized_score=0.999799, decision=FAIL, inference_ms=507.4
```

### Evidence 2 — Load and inspect

Raw anomaly score is the maximum of the smoothed anomaly map; normalized score uses the saved normal-image calibration. The decision threshold is 0.50.

| Label | Test file | Raw score | Normalized score | Decision |
|---|---|---:|---:|---|
| Good | `datasets/MVTec/bottle/test/good/000.png` | 22.097946 | 0.220167 | PASS |
| Defective (`broken_large`) | `datasets/MVTec/bottle/test/broken_large/000.png` | 47.842445 | 0.999799 | FAIL |

![Good bottle original beside its PatchCore heatmap](evidence/patchcore_bottle_good.png)

![Defective bottle original beside its PatchCore heatmap](evidence/patchcore_bottle_defective.png)

The full run details are in [`evidence/patchcore_bottle_run.json`](evidence/patchcore_bottle_run.json), and [`evidence/patchcore_bottle_evidence.py`](evidence/patchcore_bottle_evidence.py) reproduces the fit, checkpoint, and inspections. The dataset itself is not included in this repository; provide MVTec AD locally before running the script. The evidence images are modified examples from Bergmann et al.'s [MVTec AD dataset](https://doi.org/10.1007/s11263-020-01400-4), and the checkpoint was fitted on its normal images. These MVTec-derived artifacts are shared for non-commercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); see the [official dataset portal](https://www.mvtec.com/company/research/datasets/mvtec-ad).

---

