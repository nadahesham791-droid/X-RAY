# AI-Based Pneumonia Detection from Pediatric Chest X-Ray Images

[![Course](https://img.shields.io/badge/Course-AIE231%20Neural%20Networks-0B1F3A?style=flat-square)](#)
[![University](https://img.shields.io/badge/Alamein%20International%20University-FCSE-1565C0?style=flat-square)](#)
[![Framework](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.18%20%2F%203.16-FF6F00?style=flat-square)](#)
[![Web App](https://img.shields.io/badge/Dashboard-FastAPI%20%2B%20HTML%2FCSS%2FJS-0D9488?style=flat-square)](#)
[![Tests](https://img.shields.io/badge/pytest-12%2F12%20Passed-16A34A?style=flat-square)](#)
[![Test ROC-AUC](https://img.shields.io/badge/Held--Out%20ROC--AUC-0.9812-2563EB?style=flat-square)](#)

> **A Comparative Deep Learning Engineering Study of Custom CNN and VGG16 Transfer Learning Architectures**  
> **Task:** Binary Pediatric Chest Radiograph Classification (`0: NORMAL` vs. `1: PNEUMONIA`)  
> **Note:** This repository is an academic engineering project developed for **AIE231 (Neural Networks)** at **Alamein International University** and is **not** a clinically validated medical diagnostic device.

---

## Team Members & Task Distribution

All four team members own an independent modular work package, a dedicated GitHub feature branch, logged neural network experiments inside [`experiments/experiment_log.csv`](experiments/experiment_log.csv), corresponding sections of the IEEE technical report, and **3 slides (2.5 minutes each)** in the 10-minute team presentation.

| Task | Student Name | Student ID | Role | Feature Branch | Presentation |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **Task 1** | **Nada Hesham Hassan** | `24100651` | Tech Lead & Data Engineering Lead | `feat/setup-data-eda` | Slides 1–3 (`0:00–2:30`) |
| **Task 2** | **Ali Mohamed Ali** | `24100583` | Baseline & Model Architect | `feat/baselines-architectures` | Slides 4–6 (`2:30–5:00`) |
| **Task 3** | **Mohamed Tarek Ahmed** | `22100190` | Experimentation & Stability Engineer | `feat/experiments-tuning-seeds` | Slides 7–9 (`5:00–7:30`) |
| **Task 4** | **Aya Nasser Mohamed** | `24100509` | Evaluation, Error Analysis & Deployment Engineer | `feat/eval-error-deployment` | Slides 10–12 (`7:30–10:00`) |

### Detailed Per-Member Ownership

#### Task 1 — Nada Hesham Hassan (`24100651`) · *Tech Lead & Data Engineering Lead*
- **Responsibilities:** Problem formulation, repository architecture & YAML configs, automatic dataset download & integrity audit (excluding 2 corrupted JPEGs & 26 internal dev MD5 duplicates), leak-free patient-grouped 85/15 split (`StratifiedGroupKFold(group=patient_id)` with `0` train–val patient/MD5 overlap), 6 interpreted EDA figures, shared preprocessing & clinically bounded training-only augmentation, balanced training class weights, and PR code reviews.
- **Owned Files:** `README.md`, `requirements.txt`, `configs/*.yaml`, `data/download_dataset.py`, `src/utils.py`, `src/data.py`, `src/eda.py`, `src/preprocessing.py`, `src/augmentation.py`, `tests/test_data.py`, `notebooks/01_setup_audit_eda_baselines.ipynb`.
- **Logged Neural Network Experiments (4 runs):**
  - **Ablation #2:** Medical Data Augmentation ON vs. OFF (`Val ROC-AUC 0.9738 vs. 0.9655`; `NORMAL Specificity 97.45% vs. 94.90%`).
  - **Ablation #3:** Class Weights ON vs. OFF (`NORMAL Specificity +10.72 pp: 80.61% → 91.33%`).

#### Task 2 — Ali Mohamed Ali (`24100583`) · *Baseline & Model Architect*
- **Responsibilities:** Implementing both non-deep baselines (Majority Class & `64×64` 1-Hidden-Layer MLP), designing all three TensorFlow/Keras architectures (Model A Custom 4-Block CNN, Model B VGG16 Frozen Transfer Learning, Model C VGG16 Fine-Tuned `block5`), exact hand-calculated parameter proofs matching `model.summary()` (`diff = 0` verified in `pytest`), regularization design, and executed manual **`tf.GradientTape`** backpropagation verification.
- **Owned Files:** `src/baselines.py`, `src/models.py`, `src/gradient_tape_demo.py`, `tests/test_models.py`, `notebooks/02_models_and_gradient_tape.ipynb`.
- **Logged Neural Network Experiments (7 runs + Baselines & GradientTape):**
  - **Baseline 2 (`64×64` MLP)** + **Model A (Custom CNN)** + **Model B (VGG16 Frozen)** + **Model C (VGG16 Fine-Tuned)**.
  - **Ablation #1:** Dropout ON vs. OFF (`0.8553 vs. 0.9092` Macro-F1 interaction with BatchNorm + GAP).
  - **Ablation #4:** VGG16 Frozen vs. Fine-Tuned `block5` (`Val Macro-F1 0.9335 → 0.9558`, `Specificity 93.88% → 99.49%`, `ROC-AUC 0.9868 → 0.9975`).
  - **Manual `tf.GradientTape`:** Verified monotonic BCE loss drop `0.7227 → 0.6436` (Step 1) `→ 0.5188` (Step 5), L2 weight delta `0.2725`.

#### Task 3 — Mohamed Tarek Ahmed (`22100190`) · *Experimentation & Stability Engineer*
- **Responsibilities:** Training loop orchestration (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`, `mixed_float16`), controlled experiment runner, logging all 27 runs to CSV (`experiment_log.csv`, `tuning_results.csv`, `ablation_results.csv`, `final_three_seed_results.csv`), `< 30 min` Colab T4 runtime benchmarking, controlled optimizer comparison, one-factor-at-a-time hyperparameter sweeps, and multi-seed stability training (`Mean ± Std`).
- **Owned Files:** `src/train.py`, `src/experiment_runner.py`, `configs/experiments.yaml`, `experiments/*.csv`, `notebooks/03_tuning_and_ablations.ipynb`, `notebooks/04_final_three_seeds.ipynb`.
- **Logged Neural Network Experiments (14 runs):**
  - **Optimizer Study:** `Adam (0.8637)` > `SGD+Momentum (0.8216)` > `SGD (0.5845)` on identical reference settings.
  - **One-Factor Tuning:** 3 Learning Rates (`1e-4, 1e-3, 5e-3`), 3 Batch Sizes (`16, 32, 64`), and 3 Architecture Filter Widths (`16, 32, 64`).
  - **Final Stability Training:** Model C across Random Seeds `42` & `123` (combined with Seed `2026` → `Val ROC-AUC 0.9983 ± 0.0002`, `Test ROC-AUC 0.9810 ± 0.0005`).

#### Task 4 — Aya Nasser Mohamed (`24100509`) · *Evaluation, Error Analysis & Deployment Engineer*
- **Responsibilities:** Single locked evaluation on the untouched 624-image held-out test set (Confusion Matrices, ROC/PR curves, per-class metrics), 20-scan **Grad-CAM Error Analysis** uncovering the `NORMAL2-IM-*` acquisition cohort shift (16/18 inspected FPs) and testing the concrete threshold recalibration fix (`0.12 → 0.50`, `-55.7%` FPs), bit-exact shared inference pipeline (`src/inference.py`, `src/predict.py`), **Bonus TFLite FP16/Int8 Quantization**, **5-Page Responsive FastAPI Medical AI Web Dashboard (`app/`)**, and **GitHub Actions CI (`12/12 pytest`)**.
- **Owned Files:** `src/evaluate.py`, `src/error_analysis.py`, `src/inference.py`, `src/predict.py`, `app/server.py`, `app/static/`, `tests/test_inference.py`, `.github/workflows/ci.yml`, `notebooks/05_test_evaluation_error_analysis_demo.ipynb`.
- **Logged Neural Network Experiments (2 runs + Test Eval & Quantization):**
  - **Final Reproducibility Run (Seed 2026)** (`final_stage1_vgg16_frozen_seed2026`, `final_vgg16_finetuned_seed2026`).
  - **Held-Out Test Benchmark (`N = 624`):** Model C (`thr=0.50`) achieves **92.63% Accuracy**, **0.9189 Macro-F1**, **98.21% Pneumonia Recall**, **83.33% Specificity**, and **0.9812 ROC-AUC**.
  - **Bonus TFLite Benchmark:** `Keras FP32 (111.74 MB)` → `TFLite FP16 (28.34 MB, -74.6%)` → `TFLite Int8 (14.24 MB, -87.3%, 0.9814 AUC)`.

---

## Executive Results Summary

All **27 controlled neural network runs** executed on a free **Google Colab NVIDIA T4 GPU** (`100%` finished strictly under the 30-minute limit; max `25.14 min`, mean `6.7 min`). Full metrics are logged in [`FINAL_RESULTS_SUMMARY.md`](FINAL_RESULTS_SUMMARY.md).

### Held-Out Test Set Performance (`N = 624` Untouched Scans)

| Model (Decision Threshold) | Total Params | Trainable Params | Accuracy | Pneu Recall | Specificity | Macro-F1 | ROC-AUC | FN / FP |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Majority Class (`0.50`) | 0 | 0 | 62.50% | 100.00% | 0.00% | 0.3846 | 0.5000 | 0 / 234 |
| Baseline 2: 1-Layer MLP (`64×64`, `0.50`) | 1,573,121 | 1,573,121 | 77.40% | 98.46% | 42.31% | 0.7145 | 0.9168 | 6 / 135 |
| Model A: Custom 4-Block CNN (`0.50`) | 423,361 | 422,401 | 69.07% | 98.97% | 19.23% | 0.5590 | 0.9270 | 4 / 189 |
| Model B: VGG16 Frozen (`0.50`) | 14,846,273 | 131,585 | 88.46% | 95.64% | 76.50% | 0.8723 | 0.9531 | 17 / 55 |
| **Model C: VGG16 Fine-Tuned (`0.50`)** | **14,846,273** | **7,211,009** | **92.63%** | **98.21%** | **83.33%** | **0.9189** | **0.9812** | **7 / 39** |
| Model C: VGG16 Fine-Tuned (`val thr=0.12`) | 14,846,273 | 7,211,009 | 85.58% | **99.49%** | 62.39% | 0.8302 | **0.9812** | **2 / 88** |
| **3-Seed Mean ± Std (`42, 123, 2026`)** | **14,846,273** | **7,211,009** | **84.56 ± 0.88%** | **99.57 ± 0.15%** | **59.54 ± 2.50%** | **0.8163 ± 1.22%** | **0.9810 ± 0.0005** | — |

### Dataset Provenance & Audit (`experiments/reports/dataset_audit.json`)
- **Source:** Chest X-Ray Images (Pneumonia) — Kermany et al. (2018), *Cell* 172(5):1122–1131.e9 (`DOI: 10.1016/j.cell.2018.02.010`, **CC BY 4.0**).
- **Verified Counts:** `5,856` downloaded → `2` corrupted excluded → **`5,854` valid radiographs** (`4,272` PNEUMONIA [2,779 bacterial, 1,493 viral] vs. `1,582` NORMAL; `2.70:1` ratio).
- **Leak-Free Splits:** `26` internal dev exact MD5 duplicates removed; `StratifiedGroupKFold(group=patient_id)` created **4,427 Train / 777 Val / 624 Untouched Test** (`train_val_patient_overlap = 0`, `train_val_md5_overlap = 0`).

### Bonus Engineering Highlights (+5%)
1. **TFLite Model Compression:** `Keras FP32 (111.74 MB)` → **`TFLite FP16 (28.34 MB, -74.6%)`** & **`TFLite Dynamic Int8 (14.24 MB, -87.3%)`** with zero ROC-AUC drop (`0.9812–0.9814`).
2. **Automated Testing & CI:** `.github/workflows/ci.yml` executes **12 `pytest` unit tests** (zero leakage, `mixed_float16` augmentation safety, exact hand parameter formulas vs. `model.summary()`, `tf.GradientTape` loss decrease, and bit-exact training/inference parity) plus zero hard-coded path checks.
3. **5-Page Responsive Medical AI Web Dashboard:** Built with **FastAPI + HTML/CSS/JS** (`app/server.py`, `app/static/`), supporting mobile, tablet, and desktop layouts, live switching between Custom CNN (with Grad-CAM) and TFLite VGG16 models, threshold toggles (`0.50` vs. `0.12` + slider), built-in unseen & failure case demos, and downloadable HTML/JSON reports.

---

## Repository Structure

```text
PROJECT/
├── README.md                             # Project overview, team roster & quick-start guide
├── requirements.txt                      # Pinned reproducible dependencies
├── pytest.ini                            # Pytest configuration
├── .gitignore                            # Excludes raw data, venvs & >100 MB weights
├── .github/workflows/ci.yml              # GitHub Actions CI (12 unit tests + path checks)
├── REQUIREMENTS_COMPLIANCE.md            # Complete AIE231 rubric traceability matrix
├── PROJECT_STATUS.md                     # Verified phase-by-phase execution log
├── FINAL_RESULTS_SUMMARY.md              # Auto-generated held-out test metrics summary
├── configs/                              # YAML experiment & model configurations
├── data/                                 # Automated downloader & saved leak-free split manifests
├── notebooks/                            # 5 clean executed phase notebooks importing src/
│   ├── 01_setup_audit_eda_baselines.ipynb
│   ├── 02_models_and_gradient_tape.ipynb
│   ├── 03_tuning_and_ablations.ipynb
│   ├── 04_final_three_seeds.ipynb
│   └── 05_test_evaluation_error_analysis_demo.ipynb
├── src/                                  # Modular core Python package (zero hard-coded paths)
│   ├── utils.py, data.py, eda.py, preprocessing.py, augmentation.py
│   ├── baselines.py, models.py, gradient_tape_demo.py
│   ├── train.py, experiment_runner.py
│   └── evaluate.py, error_analysis.py, inference.py, predict.py
├── experiments/                          # All 27 logged Colab T4 runs (CSVs, JSONs, 40+ plots)
├── models/                               # Ready-to-run models (TFLite FP16/Int8 + Custom CNN) + demo samples
├── app/                                  # FastAPI backend (server.py) + 5-page responsive frontend (static/)
├── tests/                                # 12 automated unit tests (data, models, inference)
└── report/                               # Final academic submission deliverables
    ├── technical_report.pdf              # 10-page IEEE 2-column technical report
    ├── technical_report.tex              # IEEEtran LaTeX source
    ├── presentation.pptx                 # 12-slide presentation deck (4 speakers × 2.5 min)
    ├── defense_qa_45_questions.md        # 45 Oral Defense Q&A (English + Egyptian Arabic)
    ├── contribution_table.csv            # 4-member contribution & experiment matrix
    └── figures/                          # All high-resolution report figures
```

---

## Quick Start (Installation, Testing & Live Demo)

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Verify All 12 Unit Tests
```bash
python -m pytest tests/ -v
```

### 3. Launch the 5-Page Responsive Medical AI Web Dashboard (Works Out-of-the-Box!)
```bash
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to explore:
- **Home** — Verified KPIs & clickable held-out unseen radiographs (including our documented Failure Case)
- **Test X-Ray** — Upload any chest X-ray, switch between VGG16 TFLite & Custom CNN (with live Grad-CAM), tune threshold (`0.50` / `0.12`), and export HTML/JSON reports
- **Analysis Results** — Side-by-side original radiograph, Grad-CAM heatmap, latency, and preprocessing trace
- **About Project** — Dataset audit, leak-free split, EDA plots, preprocessing table, `tf.GradientTape` proof & team matrix
- **Model Performance** — Full test comparison chart, hand parameter budgets, confusion matrices, ROC/PR curves, tuning, 4 ablations, 3-seed stability, 20-scan error analysis & TFLite benchmarks

### 4. Run Single-Image CLI Inference
```bash
python src/predict.py --image models/metadata/demo_samples/correct_pneumonia_person100_bacteria_475.jpeg
```

### 5. Reproduce Full Training & Evaluation Pipeline (Google Colab T4 or Local GPU)
Run the 5 modular notebooks in order (`notebooks/01` → `05`), or execute via CLI:
```bash
python data/download_dataset.py --output-dir data/raw/chest_xray --manifests-dir data/manifests --source auto
python src/train.py --config configs/cnn.yaml
python src/train.py --config configs/vgg16_frozen.yaml
python src/train.py --config configs/vgg16_finetuned.yaml
python src/gradient_tape_demo.py --batch-size 16 --learning-rate 0.0001 --steps 5 --seed 42
python src/experiment_runner.py --suite tuning
python src/experiment_runner.py --suite ablations
python src/experiment_runner.py --suite three_seeds --final-config configs/vgg16_finetuned.yaml
python src/evaluate.py --config configs/base.yaml
python src/error_analysis.py --config configs/base.yaml --min-samples 20
```

---

## Final Academic Deliverables Index
- **IEEE Technical Report (10 Pages):** [`report/technical_report.pdf`](report/technical_report.pdf) & LaTeX source [`report/technical_report.tex`](report/technical_report.tex)
- **Team Presentation (12 Slides, 4 × 2.5 min):** [`report/presentation.pptx`](report/presentation.pptx)
- **Individual Oral Defense Preparation (45 Q&A — EN & AR):** [`report/defense_qa_45_questions.md`](report/defense_qa_45_questions.md)
- **Team Contribution Matrix:** [`report/contribution_table.csv`](report/contribution_table.csv)
- **Compliance & Status Audits:** [`REQUIREMENTS_COMPLIANCE.md`](REQUIREMENTS_COMPLIANCE.md) · [`PROJECT_STATUS.md`](PROJECT_STATUS.md) · [`FINAL_RESULTS_SUMMARY.md`](FINAL_RESULTS_SUMMARY.md)
