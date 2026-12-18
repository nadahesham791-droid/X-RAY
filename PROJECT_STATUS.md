# Project Execution Status — AIE231 Chest X-Ray Pneumonia Detection

**Last Updated:** 2026-12-17  
**Execution Hardware:** Free Google Colab NVIDIA T4 GPU (`TensorFlow 2.21.0`, `Python 3.13`)  
**Overall Technical Status:** **ALL 15 TECHNICAL, EXPERIMENTAL, REPORTING & PRESENTATION PHASES COMPLETED!**  
Only **Team GitHub Push & PRs** (Step 5: pushing the 4 feature branches from each student's personal GitHub account + `v1.0` tag) remains before Week 14 submission — all 4 real student names & IDs are already updated across code, CSVs, IEEE PDF, LaTeX, Slides, and Web Dashboard!

---

## Verified Phase-by-Phase Log

| Phase | Description | Status | Verified Artifact / Key Result |
| :---: | :--- | :---: | :--- |
| Phase 1 | Specification & Environment Audit | **COMPLETED** | Full AIE231 rubric mapped; Colab T4 GPU workflow validated. |
| Phase 2 | Modular Repository, Configs & CI | **COMPLETED** | Modular `src/`, `configs/*.yaml`, `.github/workflows/ci.yml`, `12/12 pytest PASSED`. |
| Phase 3 | Automatic Download & Dataset Audit | **COMPLETED** | `5,856` downloaded → 2 corrupted excluded → `5,854` valid (`dataset_audit.json`). |
| Phase 4 | EDA & Leak-Free Patient-Grouped Split | **COMPLETED** | `4,427 / 777 / 624` (`0` train–val patient/MD5 overlap) + 6 EDA figures. |
| Phase 5 | Baseline Models (Majority & 64×64 MLP) | **COMPLETED** | Test Macro-F1: Majority `0.3846` (Spec `0.00`), MLP `0.7145` (AUC `0.9168`). |
| Phase 6 | Three Keras Models + Hand Param Proofs | **COMPLETED** | Exact `summary()` match (`423,361` / `14,846,273` / `7,211,009`T); Model C Test `92.63%` Acc / `0.9189` Mac-F1. |
| Phase 7 | Controlled Optimizer Comparison | **COMPLETED** | Adam (`0.8637`) > SGD+Mom (`0.8216`) > SGD (`0.5845`). |
| Phase 8 | One-Factor Hyperparameter Tuning | **COMPLETED** | 3 LRs, 3 Batch Sizes, 3 Optimizers, 3 Arch widths logged in `tuning_results.csv`. |
| Phase 9 | Four Mandatory Ablation Studies | **COMPLETED** | Dropout, Augmentation, Class Weights (`NORMAL Spec +10.72 pp`), VGG16 Fine-Tuning (`AUC 0.9975`). |
| Phase 10 | Manual `tf.GradientTape` Step | **COMPLETED** | Monotonic BCE loss drop: `0.7227 -> 0.6436 -> 0.5188` (`ΔW = 0.2725`). |
| Phase 11 | Final 3-Seed Training (`42, 123, 2026`) | **COMPLETED** | Val AUC `0.9983 ± 0.0002`; Test AUC `0.9810 ± 0.0005`; 27/27 runs `< 30 min`. |
| Phase 12 | Final Held-Out Test Eval + TFLite Bonus | **COMPLETED** | `FINAL_RESULTS_SUMMARY.md`; TFLite FP16 (`28.3 MB`, `-74.6%`) & Int8 (`14.2 MB`, `-87.3%`). |
| Phase 13 | Error Analysis (20 Samples + Grad-CAM) | **COMPLETED** | `error_analysis_20_gradcam_grid.png`; identified `NORMAL2-IM-*` acquisition shift (16/18 FPs). |
| Phase 14 | Inference (`predict.py`) & FastAPI Medical Web Dashboard | **COMPLETED** | 5-page Navy/Medical Blue FastAPI + HTML/CSS/JS dashboard (`app/server.py`, `app/static/`), model switching, Grad-CAM, HTML/JSON reports, unseen/failure case demos, medical disclaimer. |
| Phase 15 | IEEE Technical Report PDF, Slides & Defense | **COMPLETED** | 10-page `report/technical_report.pdf`, `report/technical_report.tex`, 12-slide `report/presentation.pptx`, 45 Q&A guide. |
| Phase 16 | Team GitHub Push, 4 Feature-Branch PRs & `v1.0` Tag | **PENDING_TEAM_GITHUB** | Real 4 student names & IDs embedded everywhere; ready for GitHub push. |
