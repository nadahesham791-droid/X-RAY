# Chest X-Ray Images (Pneumonia) Dataset

## Provenance & Citation
This project uses the pediatric chest radiograph dataset originally published by Kermany et al. (2018):

> Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., ... & Zhang, K. (2018).
> *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*.
> **Cell**, 172(5), 1122–1131.e9. DOI: `10.1016/j.cell.2018.02.010`
>
> Mendeley Data V2/V3 Archive: Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018),
> *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*,
> Mendeley Data, DOI: `10.17632/rscbjbr9sj.2`

## License
- **CC BY 4.0** (Creative Commons Attribution 4.0 International) — permits academic and research use with proper attribution.
- Cohort: Retrospective pediatric patients (aged **1 to 5 years**) from Guangzhou Women and Children's Medical Center, Guangzhou, China.
- **Clinical Scope Limitation**: Pediatric single-center cohort; models trained on this dataset are strictly academic and do **not** generalize to adult chest X-rays or clinical screening without external validation.

## Automatic Download (`download_dataset.py`)
Raw images are **never committed** to GitHub. Download automatically via:

```bash
python data/download_dataset.py --output-dir data/raw/chest_xray
```

Download priority (zero manual setup required on Google Colab):
1. **KaggleHub (`paultimothymooney/chest-xray-pneumonia`)** — public dataset; preserves original JPEG filenames (`personXXXX_bacteria_YYYY.jpeg`, `IM-XXXX-0001.jpeg`) so `patient_id` grouping and bacterial/viral error breakdown remain intact.
2. **Mendeley Data Direct Archive (`ChestXRay2017.zip`)** — original Kermany et al. zip archive; preserves original JPEG filenames.
3. **Hugging Face Fallback (`hf-vision/chest-xray-pneumonia`)** — used only if both filename-preserving sources fail; flags `filenames_preserved: false` in `data/manifests/provenance.json` so limitations are honestly documented.

## Expected Directory Layout After Download
```text
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```
*(Exact counts are verified programmatically by `src/data.py` and never hardcoded.)*
