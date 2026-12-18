# FINAL RESULTS SUMMARY (Verified Held-Out Test Set Outputs)

Generated automatically by `src/evaluate.py` strictly after validation-based model selection.

## 1. Held-Out Test Model Comparison

| model                                |   threshold |   accuracy |   precision |   pneumonia_recall |   specificity |     f1 |   macro_f1 |   roc_auc |   fn |   fp |
|:-------------------------------------|------------:|-----------:|------------:|-------------------:|--------------:|-------:|-----------:|----------:|-----:|-----:|
| Baseline 1: Majority Class           |      0.5000 |     0.6250 |      0.6250 |             1.0000 |        0.0000 | 0.7692 |     0.3846 |    0.5000 |    0 |  234 |
| Baseline 2: 1-Layer MLP (64x64)      |      0.5000 |     0.7740 |      0.7399 |             0.9846 |        0.4231 | 0.8449 |     0.7145 |    0.9168 |    6 |  135 |
| Model A: Custom CNN                  |      0.5000 |     0.6907 |      0.6713 |             0.9897 |        0.1923 | 0.8000 |     0.5590 |    0.9270 |    4 |  189 |
| Model B: VGG16 Frozen                |      0.5000 |     0.8846 |      0.8715 |             0.9564 |        0.7650 | 0.9120 |     0.8723 |    0.9531 |   17 |   55 |
| Model C: VGG16 Fine-Tuned (thr=0.50) |      0.5000 |     0.9263 |      0.9076 |             0.9821 |        0.8333 | 0.9433 |     0.9189 |    0.9812 |    7 |   39 |
| Final Selected Model (val thr=0.12)  |      0.1200 |     0.8558 |      0.8151 |             0.9949 |        0.6239 | 0.8961 |     0.8302 |    0.9812 |    2 |   88 |

## 2. Final Selected Model — Three-Seed Test Stability (Mean ± Std)

| Metric | Mean ± Std |
| :--- | :---: |
| `accuracy` | 0.8456 ± 0.0088 |
| `precision` | 0.8041 ± 0.0097 |
| `pneumonia_recall` | 0.9957 ± 0.0015 |
| `specificity` | 0.5954 ± 0.0250 |
| `f1` | 0.8897 ± 0.0056 |
| `macro_f1` | 0.8163 ± 0.0122 |
| `roc_auc` | 0.9810 ± 0.0005 |

## 3. Bonus: Model Size & Speed Optimization (TFLite Quantization)

| Format | Disk Size (MB) | Single-Image Latency (ms) | Test Macro-F1 | Pneumonia Recall | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `keras_fp32` | 111.74 | 27.44 | 0.8302 | 0.9949 | 0.6239 |
| `tflite_fp16` | 28.34 | 368.00 | 0.8302 | 0.9949 | 0.6239 |
| `tflite_dynamic_int8` | 14.24 | 418.30 | 0.8361 | 0.9974 | 0.6325 |
