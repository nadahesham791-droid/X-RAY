"""AIU X-RAY — FastAPI Web Server for AI-Based Pneumonia Detection (AIE231).

Replaces Streamlit with a clean, fast, full-stack Medical AI Dashboard:
- Serves bespoke HTML/CSS/JS frontend from `app/static/`
- Reuses `src.inference.PneumoniaPredictor` & `src.preprocessing` (zero duplicated logic)
- Supports live switching between Custom CNN, VGG16 Frozen, VGG16 Fine-Tuned, and TFLite models
- Streams real verified CSV/JSON experiment artifacts & figures directly to the frontend

Launch:
    uvicorn app.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import PneumoniaPredictor

MEDICAL_DISCLAIMER = (
    "This application is an academic research demonstration (AIE231 — Alamein International University) "
    "and is NOT a clinically validated medical diagnostic device. Model output scores represent "
    "uncalibrated network activations — not confirmed clinical probabilities — and cannot replace "
    "professional radiologist interpretation or medical assessment."
)

app = FastAPI(
    title="AIU X-RAY — AI-Based Pneumonia Detection",
    description="AIE231 Neural Networks Medical Imaging Dashboard",
    version="1.0.0",
)

STATIC_DIR = REPO_ROOT / "app" / "static"
FIGURES_DIR = REPO_ROOT / "report" / "figures"
DEMO_SAMPLES_DIR = REPO_ROOT / "models" / "metadata" / "demo_samples"

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if FIGURES_DIR.is_dir():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
if DEMO_SAMPLES_DIR.is_dir():
    app.mount("/demo_samples", StaticFiles(directory=str(DEMO_SAMPLES_DIR)), name="demo_samples")

_PREDICTOR_CACHE: Dict[str, PneumoniaPredictor] = {}


def _read_json(rel_path: str) -> Dict[str, Any]:
    p = REPO_ROOT / rel_path
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _read_csv_records(rel_path: str) -> List[Dict[str, Any]]:
    p = REPO_ROOT / rel_path
    if not p.exists():
        return []
    df = pd.read_csv(p)
    return json.loads(df.to_json(orient="records"))


def discover_available_models() -> List[Dict[str, Any]]:
    """Discover all locally available trained models (Keras and lightweight TFLite)."""
    models: List[Dict[str, Any]] = []

    keras_final = REPO_ROOT / "models" / "final" / "pneumonia_final_model.keras"
    tflite_fp16 = REPO_ROOT / "models" / "final" / "pneumonia_final_tflite_fp16.tflite"
    tflite_int8 = REPO_ROOT / "models" / "final" / "pneumonia_final_tflite_dynamic_int8.tflite"

    if keras_final.exists():
        models.append(
            {
                "id": "vgg16_finetuned",
                "label": "Model C: VGG16 Fine-Tuned (Recommended • Grad-CAM)",
                "short_name": "VGG16 Fine-Tuned (block5)",
                "path": str(keras_final),
                "model_name": "vgg16_finetuned",
                "preprocessing": "vgg16",
                "prep_desc": "VGG16 preprocess_input (RGB → BGR, ImageNet mean subtraction; applied once)",
                "params": "14,846,273 total (7,211,009 trainable; block5 unfrozen)",
                "test_acc": "92.63%",
                "test_macro_f1": "0.9189",
                "test_recall": "98.21%",
                "test_spec": "83.33%",
                "test_auc": "0.9812",
                "size_mb": round(keras_final.stat().st_size / (1024 * 1024), 2),
                "backend": "keras",
                "gradcam_ready": True,
            }
        )
    elif tflite_fp16.exists():
        models.append(
            {
                "id": "vgg16_finetuned_fp16",
                "label": "Model C: VGG16 Fine-Tuned (TFLite FP16 • 28.3 MB)",
                "short_name": "VGG16 Fine-Tuned (FP16)",
                "path": str(tflite_fp16),
                "model_name": "vgg16_finetuned_tflite_fp16",
                "preprocessing": "vgg16",
                "prep_desc": "VGG16 preprocess_input (RGB → BGR, ImageNet mean subtraction; applied once)",
                "params": "14,846,273 total (FP16 quantized — -74.6% disk reduction)",
                "test_acc": "92.63%",
                "test_macro_f1": "0.9189",
                "test_recall": "98.21%",
                "test_spec": "83.33%",
                "test_auc": "0.9812",
                "size_mb": round(tflite_fp16.stat().st_size / (1024 * 1024), 2),
                "backend": "tflite",
                "gradcam_ready": False,
            }
        )

    for cnn_p in (
        REPO_ROOT / "models" / "checkpoints" / "model_a_custom_cnn_best.keras",
        REPO_ROOT / "models" / "final" / "model_a_custom_cnn.keras",
    ):
        if cnn_p.exists():
            models.append(
                {
                    "id": "custom_cnn",
                    "label": "Model A: Custom 4-Block CNN (Scratch • Grad-CAM)",
                    "short_name": "Custom 4-Block CNN",
                    "path": str(cnn_p),
                    "model_name": "custom_cnn",
                    "preprocessing": "cnn",
                    "prep_desc": "Min-Max Pixel Scaling (RGB [0, 255] ÷ 255.0 → [0.0, 1.0])",
                    "params": "423,361 total (422,401 trainable, 960 BN non-trainable)",
                    "test_acc": "69.07%",
                    "test_macro_f1": "0.5590",
                    "test_recall": "98.97%",
                    "test_spec": "19.23%",
                    "test_auc": "0.9270",
                    "size_mb": round(cnn_p.stat().st_size / (1024 * 1024), 2),
                    "backend": "keras",
                    "gradcam_ready": True,
                }
            )
            break

    vgg_frozen = REPO_ROOT / "models" / "checkpoints" / "model_b_vgg16_frozen_best.keras"
    if vgg_frozen.exists():
        models.append(
            {
                "id": "vgg16_frozen",
                "label": "Model B: VGG16 Frozen Base (Transfer • Grad-CAM)",
                "short_name": "VGG16 Frozen Base",
                "path": str(vgg_frozen),
                "model_name": "vgg16_frozen",
                "preprocessing": "vgg16",
                "prep_desc": "VGG16 preprocess_input (RGB → BGR, ImageNet mean subtraction; applied once)",
                "params": "14,846,273 total (131,585 trainable head; 13 Conv frozen)",
                "test_acc": "88.46%",
                "test_macro_f1": "0.8723",
                "test_recall": "95.64%",
                "test_spec": "76.50%",
                "test_auc": "0.9531",
                "size_mb": round(vgg_frozen.stat().st_size / (1024 * 1024), 2),
                "backend": "keras",
                "gradcam_ready": True,
            }
        )

    if keras_final.exists() and tflite_fp16.exists():
        models.append(
            {
                "id": "vgg16_tflite_fp16",
                "label": "Bonus: VGG16 TFLite FP16 (28.3 MB • -74.6% Size)",
                "short_name": "VGG16 TFLite FP16",
                "path": str(tflite_fp16),
                "model_name": "vgg16_finetuned_tflite_fp16",
                "preprocessing": "vgg16",
                "prep_desc": "VGG16 preprocess_input (RGB → BGR, ImageNet mean subtraction)",
                "params": "14,846,273 (FP16 weights — 28.34 MB)",
                "test_acc": "92.63%",
                "test_macro_f1": "0.9189",
                "test_recall": "98.21%",
                "test_spec": "83.33%",
                "test_auc": "0.9812",
                "size_mb": round(tflite_fp16.stat().st_size / (1024 * 1024), 2),
                "backend": "tflite",
                "gradcam_ready": False,
            }
        )

    if tflite_int8.exists():
        models.append(
            {
                "id": "vgg16_tflite_int8",
                "label": "Bonus: VGG16 TFLite Dynamic Int8 (14.2 MB • -87.3% Size)",
                "short_name": "VGG16 TFLite Int8",
                "path": str(tflite_int8),
                "model_name": "vgg16_finetuned_tflite_int8",
                "preprocessing": "vgg16",
                "prep_desc": "VGG16 preprocess_input (RGB → BGR, ImageNet mean subtraction)",
                "params": "14,846,273 (Dynamic Int8 — 14.24 MB)",
                "test_acc": "86.06% (thr=0.12)",
                "test_macro_f1": "0.8361",
                "test_recall": "99.74%",
                "test_spec": "63.25%",
                "test_auc": "0.9814",
                "size_mb": round(tflite_int8.stat().st_size / (1024 * 1024), 2),
                "backend": "tflite",
                "gradcam_ready": False,
            }
        )

    return models


def _get_predictor(model_cfg: Dict[str, Any]) -> PneumoniaPredictor:
    key = model_cfg["id"]
    if key not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[key] = PneumoniaPredictor(
            model_path=model_cfg["path"],
            metadata_path=REPO_ROOT / "models" / "metadata" / "model_metadata.json",
            preprocessing_mode=model_cfg["preprocessing"],
            model_name=model_cfg["model_name"],
            default_threshold=0.50,
        )
    return _PREDICTOR_CACHE[key]


def _pil_to_data_uri(img: Image.Image, max_width: int = 560) -> str:
    rgb = img.convert("RGB").copy()
    if rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        rgb = rgb.resize((max_width, int(rgb.height * ratio)), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_html_report(
    result: Dict[str, Any],
    model_cfg: Dict[str, Any],
    source_name: str,
    orig_uri: str,
    gradcam_uri: Optional[str],
    ground_truth_note: Optional[str],
) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    is_pneu = result["predicted_class"] == "PNEUMONIA"
    badge_bg = "#FDECEB" if is_pneu else "#E6F7F1"
    badge_fg = "#C62828" if is_pneu else "#0D7A5F"
    gc_block = (
        f'<div class="img-box"><h4>Grad-CAM Spatial Attention Overlay</h4><img src="{gradcam_uri}"/></div>'
        if gradcam_uri
        else ""
    )
    gt_html = (
        f"<p><strong>Held-Out Reference Ground Truth:</strong> {html.escape(ground_truth_note)}</p>"
        if ground_truth_note
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>AIU X-RAY Educational Analysis Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #0F172A; max-width: 880px; margin: 28px auto; padding: 0 20px; }}
  .hdr {{ background: linear-gradient(90deg,#0B1F3A,#1565C0); color: #fff; padding: 20px 24px; border-radius: 14px; }}
  .hdr h1 {{ margin: 0; font-size: 20px; }}
  .hdr p {{ margin: 5px 0 0; color: #CFE2FB; font-size: 13px; }}
  .badge {{ background: {badge_bg}; color: {badge_fg}; border: 1.5px solid {badge_fg}; padding: 14px 18px; border-radius: 12px; font-size: 18px; font-weight: 800; margin: 16px 0; }}
  .grid {{ display: flex; gap: 16px; flex-wrap: wrap; }}
  .img-box {{ flex: 1; min-width: 260px; border: 1px solid #DCE7F5; border-radius: 12px; padding: 12px; text-align: center; }}
  .img-box img {{ max-width: 100%; border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 13.5px; }}
  th, td {{ border: 1px solid #DCE7F5; padding: 9px 12px; text-align: left; }}
  th {{ background: #EEF5FD; color: #0B1F3A; width: 32%; }}
  .warn {{ background: #FFF8E7; border-left: 4px solid #D97706; padding: 12px 14px; border-radius: 8px; font-size: 12.5px; color: #8A5300; margin-top: 16px; }}
</style></head><body>
<div class="hdr">
  <h1>AIU X-RAY — Educational Chest Radiograph Analysis Report</h1>
  <p>AIE231 Neural Networks • Alamein International University • Generated {ts}</p>
</div>
<div class="badge">Prediction: {html.escape(result['predicted_class'])} &nbsp;|&nbsp; Model Output Score: {result['confidence']*100:.2f}%*</div>
{gt_html}
<div class="grid">
  <div class="img-box"><h4>Input Radiograph ({html.escape(source_name)})</h4><img src="{orig_uri}"/></div>
  {gc_block}
</div>
<table>
  <tr><th>Selected Architecture</th><td>{html.escape(model_cfg['label'])}</td></tr>
  <tr><th>Backend / Disk Size</th><td>{html.escape(result['backend'].upper())} ({html.escape(result['model_file'])}, {result['model_size_mb']:.2f} MB)</td></tr>
  <tr><th>Preprocessing Applied</th><td>{html.escape(model_cfg['prep_desc'])}</td></tr>
  <tr><th>Model Scores (NORMAL / PNEUMONIA)</th><td>{result['probabilities']['NORMAL']*100:.2f}% / {result['probabilities']['PNEUMONIA']*100:.2f}%</td></tr>
  <tr><th>Decision Threshold Used</th><td>{result['threshold_used']:.2f}</td></tr>
  <tr><th>Inference Latency</th><td>{result['inference_time_ms']:.2f} ms</td></tr>
</table>
<p style="font-size:12px;color:#526480;">*Note: Model output scores reflect neural network confidence on pediatric training distributions (ages 1–5) — AIE231 Academic Project, Alamein International University.</p>
</body></html>"""


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the single-page Medical AI Dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/overview")
async def api_overview() -> JSONResponse:
    """Return all verified project metadata, models, real metrics, and demo samples."""
    models = discover_available_models()
    raw_samples = _read_json("models/metadata/demo_samples/demo_samples.json")
    demo_samples = {}
    for key, info in raw_samples.items():
        fname = Path(info["filepath"]).name
        demo_samples[key] = {
            **info,
            "filename": fname,
            "url": f"/demo_samples/{fname}",
        }

    return JSONResponse(
        {
            "disclaimer": MEDICAL_DISCLAIMER,
            "models": models,
            "demo_samples": demo_samples,
            "audit": _read_json("experiments/reports/dataset_audit.json"),
            "split": _read_json("data/manifests/split_report.json"),
            "gradient_tape": _read_json("experiments/reports/gradient_tape_evidence.json"),
            "error_analysis": _read_json("experiments/reports/error_analysis_summary.json"),
            "error_samples": _read_csv_records("experiments/reports/error_analysis_20_samples.csv"),
            "metadata": _read_json("models/metadata/model_metadata.json"),
            "test_comparison": _read_csv_records("experiments/test_model_comparison.csv"),
            "tuning": _read_csv_records("experiments/tuning_results.csv"),
            "ablations": _read_csv_records("experiments/ablation_results.csv"),
            "three_seeds": _read_csv_records("experiments/final_three_seed_results.csv"),
            "contributions": _read_csv_records("report/contribution_table.csv"),
        }
    )


@app.post("/api/predict")
async def api_predict(
    model_id: str = Form("vgg16_finetuned"),
    threshold: float = Form(0.50),
    include_gradcam: bool = Form(True),
    sample_key: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> JSONResponse:
    """Run real-time inference via `src.inference.PneumoniaPredictor`."""
    models = discover_available_models()
    if not models:
        raise HTTPException(status_code=500, detail="No trained models found in models/ directory.")

    model_cfg = next((m for m in models if m["id"] == model_id), models[0])
    predictor = _get_predictor(model_cfg)

    source_name = ""
    ground_truth_note: Optional[str] = None
    failure_note: Optional[str] = None
    image_input: Any = None

    if file is not None and file.filename:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        image_input = raw_bytes
        source_name = file.filename
    elif sample_key:
        samples = _read_json("models/metadata/demo_samples/demo_samples.json")
        if sample_key not in samples:
            raise HTTPException(status_code=404, detail=f"Unknown sample_key '{sample_key}'.")
        s_info = samples[sample_key]
        s_path = REPO_ROOT / s_info["filepath"]
        if not s_path.exists():
            raise HTTPException(status_code=404, detail=f"Demo sample file missing: {s_path.name}")
        image_input = s_path
        source_name = s_path.name
        ground_truth_note = f"{s_info['true_class']} (Subtype: {s_info.get('subtype', 'N/A')})"
        failure_note = s_info.get("failure_category")
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded X-ray file or a sample_key.")

    try:
        res = predictor.predict(
            image_input=image_input,
            threshold=float(threshold),
            include_gradcam=bool(include_gradcam),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    if isinstance(image_input, (str, Path)):
        pil_orig = Image.open(image_input).convert("RGB")
    else:
        pil_orig = Image.open(io.BytesIO(image_input)).convert("RGB")

    orig_uri = _pil_to_data_uri(pil_orig)
    gc_arr = res.pop("gradcam_overlay", None)
    gradcam_uri = (
        _pil_to_data_uri(Image.fromarray(gc_arr.astype(np.uint8)))
        if gc_arr is not None
        else None
    )

    report_html = _build_html_report(
        result=res,
        model_cfg=model_cfg,
        source_name=source_name,
        orig_uri=orig_uri,
        gradcam_uri=gradcam_uri,
        ground_truth_note=ground_truth_note,
    )

    return JSONResponse(
        {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source_name": source_name,
            "image_dimensions": f"{pil_orig.width} × {pil_orig.height}",
            "model": model_cfg,
            "result": res,
            "original_image_uri": orig_uri,
            "gradcam_image_uri": gradcam_uri,
            "ground_truth_note": ground_truth_note,
            "failure_note": failure_note,
            "report_html": report_html,
        }
    )
