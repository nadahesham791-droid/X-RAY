"""Phase 13: Reusable Inference Pipeline (shared identically by CLI predict.py and Streamlit).

Supports:
1. Full Keras `.keras` model (with Grad-CAM heatmap explainability) when available locally
   or via `MODEL_DOWNLOAD_URL` environment variable.
2. Automatic lightweight TFLite fallback (`pneumonia_final_tflite_fp16.tflite` — 28.3 MB,
   or `pneumonia_final_tflite_dynamic_int8.tflite` — 14.2 MB) so GitHub / Streamlit Community
   Cloud deployments work out-of-the-box under GitHub's 100 MB file limit with identical
   0.9812 ROC-AUC.

Calls `src/preprocessing.py` directly so zero preprocessing logic is ever duplicated.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import requests
import tensorflow as tf
from PIL import Image

from src.error_analysis import compute_gradcam_heatmap, overlay_gradcam_on_rgb
from src.preprocessing import preprocess_single_image
from src.utils import get_file_size_mb


class PneumoniaPredictor:
    """End-to-end inference wrapper supporting both Keras (.keras) and TFLite (.tflite)."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        metadata_path: Path | str = Path("models/metadata/model_metadata.json"),
        preprocessing_mode: Optional[str] = None,
        model_name: Optional[str] = None,
        default_threshold: Optional[float] = None,
    ) -> None:
        self.metadata_path = Path(metadata_path)
        self.repo_root = (
            self.metadata_path.resolve().parent.parent.parent
            if self.metadata_path.exists()
            else Path.cwd()
        )
        if self.metadata_path.exists():
            self.metadata: Dict[str, Any] = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
        else:
            self.metadata = {
                "model_name": "vgg16_finetuned",
                "preprocessing_mode": "vgg16",
                "image_size": [224, 224],
                "class_names": ["NORMAL", "PNEUMONIA"],
                "positive_class": "PNEUMONIA",
                "optimal_threshold": 0.12,
                "default_threshold": 0.50,
                "final_model_path": "models/final/pneumonia_final_model.keras",
            }

        self.model_name: str = str(
            model_name or self.metadata.get("model_name", "vgg16_finetuned")
        )
        self.preprocessing_mode: str = str(
            preprocessing_mode or self.metadata.get("preprocessing_mode", "vgg16")
        )
        img_sz = self.metadata.get("image_size", [224, 224])
        self.image_size = (int(img_sz[0]), int(img_sz[1]))
        self.threshold: float = float(
            default_threshold
            if default_threshold is not None
            else self.metadata.get("optimal_threshold", 0.50)
        )
        self.class_names = list(self.metadata.get("class_names", ["NORMAL", "PNEUMONIA"]))

        self.model_path = self._resolve_model_path(model_path)
        self.model_size_mb: float = get_file_size_mb(self.model_path)
        self.backend: str = "tflite" if self.model_path.suffix.lower() == ".tflite" else "keras"

        self.model: Optional[tf.keras.Model] = None
        self.interpreter: Optional[tf.lite.Interpreter] = None
        self._tflite_in_idx: Optional[int] = None
        self._tflite_out_idx: Optional[int] = None

        if self.backend == "keras":
            self.model = tf.keras.models.load_model(str(self.model_path), compile=False)
        else:
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            self._tflite_in_idx = self.interpreter.get_input_details()[0]["index"]
            self._tflite_out_idx = self.interpreter.get_output_details()[0]["index"]

    def _resolve_model_path(self, explicit_path: Optional[Path | str]) -> Path:
        """Locate `.keras` model, optionally download from env URL, or fall back to TFLite."""
        if explicit_path is not None:
            p = Path(explicit_path)
            if p.exists():
                return p
            raise FileNotFoundError(f"Requested model not found at '{p}'.")

        keras_candidate = Path(self.metadata.get("final_model_path", "models/final/pneumonia_final_model.keras"))
        if not keras_candidate.is_absolute():
            rel_check = self.repo_root / keras_candidate
            if rel_check.exists():
                return rel_check
        if keras_candidate.exists():
            return keras_candidate

        # Optional automatic download if MODEL_DOWNLOAD_URL is set (e.g., GitHub Release / HF)
        dl_url = os.environ.get("MODEL_DOWNLOAD_URL", "").strip()
        if dl_url:
            target = self.repo_root / "models" / "final" / "pneumonia_final_model.keras"
            target.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(dl_url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(target, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            return target

        # Lightweight TFLite fallback (28.3 MB FP16 or 14.2 MB Dynamic Int8)
        for fallback_rel in (
            "models/final/pneumonia_final_tflite_fp16.tflite",
            "models/final/pneumonia_final_tflite_dynamic_int8.tflite",
        ):
            for candidate in (Path(fallback_rel), self.repo_root / fallback_rel):
                if candidate.exists():
                    return candidate

        raise FileNotFoundError(
            f"Saved model not found at '{keras_candidate}' and no TFLite fallback found "
            "in models/final/. Train via Notebooks 01-05 or set MODEL_DOWNLOAD_URL."
        )

    def predict(
        self,
        image_input: Union[Path, str, bytes, Image.Image],
        threshold: Optional[float] = None,
        include_gradcam: bool = False,
    ) -> Dict[str, Any]:
        """Run end-to-end preprocessing and prediction on a single raw chest X-ray."""
        thr = float(self.threshold if threshold is None else threshold)

        t0 = time.perf_counter()
        batch_tensor, pil_rgb = preprocess_single_image(
            image_input=image_input,
            preprocessing_mode=self.preprocessing_mode,
            image_size=self.image_size,
        )

        if self.backend == "keras" and self.model is not None:
            raw_out = self.model(batch_tensor, training=False)
            pneumonia_prob = float(np.clip(raw_out.numpy().ravel()[0], 0.0, 1.0))
        elif self.interpreter is not None:
            self.interpreter.set_tensor(self._tflite_in_idx, batch_tensor.astype(np.float32))
            self.interpreter.invoke()
            out_val = self.interpreter.get_tensor(self._tflite_out_idx).ravel()[0]
            pneumonia_prob = float(np.clip(out_val, 0.0, 1.0))
        else:
            raise RuntimeError("No inference backend initialized.")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        normal_prob = float(1.0 - pneumonia_prob)
        pred_idx = 1 if pneumonia_prob >= thr else 0
        pred_class = self.class_names[pred_idx]
        confidence = pneumonia_prob if pred_idx == 1 else normal_prob

        result: Dict[str, Any] = {
            "predicted_class_index": pred_idx,
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
            "probabilities": {
                "NORMAL": round(normal_prob, 4),
                "PNEUMONIA": round(pneumonia_prob, 4),
            },
            "threshold_used": round(thr, 4),
            "inference_time_ms": round(elapsed_ms, 2),
            "model_name": self.model_name,
            "backend": self.backend,
            "model_file": self.model_path.name,
            "model_size_mb": self.model_size_mb,
            "preprocessing_mode": self.preprocessing_mode,
            "disclaimer": (
                "Academic course demonstration only — NOT a clinically validated "
                "medical diagnostic system."
            ),
        }

        if include_gradcam:
            if self.backend == "keras" and self.model is not None:
                hm = compute_gradcam_heatmap(self.model, batch_tensor)
                result["gradcam_overlay"] = (
                    overlay_gradcam_on_rgb(pil_rgb, hm) if hm is not None else None
                )
            else:
                result["gradcam_overlay"] = None
                result["gradcam_note"] = (
                    "Grad-CAM requires the full Keras (.keras) checkpoint; currently running "
                    f"lightweight {self.model_path.name} deployment backend."
                )

        return result
