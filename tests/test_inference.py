"""Unit tests for training/inference preprocessing parity, PneumoniaPredictor, and Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src.inference import PneumoniaPredictor
from src.models import build_custom_cnn
from src.preprocessing import (
    apply_model_preprocessing,
    decode_and_resize_tf,
    preprocess_single_image,
)
from src.utils import save_json


def _save_dummy_xray(path: Path, size=(120, 96)) -> None:
    rng = np.random.default_rng(123)
    arr = rng.integers(10, 245, size=(size[1], size[0]), dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(path, format="JPEG", quality=95)


@pytest.mark.parametrize("mode", ["cnn", "vgg16"])
def test_training_and_inference_preprocessing_parity(tmp_path: Path, mode: str):
    """Verify training tf.data preprocessing matches inference preprocessing numerically."""
    img_path = tmp_path / "sample_xray.jpeg"
    _save_dummy_xray(img_path)

    # Training pipeline path
    img_tf, _ = decode_and_resize_tf(
        tf.constant(str(img_path)), tf.constant(1.0), image_size=(224, 224)
    )
    train_tensor = apply_model_preprocessing(tf.expand_dims(img_tf, 0), mode).numpy()

    # Inference pipeline path
    inf_tensor, _ = preprocess_single_image(
        img_path, preprocessing_mode=mode, image_size=(224, 224)
    )

    assert train_tensor.shape == (1, 224, 224, 3)
    assert inf_tensor.shape == (1, 224, 224, 3)
    # Both paths decode via tf.io.decode_image -> bit-exact parity!
    assert np.allclose(train_tensor, inf_tensor, atol=1e-4)


def test_pneumonia_predictor_end_to_end_and_invalid_input(tmp_path: Path):
    """Verify saved model loads cleanly, predicts valid probabilities, and rejects bad files."""
    model = build_custom_cnn(input_shape=(64, 64, 3), base_filters=8, num_blocks=2, dense_units=16)
    model_path = tmp_path / "dummy_final.keras"
    model.save(model_path)

    meta_path = tmp_path / "model_metadata.json"
    save_json(
        {
            "model_name": "custom_cnn_test",
            "preprocessing_mode": "cnn",
            "image_size": [64, 64],
            "class_names": ["NORMAL", "PNEUMONIA"],
            "positive_class": "PNEUMONIA",
            "optimal_threshold": 0.50,
            "final_model_path": str(model_path),
        },
        meta_path,
    )

    img_path = tmp_path / "xray_test.jpeg"
    _save_dummy_xray(img_path)

    predictor = PneumoniaPredictor(model_path=model_path, metadata_path=meta_path)
    res = predictor.predict(img_path, include_gradcam=True)

    assert res["predicted_class"] in ("NORMAL", "PNEUMONIA")
    assert 0.0 <= res["confidence"] <= 1.0
    assert np.isclose(
        res["probabilities"]["NORMAL"] + res["probabilities"]["PNEUMONIA"], 1.0, atol=1e-3
    )
    assert res["inference_time_ms"] > 0.0
    assert res["model_size_mb"] > 0.0
    assert res["gradcam_overlay"] is not None
    assert res["gradcam_overlay"].shape[2] == 3

    # Corrupted bytes must raise ValueError cleanly
    with pytest.raises(ValueError):
        predictor.predict(b"not-an-image-at-all")
