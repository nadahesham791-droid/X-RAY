"""Single source of truth for image preprocessing across training, evaluation, and inference.

Guarantees identical RGB decoding, resizing, and model-specific normalization between
training (`tf.data`) and inference (`predict.py` / Streamlit), while ensuring VGG16
`preprocess_input` is NEVER applied twice.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from src.augmentation import build_augmentation_fn

VALID_PREPROCESSING_MODES = {"cnn", "mlp", "vgg16"}


def apply_model_preprocessing(
    images: tf.Tensor, preprocessing_mode: str
) -> tf.Tensor:
    """Apply model-specific pixel normalization to float32 RGB tensors in [0, 255].

    Parameters
    ----------
    images : tf.Tensor
        Float32 RGB image tensor with pixel values in [0.0, 255.0].
    preprocessing_mode : str
        - 'cnn' or 'mlp': scales pixels to [0.0, 1.0].
        - 'vgg16': applies `tf.keras.applications.vgg16.preprocess_input` (RGB->BGR,
          zero-centered by ImageNet channel means). Must be applied exactly once.

    Returns
    -------
    tf.Tensor
        Preprocessed float32 tensor ready for model input.
    """
    mode = preprocessing_mode.lower()
    if mode not in VALID_PREPROCESSING_MODES:
        raise ValueError(
            f"Unsupported preprocessing_mode '{preprocessing_mode}'. "
            f"Expected one of {VALID_PREPROCESSING_MODES}."
        )
    x = tf.cast(images, tf.float32)
    if mode in ("cnn", "mlp"):
        return x / 255.0
    return tf.keras.applications.vgg16.preprocess_input(x)


def decode_and_resize_tf(
    filepath: tf.Tensor,
    label: tf.Tensor,
    image_size: Tuple[int, int] = (224, 224),
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Decode any JPEG/PNG/BMP chest X-ray to 3-channel RGB float32 in [0, 255] and resize."""
    raw_bytes = tf.io.read_file(filepath)
    image = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, size=list(image_size), method="bilinear")
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image, tf.cast(label, tf.float32)


def preprocess_single_image(
    image_input: Union[Path, str, bytes, Image.Image],
    preprocessing_mode: str,
    image_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, Image.Image]:
    """Load, validate, resize, and normalize a single raw chest X-ray for inference.

    Uses the exact same `tf.image.resize` + `apply_model_preprocessing` path as training.

    Parameters
    ----------
    image_input : Path, str, bytes, or PIL.Image.Image
        Raw chest X-ray image input.
    preprocessing_mode : str
        'cnn', 'mlp', or 'vgg16'.
    image_size : tuple[int, int]
        Target (height, width).

    Returns
    -------
    tuple[np.ndarray, PIL.Image.Image]
        (batched_tensor_np of shape (1, H, W, 3), original RGB PIL Image for visualization).
    """
    raw_bytes: Optional[bytes] = None
    try:
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            raw_bytes = path.read_bytes()
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img.load()
        elif isinstance(image_input, bytes):
            raw_bytes = image_input
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img.load()
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.copy()
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input).__name__}")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    rgb_img = pil_img.convert("RGB")
    if raw_bytes is not None:
        # Use the exact same TensorFlow decoder as `decode_and_resize_tf` for bit-exact parity
        tensor = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
        tensor.set_shape([None, None, 3])
        tensor = tf.cast(tensor, tf.float32)
    else:
        arr = np.asarray(rgb_img, dtype=np.float32)
        tensor = tf.convert_to_tensor(arr, dtype=tf.float32)

    tensor = tf.image.resize(tensor, size=list(image_size), method="bilinear")
    tensor = tf.clip_by_value(tensor, 0.0, 255.0)
    tensor = tf.expand_dims(tensor, axis=0)
    tensor = apply_model_preprocessing(tensor, preprocessing_mode)
    return tensor.numpy(), rgb_img


def build_tf_dataset(
    df: pd.DataFrame,
    preprocessing_mode: str,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    is_training: bool = False,
    augmentation_cfg: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    cache: bool = False,
) -> tf.data.Dataset:
    """Construct an optimized, leak-free `tf.data.Dataset` from a split manifest DataFrame.

    Pipeline order (guarantees no double preprocessing and fresh training augmentations):
    1. Decode RGB [0, 255] & resize -> (H, W, 3).
    2. Optional `.cache()` before random augmentation.
    3. Shuffle (training only, deterministic seed).
    4. Batch.
    5. Augmentation (STRICTLY training only, when enabled).
    6. Model-specific normalization (`apply_model_preprocessing`).
    7. Prefetch with `tf.data.AUTOTUNE`.

    Parameters
    ----------
    df : pd.DataFrame
        Manifest containing `filepath` and `label` columns.
    preprocessing_mode : str
        'cnn', 'mlp', or 'vgg16'.
    image_size : tuple[int, int]
        Target (height, width).
    batch_size : int
        Mini-batch size.
    is_training : bool
        If True, enables deterministic shuffling and optional augmentation.
        Validation and test sets MUST keep `is_training=False`.
    augmentation_cfg : dict, optional
        Augmentation config dictionary (ignored whenever `is_training=False`).
    seed : int
        Random seed for shuffling.
    cache : bool
        Whether to cache decoded resized tensors in memory.

    Returns
    -------
    tf.data.Dataset
        Ready-to-consume TensorFlow dataset yielding (batch_images, batch_labels).
    """
    if preprocessing_mode.lower() not in VALID_PREPROCESSING_MODES:
        raise ValueError(f"Invalid preprocessing_mode: {preprocessing_mode}")

    filepaths = df["filepath"].astype(str).tolist()
    labels = df["label"].astype(np.float32).to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    autotune = tf.data.AUTOTUNE

    ds = ds.map(
        lambda fp, lbl: decode_and_resize_tf(fp, lbl, image_size=image_size),
        num_parallel_calls=autotune,
        deterministic=True,
    )

    if cache:
        ds = ds.cache()

    if is_training:
        shuffle_buf = min(len(filepaths), 2048)
        ds = ds.shuffle(buffer_size=shuffle_buf, seed=seed, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size)

    if is_training and augmentation_cfg and augmentation_cfg.get("enabled", False):
        aug_fn = build_augmentation_fn(augmentation_cfg)
        ds = ds.map(aug_fn, num_parallel_calls=autotune, deterministic=True)

    ds = ds.map(
        lambda x, y: (apply_model_preprocessing(x, preprocessing_mode), y),
        num_parallel_calls=autotune,
        deterministic=True,
    )
    ds = ds.prefetch(autotune)
    return ds
