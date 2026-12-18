"""Medically justified image augmentation for Chest X-Ray training data ONLY.

Applied strictly inside the training tf.data pipeline before model-specific normalization.
Validation and test partitions must NEVER pass through these transformations.
"""

from __future__ import annotations

from typing import Any, Dict

import tensorflow as tf


def build_augmentation_fn(aug_cfg: Dict[str, Any]):
    """Create a callable TensorFlow augmentation function for [0, 255] float32 RGB batches.

    Clinically constrained defaults:
    - Small rotation (~ +/-10.8 deg): simulates minor pediatric patient tilt.
    - Moderate zoom (+/-10%) and translation (+/-5%): simulates framing differences.
    - Mild brightness & contrast jitter: simulates X-ray exposure variations.
    - Vertical flip strictly disabled (anatomically impossible).
    - Horizontal flip disabled by default (cardiac silhouette is anatomically left-sided).

    Parameters
    ----------
    aug_cfg : dict
        Augmentation sub-dictionary from YAML configuration.

    Returns
    -------
    callable
        Function mapping (images_batch, labels_batch) -> (augmented_images_batch, labels_batch).
    """
    if not aug_cfg or not aug_cfg.get("enabled", False):
        return lambda x, y: (x, y)

    layers = []
    if aug_cfg.get("horizontal_flip", False):
        layers.append(tf.keras.layers.RandomFlip("horizontal", dtype="float32"))

    rot_factor = float(aug_cfg.get("rotation_factor", 0.03))
    if rot_factor > 0:
        layers.append(
            tf.keras.layers.RandomRotation(
                factor=rot_factor,
                fill_mode="nearest",
                interpolation="bilinear",
                dtype="float32",
            )
        )

    zoom_factor = float(aug_cfg.get("zoom_factor", 0.10))
    if zoom_factor > 0:
        layers.append(
            tf.keras.layers.RandomZoom(
                height_factor=(-zoom_factor, zoom_factor),
                width_factor=(-zoom_factor, zoom_factor),
                fill_mode="nearest",
                interpolation="bilinear",
                dtype="float32",
            )
        )

    trans_factor = float(aug_cfg.get("translation_factor", 0.05))
    if trans_factor > 0:
        layers.append(
            tf.keras.layers.RandomTranslation(
                height_factor=trans_factor,
                width_factor=trans_factor,
                fill_mode="nearest",
                interpolation="bilinear",
                dtype="float32",
            )
        )

    spatial_aug = tf.keras.Sequential(layers, name="xray_spatial_augmentation") if layers else None

    brightness_delta = float(aug_cfg.get("brightness_max_delta", 12.0))
    contrast_lower = float(aug_cfg.get("contrast_lower", 0.90))
    contrast_upper = float(aug_cfg.get("contrast_upper", 1.10))

    def augment_batch(images: tf.Tensor, labels: tf.Tensor):
        x = tf.cast(images, tf.float32)
        if spatial_aug is not None:
            x = tf.cast(spatial_aug(x, training=True), tf.float32)
        batch_size = tf.shape(x)[0]
        if brightness_delta > 0:
            delta = tf.random.uniform(
                shape=(batch_size, 1, 1, 1),
                minval=-brightness_delta,
                maxval=brightness_delta,
                dtype=tf.float32,
            )
            x = x + delta
        if contrast_lower < contrast_upper:
            # Pure tensor contrast adjustment around per-image mean (GPU-safe on TF 2.21+)
            factor = tf.random.uniform(
                shape=(batch_size, 1, 1, 1),
                minval=contrast_lower,
                maxval=contrast_upper,
                dtype=tf.float32,
            )
            img_mean = tf.reduce_mean(x, axis=(1, 2), keepdims=True)
            x = (x - img_mean) * factor + img_mean
        x = tf.clip_by_value(x, 0.0, 255.0)
        return x, labels

    return augment_batch
