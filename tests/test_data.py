"""Unit tests for data auditing, patient-level leak-free splitting, and class weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.data import (
    audit_dataset,
    compute_training_class_weights,
    create_leak_free_splits,
    parse_kermany_filename,
)
from src.preprocessing import build_tf_dataset


def _make_fake_xray(path: Path, seed: int, size=(80, 70), mode="L") -> None:
    rng = np.random.default_rng(seed)
    if mode == "L":
        arr = rng.integers(20, 230, size=(size[1], size[0]), dtype=np.uint8)
    else:
        arr = rng.integers(20, 230, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path, format="JPEG", quality=92)


def test_kermany_filename_parsing():
    """Verify patient ID and subtype parsing without fabricating missing IDs."""
    assert parse_kermany_filename("person100_bacteria_475.jpeg", "PNEUMONIA") == (
        "person100",
        "bacteria",
    )
    assert parse_kermany_filename("person999_virus_1680.jpeg", "PNEUMONIA") == (
        "person999",
        "virus",
    )
    assert parse_kermany_filename("IM-0115-0001.jpeg", "NORMAL") == (
        "im-0115",
        "normal",
    )
    assert parse_kermany_filename("NORMAL2-IM-1427-0001-0001.jpeg", "NORMAL") == (
        "normal2-im-1427",
        "normal",
    )
    # Non-Kermany HF filename must return None (never fabricate patient_id)
    assert parse_kermany_filename("hf_train_normal_00001.jpeg", "NORMAL") == (
        None,
        "normal",
    )


def test_leak_free_patient_group_split(tmp_path: Path):
    """Verify zero filepath, MD5, and patient_id leakage across train/val/test."""
    raw = tmp_path / "chest_xray"
    seed = 0

    # Create 14 NORMAL patients (2 images each) and 28 PNEUMONIA patients (2 images each) in train
    for p_idx in range(1, 15):
        for view in (1, 2):
            seed += 1
            _make_fake_xray(
                raw / "train" / "NORMAL" / f"IM-{p_idx:04d}-000{view}.jpeg",
                seed=seed,
                mode="L" if view == 1 else "RGB",
            )
    for p_idx in range(1, 29):
        subtype = "bacteria" if p_idx % 2 == 0 else "virus"
        for view in (1, 2):
            seed += 1
            _make_fake_xray(
                raw / "train" / "PNEUMONIA" / f"person{p_idx}_{subtype}_{view}.jpeg",
                seed=seed,
            )

    # Tiny original val split (2 NORMAL, 2 PNEUMONIA)
    for idx in range(1, 3):
        seed += 1
        _make_fake_xray(raw / "val" / "NORMAL" / f"IM-900{idx}-0001.jpeg", seed=seed)
        seed += 1
        _make_fake_xray(
            raw / "val" / "PNEUMONIA" / f"person900{idx}_bacteria_1.jpeg", seed=seed
        )

    # Untouched test split (4 NORMAL, 6 PNEUMONIA)
    for idx in range(1, 5):
        seed += 1
        _make_fake_xray(raw / "test" / "NORMAL" / f"IM-800{idx}-0001.jpeg", seed=seed)
    for idx in range(1, 7):
        seed += 1
        _make_fake_xray(
            raw / "test" / "PNEUMONIA" / f"person800{idx}_virus_1.jpeg", seed=seed
        )

    # Inject an intentional exact duplicate of a test image into train to verify removal
    dup_src = raw / "test" / "NORMAL" / "IM-8001-0001.jpeg"
    dup_dst = raw / "train" / "NORMAL" / "IM-7777-0001.jpeg"
    dup_dst.write_bytes(dup_src.read_bytes())

    audit_df, summary = audit_dataset(raw)
    assert summary["corrupted_images_count"] == 0
    assert summary["cross_split_dev_vs_test_exact_md5_overlap"] == 1

    train_df, val_df, test_df, report = create_leak_free_splits(
        audit_df,
        val_ratio=0.15,
        seed=42,
        use_patient_groups=True,
        manifests_dir=tmp_path / "manifests",
    )

    assert report["used_patient_grouping"] is True
    assert report["removed_dev_cross_test_exact_duplicates"] == 1
    assert report["leakage_checks"]["train_val_patient_overlap"] == 0
    assert report["leakage_checks"]["train_val_md5_overlap"] == 0
    assert report["leakage_checks"]["train_test_md5_overlap"] == 0
    assert report["leakage_checks"]["val_test_md5_overlap"] == 0
    assert len(test_df) == 10

    # Verify validation tf.data is 100% deterministic (never augmented)
    aug_cfg = {"enabled": True, "rotation_factor": 0.05, "zoom_factor": 0.1}
    val_ds_1 = build_tf_dataset(
        val_df, "cnn", image_size=(64, 64), batch_size=4, is_training=False, augmentation_cfg=aug_cfg
    )
    val_ds_2 = build_tf_dataset(
        val_df, "cnn", image_size=(64, 64), batch_size=4, is_training=False, augmentation_cfg=aug_cfg
    )
    x1, y1 = next(iter(val_ds_1))
    x2, y2 = next(iter(val_ds_2))
    assert np.allclose(x1.numpy(), x2.numpy())
    assert np.array_equal(y1.numpy(), y2.numpy())


def test_balanced_class_weights():
    """Verify inverse-frequency class weights favor the minority class (NORMAL=0)."""
    y_train = np.array([0] * 100 + [1] * 300)
    cw = compute_training_class_weights(y_train)
    assert np.isclose(cw[0], 400 / (2 * 100))  # 2.0
    assert np.isclose(cw[1], 400 / (2 * 300))  # 0.6667
    assert cw[0] > cw[1]


def test_augmentation_safe_under_mixed_float16():
    """Verify training augmentation stays float32 cleanly under mixed_float16 GPU policy."""
    import tensorflow as tf
    from src.augmentation import build_augmentation_fn

    prev_policy = tf.keras.mixed_precision.global_policy()
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        aug_fn = build_augmentation_fn(
            {
                "enabled": True,
                "rotation_factor": 0.03,
                "zoom_factor": 0.10,
                "translation_factor": 0.05,
                "brightness_max_delta": 12.0,
                "contrast_lower": 0.90,
                "contrast_upper": 1.10,
            }
        )
        x = tf.random.uniform((4, 64, 64, 3), 0.0, 255.0, dtype=tf.float32)
        y = tf.constant([0.0, 1.0, 1.0, 0.0], dtype=tf.float32)
        x_aug, y_out = aug_fn(x, y)
        assert x_aug.dtype == tf.float32
        assert tuple(x_aug.shape) == (4, 64, 64, 3)
        assert float(tf.reduce_min(x_aug).numpy()) >= 0.0
        assert float(tf.reduce_max(x_aug).numpy()) <= 255.0
        assert np.array_equal(y_out.numpy(), y.numpy())
    finally:
        tf.keras.mixed_precision.set_global_policy(prev_policy)
