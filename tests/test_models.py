"""Unit tests for Models A/B/C, Baseline MLP, hand parameter formulas, and GradientTape."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from src.baselines import build_single_hidden_layer_mlp
from src.gradient_tape_demo import run_manual_gradient_tape_step
from src.models import (
    build_custom_cnn,
    build_vgg16_finetuned,
    build_vgg16_frozen,
    get_parameter_counts,
    verify_hand_parameter_calculations,
)


def test_baseline_mlp_parameters():
    """Verify single-hidden-layer MLP (64x64x3 -> 128 -> 1) exact parameter count."""
    mlp = build_single_hidden_layer_mlp(image_size=(64, 64), hidden_units=128)
    assert mlp.output_shape == (None, 1)
    assert mlp.count_params() == 1_573_121


def test_model_a_custom_cnn_hand_params():
    """Verify Model A Custom CNN hand parameter formulas match model.summary() exactly."""
    model = build_custom_cnn(
        input_shape=(224, 224, 3),
        base_filters=32,
        num_blocks=4,
        dense_units=128,
        use_batchnorm=True,
        use_dropout=True,
        dropout_rate=0.4,
    )
    table = verify_hand_parameter_calculations(model)
    counts = get_parameter_counts(model)

    assert table["match"].all()
    assert counts["total_params"] == 423_361
    assert counts["trainable_params"] == 422_401
    assert counts["non_trainable_params"] == 960
    assert model.output_shape == (None, 1)


def test_model_b_vgg16_frozen_hand_params():
    """Verify Model B Frozen VGG16 hand formulas and frozen base counts (weights=None for CI)."""
    model = build_vgg16_frozen(
        input_shape=(224, 224, 3), weights=None, dense_units=256
    )
    table = verify_hand_parameter_calculations(model)
    counts = get_parameter_counts(model)

    assert table["match"].all()
    assert counts["total_params"] == 14_846_273
    assert counts["trainable_params"] == 131_585
    assert counts["non_trainable_params"] == 14_714_688
    assert model.output_shape == (None, 1)


def test_model_c_vgg16_finetuned_hand_params(tmp_path):
    """Verify Model C Fine-Tuned VGG16 unfreezes ONLY block5 + head (fresh & from checkpoint)."""
    # Also verify loading Model B checkpoint into Model C cleanly under Keras 3
    model_b = build_vgg16_frozen(input_shape=(224, 224, 3), weights=None, dense_units=256)
    ckpt_b = tmp_path / "model_b_test.keras"
    model_b.save(ckpt_b)

    model = build_vgg16_finetuned(
        input_shape=(224, 224, 3),
        weights=None,
        init_from_checkpoint=ckpt_b,
        dense_units=256,
    )
    table = verify_hand_parameter_calculations(model)
    counts = get_parameter_counts(model)

    assert table["match"].all()
    assert counts["total_params"] == 14_846_273
    assert counts["trainable_params"] == 7_211_009
    assert counts["non_trainable_params"] == 7_635_264

    for layer in model.layers:
        if layer.name.startswith(("block1", "block2", "block3", "block4")):
            assert layer.trainable is False
        elif layer.name.startswith("block5"):
            assert layer.trainable is True


def test_manual_gradient_tape_reduces_loss():
    """Verify Phase 8 manual tf.GradientTape step updates weights and reduces loss."""
    rng = np.random.default_rng(42)
    x_batch = tf.convert_to_tensor(
        rng.uniform(0.0, 1.0, size=(8, 64, 64, 3)).astype(np.float32)
    )
    y_batch = tf.convert_to_tensor(np.array([0, 1, 1, 0, 1, 0, 1, 1], dtype=np.float32))

    evidence = run_manual_gradient_tape_step(
        x_batch=x_batch,
        y_batch=y_batch,
        learning_rate=1e-3,
        n_steps=4,
        seed=42,
    )
    assert evidence["weights_updated"] is True
    assert evidence["weight_update_l2_norm"] > 0.0
    assert evidence["loss_decreased_after_step1"] is True
    assert evidence["loss_decreased_overall"] is True
