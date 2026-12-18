"""Baseline models built before any deep convolutional neural network.

Baseline 1: Majority-Class Classifier (trivial benchmark).
Baseline 2: Single-Hidden-Layer MLP on flattened 64x64x3 chest X-rays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import compute_training_class_weights
from src.preprocessing import build_tf_dataset
from src.utils import (
    compute_binary_metrics,
    optimize_threshold_on_validation,
    save_json,
    set_global_seed,
    wall_clock_timer,
)


class MajorityClassBaseline:
    """Trivial classifier predicting the most frequent class in the training set."""

    def __init__(self) -> None:
        self.majority_class_: Optional[int] = None
        self.positive_prior_: float = 0.5

    def fit(self, y_train: np.ndarray) -> "MajorityClassBaseline":
        """Learn the majority class strictly from training labels."""
        y = np.asarray(y_train, dtype=int).ravel()
        counts = np.bincount(y, minlength=2)
        self.majority_class_ = int(np.argmax(counts))
        self.positive_prior_ = float(counts[1] / max(len(y), 1))
        return self

    def predict_proba(self, n_samples: int) -> np.ndarray:
        """Return constant probability equal to the training positive prior."""
        if self.majority_class_ is None:
            raise RuntimeError("MajorityClassBaseline must be fit before prediction.")
        return np.full(shape=(n_samples,), fill_value=self.positive_prior_, dtype=np.float32)

    def predict(self, n_samples: int) -> np.ndarray:
        """Return constant majority class predictions."""
        if self.majority_class_ is None:
            raise RuntimeError("MajorityClassBaseline must be fit before prediction.")
        return np.full(shape=(n_samples,), fill_value=self.majority_class_, dtype=int)


def build_single_hidden_layer_mlp(
    image_size: Tuple[int, int] = (64, 64),
    hidden_units: int = 128,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Build Baseline 2: a single-hidden-layer MLP operating on flattened RGB images.

    Parameter count for (64, 64, 3) -> 12,288 inputs with 128 hidden units:
      Dense(128): 12,288 * 128 + 128 = 1,572,992
      Dense(1):   128 * 1 + 1        = 129
      Total:                           1,573,121 trainable parameters.

    Parameters
    ----------
    image_size : tuple[int, int]
        Downsampled image resolution (default 64x64 to remain tractable).
    hidden_units : int
        Number of ReLU units in the single hidden Dense layer.
    dropout_rate : float
        Dropout rate after the hidden layer.

    Returns
    -------
    tf.keras.Model
        Uncompiled Keras MLP model.
    """
    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3), name="mlp_input")
    x = tf.keras.layers.Flatten(name="flatten")(inputs)
    x = tf.keras.layers.Dense(
        hidden_units, activation="relu", kernel_initializer="he_normal", name="hidden_dense"
    )(x)
    if dropout_rate > 0:
        x = tf.keras.layers.Dropout(dropout_rate, name="hidden_dropout")(x)
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", dtype="float32", name="output_sigmoid"
    )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="baseline_single_layer_mlp")


def run_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: Dict[str, Any],
    test_df: Optional[pd.DataFrame] = None,
    evaluate_on_test: bool = False,
    save_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Train and evaluate Baseline 1 (Majority Class) and Baseline 2 (1-Hidden-Layer MLP).

    By default evaluates on Validation ONLY (`evaluate_on_test=False`). Set
    `evaluate_on_test=True` ONLY during final held-out test evaluation after model selection.

    Parameters
    ----------
    train_df, val_df : pd.DataFrame
        Training and validation manifests.
    config : dict
        Loaded project YAML config.
    test_df : pd.DataFrame, optional
        Held-out test manifest (evaluated only if `evaluate_on_test=True`).
    evaluate_on_test : bool
        Guard flag preventing accidental test-set evaluation during development.
    save_dir : Path or str, optional
        Directory to store baseline model checkpoint and JSON results.

    Returns
    -------
    dict
        Metrics, parameter counts, and timing for both baselines.
    """
    seed = int(config["training"]["seed"])
    set_global_seed(seed)

    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = val_df["label"].to_numpy(dtype=int)

    # --- Baseline 1: Majority Class ---
    maj = MajorityClassBaseline().fit(y_train)
    maj_val_probs = maj.predict_proba(len(y_val))
    maj_val_metrics = compute_binary_metrics(y_val, maj_val_probs, threshold=0.50)

    results: Dict[str, Any] = {
        "majority_class": {
            "majority_class_index": maj.majority_class_,
            "majority_class_name": "PNEUMONIA" if maj.majority_class_ == 1 else "NORMAL",
            "train_positive_prior": round(maj.positive_prior_, 4),
            "val_metrics": maj_val_metrics,
            "interpretation_note": (
                "Predicts PNEUMONIA for every radiograph: achieves deceptive accuracy "
                "equal to the majority-class frequency and 100% Pneumonia Recall, "
                "but 0% Specificity (every healthy child is misclassified as sick)."
            ),
        }
    }

    if evaluate_on_test and test_df is not None:
        y_test = test_df["label"].to_numpy(dtype=int)
        maj_test_probs = maj.predict_proba(len(y_test))
        results["majority_class"]["test_metrics"] = compute_binary_metrics(
            y_test, maj_test_probs, threshold=0.50
        )

    # --- Baseline 2: Single-Hidden-Layer MLP (64x64) ---
    mlp_size = tuple(config["data"].get("mlp_image_size", [64, 64]))
    batch_size = int(config["training"]["batch_size"])
    use_cw = bool(config["data"].get("use_class_weights", True))
    class_weights = compute_training_class_weights(y_train) if use_cw else None

    train_ds = build_tf_dataset(
        train_df,
        preprocessing_mode="mlp",
        image_size=mlp_size,
        batch_size=batch_size,
        is_training=True,
        augmentation_cfg={"enabled": False},
        seed=seed,
        cache=True,
    )
    val_ds = build_tf_dataset(
        val_df,
        preprocessing_mode="mlp",
        image_size=mlp_size,
        batch_size=batch_size,
        is_training=False,
        cache=True,
    )

    mlp = build_single_hidden_layer_mlp(image_size=mlp_size, hidden_units=128, dropout_rate=0.3)
    mlp.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        )
    ]

    with wall_clock_timer() as timer:
        history = mlp.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(config["training"].get("epochs", 20)),
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

    val_probs = mlp.predict(val_ds, verbose=0).ravel()
    val_metrics_05 = compute_binary_metrics(y_val, val_probs, threshold=0.50)
    opt_thresh, val_metrics_opt = optimize_threshold_on_validation(
        y_val,
        val_probs,
        objective=config["project"].get("primary_metric", "macro_f1"),
        min_specificity=float(config["training"].get("min_specificity_constraint", 0.70)),
    )

    mlp_result: Dict[str, Any] = {
        "image_size": list(mlp_size),
        "total_params": int(mlp.count_params()),
        "epochs_trained": len(history.history["loss"]),
        "training_time_sec": round(timer["elapsed_sec"], 2),
        "class_weights_used": class_weights,
        "val_metrics_at_0_5": val_metrics_05,
        "optimal_val_threshold": opt_thresh,
        "val_metrics_at_opt_threshold": val_metrics_opt,
    }

    if evaluate_on_test and test_df is not None:
        test_ds = build_tf_dataset(
            test_df,
            preprocessing_mode="mlp",
            image_size=mlp_size,
            batch_size=batch_size,
            is_training=False,
            cache=False,
        )
        y_test = test_df["label"].to_numpy(dtype=int)
        test_probs = mlp.predict(test_ds, verbose=0).ravel()
        mlp_result["test_metrics_at_0_5"] = compute_binary_metrics(y_test, test_probs, threshold=0.50)
        mlp_result["test_metrics_at_opt_threshold"] = compute_binary_metrics(
            y_test, test_probs, threshold=opt_thresh
        )

    results["single_layer_mlp"] = mlp_result

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mlp.save(out_dir / "baseline_mlp_best.keras")
        save_json(results, out_dir / "baselines_summary.json")

    return results
