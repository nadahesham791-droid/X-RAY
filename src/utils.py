"""Shared utilities: configuration loading, deterministic seeding, GPU setup, and metrics."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def apply_dot_overrides(
    config: Dict[str, Any], overrides: Dict[str, Any]
) -> Dict[str, Any]:
    """Apply dot-separated key overrides (e.g. 'model.dropout_rate': 0.0) to a config dict."""
    updated = copy.deepcopy(config)
    for dot_key, value in overrides.items():
        parts = dot_key.split(".")
        cursor = updated
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return updated


def load_config(config_path: Path | str) -> Dict[str, Any]:
    """Load a YAML config file, resolving an optional `base_config` inheritance key."""
    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    base_ref = cfg.get("base_config")
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.exists():
            base_path = path.parent.parent / base_ref
        base_cfg = load_config(base_path)
        cfg = deep_merge(base_cfg, cfg)
    return cfg


def set_global_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def configure_runtime(mixed_precision: bool = True) -> Dict[str, Any]:
    """Configure TensorFlow GPU memory growth and optional mixed precision on GPU."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    active_policy = "float32"
    if mixed_precision and len(gpus) > 0:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        active_policy = "mixed_float16"
    else:
        tf.keras.mixed_precision.set_global_policy("float32")

    return {
        "tensorflow_version": tf.__version__,
        "gpu_count": len(gpus),
        "gpu_names": [g.name for g in gpus],
        "precision_policy": active_policy,
    }


@contextmanager
def wall_clock_timer() -> Iterator[Dict[str, float]]:
    """Context manager measuring exact elapsed wall-clock seconds."""
    record: Dict[str, float] = {"start": time.perf_counter(), "elapsed_sec": 0.0}
    try:
        yield record
    finally:
        record["elapsed_sec"] = time.perf_counter() - record["start"]


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute comprehensive binary clinical classification metrics.

    Convention: Class 0 = NORMAL (negative), Class 1 = PNEUMONIA (positive).

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels (0 or 1).
    y_prob : np.ndarray
        Predicted probabilities for Class 1 (PNEUMONIA).
    threshold : float
        Classification decision threshold on y_prob.

    Returns
    -------
    dict
        Dictionary of accuracy, precision, pneumonia_recall, specificity, f1, macro_f1,
        f2_pneumonia, roc_auc, pr_auc, and confusion counts (tn, fp, fn, tp).
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        fbeta_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true_arr = np.asarray(y_true).astype(int).ravel()
    y_prob_arr = np.asarray(y_prob).astype(float).ravel()
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    pneumonia_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan")
    )
    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if has_both_classes
        else float("nan")
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": pneumonia_recall,
        "pneumonia_recall": pneumonia_recall,
        "specificity": specificity,
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "f2_pneumonia": float(
            fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)
        ),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def optimize_threshold_on_validation(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    objective: str = "macro_f1",
    min_specificity: float = 0.70,
) -> Tuple[float, Dict[str, float]]:
    """Select an optimal probability threshold strictly on the validation set.

    Parameters
    ----------
    y_val : np.ndarray
        Validation binary labels.
    val_prob : np.ndarray
        Validation predicted probabilities for PNEUMONIA.
    objective : str
        Metric to maximize ('macro_f1', 'f2_pneumonia', or 'pneumonia_recall').
    min_specificity : float
        Minimum acceptable NORMAL specificity to avoid degenerate all-positive predictions.

    Returns
    -------
    tuple[float, dict]
        Best threshold and its full validation metrics dictionary.
    """
    candidates = np.linspace(0.10, 0.90, 81)
    best_thresh = 0.50
    best_metrics = compute_binary_metrics(y_val, val_prob, threshold=0.50)
    best_score = -1.0

    # First pass: enforce clinical specificity constraint
    for thresh in candidates:
        metrics = compute_binary_metrics(y_val, val_prob, threshold=float(thresh))
        if metrics["specificity"] < min_specificity:
            continue
        score = metrics.get(objective, metrics["macro_f1"])
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)
            best_metrics = metrics

    # Fallback if no threshold satisfied min_specificity
    if best_score < 0:
        for thresh in candidates:
            metrics = compute_binary_metrics(y_val, val_prob, threshold=float(thresh))
            score = metrics["macro_f1"]
            if score > best_score:
                best_score = score
                best_thresh = float(thresh)
                best_metrics = metrics

    return round(best_thresh, 4), best_metrics


def get_file_size_mb(path: Path | str) -> float:
    """Return file size in megabytes (MB)."""
    p = Path(path)
    if not p.exists():
        return 0.0
    return round(p.stat().st_size / (1024 * 1024), 4)


def save_json(data: Dict[str, Any], path: Path | str) -> None:
    """Save dictionary as formatted JSON, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
