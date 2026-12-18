"""Modular training entry point for any Chest X-Ray model configuration.

Features:
- Deterministic seeding & GPU mixed-precision configuration.
- Zero leakage: class weights and validation threshold tuning computed on Train/Val ONLY.
- EarlyStopping on validation loss + best checkpoint saving.
- Complete experiment logging to `experiments/experiment_log.csv` with every AIE231 column:
  run_id, date, author, model, hyperparameters, random_seed, training_time_sec,
  total_params, trainable_params, train metrics, validation metrics, and <30 min check.
- Automated learning-curve plots (loss and accuracy).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import compute_training_class_weights, load_manifests
from src.models import (
    build_model_from_config,
    build_optimizer,
    get_parameter_counts,
    verify_hand_parameter_calculations,
)
from src.preprocessing import build_tf_dataset
from src.utils import (
    apply_dot_overrides,
    compute_binary_metrics,
    configure_runtime,
    load_config,
    optimize_threshold_on_validation,
    save_json,
    set_global_seed,
    wall_clock_timer,
)

EXPERIMENT_LOG_COLUMNS = [
    "run_id",
    "date",
    "author",
    "model",
    "preprocessing",
    "optimizer",
    "learning_rate",
    "batch_size",
    "dropout_enabled",
    "dropout_rate",
    "augmentation_enabled",
    "class_weights_enabled",
    "base_filters",
    "random_seed",
    "epochs_trained",
    "training_time_sec",
    "under_30_min",
    "total_params",
    "trainable_params",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_precision",
    "val_pneumonia_recall",
    "val_specificity",
    "val_f1",
    "val_macro_f1",
    "val_roc_auc",
    "val_opt_threshold",
    "val_opt_macro_f1",
    "val_opt_pneumonia_recall",
    "val_opt_specificity",
    "hyperparameters_json",
    "checkpoint_path",
]


def append_experiment_log(row: Dict[str, Any], log_csv_path: Path | str) -> None:
    """Append a single completed run row to the master CSV experiment log."""
    csv_path = Path(log_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([{col: row.get(col) for col in EXPERIMENT_LOG_COLUMNS}])
    if csv_path.exists() and csv_path.stat().st_size > 0:
        existing = pd.read_csv(csv_path)
        # Replace same run_id + seed if re-run, otherwise append
        mask = ~(
            (existing["run_id"].astype(str) == str(row["run_id"]))
            & (existing["random_seed"].astype(int) == int(row["random_seed"]))
        )
        combined = pd.concat([existing.loc[mask], row_df], ignore_index=True)
    else:
        combined = row_df
    combined.to_csv(csv_path, index=False)


def save_learning_curves(
    history_dict: Dict[str, list],
    run_id: str,
    output_path: Path | str,
) -> Path:
    """Plot and save training vs validation loss and accuracy curves."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{run_id} — Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs, history_dict["accuracy"], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    axes[1].set_title(f"{run_id} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def train_from_config(
    config: Dict[str, Any],
    train_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
    save_checkpoint: bool = True,
    log_to_master: bool = True,
    verify_hand_params: bool = True,
) -> Dict[str, Any]:
    """Train a single neural network run from a configuration dictionary.

    Never touches the held-out test set.

    Parameters
    ----------
    config : dict
        Full merged experiment configuration.
    train_df, val_df : pd.DataFrame, optional
        Pre-loaded split manifests (loaded from config paths if omitted).
    save_checkpoint : bool
        Whether to save best model checkpoint on disk.
    log_to_master : bool
        Whether to append run metrics to `experiments/experiment_log.csv`.
    verify_hand_params : bool
        Whether to run exact formula verification against `model.summary()`.

    Returns
    -------
    dict
        Run summary dictionary containing validation metrics, paths, and runtime.
    """
    t_cfg = config["training"]
    d_cfg = config["data"]
    m_cfg = config["model"]
    p_cfg = config["paths"]
    exp_cfg = config.get("experiment", {})

    seed = int(t_cfg.get("seed", 42))
    run_id = str(exp_cfg.get("run_id", m_cfg["type"]))
    author = str(exp_cfg.get("author", "Member_1_TechLead"))

    set_global_seed(seed)
    runtime_info = configure_runtime(mixed_precision=bool(t_cfg.get("mixed_precision", True)))

    if train_df is None or val_df is None:
        train_df, val_df, _ = load_manifests(p_cfg["manifests_dir"])

    image_size = tuple(d_cfg.get("image_size", [224, 224]))
    batch_size = int(t_cfg.get("batch_size", 32))
    prep_mode = str(m_cfg.get("preprocessing", "cnn"))

    train_ds = build_tf_dataset(
        train_df,
        preprocessing_mode=prep_mode,
        image_size=image_size,
        batch_size=batch_size,
        is_training=True,
        augmentation_cfg=config.get("augmentation", {"enabled": False}),
        seed=seed,
        cache=bool(d_cfg.get("cache_in_memory", False)),
    )
    val_ds = build_tf_dataset(
        val_df,
        preprocessing_mode=prep_mode,
        image_size=image_size,
        batch_size=batch_size,
        is_training=False,
        cache=bool(d_cfg.get("cache_in_memory", False)),
    )

    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = val_df["label"].to_numpy(dtype=int)
    use_cw = bool(d_cfg.get("use_class_weights", True))
    class_weights = compute_training_class_weights(y_train) if use_cw else None

    tf.keras.backend.clear_session()
    set_global_seed(seed)
    model = build_model_from_config(config)

    if verify_hand_params:
        param_table = verify_hand_parameter_calculations(model)
        param_csv = Path(p_cfg["reports_dir"]) / f"{run_id}_hand_params.csv"
        param_csv.parent.mkdir(parents=True, exist_ok=True)
        param_table.to_csv(param_csv, index=False)

    param_counts = get_parameter_counts(model)

    optimizer = build_optimizer(
        optimizer_name=str(t_cfg.get("optimizer", "adam")),
        learning_rate=float(t_cfg.get("learning_rate", 1e-3)),
        momentum=float(t_cfg.get("momentum", 0.9)),
    )
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    ckpt_dir = Path(p_cfg["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_id}_best.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(t_cfg.get("early_stopping_patience", 5)),
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(t_cfg.get("reduce_lr_factor", 0.5)),
            patience=int(t_cfg.get("reduce_lr_patience", 2)),
            min_lr=float(t_cfg.get("min_lr", 1e-6)),
            verbose=1,
        ),
    ]
    if save_checkpoint:
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=0,
            )
        )

    print(
        f"\n[train] Starting run '{run_id}' | model={m_cfg['type']} | "
        f"opt={t_cfg['optimizer']} lr={t_cfg['learning_rate']} bs={batch_size} "
        f"seed={seed} | params={param_counts['trainable_params']:,}/{param_counts['total_params']:,}"
    )

    with wall_clock_timer() as timer:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(t_cfg.get("epochs", 20)),
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

    elapsed_sec = round(timer["elapsed_sec"], 2)
    max_allowed_sec = float(t_cfg.get("max_allowed_minutes", 30.0)) * 60.0
    under_30_min = bool(elapsed_sec < max_allowed_sec)

    # Best epoch indices (EarlyStopping restores best val_loss weights)
    best_epoch_idx = int(np.argmin(history.history["val_loss"]))
    best_train_loss = float(history.history["loss"][best_epoch_idx])
    best_train_acc = float(history.history["accuracy"][best_epoch_idx])
    best_val_loss = float(history.history["val_loss"][best_epoch_idx])

    # Exact validation probabilities from best restored weights
    val_probs = model.predict(val_ds, verbose=0).ravel()
    val_metrics_05 = compute_binary_metrics(y_val, val_probs, threshold=0.50)

    opt_thresh, val_metrics_opt = optimize_threshold_on_validation(
        y_val=y_val,
        val_prob=val_probs,
        objective=str(config["project"].get("primary_metric", "macro_f1")),
        min_specificity=float(t_cfg.get("min_specificity_constraint", 0.70)),
    )

    curve_path = save_learning_curves(
        history.history,
        run_id=f"{run_id}_seed{seed}",
        output_path=Path(p_cfg["plots_dir"]) / f"{run_id}_seed{seed}_curves.png",
    )

    hyperparams = {
        "model_type": m_cfg["type"],
        "preprocessing": prep_mode,
        "optimizer": t_cfg.get("optimizer"),
        "learning_rate": t_cfg.get("learning_rate"),
        "momentum": t_cfg.get("momentum"),
        "batch_size": batch_size,
        "base_filters": m_cfg.get("base_filters"),
        "dense_units": m_cfg.get("dense_units"),
        "use_dropout": m_cfg.get("use_dropout"),
        "dropout_rate": m_cfg.get("dropout_rate"),
        "augmentation_enabled": config.get("augmentation", {}).get("enabled", False),
        "class_weights_enabled": use_cw,
        "class_weights": class_weights,
        "precision_policy": runtime_info["precision_policy"],
    }

    row = {
        "run_id": run_id,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "author": author,
        "model": m_cfg["type"],
        "preprocessing": prep_mode,
        "optimizer": t_cfg.get("optimizer"),
        "learning_rate": float(t_cfg.get("learning_rate")),
        "batch_size": batch_size,
        "dropout_enabled": bool(m_cfg.get("use_dropout", True)),
        "dropout_rate": float(m_cfg.get("dropout_rate", 0.0)),
        "augmentation_enabled": bool(config.get("augmentation", {}).get("enabled", False)),
        "class_weights_enabled": use_cw,
        "base_filters": m_cfg.get("base_filters", "N/A"),
        "random_seed": seed,
        "epochs_trained": len(history.history["loss"]),
        "training_time_sec": elapsed_sec,
        "under_30_min": under_30_min,
        "total_params": param_counts["total_params"],
        "trainable_params": param_counts["trainable_params"],
        "train_loss": round(best_train_loss, 5),
        "train_accuracy": round(best_train_acc, 5),
        "val_loss": round(best_val_loss, 5),
        "val_accuracy": round(val_metrics_05["accuracy"], 5),
        "val_precision": round(val_metrics_05["precision"], 5),
        "val_pneumonia_recall": round(val_metrics_05["pneumonia_recall"], 5),
        "val_specificity": round(val_metrics_05["specificity"], 5),
        "val_f1": round(val_metrics_05["f1"], 5),
        "val_macro_f1": round(val_metrics_05["macro_f1"], 5),
        "val_roc_auc": round(val_metrics_05["roc_auc"], 5),
        "val_opt_threshold": opt_thresh,
        "val_opt_macro_f1": round(val_metrics_opt["macro_f1"], 5),
        "val_opt_pneumonia_recall": round(val_metrics_opt["pneumonia_recall"], 5),
        "val_opt_specificity": round(val_metrics_opt["specificity"], 5),
        "hyperparameters_json": json.dumps(hyperparams),
        "checkpoint_path": str(ckpt_path) if save_checkpoint else "",
    }

    if log_to_master:
        append_experiment_log(row, Path(p_cfg["experiments_dir"]) / "experiment_log.csv")

    run_summary = {
        "row": row,
        "runtime_info": runtime_info,
        "val_metrics_at_0_5": val_metrics_05,
        "val_metrics_at_opt_threshold": val_metrics_opt,
        "curve_path": str(curve_path),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    save_json(run_summary, Path(p_cfg["reports_dir"]) / f"{run_id}_seed{seed}_summary.json")

    print(
        f"[train] Done '{run_id}' in {elapsed_sec:.1f}s (<30m={under_30_min}) | "
        f"val_macro_f1@0.5={val_metrics_05['macro_f1']:.4f} | "
        f"val_pneu_recall={val_metrics_05['pneumonia_recall']:.4f} | "
        f"val_spec={val_metrics_05['specificity']:.4f} | "
        f"val_roc_auc={val_metrics_05['roc_auc']:.4f} | opt_thr={opt_thresh}"
    )
    del model, train_ds, val_ds
    tf.keras.backend.clear_session()
    gc.collect()
    return run_summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-run training."""
    parser = argparse.ArgumentParser(description="Train a single AIE231 Chest X-Ray model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--run-id", type=str, default=None, help="Override run_id.")
    parser.add_argument("--author", type=str, default=None, help="Override experiment author.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    overrides: Dict[str, Any] = {}
    if args.seed is not None:
        overrides["training.seed"] = args.seed
    if args.run_id is not None:
        overrides["experiment.run_id"] = args.run_id
    if args.author is not None:
        overrides["experiment.author"] = args.author
    if args.epochs is not None:
        overrides["training.epochs"] = args.epochs
    if overrides:
        cfg = apply_dot_overrides(cfg, overrides)
    train_from_config(cfg)
