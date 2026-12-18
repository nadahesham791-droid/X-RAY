"""Phase 11 & Bonus: Held-out Test Set Evaluation and TFLite Optimization Benchmark.

IMPORTANT TEST SET DISCIPLINE:
Invoke this script ONLY AFTER all hyperparameter tuning, ablation studies, and model
selection decisions have been frozen using the Validation set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.baselines import MajorityClassBaseline
from src.data import load_manifests
from src.preprocessing import build_tf_dataset
from src.utils import (
    compute_binary_metrics,
    get_file_size_mb,
    load_config,
    save_json,
)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
) -> Path:
    """Plot and save a labelled 2x2 Confusion Matrix heatmap with raw counts & row percentages."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["NORMAL (0)", "PNEUMONIA (1)"],
        yticklabels=["NORMAL (0)", "PNEUMONIA (1)"],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(
    model_probs: Dict[str, np.ndarray],
    y_true: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot comparative ROC and Precision-Recall curves across all evaluated models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))

    for name, probs in model_probs.items():
        metrics = compute_binary_metrics(y_true, probs, threshold=0.50)
        fpr, tpr, _ = roc_curve(y_true, probs)
        axes[0].plot(
            fpr, tpr, linewidth=2, label=f"{name} (AUC={metrics['roc_auc']:.4f})"
        )

        prec, rec, _ = precision_recall_curve(y_true, probs)
        axes[1].plot(
            rec, prec, linewidth=2, label=f"{name} (AP={metrics['pr_auc']:.4f})"
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random (AUC=0.500)")
    axes[0].set_title("Held-Out Test ROC Curve (Positive Class: PNEUMONIA)")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Pneumonia Recall)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("Held-Out Test Precision-Recall Curve")
    axes[1].set_xlabel("Pneumonia Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def evaluate_keras_checkpoint(
    model_path: Path | str,
    test_df: pd.DataFrame,
    preprocessing_mode: str,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    threshold: float = 0.50,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluate a saved Keras `.keras` model on the held-out Test Set."""
    model = tf.keras.models.load_model(str(model_path), compile=False)
    test_ds = build_tf_dataset(
        test_df,
        preprocessing_mode=preprocessing_mode,
        image_size=image_size,
        batch_size=batch_size,
        is_training=False,
        cache=False,
    )
    y_test = test_df["label"].to_numpy(dtype=int)

    t0 = time.perf_counter()
    probs = model.predict(test_ds, verbose=0).ravel()
    total_inf_sec = time.perf_counter() - t0
    ms_per_image = (total_inf_sec / max(len(y_test), 1)) * 1000.0

    metrics_05 = compute_binary_metrics(y_test, probs, threshold=0.50)
    metrics_opt = compute_binary_metrics(y_test, probs, threshold=threshold)
    y_pred_opt = (probs >= threshold).astype(int)
    cls_report = classification_report(
        y_test,
        y_pred_opt,
        target_names=["NORMAL", "PNEUMONIA"],
        output_dict=True,
        zero_division=0,
    )

    result = {
        "model_path": str(model_path),
        "model_size_mb": get_file_size_mb(model_path),
        "batch_inference_ms_per_image": round(ms_per_image, 3),
        "test_metrics_at_0_5": metrics_05,
        "test_metrics_at_val_threshold": metrics_opt,
        "classification_report_at_val_threshold": cls_report,
    }
    return result, probs


def benchmark_tflite_optimization(
    keras_model_path: Path | str,
    test_df: pd.DataFrame,
    preprocessing_mode: str,
    image_size: Tuple[int, int] = (224, 224),
    threshold: float = 0.50,
    output_dir: Path | str = Path("models/final"),
    max_latency_samples: int = 100,
) -> Dict[str, Any]:
    """Bonus (+5%): Convert final Keras model to FP16 & Dynamic-Range TFLite and benchmark.

    Measures exact model size on disk (MB), single-image latency (ms), and Test Macro-F1
    on the held-out test set before vs after optimization.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.mixed_precision.set_global_policy("float32")
    model = tf.keras.models.load_model(str(keras_model_path), compile=False)

    # Prepare numpy test images once using exact same preprocessing
    test_ds = build_tf_dataset(
        test_df,
        preprocessing_mode=preprocessing_mode,
        image_size=image_size,
        batch_size=32,
        is_training=False,
    )
    x_chunks, y_chunks = [], []
    for xb, yb in test_ds:
        x_chunks.append(xb.numpy())
        y_chunks.append(yb.numpy())
    x_test = np.concatenate(x_chunks, axis=0).astype(np.float32)
    y_test = np.concatenate(y_chunks, axis=0).astype(int)

    # Single-image Keras latency benchmark
    n_lat = min(max_latency_samples, len(x_test))
    _ = model(x_test[:1], training=False)  # Warmup
    t0 = time.perf_counter()
    for i in range(n_lat):
        _ = model(x_test[i : i + 1], training=False)
    keras_single_ms = ((time.perf_counter() - t0) / n_lat) * 1000.0
    keras_probs = model.predict(x_test, batch_size=32, verbose=0).ravel()
    keras_metrics = compute_binary_metrics(y_test, keras_probs, threshold=threshold)

    variants = {
        "keras_fp32": {
            "path": str(keras_model_path),
            "size_mb": get_file_size_mb(keras_model_path),
            "single_image_latency_ms": round(keras_single_ms, 2),
            "test_macro_f1": round(keras_metrics["macro_f1"], 4),
            "test_pneumonia_recall": round(keras_metrics["pneumonia_recall"], 4),
            "test_specificity": round(keras_metrics["specificity"], 4),
            "test_roc_auc": round(keras_metrics["roc_auc"], 4),
        }
    }

    for tag, mode in [("tflite_fp16", "fp16"), ("tflite_dynamic_int8", "dynamic")]:
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if mode == "fp16":
                converter.target_spec.supported_types = [tf.float16]
            tflite_bytes = converter.convert()
        except Exception:
            # Fallback: rebuild concrete function in float32 if checkpoint was saved with mixed_float16
            @tf.function(
                input_signature=[
                    tf.TensorSpec(
                        shape=[1, image_size[0], image_size[1], 3], dtype=tf.float32
                    )
                ]
            )
            def _serving_fn(inp):
                return model(inp, training=False)

            concrete = _serving_fn.get_concrete_function()
            converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if mode == "fp16":
                converter.target_spec.supported_types = [tf.float16]
            tflite_bytes = converter.convert()

        tflite_path = out_dir / f"pneumonia_final_{tag}.tflite"
        tflite_path.write_bytes(tflite_bytes)

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_det = interpreter.get_input_details()[0]
        out_det = interpreter.get_output_details()[0]

        probs_list = []
        t_start = time.perf_counter()
        from tqdm import tqdm

        for i in tqdm(range(len(x_test)), desc=f"Evaluating {tag}"):
            interpreter.set_tensor(in_det["index"], x_test[i : i + 1])
            interpreter.invoke()
            out_val = interpreter.get_tensor(out_det["index"]).ravel()[0]
            probs_list.append(float(out_val))
        total_ms = ((time.perf_counter() - t_start) / len(x_test)) * 1000.0
        t_metrics = compute_binary_metrics(y_test, np.array(probs_list), threshold=threshold)

        variants[tag] = {
            "path": str(tflite_path.as_posix()),
            "size_mb": get_file_size_mb(tflite_path),
            "size_reduction_pct": round(
                (1.0 - get_file_size_mb(tflite_path) / max(get_file_size_mb(keras_model_path), 1e-6))
                * 100.0,
                2,
            ),
            "single_image_latency_ms": round(total_ms, 2),
            "test_macro_f1": round(t_metrics["macro_f1"], 4),
            "test_pneumonia_recall": round(t_metrics["pneumonia_recall"], 4),
            "test_specificity": round(t_metrics["specificity"], 4),
            "test_roc_auc": round(t_metrics["roc_auc"], 4),
        }

    return variants


def run_full_test_evaluation(
    base_config_path: Path | str = Path("configs/base.yaml"),
    run_tflite_bonus: bool = True,
) -> Dict[str, Any]:
    """Run held-out Test Set evaluation across all baselines, Models A/B/C, and 3-seed final runs."""
    cfg = load_config(base_config_path)
    p_cfg = cfg["paths"]
    train_df, _, test_df = load_manifests(p_cfg["manifests_dir"])
    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    plots_dir = Path(p_cfg["plots_dir"])
    reports_dir = Path(p_cfg["reports_dir"])
    ckpt_dir = Path(p_cfg["checkpoints_dir"])
    meta_path = Path(p_cfg["metadata_dir"]) / "model_metadata.json"

    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    opt_thresh = float(metadata.get("optimal_threshold", 0.50))

    comparison_rows: List[Dict[str, Any]] = []
    roc_probs: Dict[str, np.ndarray] = {}

    # 1. Baseline 1: Majority Class
    maj = MajorityClassBaseline().fit(y_train)
    maj_probs = maj.predict_proba(len(y_test))
    maj_m = compute_binary_metrics(y_test, maj_probs, threshold=0.50)
    comparison_rows.append(
        {"model": "Baseline 1: Majority Class", "threshold": 0.50, **maj_m}
    )

    # 2. Baseline 2: 64x64 Single-Layer MLP (if saved)
    mlp_path = ckpt_dir / "baseline_mlp_best.keras"
    if mlp_path.exists():
        mlp_eval, mlp_probs = evaluate_keras_checkpoint(
            mlp_path, test_df, preprocessing_mode="mlp", image_size=(64, 64), threshold=0.50
        )
        comparison_rows.append(
            {
                "model": "Baseline 2: 1-Layer MLP (64x64)",
                "threshold": 0.50,
                **mlp_eval["test_metrics_at_0_5"],
            }
        )
        roc_probs["Baseline 2: MLP"] = mlp_probs

    # 3. Models A, B, C checkpoints if present
    candidates = [
        ("Model A: Custom CNN", ckpt_dir / "model_a_custom_cnn_best.keras", "cnn", 0.50),
        ("Model B: VGG16 Frozen", ckpt_dir / "model_b_vgg16_frozen_best.keras", "vgg16", 0.50),
        (
            "Model C: VGG16 Fine-Tuned (thr=0.50)",
            Path(p_cfg["final_model_dir"]) / "pneumonia_final_model.keras",
            metadata.get("preprocessing_mode", "vgg16"),
            0.50,
        ),
        (
            f"Final Selected Model (val thr={opt_thresh:.2f})",
            Path(p_cfg["final_model_dir"]) / "pneumonia_final_model.keras",
            metadata.get("preprocessing_mode", "vgg16"),
            opt_thresh,
        ),
    ]

    final_probs = None
    detailed_results: Dict[str, Any] = {}
    for label, path, prep, thr in candidates:
        if not path.exists():
            continue
        ev, probs = evaluate_keras_checkpoint(
            path,
            test_df,
            preprocessing_mode=prep,
            image_size=tuple(cfg["data"]["image_size"]),
            batch_size=int(cfg["training"]["batch_size"]),
            threshold=thr,
        )
        detailed_results[label] = ev
        metrics_to_log = ev["test_metrics_at_val_threshold"]
        comparison_rows.append({"model": label, **metrics_to_log})
        if "thr=0.50" not in label:
            roc_probs[label] = probs
        if "Final Selected Model" in label:
            final_probs = probs

    # 4. Evaluate ALL 3 random seeds of the final configuration on Test Set (mean +/- std)
    three_seed_test_rows = []
    if metadata and "three_seed_runs" in metadata:
        for run in metadata["three_seed_runs"]:
            ckpt = Path(run.get("checkpoint_path", ""))
            if ckpt.exists():
                ev_s, _ = evaluate_keras_checkpoint(
                    ckpt,
                    test_df,
                    preprocessing_mode=metadata["preprocessing_mode"],
                    image_size=tuple(metadata["image_size"]),
                    threshold=float(run.get("val_opt_threshold", 0.50)),
                )
                three_seed_test_rows.append(
                    {
                        "seed": int(run["random_seed"]),
                        "val_opt_threshold": float(run.get("val_opt_threshold", 0.50)),
                        **ev_s["test_metrics_at_val_threshold"],
                    }
                )

    three_seed_test_summary = {}
    if three_seed_test_rows:
        df_s3 = pd.DataFrame(three_seed_test_rows)
        for col in [
            "accuracy",
            "precision",
            "pneumonia_recall",
            "specificity",
            "f1",
            "macro_f1",
            "roc_auc",
        ]:
            vals = df_s3[col].astype(float).to_numpy()
            three_seed_test_summary[col] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5),
            }

    # Plots & saved test predictions
    if final_probs is not None:
        pred_df = test_df.copy()
        pred_df["y_prob"] = final_probs
        pred_df["y_pred_05"] = (final_probs >= 0.50).astype(int)
        pred_df["y_pred_opt"] = (final_probs >= opt_thresh).astype(int)
        pred_df.to_csv(reports_dir / "final_test_predictions.csv", index=False)

        plot_confusion_matrix(
            y_test,
            pred_df["y_pred_05"].to_numpy(),
            title="Final Model Confusion Matrix (Held-Out Test, Threshold = 0.50)",
            out_path=plots_dir / "test_confusion_matrix_thr05.png",
        )
        plot_confusion_matrix(
            y_test,
            pred_df["y_pred_opt"].to_numpy(),
            title=f"Final Model Confusion Matrix (Held-Out Test, Val-Tuned Threshold = {opt_thresh:.2f})",
            out_path=plots_dir / "test_confusion_matrix_opt.png",
        )

    if roc_probs:
        plot_roc_and_pr_curves(
            roc_probs, y_test, out_path=plots_dir / "test_roc_pr_curves.png"
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(Path(p_cfg["experiments_dir"]) / "test_model_comparison.csv", index=False)

    # Bonus: TFLite Quantization Benchmark
    tflite_bench = None
    final_model_path = Path(p_cfg["final_model_dir"]) / "pneumonia_final_model.keras"
    if run_tflite_bonus and final_model_path.exists():
        tflite_bench = benchmark_tflite_optimization(
            keras_model_path=final_model_path,
            test_df=test_df,
            preprocessing_mode=metadata.get("preprocessing_mode", "vgg16"),
            image_size=tuple(cfg["data"]["image_size"]),
            threshold=opt_thresh,
            output_dir=Path(p_cfg["final_model_dir"]),
        )

    # Update metadata with verified disk size & test latency
    if metadata and final_model_path.exists():
        metadata["model_size_mb"] = get_file_size_mb(final_model_path)
        if tflite_bench:
            metadata["single_image_latency_ms"] = tflite_bench["keras_fp32"][
                "single_image_latency_ms"
            ]
            metadata["tflite_benchmark"] = tflite_bench
        metadata["three_seed_test_summary"] = three_seed_test_summary
        save_json(metadata, meta_path)

    full_eval = {
        "comparison_table": comparison_rows,
        "three_seed_test_runs": three_seed_test_rows,
        "three_seed_test_summary": three_seed_test_summary,
        "detailed_results": detailed_results,
        "tflite_bonus_benchmark": tflite_bench,
    }
    save_json(full_eval, reports_dir / "final_test_evaluation.json")

    # Auto-write FINAL_RESULTS_SUMMARY.md from REAL test outputs
    _write_final_results_markdown(comp_df, three_seed_test_summary, tflite_bench)
    print("\n=== Held-Out Test Comparison ===")
    print(
        comp_df[
            [
                "model",
                "threshold",
                "accuracy",
                "precision",
                "pneumonia_recall",
                "specificity",
                "macro_f1",
                "roc_auc",
            ]
        ].to_string(index=False)
    )
    return full_eval


def _write_final_results_markdown(
    comp_df: pd.DataFrame,
    three_seed_test_summary: Dict[str, Any],
    tflite_bench: Optional[Dict[str, Any]],
    out_path: Path = Path("FINAL_RESULTS_SUMMARY.md"),
) -> None:
    """Populate FINAL_RESULTS_SUMMARY.md strictly from verified test execution outputs."""
    lines = [
        "# FINAL RESULTS SUMMARY (Verified Held-Out Test Set Outputs)",
        "",
        "Generated automatically by `src/evaluate.py` strictly after validation-based model selection.",
        "",
        "## 1. Held-Out Test Model Comparison",
        "",
        comp_df[
            [
                "model",
                "threshold",
                "accuracy",
                "precision",
                "pneumonia_recall",
                "specificity",
                "f1",
                "macro_f1",
                "roc_auc",
                "fn",
                "fp",
            ]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
    ]

    if three_seed_test_summary:
        lines.extend(
            [
                "## 2. Final Selected Model — Three-Seed Test Stability (Mean ± Std)",
                "",
                "| Metric | Mean ± Std |",
                "| :--- | :---: |",
            ]
        )
        for k, v in three_seed_test_summary.items():
            lines.append(f"| `{k}` | {v['mean']:.4f} ± {v['std']:.4f} |")
        lines.append("")

    if tflite_bench:
        lines.extend(
            [
                "## 3. Bonus: Model Size & Speed Optimization (TFLite Quantization)",
                "",
                "| Format | Disk Size (MB) | Single-Image Latency (ms) | Test Macro-F1 | Pneumonia Recall | Specificity |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, info in tflite_bench.items():
            lines.append(
                f"| `{name}` | {info['size_mb']:.2f} | {info['single_image_latency_ms']:.2f} | "
                f"{info['test_macro_f1']:.4f} | {info['test_pneumonia_recall']:.4f} | "
                f"{info['test_specificity']:.4f} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate frozen final models on the held-out Test Set."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--skip-tflite", action="store_true")
    args = parser.parse_args()
    run_full_test_evaluation(args.config, run_tflite_bonus=not args.skip_tflite)
