"""Phase 8 Mandatory Requirement: Manual training step with tf.GradientTape.

Demonstrates explicit:
1. Forward pass.
2. Binary cross-entropy loss calculation.
3. Gradient calculation via `tf.GradientTape`.
4. Parameter update via `optimizer.apply_gradients`.
5. Before/after loss verification showing strictly decreasing loss and non-zero weight update.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data import load_manifests
from src.models import build_custom_cnn
from src.preprocessing import build_tf_dataset
from src.utils import save_json, set_global_seed


def run_manual_gradient_tape_step(
    x_batch: tf.Tensor,
    y_batch: tf.Tensor,
    model: Optional[tf.keras.Model] = None,
    learning_rate: float = 1e-3,
    n_steps: int = 5,
    seed: int = 42,
    save_report_path: Optional[Path | str] = None,
    save_plot_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Execute explicit manual `tf.GradientTape` update steps and verify loss decrease.

    Parameters
    ----------
    x_batch : tf.Tensor
        Input mini-batch tensor of shape (B, H, W, 3) normalized to [0, 1].
    y_batch : tf.Tensor
        Binary ground-truth labels of shape (B,) or (B, 1).
    model : tf.keras.Model, optional
        Model to update (defaults to Model A Custom CNN).
    learning_rate : float
        Optimizer learning rate.
    n_steps : int
        Number of manual gradient steps to trace (step 1 is verified explicitly).
    seed : int
        Reproducible random seed.
    save_report_path : Path or str, optional
        Optional JSON output file documenting exact executed values.
    save_plot_path : Path or str, optional
        Optional PNG output chart plotting loss across the manual steps.

    Returns
    -------
    dict
        Detailed execution evidence (loss before/after step 1, gradient norms, weight delta).
    """
    set_global_seed(seed)
    if model is None:
        h, w, c = int(x_batch.shape[1]), int(x_batch.shape[2]), int(x_batch.shape[3])
        model = build_custom_cnn(
            input_shape=(h, w, c),
            base_filters=32,
            num_blocks=4,
            dense_units=128,
            use_batchnorm=True,
            use_dropout=False,  # Deterministic forward pass for clean before/after loss check
        )

    loss_fn = tf.keras.losses.BinaryCrossentropy()
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    y_true = tf.reshape(tf.cast(y_batch, tf.float32), (-1, 1))
    x_in = tf.cast(x_batch, tf.float32)

    # Snapshot initial weights to verify non-zero parameter updates
    initial_weights = [tf.identity(v) for v in model.trainable_variables]

    # Measure initial loss BEFORE any update using consistent training-mode BatchNorm stats
    # (Dropout is disabled in this demo so forward pass is 100% deterministic).
    initial_preds = model(x_in, training=True)
    loss_before_step1 = float(loss_fn(y_true, initial_preds).numpy())

    step_logs = []
    loss_trace = [loss_before_step1]

    for step in range(1, n_steps + 1):
        # 1 & 2. Forward pass + Loss calculation inside GradientTape context
        with tf.GradientTape() as tape:
            y_pred_train = model(x_in, training=True)
            step_loss_train = loss_fn(y_true, y_pred_train)

        # 3. Gradient calculation w.r.t. every trainable variable
        gradients = tape.gradient(step_loss_train, model.trainable_variables)
        assert all(g is not None for g in gradients), "Encountered None gradient!"

        grad_global_norm = float(tf.linalg.global_norm(gradients).numpy())

        # 4. Optimizer weight update
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        # 5. Re-evaluate loss AFTER update on the exact same mini-batch in the same mode
        post_preds = model(x_in, training=True)
        loss_after_eval = float(loss_fn(y_true, post_preds).numpy())
        loss_trace.append(loss_after_eval)

        step_logs.append(
            {
                "step": step,
                "train_pass_loss": round(float(step_loss_train.numpy()), 6),
                "eval_loss_after_update": round(loss_after_eval, 6),
                "gradient_global_l2_norm": round(grad_global_norm, 6),
            }
        )

    # Measure total L2 change in trainable parameters
    weight_diffs = [
        tf.norm(w_new - w_old) for w_new, w_old in zip(model.trainable_variables, initial_weights)
    ]
    total_weight_delta = float(tf.linalg.global_norm(weight_diffs).numpy())

    loss_after_step1 = step_logs[0]["eval_loss_after_update"]
    final_loss = step_logs[-1]["eval_loss_after_update"]

    evidence: Dict[str, Any] = {
        "model_name": model.name,
        "batch_size": int(x_in.shape[0]),
        "input_shape": list(x_in.shape[1:]),
        "learning_rate": learning_rate,
        "seed": seed,
        "loss_before_step1": round(loss_before_step1, 6),
        "loss_after_step1": round(loss_after_step1, 6),
        "step1_loss_delta": round(loss_after_step1 - loss_before_step1, 6),
        "final_loss_after_n_steps": round(final_loss, 6),
        "loss_decreased_after_step1": bool(loss_after_step1 < loss_before_step1),
        "loss_decreased_overall": bool(final_loss < loss_before_step1),
        "weight_update_l2_norm": round(total_weight_delta, 6),
        "weights_updated": bool(total_weight_delta > 0.0),
        "step_logs": step_logs,
    }

    if save_report_path is not None:
        save_json(evidence, save_report_path)

    if save_plot_path is not None:
        out_plot = Path(save_plot_path)
        out_plot.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.plot(range(0, n_steps + 1), loss_trace, marker="o", linewidth=2, color="#1f77b4")
        ax.set_title("Manual tf.GradientTape Training Step Verification (Model A Custom CNN)")
        ax.set_xlabel("Manual Gradient Update Step")
        ax.set_ylabel("Binary Cross-Entropy Loss")
        ax.set_xticks(range(0, n_steps + 1))
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_plot, dpi=200)
        plt.close(fig)

    return evidence


def main() -> None:
    """CLI entry point executing the manual GradientTape demonstration on a real X-ray batch."""
    parser = argparse.ArgumentParser(
        description="Execute manual tf.GradientTape training step verification."
    )
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run with synthetic images (for CI testing without raw dataset).",
    )
    args = parser.parse_args()

    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        x_batch = tf.convert_to_tensor(
            rng.uniform(0.0, 1.0, size=(args.batch_size, 64, 64, 3)).astype(np.float32)
        )
        y_batch = tf.convert_to_tensor(
            rng.integers(0, 2, size=(args.batch_size,)).astype(np.float32)
        )
    else:
        train_df, _, _ = load_manifests(args.manifests_dir)
        ds = build_tf_dataset(
            train_df,
            preprocessing_mode="cnn",
            image_size=(224, 224),
            batch_size=args.batch_size,
            is_training=True,
            augmentation_cfg={"enabled": False},
            seed=args.seed,
        )
        x_batch, y_batch = next(iter(ds))

    evidence = run_manual_gradient_tape_step(
        x_batch=x_batch,
        y_batch=y_batch,
        learning_rate=args.learning_rate,
        n_steps=args.steps,
        seed=args.seed,
        save_report_path=Path("experiments/reports/gradient_tape_evidence.json"),
        save_plot_path=Path("experiments/plots/gradient_tape_loss.png"),
    )
    print("Manual tf.GradientTape Execution Result:")
    print(f"  Loss BEFORE Step 1 : {evidence['loss_before_step1']:.6f}")
    print(f"  Loss AFTER  Step 1 : {evidence['loss_after_step1']:.6f}")
    print(f"  Loss AFTER  Step {args.steps} : {evidence['final_loss_after_n_steps']:.6f}")
    print(f"  Weight L2 Delta    : {evidence['weight_update_l2_norm']:.6f}")
    print(f"  Loss Decreased?    : {evidence['loss_decreased_overall']}")


if __name__ == "__main__":
    main()
