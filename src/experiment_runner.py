"""Controlled experiment runner for AIE231 Phases 5, 6, 7, and 10.

Runs:
- Phase 5: Optimizer comparison (SGD, SGD+Momentum, Adam) with all other factors fixed.
- Phase 6: One-factor-at-a-time hyperparameter tuning (3 LRs, 3 Batch Sizes, 3 Arch filter widths).
- Phase 7: Four mandatory ablation studies (Dropout, Augmentation, Class Weights, VGG16 Fine-Tuning).
- Phase 10: Three-seed training of the final validation-selected configuration (mean +/- std).

All selection decisions use Validation metrics ONLY. Held-out Test Set is never touched here.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data import load_manifests
from src.train import train_from_config
from src.utils import apply_dot_overrides, load_config, save_json


def _plot_bar_comparison(
    df: pd.DataFrame,
    x_col: str,
    metrics: List[str],
    title: str,
    out_path: Path,
) -> None:
    """Create a grouped bar chart comparing validation metrics across controlled runs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = df.set_index(x_col)[metrics]
    ax = plot_df.plot(kind="bar", figsize=(9.5, 4.8), edgecolor="black")
    ax.set_title(title)
    ax.set_ylabel("Validation Score")
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def run_optimizer_and_tuning_suite(
    suite_cfg_path: Path | str = Path("configs/experiments.yaml"),
    max_epochs_override: int | None = None,
) -> pd.DataFrame:
    """Execute Phase 5 (Optimizer comparison) & Phase 6 (One-factor-at-a-time tuning)."""
    with open(suite_cfg_path, "r", encoding="utf-8") as fh:
        suite = yaml.safe_load(fh)

    ref_cfg = load_config(suite["reference_config"])
    train_df, val_df, _ = load_manifests(ref_cfg["paths"]["manifests_dir"])
    plots_dir = Path(ref_cfg["paths"]["plots_dir"])

    tuning_rows: List[Dict[str, Any]] = []
    # Cache identical controlled configurations by signature to avoid re-training the
    # exact same reference point 4 times across sweeps.
    cached_by_sig: Dict[tuple, Dict[str, Any]] = {}

    def _execute(study_group: str, label: str, run_id: str, author: str, overrides: Dict[str, Any]):
        cfg = apply_dot_overrides(ref_cfg, overrides)
        cfg["experiment"]["run_id"] = run_id
        cfg["experiment"]["author"] = author
        if max_epochs_override is not None:
            cfg["training"]["epochs"] = max_epochs_override

        sig = (
            cfg["model"]["type"],
            cfg["model"].get("base_filters"),
            cfg["training"]["optimizer"],
            float(cfg["training"]["learning_rate"]),
            float(cfg["training"].get("momentum", 0.0)),
            int(cfg["training"]["batch_size"]),
            int(cfg["training"]["seed"]),
            int(cfg["training"]["epochs"]),
        )
        if sig in cached_by_sig:
            print(f"[tuning] Reusing identical reference run metrics for '{run_id}' ({label})")
            row = dict(cached_by_sig[sig])
            row["run_id"] = run_id
        else:
            res = train_from_config(
                cfg,
                train_df=train_df,
                val_df=val_df,
                save_checkpoint=False,
                log_to_master=True,
                verify_hand_params=False,
            )
            row = dict(res["row"])
            cached_by_sig[sig] = dict(row)

        row["study_group"] = study_group
        row["variant_label"] = label
        tuning_rows.append(row)

    # Phase 5: Optimizer comparison (strictly identical LR, BS, arch, aug, seed)
    opt_author = suite["optimizer_comparison"]["author"]
    for item in suite["optimizer_comparison"]["runs"]:
        _execute(
            study_group="optimizer",
            label=item["optimizer"],
            run_id=item["run_id"],
            author=opt_author,
            overrides={
                "training.optimizer": item["optimizer"],
                "training.learning_rate": item["learning_rate"],
                "training.momentum": item["momentum"],
            },
        )

    # Phase 6: One-factor-at-a-time tuning
    tune_author = suite["hyperparameter_tuning"]["author"]
    for item in suite["hyperparameter_tuning"]["learning_rates"]:
        _execute(
            study_group="learning_rate",
            label=f"LR={item['learning_rate']}",
            run_id=item["run_id"],
            author=tune_author,
            overrides={"training.learning_rate": item["learning_rate"]},
        )
    for item in suite["hyperparameter_tuning"]["batch_sizes"]:
        _execute(
            study_group="batch_size",
            label=f"BS={item['batch_size']}",
            run_id=item["run_id"],
            author=tune_author,
            overrides={"training.batch_size": item["batch_size"]},
        )
    for item in suite["hyperparameter_tuning"]["architecture_base_filters"]:
        _execute(
            study_group="architecture_filters",
            label=f"BaseFilters={item['base_filters']}",
            run_id=item["run_id"],
            author=tune_author,
            overrides={"model.base_filters": item["base_filters"]},
        )

    tuning_df = pd.DataFrame(tuning_rows)
    out_csv = Path(ref_cfg["paths"]["experiments_dir"]) / "tuning_results.csv"
    tuning_df.to_csv(out_csv, index=False)

    # Generate controlled comparison figures per study group
    for grp, title in [
        ("optimizer", "Phase 5: Controlled Optimizer Comparison (Val Metrics)"),
        ("learning_rate", "Phase 6a: Learning Rate Study (One-Factor-at-a-Time)"),
        ("batch_size", "Phase 6b: Batch Size Study (One-Factor-at-a-Time)"),
        ("architecture_filters", "Phase 6c: Architecture Filter Width Study"),
    ]:
        sub = tuning_df.loc[tuning_df["study_group"] == grp]
        if not sub.empty:
            _plot_bar_comparison(
                sub,
                x_col="variant_label",
                metrics=["val_macro_f1", "val_pneumonia_recall", "val_specificity", "val_roc_auc"],
                title=title,
                out_path=plots_dir / f"tuning_{grp}.png",
            )

    return tuning_df


def run_ablation_suite(
    suite_cfg_path: Path | str = Path("configs/experiments.yaml"),
    max_epochs_override: int | None = None,
) -> pd.DataFrame:
    """Execute all four mandatory Phase 7 controlled ablation studies."""
    with open(suite_cfg_path, "r", encoding="utf-8") as fh:
        suite = yaml.safe_load(fh)

    ref_cfg = load_config(suite["reference_config"])
    train_df, val_df, _ = load_manifests(ref_cfg["paths"]["manifests_dir"])
    plots_dir = Path(ref_cfg["paths"]["plots_dir"])

    ablation_rows: List[Dict[str, Any]] = []

    for study in suite["ablation_studies"]:
        study_id = study["study_id"]
        author = study["author"]
        for var in study["variants"]:
            if "config" in var:
                cfg = load_config(var["config"])
            else:
                cfg = load_config(study["base_config"])
                cfg = apply_dot_overrides(cfg, var.get("overrides", {}))

            cfg["experiment"]["run_id"] = var["run_id"]
            cfg["experiment"]["author"] = author
            if max_epochs_override is not None:
                cfg["training"]["epochs"] = max_epochs_override

            # Save Model B & C checkpoints for Ablation 4 so Model C loads Model B weights
            save_ckpt = study_id == "ablation_4_vgg16_finetune"
            if var["run_id"] == "abl4_vgg16_finetuned":
                cfg["model"]["init_from_checkpoint"] = str(
                    Path(cfg["paths"]["checkpoints_dir"]) / "abl4_vgg16_frozen_best.keras"
                )

            res = train_from_config(
                cfg,
                train_df=train_df,
                val_df=val_df,
                save_checkpoint=save_ckpt,
                log_to_master=True,
                verify_hand_params=save_ckpt,
            )
            row = dict(res["row"])
            row["study_id"] = study_id
            row["research_question"] = study["question"]
            row["hypothesis"] = study["hypothesis"]
            row["variant_label"] = var["label"]
            ablation_rows.append(row)

        sub = pd.DataFrame([r for r in ablation_rows if r["study_id"] == study_id])
        _plot_bar_comparison(
            sub,
            x_col="variant_label",
            metrics=["val_macro_f1", "val_pneumonia_recall", "val_specificity", "val_roc_auc"],
            title=f"Ablation Study: {study_id}",
            out_path=plots_dir / f"{study_id}.png",
        )

    ablation_df = pd.DataFrame(ablation_rows)
    out_csv = Path(ref_cfg["paths"]["experiments_dir"]) / "ablation_results.csv"
    ablation_df.to_csv(out_csv, index=False)
    return ablation_df


def run_final_three_seeds(
    final_config_path: Path | str = Path("configs/vgg16_finetuned.yaml"),
    frozen_init_config_path: Path | str = Path("configs/vgg16_frozen.yaml"),
    author: str = "Member_1_TechLead",
    max_epochs_override: int | None = None,
) -> Dict[str, Any]:
    """Phase 10: Train the validation-selected final configuration across 3 random seeds.

    Reports mean +/- std across all seeds on the Validation set, saves the median/best
    checkpoint into `models/final/`, and writes `models/metadata/model_metadata.json`.
    """
    final_cfg = load_config(final_config_path)
    seeds = final_cfg.get("final_seeds", [42, 123, 2026])
    train_df, val_df, _ = load_manifests(final_cfg["paths"]["manifests_dir"])

    seed_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        # For Model C (VGG16 fine-tuned), train a matching-seed frozen Model B head first
        if final_cfg["model"]["type"] == "vgg16_finetuned":
            frozen_cfg = load_config(frozen_init_config_path)
            frozen_cfg["training"]["seed"] = int(seed)
            frozen_cfg["experiment"]["run_id"] = f"final_stage1_vgg16_frozen_seed{seed}"
            frozen_cfg["experiment"]["author"] = author
            if max_epochs_override is not None:
                frozen_cfg["training"]["epochs"] = max_epochs_override
            stage1 = train_from_config(
                frozen_cfg,
                train_df=train_df,
                val_df=val_df,
                save_checkpoint=True,
                log_to_master=True,
                verify_hand_params=(seed == seeds[0]),
            )
            stage1_ckpt = stage1["row"]["checkpoint_path"]
        else:
            stage1_ckpt = None

        run_cfg = load_config(final_config_path)
        run_cfg["training"]["seed"] = int(seed)
        run_cfg["experiment"]["run_id"] = f"final_{run_cfg['model']['type']}_seed{seed}"
        run_cfg["experiment"]["author"] = author
        if stage1_ckpt:
            run_cfg["model"]["init_from_checkpoint"] = stage1_ckpt
        if max_epochs_override is not None:
            run_cfg["training"]["epochs"] = max_epochs_override

        res = train_from_config(
            run_cfg,
            train_df=train_df,
            val_df=val_df,
            save_checkpoint=True,
            log_to_master=True,
            verify_hand_params=(seed == seeds[0]),
        )
        seed_rows.append(res["row"])

    df_seeds = pd.DataFrame(seed_rows)
    metrics_cols = [
        "val_accuracy",
        "val_precision",
        "val_pneumonia_recall",
        "val_specificity",
        "val_f1",
        "val_macro_f1",
        "val_roc_auc",
        "val_opt_macro_f1",
        "training_time_sec",
    ]
    summary_stats = {}
    for col in metrics_cols:
        vals = df_seeds[col].astype(float).to_numpy()
        summary_stats[col] = {
            "mean": round(float(np.mean(vals)), 5),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5),
        }

    # Select representative best-validation checkpoint to ship in models/final/
    best_idx = int(df_seeds["val_opt_macro_f1"].idxmax())
    best_row = df_seeds.iloc[best_idx]

    final_dir = Path(final_cfg["paths"]["final_model_dir"])
    final_dir.mkdir(parents=True, exist_ok=True)
    final_model_path = final_dir / "pneumonia_final_model.keras"
    shutil.copy2(best_row["checkpoint_path"], final_model_path)

    metadata = {
        "model_name": final_cfg["model"]["type"],
        "selected_seed": int(best_row["random_seed"]),
        "all_seeds": [int(s) for s in seeds],
        "preprocessing_mode": final_cfg["model"]["preprocessing"],
        "image_size": list(final_cfg["data"]["image_size"]),
        "class_names": final_cfg["project"]["class_names"],
        "positive_class": final_cfg["project"]["positive_class"],
        "optimal_threshold": float(best_row["val_opt_threshold"]),
        "default_threshold": 0.50,
        "total_params": int(best_row["total_params"]),
        "trainable_params": int(best_row["trainable_params"]),
        "final_model_path": str(final_model_path.as_posix()),
        "three_seed_val_summary": summary_stats,
        "three_seed_runs": seed_rows,
    }
    save_json(metadata, Path(final_cfg["paths"]["metadata_dir"]) / "model_metadata.json")
    df_seeds.to_csv(
        Path(final_cfg["paths"]["experiments_dir"]) / "final_three_seed_results.csv",
        index=False,
    )
    print("\n[3-Seed Validation Summary (mean +/- std)]")
    for k, v in summary_stats.items():
        print(f"  {k:24s}: {v['mean']:.4f} +/- {v['std']:.4f}")
    return metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run AIE231 controlled experiment suites.")
    parser.add_argument(
        "--suite",
        choices=["tuning", "ablations", "three_seeds", "all"],
        required=True,
        help="Which experiment suite to run.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--final-config", type=Path, default=Path("configs/vgg16_finetuned.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch cap for debugging.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.suite in ("tuning", "all"):
        run_optimizer_and_tuning_suite(args.config, max_epochs_override=args.epochs)
    if args.suite in ("ablations", "all"):
        run_ablation_suite(args.config, max_epochs_override=args.epochs)
    if args.suite in ("three_seeds", "all"):
        run_final_three_seeds(final_config_path=args.final_config, max_epochs_override=args.epochs)
