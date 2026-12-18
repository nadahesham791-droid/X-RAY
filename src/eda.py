"""Reusable Phase 1 EDA visualization generator (imported by notebooks/01_dataset_audit_eda.ipynb)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image


def generate_all_eda_figures(
    audit_df: pd.DataFrame,
    split_report: Dict,
    output_dir: Path | str = Path("experiments/plots"),
    seed: int = 42,
) -> List[Path]:
    """Generate all 6+ mandatory, publication-ready EDA figures from audited data.

    Figures created:
    1. eda_01_class_distribution.png   — Original vs re-engineered Train/Val/Test counts.
    2. eda_02_sample_normal.png        — 3x3 representative NORMAL chest X-rays with sizes/modes.
    3. eda_03_sample_pneumonia.png     — 3x3 representative PNEUMONIA X-rays (bacteria & virus).
    4. eda_04_image_dimensions.png     — Width vs Height scatter + aspect ratio histograms.
    5. eda_05_pixel_intensity.png      — Mean/Std intensity distributions + RGB vs Grayscale bar.
    6. eda_06_class_imbalance.png      — Imbalance ratio, subtype breakdown & class weights chart.

    Parameters
    ----------
    audit_df : pd.DataFrame
        Full audited metadata DataFrame returned by `src.data.audit_dataset`.
    split_report : dict
        Split report dictionary returned by `src.data.create_leak_free_splits`.
    output_dir : Path or str
        Directory where PNG figures will be saved.
    seed : int
        Random seed for deterministic representative sample grids.

    Returns
    -------
    list[Path]
        Paths to all generated PNG figures.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    rng = np.random.default_rng(seed)
    saved: List[Path] = []

    # 1. Class distribution across original vs leak-free splits
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    orig_ct = (
        audit_df.groupby(["orig_split", "class_name"])
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "val", "test"])
        .fillna(0)
    )
    orig_ct.plot(kind="bar", ax=axes[0], color=["#2a9d8f", "#e76f51"], edgecolor="black")
    axes[0].set_title("Original Kaggle Partition (Note: Tiny 16-Image Val Split)")
    axes[0].set_xlabel("Original Partition")
    axes[0].set_ylabel("Number of Radiographs")
    axes[0].tick_params(axis="x", rotation=0)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", fontsize=8)

    new_counts = pd.DataFrame(
        {
            "NORMAL": [split_report["counts"][s]["NORMAL"] for s in ("train", "val", "test")],
            "PNEUMONIA": [
                split_report["counts"][s]["PNEUMONIA"] for s in ("train", "val", "test")
            ],
        },
        index=["train (85% dev)", "val (15% dev)", "test (untouched)"],
    )
    new_counts.plot(kind="bar", ax=axes[1], color=["#2a9d8f", "#e76f51"], edgecolor="black")
    axes[1].set_title("Re-Engineered Leak-Free Partition (Patient-Grouped 85/15 Dev)")
    axes[1].set_xlabel("Final Partition")
    axes[1].set_ylabel("Number of Radiographs")
    axes[1].tick_params(axis="x", rotation=0)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%d", fontsize=8)

    fig.tight_layout()
    p1 = out / "eda_01_class_distribution.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(p1)

    # 2 & 3. Sample image grids (NORMAL & PNEUMONIA)
    for idx_fig, (cls_name, fname) in enumerate(
        [("NORMAL", "eda_02_sample_normal.png"), ("PNEUMONIA", "eda_03_sample_pneumonia.png")]
    ):
        subset = audit_df.loc[audit_df["class_name"] == cls_name]
        sample_n = min(9, len(subset))
        chosen = subset.iloc[rng.choice(len(subset), size=sample_n, replace=False)]
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        fig.suptitle(f"Representative {cls_name} Pediatric Chest X-Rays (Size, Mode, Subtype)", fontsize=13)
        for ax, (_, row) in zip(axes.ravel(), chosen.iterrows()):
            with Image.open(row["filepath"]) as im:
                ax.imshow(im.convert("L"), cmap="gray")
            ax.set_title(
                f"{row['subtype']} | {row['width']}x{row['height']} ({row['mode']})",
                fontsize=8,
            )
            ax.axis("off")
        for ax in axes.ravel()[sample_n:]:
            ax.axis("off")
        fig.tight_layout()
        p_grid = out / fname
        fig.savefig(p_grid, dpi=180)
        plt.close(fig)
        saved.append(p_grid)

    # 4. Image width & height distributions + aspect ratio
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.scatterplot(
        data=audit_df,
        x="width",
        y="height",
        hue="class_name",
        alpha=0.35,
        s=15,
        palette={"NORMAL": "#2a9d8f", "PNEUMONIA": "#e76f51"},
        ax=axes[0],
    )
    axes[0].set_title("Native Radiograph Dimensions (Width vs. Height)")
    axes[0].set_xlabel("Width (pixels)")
    axes[0].set_ylabel("Height (pixels)")

    sns.histplot(
        data=audit_df,
        x="aspect_ratio",
        hue="class_name",
        kde=True,
        bins=35,
        palette={"NORMAL": "#2a9d8f", "PNEUMONIA": "#e76f51"},
        ax=axes[1],
    )
    axes[1].set_title("Aspect Ratio (Width / Height) Distribution by Class")
    axes[1].set_xlabel("Aspect Ratio")
    axes[1].set_ylabel("Image Count")
    fig.tight_layout()
    p4 = out / "eda_04_image_dimensions.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    saved.append(p4)

    # 5. Pixel intensity distribution + RGB vs Grayscale color modes
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(
        data=audit_df,
        x="mean_intensity",
        hue="class_name",
        kde=True,
        bins=40,
        palette={"NORMAL": "#2a9d8f", "PNEUMONIA": "#e76f51"},
        ax=axes[0],
    )
    axes[0].set_title("Mean Grayscale Pixel Intensity Distribution (Confounding Check)")
    axes[0].set_xlabel("Mean Pixel Intensity [0-255]")
    axes[0].set_ylabel("Image Count")

    mode_counts = audit_df.groupby(["class_name", "mode"]).size().unstack(fill_value=0)
    mode_counts.plot(kind="bar", stacked=True, ax=axes[1], colormap="Set2", edgecolor="black")
    axes[1].set_title("Color Mode Breakdown (1-Channel Grayscale 'L' vs 3-Channel 'RGB')")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Image Count")
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    p5 = out / "eda_05_pixel_intensity.png"
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    saved.append(p5)

    # 6. Class imbalance & subtype visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    tr_norm = split_report["counts"]["train"]["NORMAL"]
    tr_pneu = split_report["counts"]["train"]["PNEUMONIA"]
    tr_total = tr_norm + tr_pneu
    w_norm = tr_total / (2.0 * max(tr_norm, 1))
    w_pneu = tr_total / (2.0 * max(tr_pneu, 1))

    axes[0].bar(
        ["NORMAL (Class 0)\nMinority", "PNEUMONIA (Class 1)\nMajority"],
        [tr_norm / tr_total * 100, tr_pneu / tr_total * 100],
        color=["#2a9d8f", "#e76f51"],
        edgecolor="black",
    )
    axes[0].set_title(
        f"Training Split Imbalance (~{tr_pneu / max(tr_norm, 1):.2f}:1) & Balanced Class Weights"
    )
    axes[0].set_ylabel("Percentage of Training Set (%)")
    axes[0].set_ylim(0, 100)
    axes[0].text(0, tr_norm / tr_total * 100 + 2, f"w0 = {w_norm:.2f}", ha="center", fontweight="bold")
    axes[0].text(1, tr_pneu / tr_total * 100 + 2, f"w1 = {w_pneu:.2f}", ha="center", fontweight="bold")

    subtype_ct = audit_df["subtype"].value_counts()
    subtype_ct.plot(kind="bar", ax=axes[1], color="#457b9d", edgecolor="black")
    axes[1].set_title("Underlying Clinical Subtypes Parsed from Filenames")
    axes[1].set_xlabel("Subtype")
    axes[1].set_ylabel("Total Radiographs")
    axes[1].tick_params(axis="x", rotation=0)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%d", fontsize=9)

    fig.tight_layout()
    p6 = out / "eda_06_class_imbalance.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    saved.append(p6)

    return saved
