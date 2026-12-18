"""Dataset auditing, patient-level leak-free splitting, duplicate detection, and class weights."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

CLASS_TO_IDX = {"NORMAL": 0, "PNEUMONIA": 1}
IDX_TO_CLASS = {0: "NORMAL", 1: "PNEUMONIA"}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Kermany et al. (2018) filename patterns:
#   PNEUMONIA: person100_bacteria_475.jpeg, person1000_virus_1681.jpeg
#   NORMAL:    IM-0115-0001.jpeg, NORMAL2-IM-1427-0001.jpeg, NORMAL2-IM-1427-0001-0001.jpeg
_PNEUMONIA_RE = re.compile(r"^(person\d+)_(bacteria|virus)_(\d+)", re.IGNORECASE)
_NORMAL_RE = re.compile(r"^((?:NORMAL\d+-)?IM-\d+)(?:-\d+)*", re.IGNORECASE)


def parse_kermany_filename(filename: str, label_name: str) -> Tuple[Optional[str], str]:
    """Extract patient/study identifier and pneumonia subtype from a Kermany filename.

    Never fabricates identifiers if the filename does not match known patterns.

    Parameters
    ----------
    filename : str
        Image basename (e.g., 'person100_bacteria_475.jpeg').
    label_name : str
        Class label ('NORMAL' or 'PNEUMONIA').

    Returns
    -------
    tuple[Optional[str], str]
        (patient_id or None if unavailable, subtype in {'normal', 'bacteria', 'virus', 'unknown'}).
    """
    stem = Path(filename).stem
    m_pneu = _PNEUMONIA_RE.match(stem)
    if m_pneu:
        return m_pneu.group(1).lower(), m_pneu.group(2).lower()

    m_norm = _NORMAL_RE.match(stem)
    if m_norm:
        return m_norm.group(1).lower(), "normal"

    if label_name.upper() == "NORMAL":
        return None, "normal"
    if "bacteria" in stem.lower():
        return None, "bacteria"
    if "virus" in stem.lower():
        return None, "virus"
    return None, "unknown"


def compute_md5(file_path: Path) -> str:
    """Compute exact MD5 hash of a file to identify exact byte-level duplicates."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference perceptual hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def audit_dataset(
    raw_data_dir: Path | str,
    save_report_path: Optional[Path | str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Scan all raw images and compute exact dataset audit statistics.

    Checks: file counts, class balance, corrupted files, MD5 exact duplicates,
    dHash near-duplicates, width/height distributions, RGB vs grayscale mode counts,
    pixel intensity summaries, and patient ID availability.

    Parameters
    ----------
    raw_data_dir : Path or str
        Root directory containing train/, val/, and test/ folders.
    save_report_path : Path or str, optional
        Optional JSON output path for the audit summary.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Full image-level metadata DataFrame and structured audit summary dictionary.
    """
    root = Path(raw_data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {root}")

    rows: List[Dict[str, Any]] = []
    corrupted: List[Dict[str, str]] = []

    for orig_split in ("train", "val", "test"):
        split_dir = root / orig_split
        if not split_dir.is_dir():
            continue
        for cls_name, label_idx in CLASS_TO_IDX.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            for file_path in sorted(cls_dir.iterdir()):
                if (
                    not file_path.is_file()
                    or file_path.name.startswith("._")
                    or file_path.suffix.lower() not in VALID_EXTENSIONS
                ):
                    continue
                try:
                    with Image.open(file_path) as img:
                        img.load()
                        width, height = img.size
                        mode = img.mode
                        gray_arr = np.asarray(img.convert("L"), dtype=np.float32)
                        mean_intensity = float(gray_arr.mean())
                        std_intensity = float(gray_arr.std())
                        dhash = compute_dhash(img)
                    md5 = compute_md5(file_path)
                    patient_id, subtype = parse_kermany_filename(file_path.name, cls_name)
                    rows.append(
                        {
                            "filepath": file_path.as_posix(),
                            "filename": file_path.name,
                            "orig_split": orig_split,
                            "class_name": cls_name,
                            "label": label_idx,
                            "subtype": subtype,
                            "patient_id": patient_id,
                            "width": int(width),
                            "height": int(height),
                            "aspect_ratio": round(width / max(height, 1), 4),
                            "mode": mode,
                            "is_rgb": mode == "RGB",
                            "mean_intensity": round(mean_intensity, 2),
                            "std_intensity": round(std_intensity, 2),
                            "md5": md5,
                            "dhash": dhash,
                        }
                    )
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    corrupted.append({"filepath": str(file_path), "error": str(exc)})

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No valid images discovered under {root}")

    exact_dup_mask = df.duplicated(subset=["md5"], keep=False)
    near_dup_mask = df.duplicated(subset=["dhash"], keep=False)
    df["is_exact_duplicate"] = exact_dup_mask
    df["is_near_duplicate"] = near_dup_mask

    patient_coverage = float(df["patient_id"].notna().mean())
    split_counts = (
        df.groupby(["orig_split", "class_name"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    overall_class_counts = df["class_name"].value_counts().to_dict()
    imbalance_ratio = round(
        overall_class_counts.get("PNEUMONIA", 0)
        / max(overall_class_counts.get("NORMAL", 1), 1),
        4,
    )

    # Check cross-split exact duplicate overlap between original train+val and test
    dev_md5 = set(df.loc[df["orig_split"].isin(["train", "val"]), "md5"])
    test_md5 = set(df.loc[df["orig_split"] == "test", "md5"])
    cross_split_exact_dups = len(dev_md5.intersection(test_md5))

    dev_dhash = set(df.loc[df["orig_split"].isin(["train", "val"]), "dhash"])
    test_dhash = set(df.loc[df["orig_split"] == "test", "dhash"])
    cross_split_near_dups = len(dev_dhash.intersection(test_dhash))

    dev_patients = set(df.loc[df["orig_split"].isin(["train", "val"]), "patient_id"].dropna())
    test_patients = set(df.loc[df["orig_split"] == "test", "patient_id"].dropna())
    cross_split_patients = len(dev_patients.intersection(test_patients))

    summary: Dict[str, Any] = {
        "total_valid_images": int(len(df)),
        "corrupted_images_count": int(len(corrupted)),
        "corrupted_files": corrupted,
        "meets_aie231_min_5000": bool(len(df) >= 5000),
        "original_split_counts": split_counts,
        "overall_class_counts": {k: int(v) for k, v in overall_class_counts.items()},
        "subtype_counts": {k: int(v) for k, v in df["subtype"].value_counts().to_dict().items()},
        "pneumonia_to_normal_ratio": imbalance_ratio,
        "image_modes": {k: int(v) for k, v in df["mode"].value_counts().to_dict().items()},
        "width_stats": {
            "min": int(df["width"].min()),
            "median": float(df["width"].median()),
            "max": int(df["width"].max()),
        },
        "height_stats": {
            "min": int(df["height"].min()),
            "median": float(df["height"].median()),
            "max": int(df["height"].max()),
        },
        "exact_duplicate_rows": int(exact_dup_mask.sum()),
        "unique_md5_count": int(df["md5"].nunique()),
        "near_duplicate_dhash_rows": int(near_dup_mask.sum()),
        "patient_id_coverage_ratio": round(patient_coverage, 4),
        "unique_patient_ids": int(df["patient_id"].nunique(dropna=True)),
        "cross_split_dev_vs_test_exact_md5_overlap": int(cross_split_exact_dups),
        "cross_split_dev_vs_test_near_dhash_overlap": int(cross_split_near_dups),
        "cross_split_dev_vs_test_patient_overlap": int(cross_split_patients),
    }

    if save_report_path is not None:
        out = Path(save_report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return df, summary


def create_leak_free_splits(
    audit_df: pd.DataFrame,
    val_ratio: float = 0.15,
    seed: int = 42,
    use_patient_groups: bool = True,
    remove_exact_duplicates_in_dev: bool = True,
    manifests_dir: Optional[Path | str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Create reproducible Train / Validation / Test manifests without data leakage.

    Strategy:
    1. Keep the original held-out `test` split untouched.
    2. Combine original `train` + `val` (16 images) into the development pool.
    3. Remove any exact MD5 duplicates inside the development pool and any dev sample
       whose exact MD5 appears in `test` (preventing cross-split memorization).
    4. If `patient_id` identifiers are available for >= 95% of dev samples and
       `use_patient_groups=True`, split 85/15 using `StratifiedGroupKFold` grouped by
       patient/near-duplicate group so no patient spans Train and Validation.
       Otherwise, fall back to `StratifiedShuffleSplit` grouped by `dhash` if needed and
       explicitly document the limitation without fabricating patient IDs.

    Parameters
    ----------
    audit_df : pd.DataFrame
        Output DataFrame from `audit_dataset`.
    val_ratio : float
        Validation fraction of the development pool (default 0.15).
    seed : int
        Random seed for deterministic splitting.
    use_patient_groups : bool
        Whether to use patient-level group splitting when patient IDs exist.
    remove_exact_duplicates_in_dev : bool
        Drop exact MD5 duplicates within dev and exact MD5 overlaps with test.
    manifests_dir : Path or str, optional
        If provided, saves `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`,
        and `split_report.json`.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]
        (train_df, val_df, test_df, split_report).
    """
    test_df = audit_df.loc[audit_df["orig_split"] == "test"].copy().reset_index(drop=True)
    dev_df = (
        audit_df.loc[audit_df["orig_split"].isin(["train", "val"])]
        .copy()
        .reset_index(drop=True)
    )

    if test_df.empty or dev_df.empty:
        raise ValueError("Both development (train+val) and test partitions must be non-empty.")

    removed_cross_test_dups = 0
    removed_internal_dups = 0
    if remove_exact_duplicates_in_dev:
        test_md5_set = set(test_df["md5"])
        before = len(dev_df)
        dev_df = dev_df.loc[~dev_df["md5"].isin(test_md5_set)].copy()
        removed_cross_test_dups = before - len(dev_df)

        before_int = len(dev_df)
        dev_df = dev_df.drop_duplicates(subset=["md5"], keep="first").copy()
        removed_internal_dups = before_int - len(dev_df)
        dev_df = dev_df.reset_index(drop=True)

    patient_coverage = float(dev_df["patient_id"].notna().mean())
    used_patient_grouping = bool(use_patient_groups and patient_coverage >= 0.95)

    y_dev = dev_df["label"].to_numpy()
    n_splits = max(2, int(round(1.0 / val_ratio)))  # 0.15 -> 7 folds (~14.3% val)

    if used_patient_grouping:
        # Use genuine parsed patient_id; any rare unmatched file uses its own dhash group
        groups = dev_df["patient_id"].fillna(dev_df["dhash"]).astype(str).to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        best_split = None
        best_diff = float("inf")
        for tr_idx, va_idx in sgkf.split(dev_df, y_dev, groups):
            actual_ratio = len(va_idx) / len(dev_df)
            diff = abs(actual_ratio - val_ratio)
            if diff < best_diff:
                best_diff = diff
                best_split = (tr_idx, va_idx)
        train_idx, val_idx = best_split
        split_method = f"StratifiedGroupKFold(n_splits={n_splits}, group=patient_id)"
        patient_limitation = (
            "Patient IDs were parsed directly from Kermany et al. filenames; "
            "zero patient_id overlap verified between train and validation splits."
        )
    else:
        # Group by perceptual dhash so near-identical images never leak across train/val
        groups = dev_df["dhash"].astype(str).to_numpy()
        unique_groups = np.unique(groups)
        if len(unique_groups) >= n_splits * 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_idx, val_idx = next(sgkf.split(dev_df, y_dev, groups))
            split_method = (
                f"StratifiedGroupKFold(n_splits={n_splits}, group=dhash_no_patient_ids)"
            )
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            train_idx, val_idx = next(sss.split(dev_df, y_dev))
            split_method = f"StratifiedShuffleSplit(val_ratio={val_ratio})"
        patient_limitation = (
            "Patient identifiers were unavailable in this dataset mirror; "
            "no patient IDs were fabricated. Exact/near-duplicate leakage checks were applied, "
            "but true patient-level independence cannot be claimed."
        )

    train_df = dev_df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = dev_df.iloc[val_idx].copy().reset_index(drop=True)

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Strict leakage verification assertions
    train_paths = set(train_df["filepath"])
    val_paths = set(val_df["filepath"])
    test_paths = set(test_df["filepath"])
    assert train_paths.isdisjoint(val_paths), "Leakage: filepath overlap between train and val!"
    assert train_paths.isdisjoint(test_paths), "Leakage: filepath overlap between train and test!"
    assert val_paths.isdisjoint(test_paths), "Leakage: filepath overlap between val and test!"

    md5_tr_va = len(set(train_df["md5"]).intersection(set(val_df["md5"])))
    md5_tr_te = len(set(train_df["md5"]).intersection(set(test_df["md5"])))
    md5_va_te = len(set(val_df["md5"]).intersection(set(test_df["md5"])))

    pat_tr_va = len(
        set(train_df["patient_id"].dropna()).intersection(set(val_df["patient_id"].dropna()))
    )
    pat_tr_te = len(
        set(train_df["patient_id"].dropna()).intersection(set(test_df["patient_id"].dropna()))
    )

    if used_patient_grouping:
        assert pat_tr_va == 0, f"Patient leakage detected between train and val ({pat_tr_va})!"

    total_final = len(train_df) + len(val_df) + len(test_df)
    split_report: Dict[str, Any] = {
        "split_method": split_method,
        "seed": seed,
        "target_val_ratio_of_dev": val_ratio,
        "actual_val_ratio_of_dev": round(len(val_df) / max(len(train_df) + len(val_df), 1), 4),
        "used_patient_grouping": used_patient_grouping,
        "patient_id_coverage_in_dev": round(patient_coverage, 4),
        "patient_limitation_note": patient_limitation,
        "removed_dev_cross_test_exact_duplicates": int(removed_cross_test_dups),
        "removed_dev_internal_exact_duplicates": int(removed_internal_dups),
        "counts": {
            "train": {
                "total": int(len(train_df)),
                "NORMAL": int((train_df["label"] == 0).sum()),
                "PNEUMONIA": int((train_df["label"] == 1).sum()),
                "share_of_total": round(len(train_df) / total_final, 4),
            },
            "val": {
                "total": int(len(val_df)),
                "NORMAL": int((val_df["label"] == 0).sum()),
                "PNEUMONIA": int((val_df["label"] == 1).sum()),
                "share_of_total": round(len(val_df) / total_final, 4),
            },
            "test": {
                "total": int(len(test_df)),
                "NORMAL": int((test_df["label"] == 0).sum()),
                "PNEUMONIA": int((test_df["label"] == 1).sum()),
                "share_of_total": round(len(test_df) / total_final, 4),
            },
        },
        "leakage_checks": {
            "train_val_md5_overlap": int(md5_tr_va),
            "train_test_md5_overlap": int(md5_tr_te),
            "val_test_md5_overlap": int(md5_va_te),
            "train_val_patient_overlap": int(pat_tr_va),
            "train_test_patient_overlap": int(pat_tr_te),
        },
    }

    if manifests_dir is not None:
        m_dir = Path(manifests_dir)
        m_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(m_dir / "train_manifest.csv", index=False)
        val_df.to_csv(m_dir / "val_manifest.csv", index=False)
        test_df.to_csv(m_dir / "test_manifest.csv", index=False)
        (m_dir / "split_report.json").write_text(
            json.dumps(split_report, indent=2), encoding="utf-8"
        )

    return train_df, val_df, test_df, split_report


def load_manifests(
    manifests_dir: Path | str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load previously generated Train, Validation, and Test CSV manifests."""
    m_dir = Path(manifests_dir)
    train_df = pd.read_csv(m_dir / "train_manifest.csv")
    val_df = pd.read_csv(m_dir / "val_manifest.csv")
    test_df = pd.read_csv(m_dir / "test_manifest.csv")
    return train_df, val_df, test_df


def compute_training_class_weights(train_labels: np.ndarray) -> Dict[int, float]:
    """Compute balanced inverse-frequency class weights strictly from training labels.

    Formula: w_c = N_train / (2 * N_c)

    Parameters
    ----------
    train_labels : np.ndarray
        Binary labels (0=NORMAL, 1=PNEUMONIA) from the training split ONLY.

    Returns
    -------
    dict[int, float]
        Mapping {0: weight_normal, 1: weight_pneumonia}.
    """
    y = np.asarray(train_labels, dtype=int).ravel()
    classes = np.array([0, 1], dtype=int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): round(float(w), 6) for cls, w in zip(classes, weights)}
