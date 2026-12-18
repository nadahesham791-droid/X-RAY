"""Automatic multi-source downloader for the Chest X-Ray (Pneumonia) dataset.

Download priority:
1. KaggleHub (`paultimothymooney/chest-xray-pneumonia`) — preserves original filenames.
2. Mendeley Data V2/V3 direct zip (`ChestXRay2017.zip`) — preserves original filenames.
3. Hugging Face (`hf-vision/chest-xray-pneumonia`) — fallback if primary sources fail.

Records provenance metadata to `data/manifests/provenance.json` without hardcoding counts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import requests
from tqdm import tqdm

KAGGLE_DATASET_SLUG = "paultimothymooney/chest-xray-pneumonia"
MENDELEY_DIRECT_URL = (
    "https://data.mendeley.com/public-files/datasets/rscbjbr9sj/"
    "files/1d1fa33f-c30c-4a5f-a3d1-7fa15c320a1f/file_downloaded"
)
HF_DATASET_ID = "hf-vision/chest-xray-pneumonia"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _count_images_in_root(root: Path) -> Dict[str, Dict[str, int]]:
    """Count image files per split and class folder under a dataset root."""
    summary: Dict[str, Dict[str, int]] = {}
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        summary[split] = {}
        for cls_name in ("NORMAL", "PNEUMONIA"):
            cls_dir = split_dir / cls_name
            if cls_dir.exists():
                count = sum(
                    1
                    for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
                )
                summary[split][cls_name] = count
    return summary


def _locate_chest_xray_root(search_dir: Path) -> Optional[Path]:
    """Locate the folder directly containing train/ and test/ subdirectories."""
    candidates = [
        search_dir,
        search_dir / "chest_xray",
        search_dir / "chest_xray" / "chest_xray",
    ]
    for candidate in candidates:
        if (candidate / "train" / "NORMAL").is_dir() and (
            candidate / "test" / "PNEUMONIA"
        ).is_dir():
            return candidate

    for train_dir in search_dir.rglob("train"):
        parent = train_dir.parent
        # Skip macOS metadata artifacts like __MACOSX
        if "__MACOSX" in parent.parts:
            continue
        if (parent / "train" / "NORMAL").is_dir() and (
            parent / "test" / "PNEUMONIA"
        ).is_dir():
            return parent
    return None


def _copy_clean_splits(src_root: Path, dst_root: Path) -> None:
    """Copy train, val (if present), and test splits cleanly into dst_root."""
    dst_root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        src_split = src_root / split
        if not src_split.is_dir():
            continue
        for cls_name in ("NORMAL", "PNEUMONIA"):
            src_cls = src_split / cls_name
            if not src_cls.is_dir():
                continue
            dst_cls = dst_root / split / cls_name
            dst_cls.mkdir(parents=True, exist_ok=True)
            for file_path in src_cls.iterdir():
                if (
                    file_path.is_file()
                    and not file_path.name.startswith("._")
                    and file_path.suffix.lower() in VALID_EXTENSIONS
                ):
                    target = dst_cls / file_path.name
                    if not target.exists():
                        shutil.copy2(file_path, target)


def download_via_kagglehub(output_dir: Path) -> Dict[str, object]:
    """Download dataset using kagglehub (public dataset, works smoothly on Colab)."""
    import kagglehub

    downloaded_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    src_root = _locate_chest_xray_root(downloaded_path)
    if src_root is None:
        raise FileNotFoundError(
            f"Could not find train/test folders inside kagglehub download: {downloaded_path}"
        )
    _copy_clean_splits(src_root, output_dir)
    return {
        "source": "kagglehub",
        "identifier": KAGGLE_DATASET_SLUG,
        "url": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET_SLUG}",
        "license": "CC BY 4.0",
        "filenames_preserved": True,
    }


def download_via_mendeley(output_dir: Path, cache_dir: Path) -> Dict[str, object]:
    """Download original ChestXRay2017.zip directly from Mendeley Data."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "ChestXRay2017.zip"
    extract_dir = cache_dir / "mendeley_extracted"

    if not zip_path.exists():
        print(f"Downloading Mendeley Data archive to {zip_path}...")
        with requests.get(MENDELEY_DIRECT_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("content-length", 0))
            with open(zip_path, "wb") as fh, tqdm(
                total=total_bytes, unit="B", unit_scale=True, desc="ChestXRay2017.zip"
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        pbar.update(len(chunk))

    if not extract_dir.exists():
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    src_root = _locate_chest_xray_root(extract_dir)
    if src_root is None:
        raise FileNotFoundError(
            f"Could not find train/test folders inside Mendeley extract: {extract_dir}"
        )
    _copy_clean_splits(src_root, output_dir)
    return {
        "source": "mendeley_direct",
        "identifier": "10.17632/rscbjbr9sj.2",
        "url": "https://data.mendeley.com/datasets/rscbjbr9sj/2",
        "license": "CC BY 4.0",
        "filenames_preserved": True,
    }


def download_via_huggingface(output_dir: Path) -> Dict[str, object]:
    """Fallback downloader using Hugging Face datasets (`hf-vision/chest-xray-pneumonia`)."""
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET_ID)
    split_map = {"train": "train", "validation": "val", "val": "val", "test": "test"}
    label_names = None

    for hf_split, target_split in split_map.items():
        if hf_split not in ds:
            continue
        split_ds = ds[hf_split]
        if label_names is None and hasattr(split_ds.features["label"], "names"):
            label_names = [n.upper() for n in split_ds.features["label"].names]
        for idx, row in enumerate(tqdm(split_ds, desc=f"Exporting HF {hf_split}")):
            label_int = int(row["label"])
            cls_name = (
                label_names[label_int]
                if label_names and label_int < len(label_names)
                else ("PNEUMONIA" if label_int == 1 else "NORMAL")
            )
            dst_cls = output_dir / target_split / cls_name
            dst_cls.mkdir(parents=True, exist_ok=True)
            img = row["image"]
            out_file = dst_cls / f"hf_{target_split}_{cls_name.lower()}_{idx:05d}.jpeg"
            if not out_file.exists():
                img.convert("RGB").save(out_file, format="JPEG", quality=95)

    return {
        "source": "huggingface",
        "identifier": HF_DATASET_ID,
        "url": f"https://huggingface.co/datasets/{HF_DATASET_ID}",
        "license": "CC BY 4.0 (original Kermany et al. 2018)",
        "filenames_preserved": False,
        "limitation_note": (
            "Hugging Face Parquet mirror strips original Kermany filenames; "
            "patient_id grouping cannot be inferred from filenames."
        ),
    }


def download_dataset(
    output_dir: Path,
    manifests_dir: Path,
    preferred_source: str = "auto",
    force: bool = False,
) -> Dict[str, object]:
    """Ensure the Chest X-Ray dataset exists locally and write provenance.json.

    Parameters
    ----------
    output_dir : Path
        Target directory containing train/, val/, and test/ folders.
    manifests_dir : Path
        Directory where `provenance.json` will be stored.
    preferred_source : str
        One of 'auto', 'kagglehub', 'mendeley', or 'huggingface'.
    force : bool
        If True, re-download even if images already exist in output_dir.

    Returns
    -------
    dict
        Provenance metadata including verified per-split counts.
    """
    manifests_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = manifests_dir / "provenance.json"

    existing_counts = _count_images_in_root(output_dir)
    existing_total = sum(sum(c.values()) for c in existing_counts.values())
    if existing_total >= 5000 and not force:
        print(f"Dataset already present at {output_dir} ({existing_total} images).")
        if provenance_path.exists():
            return json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance = {
            "source": "preexisting_local",
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(output_dir),
            "filenames_preserved": True,
            "verified_counts": existing_counts,
            "total_images": existing_total,
            "citation": (
                "Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). "
                "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. "
                "Cell, 172(5), 1122-1131.e9. DOI: 10.1016/j.cell.2018.02.010"
            ),
        }
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        return provenance

    source_order = {
        "auto": ["kagglehub", "mendeley", "huggingface"],
        "kagglehub": ["kagglehub"],
        "mendeley": ["mendeley"],
        "huggingface": ["huggingface"],
    }.get(preferred_source, ["kagglehub", "mendeley", "huggingface"])

    errors = {}
    meta = None
    cache_dir = output_dir.parent / "cache"

    for src in source_order:
        try:
            print(f"[download_dataset] Attempting source: {src} ...")
            if src == "kagglehub":
                meta = download_via_kagglehub(output_dir)
            elif src == "mendeley":
                meta = download_via_mendeley(output_dir, cache_dir=cache_dir)
            elif src == "huggingface":
                meta = download_via_huggingface(output_dir)
            break
        except Exception as exc:
            errors[src] = f"{type(exc).__name__}: {exc}"
            print(f"[download_dataset] Source '{src}' failed: {errors[src]}")

    if meta is None:
        raise RuntimeError(
            "All dataset download sources failed:\n" + json.dumps(errors, indent=2)
        )

    counts = _count_images_in_root(output_dir)
    total = sum(sum(c.values()) for c in counts.values())
    if total < 5000:
        raise RuntimeError(
            f"Downloaded image count ({total}) is below AIE231 minimum requirement (5,000)."
        )

    provenance = {
        **meta,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "verified_counts": counts,
        "total_images": total,
        "fallback_errors": errors,
        "citation": (
            "Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). "
            "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. "
            "Cell, 172(5), 1122-1131.e9. DOI: 10.1016/j.cell.2018.02.010"
        ),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Download verified: {total} images saved to {output_dir}")
    print(json.dumps(counts, indent=2))
    return provenance


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download and verify the Chest X-Ray (Pneumonia) dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/chest_xray"),
        help="Destination root directory for train/val/test folders.",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Directory to store provenance.json.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "kagglehub", "mendeley", "huggingface"],
        default="auto",
        help="Dataset download source priority.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if output directory already has >= 5,000 images.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_dataset(
        output_dir=args.output_dir,
        manifests_dir=args.manifests_dir,
        preferred_source=args.source,
        force=args.force,
    )
