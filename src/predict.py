"""Single CLI entry point for raw chest X-ray inference (AIE231 Section 3.7).

Example:
    python src/predict.py --image path/to/xray.jpeg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference import PneumoniaPredictor


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Predict NORMAL vs PNEUMONIA from a single raw chest X-ray image."
    )
    parser.add_argument(
        "--image", type=Path, required=True, help="Path to a raw chest X-ray image."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional override path to saved .keras model.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("models/metadata/model_metadata.json"),
        help="Path to model_metadata.json.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold override.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute single-image CLI inference and print structured JSON output."""
    args = parse_args()
    predictor = PneumoniaPredictor(model_path=args.model, metadata_path=args.metadata)
    result = predictor.predict(
        image_input=args.image,
        threshold=args.threshold,
        include_gradcam=False,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
