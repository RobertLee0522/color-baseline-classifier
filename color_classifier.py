#!/usr/bin/env python3
"""Build and query a photo-based colour-grade database.

The supplied reference images are named with their grade, for example
``1.png``, ``1-2.png`` and ``5.png``.  The script measures a centre region of
each tile in CIE Lab space and classifies a new image by its Delta E distance.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_ROI = (0.35, 0.35, 0.65, 0.65)  # x1, y1, x2, y2 as image fractions


def read_image(path: Path) -> np.ndarray:
    """Read paths safely even when their filename contains non-ASCII text."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def parse_roi(value: str) -> tuple[float, float, float, float]:
    try:
        roi = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI must be x1,y1,x2,y2") from exc
    if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        raise argparse.ArgumentTypeError("ROI fractions must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return roi  # type: ignore[return-value]


def grade_value(label: str) -> float:
    """Turn labels such as 3-4 into sortable numerical positions (3.5)."""
    parts = label.split("-")
    if not 1 <= len(parts) <= 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Reference filename must be a grade like '3' or '3-4': {label}")
    return sum(float(part) for part in parts) / len(parts)


def lab_measurement(image: np.ndarray, roi: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, int]:
    """Return robust median Lab colour, channel MAD and number of sampled pixels."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = roi
    crop = image[round(y1 * height):round(y2 * height), round(x1 * width):round(x2 * width)]
    if crop.size == 0:
        raise ValueError("ROI does not contain pixels")

    # Lab is perceptually more useful than RGB; float input gives L*=0..100.
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    median = np.median(lab, axis=0)
    distance = np.linalg.norm(lab - median, axis=1)
    # Exclude the noisiest 15% (edges, glare, dirt) before the final reading.
    cutoff = np.quantile(distance, 0.85)
    clean = lab[distance <= cutoff]
    median = np.median(clean, axis=0)
    mad = np.median(np.abs(clean - median), axis=0)
    return median, mad, int(clean.shape[0])


def make_record(path: Path, roi: tuple[float, float, float, float]) -> dict:
    label = path.stem
    image = read_image(path)
    median, mad, pixels = lab_measurement(image, roi)
    return {
        "label": label,
        "value": grade_value(label),
        "source": path.name,
        "lab": [round(float(value), 4) for value in median],
        "lab_mad": [round(float(value), 4) for value in mad],
        "sampled_pixels": pixels,
    }


def build_database(args: argparse.Namespace) -> int:
    source = Path(args.references)
    paths = sorted((item for item in source.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES), key=lambda item: grade_value(item.stem))
    if not paths:
        raise ValueError(f"No image files found in {source}")
    records = [make_record(path, args.roi) for path in paths]
    database = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "colour_space": "CIE Lab (D65 / sRGB image conversion)",
        "comparison": "CIE76 Delta E",
        "roi": list(args.roi),
        "capture_protocol": {
            "required": [
                "Use the same camera, lens distance, lighting, exposure and white balance as the reference photos.",
                "Place the sample in the same central position and keep the full ROI inside the material.",
                "For absolute colour accuracy, include a calibrated grey card or colour checker in every image.",
            ],
            "note": "Without calibrated capture, results are repeatable photo-based grades, not laboratory colour measurements.",
        },
        "references": records,
    }
    output = Path(args.database)
    output.write_text(json.dumps(database, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created {output} with {len(records)} reference grades.")
    for record in records:
        print(f"  {record['label']:>4}: Lab {record['lab']}")
    return 0


def classify_image(image_path: Path, database_path: Path) -> dict:
    """Classify an image and return a UI/API-friendly result dictionary."""
    database = json.loads(database_path.read_text(encoding="utf-8"))
    roi = tuple(database["roi"])
    image = read_image(image_path)
    lab, mad, pixels = lab_measurement(image, roi)
    candidates = []
    for reference in database["references"]:
        distance = float(np.linalg.norm(lab - np.asarray(reference["lab"], dtype=float)))
        candidates.append({"label": reference["label"], "value": reference["value"], "delta_e": distance})
    candidates.sort(key=lambda item: item["delta_e"])
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    # A close first/second score means the sample lies near a grade boundary.
    separation = (second["delta_e"] - best["delta_e"]) if second else float("inf")
    confidence = "high" if separation >= 2.0 else "medium" if separation >= 0.7 else "low"
    result = {
        "image": str(image_path),
        "grade": best["label"],
        "delta_e": round(best["delta_e"], 3),
        "confidence": confidence,
        "boundary_candidate": second["label"] if second and confidence != "high" else None,
        "measured_lab": [round(float(value), 4) for value in lab],
        "lab_mad": [round(float(value), 4) for value in mad],
        "sampled_pixels": pixels,
        "nearest": [{**item, "delta_e": round(item["delta_e"], 3)} for item in candidates[:3]],
    }
    return result


def classify(args: argparse.Namespace) -> int:
    result = classify_image(Path(args.image), Path(args.database))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Result: grade {result['grade']}  |  ΔE {result['delta_e']:.3f}  |  confidence: {result['confidence']}")
        if result["boundary_candidate"]:
            print(f"Near boundary with: {result['boundary_candidate']}")
        print("Measured Lab: " + ", ".join(f"{number:.2f}" for number in result["measured_lab"]))
        print("Nearest: " + ", ".join(f"{item['label']} (ΔE {item['delta_e']:.2f})" for item in result["nearest"]))
    return 0


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Photo-based colour grade database and classifier")
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build database from labelled reference images")
    build.add_argument("--references", required=True, help="Folder containing 1.png, 1-2.png, etc.")
    build.add_argument("--database", default="color_database.json", help="Output database path")
    build.add_argument("--roi", type=parse_roi, default=DEFAULT_ROI, help="Central sample ROI as x1,y1,x2,y2 fractions")
    build.set_defaults(func=build_database)
    query = commands.add_parser("classify", help="Classify one new sample photo")
    query.add_argument("image", help="Sample image path")
    query.add_argument("--database", default="color_database.json", help="Database path")
    query.add_argument("--json", action="store_true", help="Print structured JSON result")
    query.set_defaults(func=classify)
    return cli


def main() -> int:
    try:
        args = parser().parse_args()
        return args.func(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
