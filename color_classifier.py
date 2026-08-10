#!/usr/bin/env python3
"""Build and query a two-block photo-based colour standard database."""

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
DEFAULT_ROI = (0.35, 0.35, 0.65, 0.65)
GRADE_LABEL_PATTERN = re.compile(r"\d+(?:-\d+)?$")
POSITION_NAMES = {"upper": "上半", "lower": "下半"}
ROI_CONFIG_FILENAME = "roi_config.json"


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"Cannot write image: {path}")
    encoded.tofile(str(path))


def parse_roi(value: str) -> tuple[float, float, float, float]:
    try:
        roi = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI must be x1,y1,x2,y2") from exc
    if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        raise argparse.ArgumentTypeError("ROI fractions must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return roi  # type: ignore[return-value]


def grade_value(label: str) -> float:
    parts = label.split("-")
    if not 1 <= len(parts) <= 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Reference filename must be a grade like '3' or '3-4': {label}")
    return sum(float(part) for part in parts) / len(parts)


def lab_measurement(image: np.ndarray, roi: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, int]:
    """Return robust median Lab colour, channel MAD and sampled-pixel count."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = roi
    crop = image[round(y1 * height):round(y2 * height), round(x1 * width):round(x2 * width)]
    if crop.size == 0:
        raise ValueError("ROI does not contain pixels")
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    median = np.median(lab, axis=0)
    distance = np.linalg.norm(lab - median, axis=1)
    clean = lab[distance <= np.quantile(distance, 0.85)]
    median = np.median(clean, axis=0)
    mad = np.median(np.abs(clean - median), axis=0)
    return median, mad, int(clean.shape[0])


def lab_to_rgb(lab: np.ndarray | list[float]) -> list[int]:
    """Convert one OpenCV CIE Lab colour point to an 8-bit sRGB triplet."""
    lab_pixel = np.asarray(lab, dtype=np.float32).reshape(1, 1, 3)
    bgr = cv2.cvtColor(lab_pixel, cv2.COLOR_LAB2BGR)[0, 0]
    rgb = np.clip(np.rint(bgr[::-1] * 255.0), 0, 255).astype(int)
    return [int(value) for value in rgb]


def rgb_to_hex(rgb: list[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def find_horizontal_split(
    image: np.ndarray,
    x_range: tuple[float, float],
    search_range: tuple[float, float] = (0.40, 0.62),
) -> tuple[float, float]:
    """Find the strongest horizontal colour transition near the image centre."""
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    x1, x2 = round(x_range[0] * width), round(x_range[1] * width)
    row_colours = np.median(lab[:, x1:x2], axis=1)
    window = max(12, round(0.025 * height))
    gap = max(3, round(0.005 * height))
    start, stop = round(search_range[0] * height), round(search_range[1] * height)
    best_y, best_score = start, -1.0
    for y in range(start, stop):
        upper = np.median(row_colours[y - window:y - gap], axis=0)
        lower = np.median(row_colours[y + gap:y + window], axis=0)
        score = float(np.linalg.norm(upper - lower))
        if score > best_score:
            best_y, best_score = y, score
    return best_y / height, best_score


def standard_block_rois(
    image: np.ndarray,
    sample_roi: tuple[float, float, float, float],
) -> tuple[float, float, dict[str, tuple[float, float, float, float]]]:
    """Create equal-height ROIs above and below the detected block boundary."""
    x1, y1, x2, y2 = sample_roi
    split_y, split_score = find_horizontal_split(image, (x1, x2))
    boundary_gap = 0.012
    block_height = min(0.10, split_y - y1 - boundary_gap, y2 - split_y - boundary_gap)
    if block_height < 0.03:
        raise ValueError("Detected colour boundary leaves too little area for separate measurements")
    rois = {
        "upper": (x1, split_y - boundary_gap - block_height, x2, split_y - boundary_gap),
        "lower": (x1, split_y + boundary_gap, x2, split_y + boundary_gap + block_height),
    }
    return split_y, split_score, rois


def validate_block_rois(rois: dict[str, list[float] | tuple[float, ...]]) -> dict[str, tuple[float, float, float, float]]:
    validated = {}
    for position in ("upper", "lower"):
        values = tuple(float(value) for value in rois.get(position, []))
        if len(values) != 4 or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
            raise ValueError(f"Invalid {position} ROI in {ROI_CONFIG_FILENAME}")
        validated[position] = values
    if validated["upper"][3] >= validated["lower"][1]:
        raise ValueError("Upper and lower standard ROIs must not overlap")
    return validated


def validate_sample_band_rois(
    rois: dict[str, list[float] | tuple[float, ...]],
) -> dict[str, tuple[float, float, float, float]]:
    """Validate two freely positioned, non-overlapping sample measurement regions."""
    validated = {}
    for position in ("upper", "lower"):
        values = tuple(float(value) for value in rois.get(position, []))
        if len(values) != 4 or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
            raise ValueError(f"測試品 {position} 量測框超出圖片範圍")
        validated[position] = values
    upper, lower = validated["upper"], validated["lower"]
    overlap_width = min(upper[2], lower[2]) - max(upper[0], lower[0])
    overlap_height = min(upper[3], lower[3]) - max(upper[1], lower[1])
    if overlap_width > 0 and overlap_height > 0:
        raise ValueError("測試品的 A 區與 B 區量測框不可重疊")
    return validated


def load_roi_config(source: Path) -> dict[str, dict[str, tuple[float, float, float, float]]]:
    path = source / ROI_CONFIG_FILENAME
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    images = data.get("images", {})
    return {name: validate_block_rois(entry) for name, entry in images.items()}


def measurement_dict(image: np.ndarray, roi: tuple[float, float, float, float], position: str) -> dict:
    median, mad, pixels = lab_measurement(image, roi)
    rgb = lab_to_rgb(median)
    return {
        "position": position,
        "position_name": POSITION_NAMES[position],
        "roi": [round(float(value), 6) for value in roi],
        "lab": [round(float(value), 4) for value in median],
        "lab_mad": [round(float(value), 4) for value in mad],
        "rgb": rgb,
        "hex": rgb_to_hex(rgb),
        "sampled_pixels": pixels,
    }


def colour_difference(upper: dict, lower: dict) -> dict:
    """Return the signed upper-minus-lower difference and total CIE76 colour difference."""
    upper_lab = np.asarray(upper["lab"], dtype=float)
    lower_lab = np.asarray(lower["lab"], dtype=float)
    upper_rgb = np.asarray(upper["rgb"], dtype=int)
    lower_rgb = np.asarray(lower["rgb"], dtype=int)
    delta_lab = upper_lab - lower_lab
    delta_rgb = upper_rgb - lower_rgb
    delta_e = float(np.linalg.norm(delta_lab))
    delta_l = float(delta_lab[0])
    if abs(delta_l) < 0.5:
        lightness_direction = "A、B 明暗接近"
    elif delta_l > 0:
        lightness_direction = "A 區較淺"
    else:
        lightness_direction = "A 區較深"
    if delta_e < 1.0:
        difference_level = "極小"
    elif delta_e < 2.0:
        difference_level = "輕微"
    elif delta_e < 3.5:
        difference_level = "可辨識"
    elif delta_e < 5.0:
        difference_level = "明顯"
    else:
        difference_level = "很大"
    return {
        "delta_lab": [round(float(value), 4) for value in delta_lab],
        "delta_rgb": [int(value) for value in delta_rgb],
        "delta_e": round(delta_e, 4),
        "lightness_direction": lightness_direction,
        "difference_level": difference_level,
    }


def sample_band_comparison(
    image: np.ndarray,
    sample_roi: tuple[float, float, float, float],
    references: list[dict],
    configured_rois: dict[str, list[float] | tuple[float, ...]] | None = None,
) -> dict:
    """Measure two sample regions and compare their relationship with each standard pair."""
    if configured_rois:
        rois = validate_sample_band_rois(configured_rois)
        split_y = (rois["upper"][3] + rois["lower"][1]) / 2.0
        split_score = 0.0
        roi_source = "manual"
    else:
        split_y, split_score, rois = standard_block_rois(image, sample_roi)
        roi_source = "automatic"
    blocks = [measurement_dict(image, rois[position], position) for position in ("upper", "lower")]
    sample_difference = colour_difference(blocks[0], blocks[1])
    sample_delta_vector = np.asarray(sample_difference["delta_lab"], dtype=float)

    pair_candidates = []
    for reference in references:
        standard_blocks = {block["position"]: block for block in reference["blocks"]}
        upper_distance = float(np.linalg.norm(
            np.asarray(blocks[0]["lab"], dtype=float) - np.asarray(standard_blocks["upper"]["lab"], dtype=float)
        ))
        lower_distance = float(np.linalg.norm(
            np.asarray(blocks[1]["lab"], dtype=float) - np.asarray(standard_blocks["lower"]["lab"], dtype=float)
        ))
        standard_difference = colour_difference(standard_blocks["upper"], standard_blocks["lower"])
        relationship_delta_e = float(np.linalg.norm(
            sample_delta_vector - np.asarray(standard_difference["delta_lab"], dtype=float)
        ))
        pair_candidates.append({
            "label": reference["label"],
            "pair_delta_e": (upper_distance + lower_distance) / 2.0,
            "upper_delta_e": upper_distance,
            "lower_delta_e": lower_distance,
            "relationship_delta_e": relationship_delta_e,
            "standard_difference": standard_difference,
        })
    pair_candidates.sort(key=lambda item: (item["pair_delta_e"], item["relationship_delta_e"]))
    standard_comparisons = []
    for candidate in pair_candidates:
        contrast_delta = sample_difference["delta_e"] - candidate["standard_difference"]["delta_e"]
        standard_comparisons.append({
            "label": candidate["label"],
            "pair_delta_e": round(float(candidate["pair_delta_e"]), 4),
            "upper_delta_e": round(float(candidate["upper_delta_e"]), 4),
            "lower_delta_e": round(float(candidate["lower_delta_e"]), 4),
            "relationship_delta_e": round(float(candidate["relationship_delta_e"]), 4),
            "difference": candidate["standard_difference"],
            "contrast_delta_e": round(float(contrast_delta), 4),
        })
    best_pair = standard_comparisons[0]
    standards_by_difference = sorted(
        ({"label": item["label"], "delta_e": item["difference"]["delta_e"]} for item in standard_comparisons),
        key=lambda item: item["delta_e"],
    )
    sample_delta_e = sample_difference["delta_e"]
    lower_standard = None
    upper_standard = None
    for item in standards_by_difference:
        if item["delta_e"] <= sample_delta_e:
            lower_standard = item
        if item["delta_e"] >= sample_delta_e and upper_standard is None:
            upper_standard = item
    if lower_standard is None:
        upper_standard = standards_by_difference[0]
        position_text = f"低於群組 {upper_standard['label']}"
    elif upper_standard is None:
        lower_standard = standards_by_difference[-1]
        position_text = f"高於群組 {lower_standard['label']}"
    elif lower_standard["label"] == upper_standard["label"]:
        position_text = f"接近群組 {lower_standard['label']}"
    else:
        position_text = f"介於群組 {lower_standard['label']} ～ {upper_standard['label']}"
    return {
        "split_y": round(float(split_y), 6),
        "split_delta_e": round(float(split_score), 4),
        "roi_source": roi_source,
        "blocks": blocks,
        "sample_difference": sample_difference,
        "matched_standard": best_pair,
        "standard_comparisons": standard_comparisons,
        "difference_scale": {
            "standards": standards_by_difference,
            "lower_standard": lower_standard,
            "upper_standard": upper_standard,
            "position_text": position_text,
        },
    }


def make_record(
    path: Path,
    sample_roi: tuple[float, float, float, float],
    configured_rois: dict[str, tuple[float, float, float, float]] | None = None,
) -> dict:
    image = read_image(path)
    detected_split_y, split_score, detected_rois = standard_block_rois(image, sample_roi)
    rois = configured_rois or detected_rois
    split_y = (rois["upper"][3] + rois["lower"][1]) / 2 if configured_rois else detected_split_y
    return {
        "label": path.stem,
        "value": grade_value(path.stem),
        "source": path.name,
        "split_y": round(split_y, 6),
        "split_delta_e": round(split_score, 4),
        "roi_source": "manual" if configured_rois else "automatic",
        "blocks": [measurement_dict(image, rois[position], position) for position in ("upper", "lower")],
    }


def save_standard_preview(path: Path, record: dict) -> None:
    """Write a review image; preview files are never database inputs."""
    image = read_image(path)
    height, width = image.shape[:2]
    colours = {"upper": (70, 190, 40), "lower": (30, 160, 230)}
    for block in record["blocks"]:
        x1, y1, x2, y2 = block["roi"]
        left_top = (round(x1 * width), round(y1 * height))
        right_bottom = (round(x2 * width), round(y2 * height))
        colour = colours[block["position"]]
        cv2.rectangle(image, left_top, right_bottom, colour, max(3, min(width, height) // 180))
        cv2.putText(image, block["position"].upper(), (left_top[0] + 8, left_top[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2, cv2.LINE_AA)

    footer_height = max(156, height // 7)
    canvas = np.full((height + footer_height, width, 3), 255, dtype=np.uint8)
    canvas[:height] = image
    upper, lower = record["blocks"]
    font_scale = max(0.65, width / 1750)
    thickness = max(2, width // 750)
    cv2.putText(canvas, f"STANDARD GROUP {record['label']}   |   split Y: {record['split_y']:.3f}", (24, height + 38), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (44, 71, 88), thickness, cv2.LINE_AA)
    upper_text = f"UPPER RGB({upper['rgb'][0]}, {upper['rgb'][1]}, {upper['rgb'][2]}) {upper['hex']}   Lab {upper['lab'][0]:.2f}, {upper['lab'][1]:.2f}, {upper['lab'][2]:.2f}"
    lower_text = f"LOWER RGB({lower['rgb'][0]}, {lower['rgb'][1]}, {lower['rgb'][2]}) {lower['hex']}   Lab {lower['lab'][0]:.2f}, {lower['lab'][1]:.2f}, {lower['lab'][2]:.2f}"
    cv2.putText(canvas, upper_text, (24, height + 82), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (44, 71, 88), thickness, cv2.LINE_AA)
    cv2.putText(canvas, lower_text, (24, height + 126), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (44, 71, 88), thickness, cv2.LINE_AA)
    write_image(path.with_name(f"preview_{path.name}"), canvas)


def build_database(args: argparse.Namespace) -> int:
    source = Path(args.references)
    paths = sorted(
        (item for item in source.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES and GRADE_LABEL_PATTERN.fullmatch(item.stem)),
        key=lambda item: grade_value(item.stem),
    )
    if not paths:
        raise ValueError(f"No grade-labelled image files found in {source}")
    roi_config = load_roi_config(source)
    records = [make_record(path, args.roi, roi_config.get(path.name)) for path in paths]
    database = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "colour_space": "CIE Lab (D65 / sRGB image conversion)",
        "comparison": "CIE76 Delta E",
        "roi": list(args.roi),
        "standard_method": {
            "description": "Use saved manual ROIs when available; otherwise detect each reference image's horizontal boundary and measure upper/lower blocks separately.",
            "manual_config": ROI_CONFIG_FILENAME,
            "boundary_search_y": [0.40, 0.62],
            "boundary_gap": 0.012,
            "maximum_block_height": 0.10,
            "outlier_rejection": "Discard the 15% of ROI pixels furthest from the initial Lab median.",
        },
        "capture_protocol": {
            "required": [
                "Use the same camera, lens distance, lighting, exposure and white balance as the reference photos.",
                "Place a single new sample so it fully covers the centre ROI.",
                "For absolute colour accuracy, include a calibrated grey card or colour checker in every image.",
            ],
            "note": "Without calibrated capture, results are repeatable photo-based grades, not laboratory colour measurements.",
        },
        "references": records,
    }
    output = Path(args.database)
    output.write_text(json.dumps(database, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path, record in zip(paths, records):
        save_standard_preview(path, record)
    report = {
        "purpose": "Golden baseline upper/lower block measurement setup",
        "created_at": database["created_at"],
        "standard_source": "Grade-labelled source images in this folder",
        "preview_note": "preview_*.png shows both ROIs and is never used as a database input",
        "colour_space": database["colour_space"],
        "comparison": database["comparison"],
        "standard_method": database["standard_method"],
        "references": records,
    }
    (source / "standard_measurement_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (source / "measurement_setup.txt").write_text(
        "標準品量測設定\n\n"
        "1. 程式只讀取檔名為色段的原始圖：1.png、1-2.png、…、5.png。\n"
        "2. 每張圖會在高度 40%～62% 之間自動尋找上下色塊分界。\n"
        "3. 避開分界後，分別量測上半與下半色塊並保存兩組 Lab。\n"
        "4. preview_*.png 會畫出兩個量測框，只供檢查，不會納入標準色。\n"
        "5. 每區排除距初始 Lab 中位數最遠的 15% 像素，再取中位數。\n"
        "6. 新樣品會與所有群組的上下色塊逐一計算 Delta E。\n",
        encoding="utf-8",
    )
    print(f"Created {output} with {len(records)} groups and {len(records) * 2} colour blocks.")
    for record in records:
        upper, lower = record["blocks"]
        print(f"  {record['label']:>4} [{record['roi_source']}]: upper {upper['lab']} | lower {lower['lab']}")
    return 0


def classify_image(
    image_path: Path,
    database_path: Path,
    sample_band_rois: dict[str, list[float] | tuple[float, ...]] | None = None,
) -> dict:
    """Compare one central sample colour with every standard upper/lower block."""
    database = json.loads(database_path.read_text(encoding="utf-8"))
    if database.get("schema_version") != 2:
        raise ValueError("Colour database is outdated; rebuild it from goldenbaseline")
    roi = tuple(database["roi"])
    image = read_image(image_path)
    lab, mad, pixels = lab_measurement(image, roi)
    sample_rgb = lab_to_rgb(lab)
    band_comparison = sample_band_comparison(image, roi, database["references"], sample_band_rois)
    candidates = []
    for reference in database["references"]:
        for block in reference["blocks"]:
            distance = float(np.linalg.norm(lab - np.asarray(block["lab"], dtype=float)))
            match_label = f"{reference['label']}／{block['position_name']}"
            candidates.append({
                "label": reference["label"],
                "value": reference["value"],
                "position": block["position"],
                "position_name": block["position_name"],
                "match_label": match_label,
                "delta_e": distance,
            })
    candidates.sort(key=lambda item: item["delta_e"])
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    group_candidates = {}
    for candidate in candidates:
        current = group_candidates.get(candidate["label"])
        if current is None or candidate["delta_e"] < current["delta_e"]:
            group_candidates[candidate["label"]] = candidate
    nearest_groups = sorted(group_candidates.values(), key=lambda item: item["delta_e"])
    first_group = nearest_groups[0]
    second_group = nearest_groups[1] if len(nearest_groups) > 1 else first_group
    distance_sum = first_group["delta_e"] + second_group["delta_e"]
    if distance_sum <= 1e-9:
        estimated_value = (first_group["value"] + second_group["value"]) / 2
    else:
        estimated_value = (
            first_group["value"] * second_group["delta_e"]
            + second_group["value"] * first_group["delta_e"]
        ) / distance_sum
    lower_group, upper_group = sorted((first_group, second_group), key=lambda item: item["value"])
    separation = (second["delta_e"] - best["delta_e"]) if second else float("inf")
    confidence = "high" if separation >= 2.0 else "medium" if separation >= 0.7 else "low"
    return {
        "image": str(image_path),
        "grade": best["label"],
        "block_position": best["position"],
        "block_position_name": best["position_name"],
        "match_label": best["match_label"],
        "sample_rgb": sample_rgb,
        "sample_hex": rgb_to_hex(sample_rgb),
        "standard_rgb": next(
            block["rgb"]
            for reference in database["references"] if reference["label"] == best["label"]
            for block in reference["blocks"] if block["position"] == best["position"]
        ),
        "standard_hex": next(
            block["hex"]
            for reference in database["references"] if reference["label"] == best["label"]
            for block in reference["blocks"] if block["position"] == best["position"]
        ),
        "delta_e": round(best["delta_e"], 3),
        "confidence": confidence,
        "boundary_candidate": second["match_label"] if second and confidence != "high" else None,
        "scale": {
            "estimated_value": round(float(estimated_value), 3),
            "lower_label": lower_group["label"],
            "lower_value": lower_group["value"],
            "upper_label": upper_group["label"],
            "upper_value": upper_group["value"],
            "closest_group": first_group["label"],
            "closest_group_delta_e": round(first_group["delta_e"], 3),
            "second_group": second_group["label"],
            "second_group_delta_e": round(second_group["delta_e"], 3),
        },
        "measured_lab": [round(float(value), 4) for value in lab],
        "lab_mad": [round(float(value), 4) for value in mad],
        "sampled_pixels": pixels,
        "nearest": [{**item, "delta_e": round(item["delta_e"], 3)} for item in candidates[:5]],
        "band_comparison": band_comparison,
    }


def classify(args: argparse.Namespace) -> int:
    result = classify_image(Path(args.image), Path(args.database))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Result: {result['match_label']} | Delta E {result['delta_e']:.3f} | confidence: {result['confidence']}")
        if result["boundary_candidate"]:
            print(f"Near boundary with: {result['boundary_candidate']}")
        print("Measured Lab: " + ", ".join(f"{number:.2f}" for number in result["measured_lab"]))
        bands = result["band_comparison"]
        difference = bands["sample_difference"]
        standard = bands["matched_standard"]
        print(
            f"Band difference: Delta E {difference['delta_e']:.2f} "
            f"({difference['lightness_direction']}, {difference['difference_level']})"
        )
        print(
            f"Matched standard pair: {standard['label']} | standard Delta E "
            f"{standard['difference']['delta_e']:.2f} | contrast change {standard['contrast_delta_e']:+.2f}"
        )
        print("Nearest: " + ", ".join(f"{item['match_label']} (Delta E {item['delta_e']:.2f})" for item in result["nearest"]))
    return 0


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Photo-based two-block colour standard classifier")
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build database from labelled two-block reference images")
    build.add_argument("--references", required=True, help="Folder containing 1.png, 1-2.png, etc.")
    build.add_argument("--database", default="color_database.json", help="Output database path")
    build.add_argument("--roi", type=parse_roi, default=DEFAULT_ROI, help="Central working area as x1,y1,x2,y2 fractions")
    build.set_defaults(func=build_database)
    query = commands.add_parser("classify", help="Classify one new single-colour sample photo")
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
