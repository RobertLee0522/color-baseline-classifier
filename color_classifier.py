#!/usr/bin/env python3
"""Build and query a two-block photo-based colour standard database."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import colour_correction


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_ROI = (0.35, 0.35, 0.65, 0.65)
GRADE_LABEL_PATTERN = re.compile(r"\d+(?:-\d+)?$")
POSITION_NAMES = {"upper": "上半", "lower": "下半", "standard": "標準 S"}
SAMPLE_REGION_NAMES = {"upper": "A", "lower": "B", "standard": "S"}
ROI_CONFIG_FILENAME = "roi_config.json"

DEFAULT_BAND_ROI = (0.02, 0.02, 0.98, 0.98)
BAND_MERGE_DELTA_E = 0.5
BAND_EDGE_SENSITIVITY = 10.0
BAND_EDGE_FLOOR = 0.3
BAND_SPREAD_FLOOR = 0.05
BAND_MIN_FRACTION = 0.025
BAND_INSET_RATIO = 0.12
BAND_CROSS_INSET_RATIO = 0.12
AXIS_NAMES = {"x": "橫向並排（直條）", "y": "縱向堆疊（橫條）"}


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
    if colour_correction.active() is not None:
        lab = colour_correction.corrected_lab(crop)
    else:
        lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    median = np.median(lab, axis=0)
    distance = np.linalg.norm(lab - median, axis=1)
    clean = lab[distance <= np.quantile(distance, 0.85)]
    median = np.median(clean, axis=0)
    mad = np.median(np.abs(clean - median), axis=0)
    return median, mad, int(clean.shape[0])


def delta_e_2000(lab1: np.ndarray | list[float], lab2: np.ndarray | list[float]) -> float:
    """CIEDE2000 colour difference between two CIE Lab points.

    CIE76 (plain Euclidean Lab distance) is not perceptually uniform, so the same
    numeric difference means different things in the blue, dark and saturated
    regions. Grading compares differences measured on different colours, so the
    metric has to be comparable across hues.
    """
    l1, a1, b1 = (float(value) for value in lab1)
    l2, a2, b2 = (float(value) for value in lab2)

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_mean = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(c_mean**7 / (c_mean**7 + 25.0**7))) if c_mean > 0 else 0.0
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360 if (a1p or b1) else 0.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360 if (a2p or b2) else 0.0

    delta_lp = l2 - l1
    delta_cp = c2p - c1p
    if c1p * c2p == 0:
        delta_hp = 0.0
    else:
        delta_hp = h2p - h1p
        delta_hp -= 360 * round(delta_hp / 360)
    delta_big_hp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(delta_hp / 2))

    lp_mean = (l1 + l2) / 2
    cp_mean = (c1p + c2p) / 2
    if c1p * c2p == 0:
        hp_mean = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hp_mean = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hp_mean = (h1p + h2p + 360) / 2
    else:
        hp_mean = (h1p + h2p - 360) / 2

    t = (
        1
        - 0.17 * np.cos(np.radians(hp_mean - 30))
        + 0.24 * np.cos(np.radians(2 * hp_mean))
        + 0.32 * np.cos(np.radians(3 * hp_mean + 6))
        - 0.20 * np.cos(np.radians(4 * hp_mean - 63))
    )
    s_l = 1 + (0.015 * (lp_mean - 50) ** 2) / np.sqrt(20 + (lp_mean - 50) ** 2)
    s_c = 1 + 0.045 * cp_mean
    s_h = 1 + 0.015 * cp_mean * t
    r_t = -2 * np.sqrt(cp_mean**7 / (cp_mean**7 + 25.0**7)) * np.sin(
        np.radians(60 * np.exp(-(((hp_mean - 275) / 25) ** 2)))
    ) if cp_mean > 0 else 0.0

    term_l = delta_lp / s_l
    term_c = delta_cp / s_c
    term_h = delta_big_hp / s_h
    return float(np.sqrt(term_l**2 + term_c**2 + term_h**2 + r_t * term_c * term_h))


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


def find_sample_area(
    image: np.ndarray,
    roi: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Shrink the working area to the sample, dropping the surrounding background.

    Background matters more than it looks: the background-to-sample edge is the
    strongest step in the picture, so left in, it is read as a band boundary and
    can even decide the layout orientation. The surrounding frame of the working
    area is taken as the background colour, and rows and columns that are mostly
    unlike it bound the sample. A sample that already fills the frame leaves
    nearly every row and column occupied, so the area is returned unchanged.
    """
    height, width = image.shape[:2]
    x1, y1 = round(roi[0] * width), round(roi[1] * height)
    x2, y2 = round(roi[2] * width), round(roi[3] * height)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Working area does not contain pixels")
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    crop_height, crop_width = lab.shape[:2]
    edge = max(2, round(0.03 * min(crop_height, crop_width)))
    ring = np.zeros((crop_height, crop_width), dtype=bool)
    ring[:edge] = ring[-edge:] = True
    ring[:, :edge] = ring[:, -edge:] = True

    # Fit the background as a smooth surface rather than one colour: real
    # lighting falls off across the frame, and a flat background estimate would
    # then read as "unlike background" on the dim side and swallow the sample.
    ys, xs = np.mgrid[0:crop_height, 0:crop_width]
    xs = xs / max(crop_width - 1, 1)
    ys = ys / max(crop_height - 1, 1)
    basis = np.stack([np.ones_like(xs), xs, ys, xs * ys, xs**2, ys**2], axis=-1)
    coefficients, *_ = np.linalg.lstsq(basis[ring], lab[ring], rcond=None)
    distance = np.linalg.norm(lab - basis @ coefficients, axis=2)
    unlike_background = distance > max(4.0, 0.25 * float(np.quantile(distance, 0.99)))

    rows = np.flatnonzero(unlike_background.mean(axis=1) > 0.5)
    columns = np.flatnonzero(unlike_background.mean(axis=0) > 0.5)
    if rows.size < 0.15 * crop_height or columns.size < 0.15 * crop_width:
        return roi
    margin_y = max(1, round(0.02 * (rows[-1] - rows[0])))
    margin_x = max(1, round(0.02 * (columns[-1] - columns[0])))
    return (
        (x1 + columns[0] + margin_x) / width,
        (y1 + rows[0] + margin_y) / height,
        (x1 + columns[-1] - margin_x + 1) / width,
        (y1 + rows[-1] - margin_y + 1) / height,
    )


def band_profile(lab_crop: np.ndarray, axis: str) -> np.ndarray:
    """Collapse the working area to one colour per column ('x') or per row ('y')."""
    return np.median(lab_crop, axis=0 if axis == "x" else 1)


def step_scores(profile: np.ndarray, window: int, gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Colour step at every position, and how significant that step is.

    The gap skips the transition pixels themselves, which are a blend of the two
    neighbours and would otherwise blunt the peak.

    Significance divides the step by the spread inside the two windows being
    compared, which is what separates a boundary from a lighting gradient. A
    gradient produces a step *and* a proportional spread within each window, so
    its ratio stays low however steep it is, while a real boundary sits between
    two flat runs and its ratio is large even when the two colours are close.
    """
    segment = window - gap
    count = profile.shape[0]
    if segment < 1 or count < 2 * window + 1:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    windows = sliding_window_view(profile, segment, axis=0)
    medians = np.median(windows, axis=-1)
    spread = np.linalg.norm(np.median(np.abs(windows - medians[..., None]), axis=-1), axis=1)
    positions = np.arange(window, count - window + 1)
    left, right = positions - window, positions + gap
    steps = np.linalg.norm(medians[right] - medians[left], axis=1)
    # Quantisation makes a clean run's spread exactly zero, which would rank a
    # meaningless step as infinitely significant, so the divisor gets a floor.
    local = spread[left] + spread[right]
    return steps, steps / np.maximum(local, max(BAND_SPREAD_FLOOR, 0.5 * float(np.median(local)))), positions


def find_band_edges(
    steps: np.ndarray,
    significance: np.ndarray,
    positions: np.ndarray,
    min_band: int,
    threshold: float,
    floor: float,
) -> list[int]:
    """Take the most significant steps first, keeping them at least one band apart.

    The floor keeps a perfectly flat strip from promoting meaningless steps: with
    no spread at all, any step is infinitely significant.
    """
    edges: list[int] = []
    for index in np.argsort(significance)[::-1]:
        if significance[index] < threshold:
            break
        if steps[index] < floor:
            continue
        position = int(positions[index])
        if all(abs(position - edge) >= min_band for edge in edges):
            edges.append(position)
    return sorted(edges)


def band_drift(profile: np.ndarray, bounds: tuple[int, int]) -> float:
    """How much a band's own colour shifts from one end of itself to the other.

    A band should be one colour. Drift means the lighting falls across it, and
    once drift approaches the difference between neighbouring bands, no detector
    can tell a boundary from the slope.
    """
    start, end = bounds
    third = max(1, (end - start) // 3)
    near = np.median(profile[start : start + third], axis=0)
    far = np.median(profile[end - third : end], axis=0)
    return delta_e_2000(near, far)


def band_quality(
    bands: list[dict],
    steps: np.ndarray,
    positions: np.ndarray,
    edges: list[int],
    min_band: int,
) -> dict:
    """Judge whether the bands are separated by more than the photo's own noise.

    Two things masquerade as boundaries: lighting sloping across a band, and
    grain or compression inside it. When either is comparable to the difference
    between neighbouring bands the result cannot be trusted however the
    thresholds are set, and saying so is more use than a confident wrong answer.
    """
    differences = [band["delta_e_to_next"] for band in bands if band["delta_e_to_next"] is not None]
    separation = min(differences) if differences else 0.0
    drift = max((band["drift"] for band in bands), default=0.0)
    off_edge = steps[[all(abs(int(position) - edge) >= min_band for edge in edges) for position in positions]] if edges else steps
    grain = float(np.quantile(off_edge, 0.90)) if off_edge.size else 0.0
    # A single band has nothing to be separated from, so there is nothing to doubt.
    reliable = not differences or separation >= 2 * max(drift, grain)
    return {
        "separation": round(separation, 3),
        "drift": round(drift, 3),
        "grain": round(grain, 3),
        "reliable": reliable,
        "warning": None if reliable or not differences else (
            "光線不均：色段內部本身的顏色變化已接近段與段的差異" if drift >= grain
            else "雜訊或壓縮過重：段內的顏色跳動已接近段與段的差異"
        ),
    }


def band_roi(
    bounds: tuple[int, int],
    axis: str,
    roi: tuple[float, float, float, float],
    size: tuple[int, int],
    inset: float,
) -> tuple[float, float, float, float]:
    """Turn a band's extent along the profile into an image-fraction ROI.

    Each band is inset from its own edges so the measured area stays clear of the
    transitions, and inset on the cross axis to avoid the strip's outer edges.
    """
    width, height = size
    start, end = bounds
    pad = max(round(inset * (end - start)), 1)
    if (end - start) - 2 * pad < 2:
        pad = max(((end - start) - 2) // 2, 0)
    near, far = start + pad, end - pad
    if axis == "x":
        origin = round(roi[0] * width)
        cross_pad = BAND_CROSS_INSET_RATIO * (roi[3] - roi[1])
        return ((origin + near) / width, roi[1] + cross_pad, (origin + far) / width, roi[3] - cross_pad)
    origin = round(roi[1] * height)
    cross_pad = BAND_CROSS_INSET_RATIO * (roi[2] - roi[0])
    return (roi[0] + cross_pad, (origin + near) / height, roi[2] - cross_pad, (origin + far) / height)


def detect_colour_bands(
    image: np.ndarray,
    roi: tuple[float, float, float, float] = DEFAULT_BAND_ROI,
    axis: str = "auto",
    merge_delta_e: float = BAND_MERGE_DELTA_E,
    inset: float = BAND_INSET_RATIO,
    auto_crop: bool = True,
    sensitivity: float = BAND_EDGE_SENSITIVITY,
) -> dict:
    """Split a multi-band sample into its colour segments and frame each one.

    Works for strips laid out either way round: the axis carrying the bands is
    the one with the stronger colour step, because collapsing across the bands
    leaves a flat profile while collapsing along them does not.

    Whether a step is a real boundary is judged against the noise inside the
    bands rather than against a fixed colour difference. A step of 1 is a
    boundary on a clean strip and is nothing on a grainy one, so an absolute
    threshold either misses the subtle same-hue boundaries that a light-to-dark
    ramp is made of, or invents boundaries in noise.
    """
    height, width = image.shape[:2]
    given_roi = roi
    if auto_crop:
        roi = find_sample_area(image, roi)
    x1, y1 = round(roi[0] * width), round(roi[1] * height)
    x2, y2 = round(roi[2] * width), round(roi[3] * height)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Working area does not contain pixels")
    lab_crop = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

    measured = {}
    for candidate in ("x", "y"):
        profile = band_profile(lab_crop, candidate)
        count = profile.shape[0]
        min_band = max(3, round(BAND_MIN_FRACTION * count))
        # Keep both comparison windows inside one band, or a narrow band's own
        # width would blunt the very step that marks its edge.
        window = max(4, min(round(0.02 * count), max(4, min_band // 2)))
        steps, significance, positions = step_scores(profile, window, max(1, round(0.3 * window)))
        # Only steps big enough to mean anything get to speak for their axis.
        real = significance[steps >= BAND_EDGE_FLOOR]
        measured[candidate] = (profile, steps, significance, positions, min_band, float(real.max(initial=0.0)))
    if axis == "auto":
        axis = max(("x", "y"), key=lambda candidate: measured[candidate][5])
    elif axis not in ("x", "y"):
        raise ValueError(f"Unknown band axis: {axis}")
    profile, steps, significance, positions, min_band, best_significance = measured[axis]

    count = profile.shape[0]
    edges = find_band_edges(steps, significance, positions, min_band, sensitivity, BAND_EDGE_FLOOR)
    bounds = [(start, end) for start, end in zip([0, *edges], [*edges, count])]

    def measure(extent: tuple[int, int]) -> dict:
        return colour_measurement(image, band_roi(extent, axis, roi, (width, height), inset))

    bands = [measure(extent) for extent in bounds]
    # Neighbours that are not actually different colours are one band that the
    # step detector split; merging by CIEDE2000 is what decides how many bands
    # there really are, so the edge threshold above can stay permissive.
    while len(bands) > 1:
        deltas = [delta_e_2000(bands[i]["lab"], bands[i + 1]["lab"]) for i in range(len(bands) - 1)]
        closest = int(np.argmin(deltas))
        if deltas[closest] >= merge_delta_e:
            break
        bounds[closest : closest + 2] = [(bounds[closest][0], bounds[closest + 1][1])]
        bands[closest : closest + 2] = [measure(bounds[closest])]

    for index, band in enumerate(bands):
        band["index"] = index + 1
        band["name"] = f"第{index + 1}段"
        band["extent"] = [round(bounds[index][0] / count, 6), round(bounds[index][1] / count, 6)]
        band["drift"] = round(band_drift(profile, bounds[index]), 3)
        following = bands[index + 1] if index + 1 < len(bands) else None
        band["delta_e_to_next"] = round(delta_e_2000(band["lab"], following["lab"]), 3) if following else None

    quality = band_quality(bands, steps, positions, edges, min_band)
    return {
        "axis": axis,
        "axis_name": AXIS_NAMES[axis],
        "working_roi": [round(float(value), 6) for value in given_roi],
        "sample_roi": [round(float(value), 6) for value in roi],
        "auto_cropped": bool(auto_crop and tuple(roi) != tuple(given_roi)),
        "band_count": len(bands),
        "edge_peak": round(float(steps.max(initial=0.0)), 4),
        "best_significance": round(best_significance, 2),
        "sensitivity": sensitivity,
        "quality": quality,
        "merge_delta_e": merge_delta_e,
        "bands": bands,
    }


def validate_block_rois(rois: dict[str, list[float] | tuple[float, ...]]) -> dict[str, tuple[float, float, float, float]]:
    validated = {}
    for position in ("upper", "lower"):
        values = tuple(float(value) for value in rois.get(position, []))
        if len(values) != 4 or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
            raise ValueError(f"Invalid {position} ROI in {ROI_CONFIG_FILENAME}")
        validated[position] = values
    # Side by side is as valid as stacked (it depends on how the camera is
    # mounted); the two boxes only must not share pixels.
    upper, lower = validated["upper"], validated["lower"]
    overlap_width = min(upper[2], lower[2]) - max(upper[0], lower[0])
    overlap_height = min(upper[3], lower[3]) - max(upper[1], lower[1])
    if overlap_width > 0 and overlap_height > 0:
        raise ValueError("Upper and lower standard ROIs must not overlap")
    return validated


def validate_sample_band_rois(
    rois: dict[str, list[float] | tuple[float, ...]],
) -> dict[str, tuple[float, float, float, float]]:
    """Validate the sample measurement regions: required A/B, optional standard S.

    "upper" (A) and "lower" (B) are the sample's own two blocks and are always
    required. "standard" (S) is an optional third region for a physical
    reference swatch photographed alongside the sample, used to check how far
    A and B individually drift from it. Whichever regions are present must not
    overlap each other.
    """
    positions = ["upper", "lower"]
    if "standard" in rois:
        positions.append("standard")
    validated = {}
    for position in positions:
        values = tuple(float(value) for value in rois.get(position, []))
        if len(values) != 4 or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
            raise ValueError(f"測試品 {SAMPLE_REGION_NAMES[position]} 區量測框超出圖片範圍")
        validated[position] = values
    for first, second in combinations(positions, 2):
        box_a, box_b = validated[first], validated[second]
        overlap_width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
        overlap_height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
        if overlap_width > 0 and overlap_height > 0:
            raise ValueError(
                f"測試品的 {SAMPLE_REGION_NAMES[first]} 區與 {SAMPLE_REGION_NAMES[second]} 區量測框不可重疊"
            )
    return validated


def load_roi_config(source: Path) -> dict[str, dict[str, tuple[float, float, float, float]]]:
    path = source / ROI_CONFIG_FILENAME
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    images = data.get("images", {})
    return {name: validate_block_rois(entry) for name, entry in images.items()}


def colour_measurement(image: np.ndarray, roi: tuple[float, float, float, float]) -> dict:
    """Robust colour of one region, in every representation the callers report."""
    median, mad, pixels = lab_measurement(image, roi)
    rgb = lab_to_rgb(median)
    return {
        "roi": [round(float(value), 6) for value in roi],
        "lab": [round(float(value), 4) for value in median],
        "lab_mad": [round(float(value), 4) for value in mad],
        "rgb": rgb,
        "hex": rgb_to_hex(rgb),
        "sampled_pixels": pixels,
    }


def measurement_dict(image: np.ndarray, roi: tuple[float, float, float, float], position: str) -> dict:
    return {
        "position": position,
        "position_name": POSITION_NAMES[position],
        **colour_measurement(image, roi),
    }


def measure_pair(
    image: np.ndarray,
    rois: dict[str, tuple[float, float, float, float]],
) -> tuple[list[dict], float]:
    """Measure the upper/lower blocks and the CIEDE2000 difference between them.

    That difference is the quantity a grade actually describes, and unlike an
    absolute colour it stays meaningful when the sample is a different colour
    from the reference cards.
    """
    blocks = [measurement_dict(image, rois[position], position) for position in ("upper", "lower")]
    return blocks, delta_e_2000(blocks[0]["lab"], blocks[1]["lab"])


def colour_difference(upper: dict, lower: dict) -> dict:
    """Return the signed upper-minus-lower difference and CIEDE2000 colour difference."""
    upper_lab = np.asarray(upper["lab"], dtype=float)
    lower_lab = np.asarray(lower["lab"], dtype=float)
    upper_rgb = np.asarray(upper["rgb"], dtype=int)
    lower_rgb = np.asarray(lower["rgb"], dtype=int)
    delta_lab = upper_lab - lower_lab
    delta_rgb = upper_rgb - lower_rgb
    delta_e = delta_e_2000(upper_lab, lower_lab)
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


def locate_on_difference_scale(value: float, standards_by_difference: list[dict]) -> dict:
    """Where one ΔE00 value falls among the standards' own pair differences.

    Used both for the sample's own A-B difference and, when a standard S
    region is measured, for the S-A / S-B differences — all three are ΔE00
    numbers on the same axis, so the same bracket/interpolation logic applies.
    """
    lower_standard = None
    upper_standard = None
    for item in standards_by_difference:
        if item["delta_e"] <= value:
            lower_standard = item
        if item["delta_e"] >= value and upper_standard is None:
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
    return {"lower_standard": lower_standard, "upper_standard": upper_standard, "position_text": position_text}


def sample_band_comparison(
    image: np.ndarray,
    sample_roi: tuple[float, float, float, float],
    references: list[dict],
    configured_rois: dict[str, list[float] | tuple[float, ...]] | None = None,
) -> dict:
    """Measure the sample's A/B regions (and optional standard S region) and compare their relationship with each standard pair."""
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
        upper_distance = delta_e_2000(blocks[0]["lab"], standard_blocks["upper"]["lab"])
        lower_distance = delta_e_2000(blocks[1]["lab"], standard_blocks["lower"]["lab"])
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
    sample_scale = locate_on_difference_scale(sample_difference["delta_e"], standards_by_difference)

    standard_reference = None
    if "standard" in rois:
        standard_block = measurement_dict(image, rois["standard"], "standard")
        upper_reference_delta_e = delta_e_2000(standard_block["lab"], blocks[0]["lab"])
        lower_reference_delta_e = delta_e_2000(standard_block["lab"], blocks[1]["lab"])
        standard_reference = {
            "block": standard_block,
            "upper_delta_e": round(float(upper_reference_delta_e), 4),
            "lower_delta_e": round(float(lower_reference_delta_e), 4),
            "upper_scale": locate_on_difference_scale(upper_reference_delta_e, standards_by_difference),
            "lower_scale": locate_on_difference_scale(lower_reference_delta_e, standards_by_difference),
        }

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
            "lower_standard": sample_scale["lower_standard"],
            "upper_standard": sample_scale["upper_standard"],
            "position_text": sample_scale["position_text"],
        },
        "standard_reference": standard_reference,
    }


def standard_box_grade_gaps(standard_reference: dict, references: list[dict]) -> list[dict]:
    """How far S-A and S-B sit from every grade's own ΔE00, one row per grade (lowest grade first).

    A gap is the measured S-A (or S-B) ΔE00 minus that grade's standard pair
    ΔE00: 0 means S differs from that region exactly as much as that grade's
    two blocks differ; positive means a bigger difference than the grade.
    """
    rows = [
        {
            "label": reference["label"],
            "standard_delta_e": float(reference["pair_delta_e"]),
            "a_gap": float(standard_reference["upper_delta_e"]) - float(reference["pair_delta_e"]),
            "b_gap": float(standard_reference["lower_delta_e"]) - float(reference["pair_delta_e"]),
        }
        for reference in sorted(references, key=lambda item: item["value"])
    ]
    for key in ("a_gap", "b_gap"):
        closest = min(rows, key=lambda row: abs(row[key]))
        for row in rows:
            row[f"{key}_closest"] = row is closest
    return rows


def make_record(
    path: Path,
    sample_roi: tuple[float, float, float, float],
    configured_rois: dict[str, tuple[float, float, float, float]] | None = None,
) -> dict:
    image = read_image(path)
    if configured_rois:
        # Manual boxes win; boundary detection is not needed and may fail on
        # photos framed differently from the factory references.
        rois = configured_rois
        split_y = (rois["upper"][3] + rois["lower"][1]) / 2
        split_score = 0.0
    else:
        split_y, split_score, rois = standard_block_rois(image, sample_roi)
    blocks, pair_delta_e = measure_pair(image, rois)
    return {
        "label": path.stem,
        "value": grade_value(path.stem),
        "source": path.name,
        "split_y": round(split_y, 6),
        "split_score": round(split_score, 4),
        "pair_delta_e": round(pair_delta_e, 4),
        "roi_source": "manual" if configured_rois else "automatic",
        "blocks": blocks,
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
    cv2.putText(canvas, f"STANDARD GROUP {record['label']}   |   split Y: {record['split_y']:.3f}   |   PAIR dE00: {record['pair_delta_e']:.2f}", (24, height + 38), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (44, 71, 88), thickness, cv2.LINE_AA)
    upper_text = f"UPPER RGB({upper['rgb'][0]}, {upper['rgb'][1]}, {upper['rgb'][2]}) {upper['hex']}   Lab {upper['lab'][0]:.2f}, {upper['lab'][1]:.2f}, {upper['lab'][2]:.2f}"
    lower_text = f"LOWER RGB({lower['rgb'][0]}, {lower['rgb'][1]}, {lower['rgb'][2]}) {lower['hex']}   Lab {lower['lab'][0]:.2f}, {lower['lab'][1]:.2f}, {lower['lab'][2]:.2f}"
    cv2.putText(canvas, upper_text, (24, height + 82), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (44, 71, 88), thickness, cv2.LINE_AA)
    cv2.putText(canvas, lower_text, (24, height + 126), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (44, 71, 88), thickness, cv2.LINE_AA)
    write_image(path.with_name(f"preview_{path.name}"), canvas)


def save_band_preview(path: Path, image: np.ndarray, detection: dict) -> Path:
    """Draw the generated frames on the sample and strip the colours underneath."""
    canvas_image = image.copy()
    height, width = canvas_image.shape[:2]
    thickness = max(2, min(width, height) // 300)
    for band in detection["bands"]:
        x1, y1, x2, y2 = band["roi"]
        left_top = (round(x1 * width), round(y1 * height))
        right_bottom = (round(x2 * width), round(y2 * height))
        cv2.rectangle(canvas_image, left_top, right_bottom, (60, 220, 60), thickness)
        cv2.putText(canvas_image, str(band["index"]), (left_top[0] + 6, left_top[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 220, 60), thickness, cv2.LINE_AA)

    strip_height = max(96, height // 8)
    canvas = np.full((height + strip_height, width, 3), 255, dtype=np.uint8)
    canvas[:height] = canvas_image
    cell = width / len(detection["bands"])
    for index, band in enumerate(detection["bands"]):
        left, right = round(index * cell), round((index + 1) * cell)
        canvas[height:, left:right] = np.array(band["rgb"][::-1], dtype=np.uint8)
        text_colour = (255, 255, 255) if sum(band["rgb"]) / 3 < 135 else (24, 38, 48)
        scale = max(0.4, width / 2600)
        cv2.putText(canvas, f"{band['index']}", (left + 8, height + 28), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.4, text_colour, max(1, thickness // 2), cv2.LINE_AA)
        cv2.putText(canvas, band["hex"], (left + 8, height + strip_height - 14), cv2.FONT_HERSHEY_SIMPLEX, scale, text_colour, max(1, thickness // 2), cv2.LINE_AA)
    output = path.with_name(f"bands_{path.stem}.png")
    write_image(output, canvas)
    return output


def render_annotated_preview(image: np.ndarray, result: dict) -> np.ndarray:
    """Draw the measured A/B blocks (and the standard S reference, if present) on a copy of the sample photo.

    Shared by the engineer UI, the operator UI, and the result recorder so
    every displayed or saved annotation comes from the same drawing code.
    """
    canvas = image.copy()
    height, width = canvas.shape[:2]
    colours = {"upper": (106, 184, 32), "lower": (39, 139, 229), "standard": (240, 123, 63)}
    thickness = max(4, min(width, height) // 160)
    standard_reference = result.get("band_comparison", {}).get("standard_reference")
    blocks = list(result["blocks"])
    if standard_reference:
        blocks = blocks + [standard_reference["block"]]
    for block in blocks:
        x1, y1, x2, y2 = block["roi"]
        colour = colours.get(block["position"], (106, 184, 32))
        cv2.rectangle(
            canvas,
            (round(x1 * width), round(y1 * height)),
            (round(x2 * width), round(y2 * height)),
            colour,
            thickness,
        )
    return canvas


def detect_bands(args: argparse.Namespace) -> int:
    path = Path(args.image)
    image = read_image(path)
    detection = detect_colour_bands(image, args.roi, args.axis, args.min_delta, auto_crop=not args.no_auto_crop, sensitivity=args.sensitivity)
    detection["image"] = str(path)
    if not args.no_preview:
        detection["preview"] = str(save_band_preview(path, image, detection))
    if args.json:
        print(json.dumps(detection, ensure_ascii=False, indent=2))
        return 0
    count = detection["band_count"]
    print(f"Layout: {detection['axis_name']} | {count} band{'s' if count != 1 else ''}")
    print(f"Edges: strongest step {detection['edge_peak']:.2f} | best significance {detection['best_significance']:.1f} (threshold {detection['sensitivity']:.1f})")
    quality = detection["quality"]
    print(f"Quality: separation {quality['separation']:.2f} vs drift {quality['drift']:.2f} / grain {quality['grain']:.2f}"
          + ("" if quality["reliable"] else "  <-- UNRELIABLE"))
    if quality["warning"]:
        print(f"  {quality['warning']}")
    if detection["auto_cropped"]:
        print("Sample area: " + ", ".join(f"{value:.3f}" for value in detection["sample_roi"]))
    for band in detection["bands"]:
        roi_text = ", ".join(f"{value:.3f}" for value in band["roi"])
        gap = f" | dE00 to next {band['delta_e_to_next']:.2f}" if band["delta_e_to_next"] is not None else ""
        print(f"  {band['name']}: RGB {band['rgb']} {band['hex']} | ROI {roi_text}{gap}")
    if "preview" in detection:
        print(f"Preview: {detection['preview']}")
    return 0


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
        "schema_version": 3,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "colour_space": "CIE Lab (D65 / sRGB image conversion)",
        # Created-at of the colour-checker correction the standards were measured with (None = off).
        "colour_correction": colour_correction.stamp(),
        "comparison": "CIEDE2000 Delta E between the upper and lower block of each pair",
        "roi": list(args.roi),
        "standard_method": {
            "description": "Use saved manual ROIs when available; otherwise detect each reference image's horizontal boundary and measure upper/lower blocks separately.",
            "grading_quantity": "Each group stores pair_delta_e, the CIEDE2000 difference between its own two blocks. A sample is graded by how closely its own pair difference matches those, so grading does not require the sample to be the same colour as the reference cards.",
            "manual_config": ROI_CONFIG_FILENAME,
            "boundary_search_y": [0.40, 0.62],
            "boundary_gap": 0.012,
            "maximum_block_height": 0.10,
            "outlier_rejection": "Discard the 15% of ROI pixels furthest from the initial Lab median.",
        },
        "capture_protocol": {
            "required": [
                "Use the same camera, lens distance, lighting, exposure and white balance as the reference photos.",
                "Photograph the sample as two blocks in one frame, laid out like the reference cards.",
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
        "6. 每組會算出上下色塊之間的 CIEDE2000 色差（pair_delta_e），這才是色段刻度。\n"
        "7. 新樣品同樣拍成上下兩塊，用它自己的色差去對這條刻度，因此樣品顏色不必和標準相同。\n",
        encoding="utf-8",
    )
    print(f"Created {output} with {len(records)} groups and {len(records) * 2} colour blocks.")
    for record in records:
        print(f"  {record['label']:>4} [{record['roi_source']}]: pair dE00 {record['pair_delta_e']:.3f}")
    return 0


def nearest_standard_block(lab: list[float], references: list[dict]) -> dict:
    """Closest absolute standard colour; a capture sanity check, not the grade."""
    matches = (
        {
            "label": reference["label"],
            "position": block["position"],
            "match_label": f"{reference['label']}／{block['position_name']}",
            "delta_e": delta_e_2000(lab, block["lab"]),
        }
        for reference in references
        for block in reference["blocks"]
    )
    closest = min(matches, key=lambda item: item["delta_e"])
    return {**closest, "delta_e": round(closest["delta_e"], 3)}


def classify_image(
    image_path: Path,
    database_path: Path,
    sample_band_rois: dict[str, list[float] | tuple[float, ...]] | None = None,
) -> dict:
    """Grade one two-block sample by its own colour difference, not its colour.

    The sample's upper/lower CIEDE2000 difference is placed on the scale formed
    by the reference groups' own pair differences, so a sample of any colour can
    be graded against the same standards.
    """
    database = json.loads(database_path.read_text(encoding="utf-8"))
    if database.get("schema_version") != 3:
        raise ValueError("Colour database is outdated; rebuild it from goldenbaseline")
    return classify_frame(read_image(image_path), database, sample_band_rois, str(image_path))


def classify_frame(
    image: np.ndarray,
    database: dict,
    sample_band_rois: dict[str, list[float] | tuple[float, ...]] | None = None,
    image_name: str = "",
) -> dict:
    """classify_image() on an image already in memory (e.g. a live camera frame) and a loaded database."""
    if database.get("schema_version") != 3:
        raise ValueError("Colour database is outdated; rebuild it from goldenbaseline")
    roi = tuple(database["roi"])
    if sample_band_rois:
        rois = validate_sample_band_rois(sample_band_rois)
        split_score = 1.0
        roi_source = "manual"
    else:
        try:
            _, split_score, rois = standard_block_rois(image, roi)
            roi_source = "automatic"
        except ValueError as exc:
            raise ValueError(f"Sample photo must show two colour blocks like the reference cards: {exc}") from exc
    blocks, sample_delta_e = measure_pair(image, rois)
    band_comparison = sample_band_comparison(image, roi, database["references"], sample_band_rois)

    candidates = sorted(
        (
            {
                "label": reference["label"],
                "value": reference["value"],
                "standard_delta_e": reference["pair_delta_e"],
                "gap": abs(sample_delta_e - reference["pair_delta_e"]),
            }
            for reference in database["references"]
        ),
        key=lambda item: item["gap"],
    )
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None

    scale_points = sorted(database["references"], key=lambda item: item["pair_delta_e"])
    scale_deltas = [reference["pair_delta_e"] for reference in scale_points]
    scale_values = [reference["value"] for reference in scale_points]
    estimated_value = float(np.interp(sample_delta_e, scale_deltas, scale_values))
    index = int(np.searchsorted(scale_deltas, sample_delta_e))
    bracket = sorted(
        (scale_points[min(max(index - 1, 0), len(scale_points) - 1)], scale_points[min(index, len(scale_points) - 1)]),
        key=lambda item: item["value"],
    )

    if sample_delta_e < scale_deltas[0] - 1.0:
        out_of_range = "below"
    elif sample_delta_e > scale_deltas[-1] + 1.0:
        out_of_range = "above"
    else:
        out_of_range = None

    # A photo with no boundary at all and a photo of a flawless sample both look
    # flat, so this cannot be resolved from the image; report the ambiguity
    # instead of erroring out on a legitimate top-grade sample. The weakest
    # reference card sets the floor for what a real boundary looks like here.
    weakest_reference = min(reference["split_score"] for reference in database["references"])
    weak_boundary = split_score < 0.5 * weakest_reference

    separation = (second["gap"] - best["gap"]) if second else float("inf")
    if out_of_range or weak_boundary:
        confidence = "low"
    else:
        confidence = "high" if separation >= 1.0 else "medium" if separation >= 0.35 else "low"

    return {
        "image": image_name,
        "grade": best["label"],
        "sample_delta_e": round(sample_delta_e, 3),
        "standard_delta_e": round(best["standard_delta_e"], 3),
        "delta_gap": round(best["gap"], 3),
        "split_score": round(split_score, 4),
        "confidence": confidence,
        "out_of_range": out_of_range,
        "weak_boundary": weak_boundary,
        "boundary_candidate": second["label"] if second and confidence != "high" else None,
        "scale": {
            "estimated_value": round(estimated_value, 3),
            "lower_label": bracket[0]["label"],
            "lower_value": bracket[0]["value"],
            "upper_label": bracket[1]["label"],
            "upper_value": bracket[1]["value"],
            "closest_group": best["label"],
            "closest_group_gap": round(best["gap"], 3),
            "second_group": second["label"] if second else best["label"],
            "second_group_gap": round(second["gap"], 3) if second else round(best["gap"], 3),
        },
        "blocks": blocks,
        "colour_check": nearest_standard_block(blocks[0]["lab"], database["references"]),
        "nearest": [{**item, "gap": round(item["gap"], 3)} for item in candidates[:5]],
        "band_comparison": band_comparison,
        "colour_correction": colour_correction.stamp(),
        "correction_mismatch": database.get("colour_correction") != colour_correction.stamp(),
    }


def operator_hint(result: dict) -> str | None:
    """One-line warning for the operator screen; None when the result is clean."""
    if result.get("correction_mismatch"):
        return "⚠ 色彩校正與標準品建立時不同，請重新建立標準品"
    if result["confidence"] == "low" or result["weak_boundary"] or result["out_of_range"]:
        return "⚠ 建議重新拍攝確認"
    return None


def classify(args: argparse.Namespace) -> int:
    result = classify_image(Path(args.image), Path(args.database))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        scale = result["scale"]
        print(f"Result: group {result['grade']} | estimated {scale['estimated_value']:.2f} | confidence: {result['confidence']}")
        print(f"Sample pair dE00 {result['sample_delta_e']:.3f} vs standard {result['standard_delta_e']:.3f} (gap {result['delta_gap']:.3f})")
        if result["weak_boundary"]:
            print("No clear boundary between the two blocks: either the sample really has no colour difference, or the photo is not laid out like the reference cards")
        if result["out_of_range"]:
            print(f"Sample difference falls {result['out_of_range']} the whole reference scale")
        elif result["boundary_candidate"]:
            print(f"Near boundary with: {result['boundary_candidate']}")
        for block in result["blocks"]:
            print(f"  {block['position']:>5}: RGB {block['rgb']} {block['hex']} | Lab " + ", ".join(f"{number:.2f}" for number in block["lab"]))
        print("Nearest: " + ", ".join(f"{item['label']} (gap {item['gap']:.2f})" for item in result["nearest"]))
    return 0


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Photo-based two-block colour standard classifier")
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build database from labelled two-block reference images")
    build.add_argument("--references", required=True, help="Folder containing 1.png, 1-2.png, etc.")
    build.add_argument("--database", default="color_database.json", help="Output database path")
    build.add_argument("--roi", type=parse_roi, default=DEFAULT_ROI, help="Central working area as x1,y1,x2,y2 fractions")
    build.set_defaults(func=build_database)
    query = commands.add_parser("classify", help="Grade one new two-block sample photo by its own colour difference")
    query.add_argument("image", help="Sample image path")
    query.add_argument("--database", default="color_database.json", help="Database path")
    query.add_argument("--json", action="store_true", help="Print structured JSON result")
    query.set_defaults(func=classify)
    bands = commands.add_parser("bands", help="Detect the colour bands of a multi-band sample and frame each one")
    bands.add_argument("image", help="Sample image path")
    bands.add_argument("--roi", type=parse_roi, default=DEFAULT_BAND_ROI, help="Working area as x1,y1,x2,y2 fractions")
    bands.add_argument("--axis", choices=("auto", "x", "y"), default="auto", help="Band layout: x for side-by-side columns, y for stacked rows")
    bands.add_argument("--min-delta", type=float, default=BAND_MERGE_DELTA_E, help="Merge neighbouring bands closer than this CIEDE2000 difference")
    bands.add_argument("--sensitivity", type=float, default=BAND_EDGE_SENSITIVITY, help="How many times the local spread a step must exceed to count as a boundary; lower finds fainter boundaries")
    bands.add_argument("--no-auto-crop", action="store_true", help="Keep the whole working area instead of trimming to the detected sample")
    bands.add_argument("--no-preview", action="store_true", help="Skip writing bands_<name>.png")
    bands.add_argument("--json", action="store_true", help="Print structured JSON result")
    bands.set_defaults(func=detect_bands)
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
