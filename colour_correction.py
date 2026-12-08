"""Colour correction from one photo of a 24-patch colour checker chart.

The camera only has white balance, which makes greys grey but leaves the
colours of saturated materials off: the sensor's red/green/blue response is
not the one CIE Lab assumes. Shooting a chart with known colours lets us fit

    linear = srgb_decode(pixel) ** exponent        (tone: per-camera gamma)
    corrected = matrix @ linear                    (3x3 colour mixing)

and every Lab measurement (standards and samples alike) is then taken from
the corrected pixels. Only the pixels inside a measurement box are converted,
so the live preview costs nothing extra.

The correction is tied to the exposure, gain and white balance it was shot
with; change those and the chart has to be shot again.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np


COLOUR_CORRECTION_FILENAME = "colour_correction.json"
CHART_ROWS, CHART_COLUMNS = 4, 6

# Classic 24-patch ColorChecker, row by row from dark skin (top left) to black
# (bottom right), as sRGB (D65) values published by X-Rite. A chart measured
# with a spectrophotometer can replace them through colour_chart_reference.json.
CHART_PATCHES = (
    ("深膚色", (115, 82, 68)), ("淺膚色", (194, 150, 130)), ("天藍", (98, 122, 157)),
    ("葉綠", (87, 108, 67)), ("藍花", (133, 128, 177)), ("藍綠", (103, 189, 170)),
    ("橘", (214, 126, 44)), ("紫藍", (80, 91, 166)), ("中紅", (193, 90, 99)),
    ("紫", (94, 60, 108)), ("黃綠", (157, 188, 64)), ("橘黃", (224, 163, 46)),
    ("藍", (56, 61, 150)), ("綠", (70, 148, 73)), ("紅", (175, 54, 60)),
    ("黃", (231, 199, 31)), ("洋紅", (187, 86, 149)), ("青", (8, 133, 161)),
    ("白", (243, 243, 242)), ("灰 8", (200, 200, 200)), ("灰 6.5", (160, 160, 160)),
    ("灰 5", (122, 122, 121)), ("灰 3.5", (85, 85, 85)), ("黑", (52, 52, 52)),
)
NEUTRAL_PATCHES = range(18, 24)   # white .. black, 0-based
# The four patches the operator clicks, in this order (0-based indices).
CORNER_PATCHES = (0, 5, 23, 18)
CORNER_NAMES = ("左上「深膚色」（咖啡色）", "右上「藍綠」", "右下「黑」", "左下「白」")

SAMPLE_FRACTION = 0.4        # side of the sampled square, as a share of the patch pitch
CLIPPED_LEVEL = 250          # a white patch at or above this (0-255) is over-exposed
MIN_WHITE_LEVEL = 60         # a white patch below this is too dark to fit
EXPONENTS = np.round(np.arange(0.40, 2.601, 0.02), 2)
POOR_FIT_DELTA_E = 4.0       # mean ΔE00 after correction worth warning about

# sRGB primaries / D65, matching OpenCV's BGR2Lab constants.
_RGB_TO_XYZ = np.array([
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
])
_WHITE = np.array([0.950456, 1.0, 1.088754])


class ColourCorrection(NamedTuple):
    matrix: np.ndarray            # 3x3, acts on linear [B, G, R]
    exponent: float
    created_at: str
    delta_e_before: tuple[float, float]   # (mean, max) ΔE00 against the chart, uncorrected
    delta_e_after: tuple[float, float]    # (mean, max) after correction
    camera: dict                  # exposure_us / gain / balance_ratio at the time


_active: ColourCorrection | None = None
_lut: np.ndarray | None = None


def set_active(correction: ColourCorrection | None) -> None:
    """Make `correction` (or none) apply to every Lab measurement from now on."""
    global _active, _lut
    _lut = None if correction is None else decode_table(correction.exponent)
    _active = correction  # assigned last: a reader sees old or new, never half


def active() -> ColourCorrection | None:
    return _active


def stamp(correction: ColourCorrection | None = None) -> str | None:
    """Identifies a correction in a database, so mismatched standards can be spotted."""
    correction = _active if correction is None else correction
    return None if correction is None else correction.created_at


# ---- colour maths ----------------------------------------------------

def srgb_decode(values: np.ndarray) -> np.ndarray:
    """sRGB-encoded 0..1 to linear 0..1."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def decode_table(exponent: float) -> np.ndarray:
    """8-bit camera value -> linear light, for one tone exponent."""
    return (srgb_decode(np.arange(256) / 255.0) ** exponent).astype(np.float32)


def linear_bgr_to_lab(linear_bgr: np.ndarray) -> np.ndarray:
    """Linear BGR (N, 3) to CIE Lab (N, 3), D65; values above white are kept, not clipped."""
    rgb = np.maximum(np.asarray(linear_bgr, dtype=np.float64)[:, ::-1], 0.0)
    xyz = rgb @ _RGB_TO_XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lightness = np.where(xyz[:, 1] > 0.008856, 116.0 * f[:, 1] - 16.0, 903.3 * xyz[:, 1])
    return np.stack([lightness, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])], axis=1)


def corrected_lab(pixels_bgr: np.ndarray, correction: ColourCorrection | None = None) -> np.ndarray:
    """Lab (N, 3) of 8-bit BGR pixels (any shape ending in 3) after colour correction."""
    correction = correction or _active
    table = _lut if correction is _active and _lut is not None else decode_table(correction.exponent)
    linear = table[np.asarray(pixels_bgr, dtype=np.uint8).reshape(-1, 3)]
    return linear_bgr_to_lab(linear @ correction.matrix.T)


def chart_reference(path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Reference (linear BGR, Lab) of the 24 patches; a measured chart file wins over the published values."""
    if path is not None and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        lab = np.asarray(data["lab"], dtype=np.float64)
        if lab.shape != (24, 3):
            raise ValueError(f"{path.name}: 'lab' must list 24 [L, a, b] values")
        return lab_to_linear_bgr(lab), lab
    srgb = np.array([rgb for _, rgb in CHART_PATCHES], dtype=np.float64) / 255.0
    linear = srgb_decode(srgb)[:, ::-1]
    return linear, linear_bgr_to_lab(linear)


def lab_to_linear_bgr(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[:, 0] + 16.0) / 116.0
    f = np.stack([fy + lab[:, 1] / 500.0, fy, fy - lab[:, 2] / 200.0], axis=1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16.0 / 116.0) / 7.787) * _WHITE
    return (xyz @ np.linalg.inv(_RGB_TO_XYZ).T)[:, ::-1]


def _delta_e(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    from color_classifier import delta_e_2000  # late: color_classifier imports this module
    return np.array([delta_e_2000(a, b) for a, b in zip(lab1, lab2)])


# ---- the chart in a photo ----------------------------------------------

def patch_centres(corners: list[tuple[float, float]]) -> np.ndarray:
    """(24, 2) pixel centres of every patch, from the centres of the four CORNER_PATCHES.

    Bilinear between the corners, so a chart shot at a slight angle or
    rotated still lines up; clicking by patch (not by screen position) also
    makes an upside-down chart work.
    """
    top_left, top_right, bottom_right, bottom_left = (np.asarray(point, dtype=np.float64) for point in corners)
    centres = []
    for row in range(CHART_ROWS):
        v = row / (CHART_ROWS - 1)
        for column in range(CHART_COLUMNS):
            u = column / (CHART_COLUMNS - 1)
            centres.append(
                (1 - u) * (1 - v) * top_left + u * (1 - v) * top_right
                + u * v * bottom_right + (1 - u) * v * bottom_left
            )
    return np.array(centres)


def sample_half_size(corners: list[tuple[float, float]]) -> float:
    top_left, top_right, bottom_right, bottom_left = (np.asarray(point, dtype=np.float64) for point in corners)
    pitch_x = min(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)) / (CHART_COLUMNS - 1)
    pitch_y = min(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)) / (CHART_ROWS - 1)
    return max(1.0, SAMPLE_FRACTION * min(pitch_x, pitch_y) / 2.0)


def sample_patches(image: np.ndarray, corners: list[tuple[float, float]]) -> np.ndarray:
    """(24, 3) median BGR (0-255) of a square in the middle of every patch."""
    height, width = image.shape[:2]
    half = sample_half_size(corners)
    values = []
    for x, y in patch_centres(corners):
        x1, x2 = int(round(x - half)), int(round(x + half)) + 1
        y1, y2 = int(round(y - half)), int(round(y + half)) + 1
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            raise ValueError("有色塊落在畫面外，請重新點選四個角落色塊")
        values.append(np.median(image[y1:y2, x1:x2].reshape(-1, 3), axis=0))
    return np.array(values, dtype=np.float64)


# ---- fitting -----------------------------------------------------------

def check_patches(patches_bgr: np.ndarray) -> None:
    """Refuse a shot that cannot give a trustworthy fit, saying why."""
    white = patches_bgr[18]
    if white.max() >= CLIPPED_LEVEL:
        raise ValueError("白色色塊過曝，請降低曝光或增益後再拍色卡")
    if white.max() < MIN_WHITE_LEVEL:
        raise ValueError("色卡太暗，請提高曝光或增益後再拍色卡")
    greys = patches_bgr[list(NEUTRAL_PATCHES)].mean(axis=1)
    if np.any(np.diff(greys) >= 0):
        raise ValueError("下排灰階沒有由白到黑逐漸變暗：四個角落可能點錯，或色卡被反光遮住")


def _fit_matrix(camera_linear: np.ndarray, target_linear: np.ndarray) -> np.ndarray:
    """Weighted least squares 3x3; dark patches get more weight so they are not ignored."""
    weights = 1.0 / (target_linear.mean(axis=1) + 0.03)
    sqrt_w = np.sqrt(weights)[:, None]
    solution, *_ = np.linalg.lstsq(camera_linear * sqrt_w, target_linear * sqrt_w, rcond=None)
    return solution.T


def fit_colour_correction(
    patches_bgr: np.ndarray,
    camera_settings: dict | None = None,
    reference_path: Path | None = None,
) -> ColourCorrection:
    check_patches(patches_bgr)
    target_linear, target_lab = chart_reference(reference_path)
    values = np.clip(patches_bgr, 0, 255) / 255.0
    before_lab = linear_bgr_to_lab(srgb_decode(values))
    before = _delta_e(before_lab, target_lab)

    best = None
    for exponent in EXPONENTS:
        camera_linear = srgb_decode(values) ** exponent
        matrix = _fit_matrix(camera_linear, target_linear)
        after = _delta_e(linear_bgr_to_lab(camera_linear @ matrix.T), target_lab)
        if best is None or after.mean() < best[2].mean():
            best = (float(exponent), matrix, after)
    exponent, matrix, after = best
    camera = {}
    for key in ("exposure_us", "gain", "balance_ratio"):
        if camera_settings and camera_settings.get(key) is not None:
            camera[key] = camera_settings[key]
    return ColourCorrection(
        matrix=matrix,
        exponent=exponent,
        created_at=datetime.now().isoformat(timespec="seconds"),
        delta_e_before=(round(float(before.mean()), 2), round(float(before.max()), 2)),
        delta_e_after=(round(float(after.mean()), 2), round(float(after.max()), 2)),
        camera=camera,
    )


# ---- storage and reporting --------------------------------------------

def save_colour_correction(path: Path, correction: ColourCorrection) -> None:
    data = {
        "matrix_bgr": [[round(float(value), 6) for value in row] for row in correction.matrix],
        "exponent": correction.exponent,
        "created_at": correction.created_at,
        "delta_e_before": list(correction.delta_e_before),
        "delta_e_after": list(correction.delta_e_after),
        "camera": correction.camera,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_colour_correction(path: Path) -> ColourCorrection:
    data = json.loads(path.read_text(encoding="utf-8"))
    matrix = np.asarray(data["matrix_bgr"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{path.name}: matrix_bgr must be 3x3 numbers")
    return ColourCorrection(
        matrix=matrix,
        exponent=float(data["exponent"]),
        created_at=str(data["created_at"]),
        delta_e_before=tuple(data["delta_e_before"]),
        delta_e_after=tuple(data["delta_e_after"]),
        camera=dict(data.get("camera") or {}),
    )


def describe_colour_correction(correction: ColourCorrection) -> str:
    created = correction.created_at.replace("T", " ")[:16]
    before_mean, _ = correction.delta_e_before
    after_mean, after_max = correction.delta_e_after
    return f"建立於 {created}，色卡平均 ΔE {before_mean:.1f} → {after_mean:.1f}（最大 {after_max:.1f}）"


def settings_drift(correction: ColourCorrection, settings: dict, tolerance: float = 0.02) -> list[str]:
    """Which camera settings differ from when the chart was shot (names in Chinese)."""
    changed = []
    saved = correction.camera

    def differs(a, b) -> bool:
        return abs(float(a) - float(b)) > tolerance * max(abs(float(a)), abs(float(b)), 1.0)

    if "exposure_us" in saved and settings.get("exposure_us") is not None and differs(saved["exposure_us"], settings["exposure_us"]):
        changed.append("曝光")
    if "gain" in saved and settings.get("gain") is not None and abs(float(saved["gain"]) - float(settings["gain"])) > 0.1:
        changed.append("增益")
    old, new = saved.get("balance_ratio"), settings.get("balance_ratio")
    if old and new and any(differs(old[channel], new.get(channel, old[channel])) for channel in old):
        changed.append("白平衡")
    return changed


def restore_colour_correction(enabled: bool, path: Path) -> str | None:
    """Re-apply the saved correction at start-up; returns a problem to show, or None."""
    set_active(None)
    if not enabled:
        return None
    try:
        correction = load_colour_correction(path)
    except FileNotFoundError:
        return "找不到色彩校正檔，色彩校正未開啟"
    except (OSError, ValueError, KeyError, TypeError):
        logging.exception("Failed to read %s", path)
        return "色彩校正檔無法讀取，色彩校正未開啟"
    set_active(correction)
    logging.info("Colour correction on: %s", describe_colour_correction(correction))
    return None
