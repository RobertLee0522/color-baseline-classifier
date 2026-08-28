#!/usr/bin/env python3
"""Persist one classification result as a self-contained, never-overwritten folder."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image

from color_classifier import read_image, render_annotated_preview, write_image


def _unique_folder(root: Path, base_name: str) -> Path:
    """Return the first `root/base_name[_N]` that does not exist yet."""
    candidate = root / base_name
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = root / f"{base_name}_{suffix}"
    return candidate


def save_classification_record(
    image_path: Path,
    result: dict,
    database_path: Path,
    roi_source: str,
    output_root: Path,
    scale_image: Image.Image | None = None,
) -> Path:
    """Write one classification run to its own timestamped folder under output_root.

    Never overwrites an earlier run: if the timestamped name is already taken
    (two saves within the same second), a numeric suffix is added instead.

    scale_image, if given, is a screenshot of the on-screen colour-segment
    readout (grade text + scale bar) saved alongside the record as
    segment.png. It's optional and best-effort -- the caller passes None
    when it couldn't be captured, and the record is still written in full.
    """
    now = datetime.now()
    base_name = f"{image_path.stem}_{now.strftime('%Y%m%d_%H%M%S')}"
    output_root.mkdir(parents=True, exist_ok=True)
    folder = _unique_folder(output_root, base_name)
    folder.mkdir(parents=True)

    try:
        shutil.copy2(image_path, folder / f"original{image_path.suffix}")

        image = read_image(image_path)
        annotated = render_annotated_preview(image, result)
        write_image(folder / "annotated.png", annotated)

        if scale_image is not None:
            scale_image.save(folder / "segment.png")

        record = {
            "saved_at": now.isoformat(timespec="seconds"),
            "source_image": image_path.name,
            "source_path": str(image_path),
            "database_path": str(database_path),
            "roi_source": roi_source,
            "classification": result,
        }
        (folder / "result.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        summary_lines = [
            "辨識結果摘要",
            "============",
            f"保存時間：{now.strftime('%Y-%m-%d %H:%M:%S')}",
            f"原始照片：{image_path.name}",
            f"色段：{result['grade']}",
            f"樣品上下色差 ΔE00：{result['sample_delta_e']:.2f}",
            f"標準 {result['grade']} 色差 ΔE00：{result['standard_delta_e']:.2f}",
            f"信心度：{result['confidence']}",
        ]
        (folder / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    except Exception:
        # A failure partway through would otherwise leave an incomplete folder
        # (e.g. only original.<ext>) indistinguishable from a real record.
        shutil.rmtree(folder, ignore_errors=True)
        raise

    return folder
