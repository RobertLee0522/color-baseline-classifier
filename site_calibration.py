#!/usr/bin/env python3
"""On-site standard calibration: re-photograph the standard cards under the
site's own lighting and grade against those instead of the factory set.

The factory standards in goldenbaseline/ are tracked in git and never
written to. Site photos go to site_baseline/ and the database built from
them to site_color_database.json -- both per-machine and git-ignored, so a
commit can never replace the factory standards with one site's calibration.
"""

from __future__ import annotations

import argparse
import json
import logging
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np

from color_classifier import (
    DEFAULT_ROI,
    GRADE_LABEL_PATTERN,
    IMAGE_SUFFIXES,
    ROI_CONFIG_FILENAME,
    build_database,
    grade_value,
    load_roi_config,
    measure_pair,
    read_image,
    validate_sample_band_rois,
    write_image,
)


APP_DIR = Path(__file__).resolve().parent
FACTORY_DIR = APP_DIR / "goldenbaseline"
FACTORY_DATABASE_PATH = APP_DIR / "color_database.json"
SITE_DIR = APP_DIR / "site_baseline"
SITE_DATABASE_PATH = APP_DIR / "site_color_database.json"
SITE_STATE_PATH = APP_DIR / "site_calibration.json"

PAGE_BG = "#f4f6f8"
HEADER_BG = "#123b55"
ERROR_COLOUR = "#c23b2e"
OK_COLOUR = "#1f8a4c"
NOTE_COLOUR = "#657681"
LIVE_REFRESH_MS = 300


# ---- files ---------------------------------------------------------------

def standard_labels(reference_dir: Path = FACTORY_DIR) -> list[str]:
    """The grades to calibrate: the same set the factory standards cover, lowest first."""
    labels = [
        path.stem for path in reference_dir.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES and GRADE_LABEL_PATTERN.fullmatch(path.stem)
    ] if reference_dir.exists() else []
    return sorted(labels, key=grade_value)


def captured_labels(site_dir: Path) -> set[str]:
    if not site_dir.exists():
        return set()
    return {
        path.stem for path in site_dir.iterdir()
        if path.suffix.lower() == ".png" and GRADE_LABEL_PATTERN.fullmatch(path.stem)
    }


def save_standard_capture(image: np.ndarray, label: str, rois: dict, site_dir: Path) -> Path:
    """Store one site photo of a standard, with the A/B boxes it is measured with.

    The boxes go into the folder's roi_config.json (the same format the
    factory folder uses), so build_database measures exactly what was framed.
    """
    if not GRADE_LABEL_PATTERN.fullmatch(label):
        raise ValueError(f"Not a grade label: {label}")
    boxes = validate_sample_band_rois({"upper": rois["upper"], "lower": rois["lower"]})
    site_dir.mkdir(parents=True, exist_ok=True)
    path = site_dir / f"{label}.png"
    write_image(path, image)

    config_path = site_dir / ROI_CONFIG_FILENAME
    config = {"schema_version": 1, "coordinate_system": "Normalized image fractions: x1, y1, x2, y2", "images": {}}
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except ValueError:
            logging.exception("Unreadable %s; starting it again", config_path)
    config.setdefault("images", {})[path.name] = {position: list(box) for position, box in boxes.items()}
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def measured_pair_delta_e(site_dir: Path, label: str) -> float | None:
    """The upper/lower ΔE00 of one site photo, measured with its saved boxes."""
    path = site_dir / f"{label}.png"
    boxes = load_roi_config(site_dir).get(path.name) if path.exists() else None
    if not boxes:
        return None
    _blocks, delta_e = measure_pair(read_image(path), boxes)
    return float(delta_e)


def build_site_database(site_dir: Path, database_path: Path, factory_database_path: Path = FACTORY_DATABASE_PATH) -> dict:
    """Build the site database the same way as the factory one, from the site photos.

    One adjustment: each record's split_score (auto-detected boundary
    strength) is replaced by the factory value for the same grade. The
    weakest standard's split_score sets the "weak boundary" floor for
    samples, which are always graded with hand-placed boxes (fixed score
    1.0). Site photos are framed by hand too, so their auto-detected score
    says nothing -- but a large one would push that floor above 1.0 and flag
    every sample as "retake". Keeping the factory values keeps that check
    behaving exactly as it does with the factory standards.
    """
    build_database(argparse.Namespace(references=str(site_dir), database=str(database_path), roi=DEFAULT_ROI))
    database = json.loads(database_path.read_text(encoding="utf-8"))
    try:
        factory = json.loads(factory_database_path.read_text(encoding="utf-8"))
        factory_scores = {record["label"]: record["split_score"] for record in factory["references"]}
    except (OSError, ValueError, KeyError):
        logging.exception("Factory database unavailable; keeping the site split scores")
        return database
    for record in database["references"]:
        if record["label"] in factory_scores:
            record["site_split_score"] = record["split_score"]
            record["split_score"] = factory_scores[record["label"]]
    database["split_score_source"] = "factory standards (site photos are framed by hand; see site_split_score)"
    database_path.write_text(json.dumps(database, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return database


def scale_inversions(database: dict) -> list[tuple[str, str]]:
    """Adjacent grades (lower, higher) whose ΔE00 does not shrink as the grade rises.

    The scale works best when a higher grade (closer colours) always has a
    smaller upper/lower difference; where it doesn't, samples between those
    two grades are hard to tell apart.
    """
    records = sorted(database["references"], key=lambda record: record["value"])
    return [
        (low["label"], high["label"])
        for low, high in zip(records, records[1:])
        if high["pair_delta_e"] >= low["pair_delta_e"]
    ]


def scale_problems(database: dict, factory: dict | None = None) -> list[str]:
    """Readable inversions in `database`, leaving out ones the factory set already has.

    The factory standards are themselves not perfectly ordered (3 vs 3-4), so
    only an inversion the site photos introduced points at a bad capture.
    """
    known = set(scale_inversions(factory)) if factory else set()
    delta_e = {record["label"]: record["pair_delta_e"] for record in database["references"]}
    return [
        f"{low}（ΔE {delta_e[low]:.2f}）→ {high}（ΔE {delta_e[high]:.2f}）"
        for low, high in scale_inversions(database)
        if (low, high) not in known
    ]


def load_site_state(path: Path = SITE_STATE_PATH) -> dict:
    state = {"use_site": False, "built_at": None}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            state.update({key: data[key] for key in state if key in data})
        except (OSError, ValueError):
            logging.exception("Failed to read %s; using the factory standards", path)
    return state


def save_site_state(state: dict, path: Path = SITE_STATE_PATH) -> None:
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def site_database_in_use(state: dict | None = None, database_path: Path = SITE_DATABASE_PATH) -> bool:
    state = load_site_state() if state is None else state
    return bool(state["use_site"]) and database_path.exists()


# ---- window --------------------------------------------------------------

class StandardCalibrationDialog(tk.Toplevel):
    """Walks through photographing every standard under the site lighting.

    Non-modal on purpose: the boxes are dragged on the main window's live
    preview while this window stays open beside it.
    """

    def __init__(self, master, on_database_changed) -> None:
        super().__init__(master)
        self.app = master
        self.on_database_changed = on_database_changed
        self.labels = standard_labels()
        self.factory_delta_e = self.load_factory_delta_e()
        self.rows: dict[str, dict] = {}
        self.live_job: str | None = None

        self.title("標準品校正")
        self.geometry("640x720")
        self.minsize(600, 660)
        self.configure(bg=PAGE_BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.create_layout()
        self.refresh_rows()
        self.refresh_mode()
        self.refresh_live()

    @staticmethod
    def load_factory_delta_e() -> dict[str, float]:
        try:
            database = json.loads(FACTORY_DATABASE_PATH.read_text(encoding="utf-8"))
            return {record["label"]: record["pair_delta_e"] for record in database["references"]}
        except (OSError, ValueError, KeyError):
            logging.exception("Failed to read the factory standards for comparison")
            return {}

    def create_layout(self) -> None:
        header = tk.Frame(self, bg=HEADER_BG)
        header.pack(fill="x")
        tk.Label(header, text="標準品校正（現場光源）", font=("Microsoft JhengHei UI", 18, "bold"), bg=HEADER_BG, fg="white").pack(anchor="w", padx=22, pady=(10, 0))
        tk.Label(
            header,
            text="1. 相機參數先調好並儲存，校正後不要再改。\n"
                 "2. 依序把每個標準品放到相機下，在主畫面把綠框、橘框拖到上下兩個色塊，按該列的「拍攝」。\n"
                 "3. 全部拍完後按「建立現場標準並使用」。\n"
                 "照片存在 site_baseline/（不進 git），不會覆蓋原廠的 goldenbaseline。",
            font=("Microsoft JhengHei UI", 9), bg=HEADER_BG, fg="#d9eaf2", justify="left",
        ).pack(anchor="w", padx=24, pady=(2, 10))

        self.live_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 12, "bold"), bg=PAGE_BG, fg=HEADER_BG)
        self.live_label.pack(pady=(10, 4))

        table = tk.Frame(self, bg=PAGE_BG)
        table.pack(fill="x", padx=22)
        for column, (title, width) in enumerate((("色段", 6), ("狀態", 14), ("現場 ΔE00", 10), ("原廠 ΔE00", 10), ("", 8))):
            tk.Label(table, text=title, font=("Microsoft JhengHei UI", 10, "bold"), bg=PAGE_BG, fg=NOTE_COLOUR, width=width, anchor="w").grid(row=0, column=column, sticky="w", pady=(0, 4))
        for row, label in enumerate(self.labels, start=1):
            widgets = {
                "status": tk.Label(table, text="", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, width=14, anchor="w"),
                "site": tk.Label(table, text="—", font=("Consolas", 10), bg=PAGE_BG, width=10, anchor="w"),
                "button": ttk.Button(table, text="拍攝", width=8, command=lambda label=label: self.capture(label)),
            }
            tk.Label(table, text=label, font=("Microsoft JhengHei UI", 12, "bold"), bg=PAGE_BG, fg=HEADER_BG, width=6, anchor="w").grid(row=row, column=0, sticky="w", pady=2)
            widgets["status"].grid(row=row, column=1, sticky="w")
            widgets["site"].grid(row=row, column=2, sticky="w")
            factory = self.factory_delta_e.get(label)
            tk.Label(table, text=f"{factory:.2f}" if factory is not None else "—", font=("Consolas", 10), bg=PAGE_BG, fg=NOTE_COLOUR, width=10, anchor="w").grid(row=row, column=3, sticky="w")
            widgets["button"].grid(row=row, column=4, sticky="e", pady=2)
            self.rows[label] = widgets

        self.mode_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 10, "bold"), bg=PAGE_BG)
        self.mode_label.pack(pady=(14, 2))
        self.status_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, fg=NOTE_COLOUR, wraplength=580, justify="left")
        self.status_label.pack(pady=(0, 6))

        buttons = tk.Frame(self, bg=PAGE_BG)
        buttons.pack(fill="x", side="bottom", padx=18, pady=(0, 16))
        ttk.Button(buttons, text="關閉", command=self.on_close).pack(side="right", padx=4)
        self.build_button = ttk.Button(buttons, text="建立現場標準並使用", command=self.build_and_use)
        self.build_button.pack(side="right", padx=4)
        self.switch_button = ttk.Button(buttons, text="", command=self.toggle_mode)
        self.switch_button.pack(side="left", padx=4)

    # ---- state shown in the window ---------------------------------

    def refresh_rows(self) -> None:
        captured = captured_labels(SITE_DIR)
        for label, widgets in self.rows.items():
            path = SITE_DIR / f"{label}.png"
            if label in captured:
                taken = datetime.fromtimestamp(path.stat().st_mtime).strftime("%m-%d %H:%M")
                widgets["status"].configure(text=f"已拍 {taken}", fg=OK_COLOUR)
                widgets["button"].configure(text="重拍")
                try:
                    delta_e = measured_pair_delta_e(SITE_DIR, label)
                except Exception:
                    logging.exception("Failed to measure site standard %s", label)
                    delta_e = None
                widgets["site"].configure(text=f"{delta_e:.2f}" if delta_e is not None else "—")
            else:
                widgets["status"].configure(text="未拍", fg=NOTE_COLOUR)
                widgets["button"].configure(text="拍攝")
                widgets["site"].configure(text="—")
        missing = [label for label in self.labels if label not in captured]
        self.build_button.state(["disabled"] if missing else ["!disabled"])
        if missing:
            self.show_status(f"還沒拍：{'、'.join(missing)}")

    def refresh_mode(self) -> None:
        state = load_site_state()
        if site_database_in_use(state):
            self.mode_label.configure(text=f"目前使用：現場校正標準（{state['built_at'] or ''}）", fg=OK_COLOUR)
            self.switch_button.configure(text="改用原廠標準")
            self.switch_button.state(["!disabled"])
        else:
            self.mode_label.configure(text="目前使用：原廠標準（goldenbaseline）", fg=HEADER_BG)
            self.switch_button.configure(text="改用現場標準")
            self.switch_button.state(["!disabled"] if SITE_DATABASE_PATH.exists() else ["disabled"])

    def refresh_live(self) -> None:
        """Mirror the main window's live ΔE00: the number this standard will be stored with."""
        self.live_job = None
        result = self.app.current_result if self.app.camera_mode == "live" else None
        can_capture = self.app.camera_mode == "live" and self.app.live_frame_image is not None
        if not can_capture:
            self.live_label.configure(text="請先在主畫面開啟相機（即時預覽）", fg=ERROR_COLOUR)
        elif result is None:
            self.live_label.configure(text="目前框內無法量測，請把框對到上下兩個色塊", fg=ERROR_COLOUR)
        else:
            self.live_label.configure(text=f"目前畫面兩框色差 ΔE00：{result['sample_delta_e']:.2f}", fg=HEADER_BG)
        for widgets in self.rows.values():
            widgets["button"].state(["!disabled"] if can_capture else ["disabled"])
        self.live_job = self.after(LIVE_REFRESH_MS, self.refresh_live)

    def show_status(self, text: str, error: bool = False) -> None:
        self.status_label.configure(text=text, fg=ERROR_COLOUR if error else NOTE_COLOUR)

    # ---- actions ----------------------------------------------------

    def capture(self, label: str) -> None:
        frame = self.app.camera.latest() if self.app.camera is not None else None
        if frame is None or not self.app.camera_is_delivering(frame):
            self.show_status("相機沒有影像，無法拍攝", error=True)
            return
        if (SITE_DIR / f"{label}.png").exists() and not messagebox.askyesno(
            "重拍標準品", f"色段 {label} 已經拍過，要用目前畫面取代嗎？", parent=self,
        ):
            return
        try:
            save_standard_capture(frame.image, label, self.app.sample_rois, SITE_DIR)
        except (OSError, ValueError) as exc:
            logging.exception("Failed to save site standard %s", label)
            self.show_status(f"色段 {label} 儲存失敗：{exc}", error=True)
            return
        logging.info("Captured site standard %s with boxes %s", label, self.app.sample_rois)
        self.refresh_rows()
        delta_e = self.rows[label]["site"].cget("text")
        self.show_status(f"已拍色段 {label}（ΔE00 {delta_e}）。")
        # Nudge the operator to the next one still missing.
        missing = [item for item in self.labels if item not in captured_labels(SITE_DIR)]
        if missing:
            self.show_status(f"已拍色段 {label}（ΔE00 {delta_e}）。下一個：{missing[0]}")

    def build_and_use(self) -> None:
        try:
            database = build_site_database(SITE_DIR, SITE_DATABASE_PATH)
        except Exception as exc:
            logging.exception("Failed to build the site standards")
            self.show_status(f"建立現場標準失敗：{exc}", error=True)
            return
        try:
            factory = json.loads(FACTORY_DATABASE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            factory = None
        problems = scale_problems(database, factory)
        if problems and not messagebox.askyesno(
            "現場標準順序異常",
            "以下相鄰色段的色差沒有隨色段變小（原廠標準沒有這個問題），判級可能出錯：\n\n" + "\n".join(problems)
            + "\n\n建議重拍這些標準品（確認框有對準上下兩色塊）。\n仍要使用這組現場標準嗎？",
            parent=self, icon="warning",
        ):
            self.show_status("已建立但未啟用；目前仍使用原本的標準。", error=True)
            self.refresh_mode()
            return
        state = {"use_site": True, "built_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
        save_site_state(state)
        logging.info("Built and activated site standards: %s", {r["label"]: r["pair_delta_e"] for r in database["references"]})
        self.on_database_changed()
        self.refresh_mode()
        self.show_status("現場標準已建立並啟用，主畫面改用現場標準判級。")

    def toggle_mode(self) -> None:
        state = load_site_state()
        state["use_site"] = not site_database_in_use(state)
        save_site_state(state)
        logging.info("Standards switched to %s", "site" if state["use_site"] else "factory")
        self.on_database_changed()
        self.refresh_mode()

    def on_close(self) -> None:
        if self.live_job is not None:
            self.after_cancel(self.live_job)
            self.live_job = None
        self.destroy()
