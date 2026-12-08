#!/usr/bin/env python3
"""Factory-floor HMI for the two-block colour grading check.

Shows only what an operator needs: which colour segment the sample falls
into. No ΔE numbers, no confidence scores, no pass/fail judgement.

Measurement always uses a fixed, manually-adjustable box that is remembered
between runs, instead of automatic boundary detection -- on real production
photos the automatic detection was found to pick the wrong region often
enough that a remembered manual box is more reliable in practice.
"""

from __future__ import annotations

import json
import logging
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageGrab, ImageTk

from camera_source import (
    AravisCamera,
    FLAT_FIELD_FILENAME,
    CameraError,
    configure_camera_event_log,
    load_camera_config,
    render_live_frame,
    restore_flat_field,
    save_capture,
)
from camera_settings_dialog import CameraSettingsDialog, ToggleSwitch
from colour_correction import COLOUR_CORRECTION_FILENAME, restore_colour_correction, stamp as colour_correction_stamp
from color_classifier import (
    IMAGE_SUFFIXES,
    classify_frame,
    classify_image,
    operator_hint,
    standard_box_grade_gaps,
    read_image,
    render_annotated_preview,
    validate_sample_band_rois,
    write_image,
)
from color_ui import DATABASE_PATH, load_or_build_database
from result_recorder import save_classification_record
from sample_roi_editor import (
    SampleRoiEditor,
    default_standard_roi,
    drag_roi,
    hit_test_rois,
    is_symmetric,
    make_symmetric,
)
from site_calibration import (
    SITE_DATABASE_PATH,
    SITE_DIR,
    StandardCalibrationDialog,
    build_site_database,
    load_site_state,
    site_database_in_use,
)


APP_DIR = Path(__file__).resolve().parent
ROI_STATE_PATH = APP_DIR / "operator_roi_state.json"
TEST_RECORDS_DIR = APP_DIR / "test_records"
LOG_PATH = APP_DIR / "operator_ui.log"
# Plain-language record of camera connects, disconnects and outages.
CAMERA_EVENT_LOG_PATH = APP_DIR / "camera_events.log"
FLAT_FIELD_PATH = APP_DIR / FLAT_FIELD_FILENAME
COLOUR_CORRECTION_PATH = APP_DIR / COLOUR_CORRECTION_FILENAME
CAPTURES_DIR = APP_DIR / "captures"
CAMERA_CONFIG_PATH = APP_DIR / "camera_config.json"
# Single reusable still of the live view, handed to the box editor so it can
# be dragged over a real frame before any photo has been taken.
ROI_SETUP_PATH = CAPTURES_DIR / "_roi_setup.png"

LIVE_INTERVAL_MS = 40
LIVE_PREVIEW_SIZE = (560, 420)
# No new frame for this long while live = the camera has stopped delivering.
LIVE_STALE_SECONDS = 3.0
# How often the live picture is graded (one grading takes ~40 ms on a Pi 5).
LIVE_MEASURE_SECONDS = 0.25
LIVE_IDLE_NOTE = "即時量測中：可直接在畫面上拖曳框（拖四角調整大小），放好樣品後按「拍照並檢測」保存"

NEUTRAL_COLOUR = "#123b55"
FAIL_COLOUR = "#c23b2e"
STATUS_COLOUR = "#5c6973"
FILENAME_COLOUR = "#3f515d"
HEADER_TEXT_COLOUR = "#50636f"
PAGE_BG = "#f4f6f8"
S_COLOUR = "#3f7bf0"
A_COLOUR = "#16834e"
B_COLOUR = "#b66b12"
CLOSEST_BG = "#dbe7fb"

CANNOT_GRADE_MESSAGE = "目前無法辨識，請聯絡工程人員。"
CAMERA_UNAVAILABLE_MESSAGE = "無法開啟相機，請確認相機已接上並通電，或聯絡工程人員。"

# Starting point before the operator has ever adjusted the box. Expected to
# need adjusting once for a given camera/rig setup; after that it is
# remembered in ROI_STATE_PATH and reused automatically.
DEFAULT_SAMPLE_ROIS: dict[str, tuple[float, float, float, float]] = {
    "upper": (0.35, 0.38, 0.65, 0.48),
    "lower": (0.35, 0.52, 0.65, 0.62),
}


def configure_logging() -> None:
    """Send real exception detail to a log file; the operator screen never shows it."""
    logging.basicConfig(
        filename=str(LOG_PATH),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    configure_camera_event_log(CAMERA_EVENT_LOG_PATH)


def load_symmetric_state() -> bool:
    """Whether A and B were last kept mirror-symmetric about the centre line."""
    try:
        return bool(json.loads(ROI_STATE_PATH.read_text(encoding="utf-8")).get("symmetric", False))
    except (OSError, ValueError, AttributeError):
        return False


def load_roi_state() -> dict[str, tuple[float, float, float, float]]:
    """Load the last-remembered measurement box; fall back to the starting default."""
    if ROI_STATE_PATH.exists():
        try:
            data = json.loads(ROI_STATE_PATH.read_text(encoding="utf-8"))
            return validate_sample_band_rois(data)
        except (OSError, ValueError):
            logging.exception("Failed to load operator_roi_state.json; using default box")
    return dict(DEFAULT_SAMPLE_ROIS)


def save_roi_state(rois: dict[str, tuple[float, float, float, float]], symmetric: bool | None = None) -> None:
    """Persist the current measurement box so the next run starts from it.

    `symmetric` None keeps the remembered 對稱框 setting.
    """
    if symmetric is None:
        symmetric = load_symmetric_state()
    payload = {position: list(box) for position, box in rois.items()}
    payload["symmetric"] = bool(symmetric)
    ROI_STATE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class OperatorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("色差檢測")
        self.geometry("1000x920")
        self.minsize(920, 840)
        self.configure(bg=PAGE_BG)

        self.sample_rois = load_roi_state()
        self.symmetric_boxes = load_symmetric_state() and is_symmetric(self.sample_rois)
        self.current_image_path: Path | None = None
        self.current_result: dict | None = None
        self.preview_image: ImageTk.PhotoImage | None = None
        self.roi_editor: SampleRoiEditor | None = None
        self.camera_settings: CameraSettingsDialog | None = None
        self.calibration: StandardCalibrationDialog | None = None
        # Factory standards (goldenbaseline) or the site calibration; see load_database().
        self.database_path: Path = DATABASE_PATH
        # None = normal single-photo mode (auto-save). A list = batch mode:
        # every photo in a chosen folder, worked through one at a time with a
        # manual save-and-advance step instead of auto-save.
        self.batch_files: list[Path] | None = None
        self.batch_index: int = 0
        # Live camera: "off" (no camera open), "live" (preview running, waiting
        # for the shutter) or "frozen" (camera still open, but the preview is
        # showing the last capture's result).
        self.camera: AravisCamera | None = None
        self.camera_mode: str = "off"
        self.last_shown_frame: int = -1
        # Note shown above the live picture after a capture, so the operator
        # knows the result below belongs to the photo just taken.
        self.live_note: str = ""
        # Live frame currently on screen, its displayed size, and the box
        # being dragged on it: (position, mode, corner, start xy, start box).
        self.live_frame_image = None
        self.live_display_size: tuple[int, int] = (1, 1)
        self.live_drag: tuple | None = None
        self.last_live_measure: float = 0.0
        self.live_measure_failed = False
        self.live_job: str | None = None
        self.database: dict | None = None  # set below; declared first so an
        # early <Configure> (e.g. during create_layout's widget packing)
        # can safely call draw_scale() before load_database() has run.

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        # Before any standard is measured: the correction changes every Lab value.
        correction_problem = restore_colour_correction(
            bool(load_camera_config(CAMERA_CONFIG_PATH).get("colour_correction")), COLOUR_CORRECTION_PATH,
        )
        self.create_layout()
        self.database = self.load_database()
        if correction_problem:
            self.after_idle(lambda: messagebox.showwarning("色彩校正", f"{correction_problem}。\n請到「相機設定」重新拍攝色卡校正。"))
        self.after_idle(lambda: self.draw_scale(self.current_result))
        self.after_idle(lambda: self.show_standard_comparison(self.current_result))

    def load_database(self) -> dict | None:
        """The standards to grade against: the site calibration when it is switched on, else the factory set."""
        try:
            factory = load_or_build_database()  # keeps the factory database current either way
            state = load_site_state()
            if site_database_in_use(state):
                database = json.loads(SITE_DATABASE_PATH.read_text(encoding="utf-8"))
                if database.get("colour_correction") != colour_correction_stamp():
                    # The site photos are kept, so re-measuring them with the
                    # current colour correction is all a switch needs.
                    logging.info("Colour correction changed; re-measuring the site standards")
                    database = build_site_database(SITE_DIR, SITE_DATABASE_PATH)
                self.database_path = SITE_DATABASE_PATH
                self.standards_label.configure(text=f"標準：現場校正（{state['built_at'] or ''}）", fg="#1f8a4c")
            else:
                database = factory
                self.database_path = DATABASE_PATH
                self.standards_label.configure(text="標準：原廠（goldenbaseline）", fg=STATUS_COLOUR)
            return database
        except (OSError, ValueError):
            logging.exception("Failed to load or build the colour database")
            messagebox.showerror("無法建立標準資料庫", CANNOT_GRADE_MESSAGE)
            return None

    def reload_database(self) -> None:
        """Switch standards (after a calibration or a toggle) and re-grade what is on screen."""
        self.database = self.load_database()
        if self.camera_mode == "live":
            self.measure_live(force=True)
        elif self.current_image_path is not None:
            self.analyse(self.current_image_path)
        else:
            self.draw_scale(self.current_result)

    def open_calibration(self) -> None:
        if self.calibration is not None and self.calibration.winfo_exists():
            self.calibration.lift()
            self.calibration.focus_force()
            return
        self.calibration = StandardCalibrationDialog(self, self.reload_database)

    def create_layout(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Choose.TButton", font=("Microsoft JhengHei UI", 16, "bold"),
            padding=(28, 16), background="#146c94", foreground="white",
        )
        style.map("Choose.TButton", background=[("active", "#0d5272")])
        style.configure(
            "Adjust.TButton", font=("Microsoft JhengHei UI", 12, "bold"),
            padding=(16, 10),
        )
        style.map("Adjust.TButton", foreground=[("disabled", "#9aa5ab")])
        style.configure(
            "SaveNext.TButton", font=("Microsoft JhengHei UI", 13, "bold"),
            padding=(20, 12), background="#1f8a4c", foreground="white",
        )
        style.map(
            "SaveNext.TButton",
            background=[("active", "#166238"), ("disabled", "#c7d0d4")],
            foreground=[("disabled", "#8a9399")],
        )
        style.configure("Skip.TButton", font=("Microsoft JhengHei UI", 11), padding=(16, 10))
        style.map("Skip.TButton", foreground=[("disabled", "#9aa5ab")])

        tk.Label(
            self, text="色差檢測", font=("Microsoft JhengHei UI", 22, "bold"),
            bg=PAGE_BG, fg="#123b55",
        ).pack(pady=(18, 0))
        self.standards_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 9, "bold"), bg=PAGE_BG, fg=STATUS_COLOUR)
        self.standards_label.pack(pady=(0, 4))

        button_row = tk.Frame(self, bg=PAGE_BG)
        button_row.pack(pady=(2, 4))
        ttk.Button(button_row, text="選擇照片", style="Choose.TButton", command=self.choose_image).pack(side="left", padx=6)
        ttk.Button(button_row, text="選擇資料夾", style="Choose.TButton", command=self.choose_folder).pack(side="left", padx=6)
        self.camera_button = ttk.Button(button_row, text="開啟相機", style="Choose.TButton", command=self.on_camera_button)
        self.camera_button.pack(side="left", padx=6)
        self.close_camera_button = ttk.Button(button_row, text="關閉相機", style="Adjust.TButton", command=self.close_camera)
        self.close_camera_button.pack(side="left", padx=6)
        self.close_camera_button.state(["disabled"])
        self.adjust_button = ttk.Button(button_row, text="調整框位置", style="Adjust.TButton", command=self.open_roi_editor)
        self.adjust_button.pack(side="left", padx=6)
        self.adjust_button.state(["disabled"])

        batch_row = tk.Frame(self, bg=PAGE_BG)
        batch_row.pack(pady=(2, 10))
        self.batch_progress_label = tk.Label(
            batch_row, text="", font=("Microsoft JhengHei UI", 10, "bold"),
            bg=PAGE_BG, fg=STATUS_COLOUR,
        )
        self.batch_progress_label.pack(side="left", padx=(0, 10))
        self.previous_button = ttk.Button(batch_row, text="上一張", style="Skip.TButton", command=self.go_to_previous_photo)
        self.previous_button.pack(side="left", padx=6)
        self.previous_button.state(["disabled"])
        self.save_next_button = ttk.Button(batch_row, text="儲存並下一張", style="SaveNext.TButton", command=self.save_and_next)
        self.save_next_button.pack(side="left", padx=6)
        self.save_next_button.state(["disabled"])
        self.skip_button = ttk.Button(batch_row, text="跳過（不儲存）", style="Skip.TButton", command=self.skip_current)
        self.skip_button.pack(side="left", padx=6)
        self.skip_button.state(["disabled"])
        # Engineer setting, kept off the operator's main button row.
        self.camera_settings_button = ttk.Button(batch_row, text="相機設定", style="Skip.TButton", command=self.open_camera_settings)
        self.camera_settings_button.pack(side="left", padx=(24, 6))
        self.camera_settings_button.state(["disabled"])
        ttk.Button(batch_row, text="標準品校正", style="Skip.TButton", command=self.open_calibration).pack(side="left", padx=6)
        symmetric_box = tk.Frame(batch_row, bg=PAGE_BG)
        symmetric_box.pack(side="left", padx=(12, 6))
        tk.Label(symmetric_box, text="對稱框", font=("Microsoft JhengHei UI", 11, "bold"), bg=PAGE_BG, fg="#123b55").pack(side="left", padx=(0, 6))
        self.symmetric_switch = ToggleSwitch(symmetric_box, self.on_symmetric_switch, PAGE_BG)
        self.symmetric_switch.pack(side="left")
        self.symmetric_switch.set(self.symmetric_boxes)

        self.preview_filename_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 11, "bold"), fg=FILENAME_COLOUR, bg=PAGE_BG)
        self.preview_filename_label.pack(pady=(0, 2))

        preview_row = tk.Frame(self, bg=PAGE_BG)
        preview_row.pack(pady=(0, 6))
        self.preview_label = tk.Label(preview_row, text="尚未選擇照片", font=("Microsoft JhengHei UI", 12), fg="#60717d", bg=PAGE_BG)
        self.preview_label.pack(side="left")
        self.create_standard_panel(preview_row)
        self.preview_label.bind("<ButtonPress-1>", self.on_preview_press)
        self.preview_label.bind("<B1-Motion>", self.on_preview_drag)
        self.preview_label.bind("<ButtonRelease-1>", self.on_preview_release)
        self.preview_label.bind("<Motion>", self.on_preview_hover)

        result_frame = tk.Frame(self, bg=PAGE_BG)
        result_frame.pack(fill="both", expand=True, padx=30, pady=(4, 4))

        self.grade_label = tk.Label(
            result_frame, text="—", font=("Microsoft JhengHei UI", 64, "bold"),
            bg=PAGE_BG, fg=NEUTRAL_COLOUR,
        )
        self.grade_label.pack(pady=(20, 2))

        self.estimate_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 13),
            bg=PAGE_BG, fg=STATUS_COLOUR,
        )
        self.estimate_label.pack(pady=(0, 6))

        self.scale_canvas = tk.Canvas(result_frame, height=112, bg=PAGE_BG, highlightthickness=0)
        self.scale_canvas.pack(fill="x", padx=10, pady=(0, 8))
        self.scale_canvas.bind("<Configure>", lambda _event: self.draw_scale(self.current_result))

        self.hint_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 14, "bold"),
            bg=PAGE_BG, fg="#a66c00",
        )
        self.hint_label.pack(pady=(0, 6))

        self.status_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 10),
            bg=PAGE_BG, fg=STATUS_COLOUR,
        )
        self.status_label.pack(pady=(0, 10))

    # ---- S box: comparison list beside the picture ---------------------

    def create_standard_panel(self, parent: tk.Frame) -> None:
        panel = tk.Frame(parent, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        panel.pack(side="left", fill="y", padx=(12, 0))
        tk.Label(panel, text="S 標準框比對", font=("Microsoft JhengHei UI", 11, "bold"), bg="white", fg=S_COLOUR).pack(anchor="w", padx=10, pady=(8, 2))
        self.standard_toggle_button = ttk.Button(panel, text="加入 S 框", style="Skip.TButton", command=self.toggle_standard_box)
        self.standard_toggle_button.pack(fill="x", padx=10, pady=(0, 6))
        self.standard_summary_label = tk.Label(panel, text="", font=("Microsoft JhengHei UI", 9), bg="white", fg=STATUS_COLOUR, justify="left", anchor="w")
        self.standard_summary_label.pack(fill="x", padx=10, pady=(0, 4))

        table = tk.Frame(panel, bg="white")
        table.pack(fill="x", padx=6, pady=(0, 8))
        headers = (("色段", HEADER_TEXT_COLOUR), ("標準ΔE", HEADER_TEXT_COLOUR), ("S−A 差", A_COLOUR), ("S−B 差", B_COLOUR))
        for column, (title, colour) in enumerate(headers):
            tk.Label(table, text=title, font=("Microsoft JhengHei UI", 9, "bold"), bg="white", fg=colour, width=7).grid(row=0, column=column)
        self.standard_rows: list[list[tk.Label]] = []
        for row in range(1, 10):
            cells = [tk.Label(table, text="", font=("Consolas", 9), bg="white", fg="#253946", width=7) for _ in headers]
            for column, cell in enumerate(cells):
                cell.grid(row=row, column=column, pady=1)
            self.standard_rows.append(cells)
        tk.Label(
            panel, text="差 = S 與該區色差 − 該色段標準色差\n最接近 0 的色段以藍底標示", font=("Microsoft JhengHei UI", 8),
            bg="white", fg=STATUS_COLOUR, justify="left",
        ).pack(anchor="w", padx=10, pady=(0, 8))

    def show_standard_comparison(self, result: dict | None) -> None:
        """Fill the S list from a result (None = nothing measured right now)."""
        has_box = "standard" in self.sample_rois
        self.standard_toggle_button.configure(text="移除 S 框" if has_box else "加入 S 框")
        reference = (result or {}).get("band_comparison", {}).get("standard_reference")
        references = sorted(self.database["references"], key=lambda item: item["value"]) if self.database else []
        rows = standard_box_grade_gaps(reference, references) if reference and references else None

        if not has_box:
            self.standard_summary_label.configure(text="按「加入 S 框」，再把藍框拖到\n畫面中的實體標準色塊上。", fg=STATUS_COLOUR)
        elif rows is None:
            self.standard_summary_label.configure(text="尚未量到 S 框。", fg=STATUS_COLOUR)
        else:
            largest = max(references, key=lambda item: item["pair_delta_e"])

            def where(value: float, closest_key: str) -> str:
                # Same 1.0 margin classify_frame uses for "out of range".
                if value > largest["pair_delta_e"] + 1.0:
                    return f"超出刻度（比色段 {largest['label']} 還大）"
                return "最接近 " + next(row["label"] for row in rows if row[closest_key])

            self.standard_summary_label.configure(
                text=f"S↔A  ΔE00 {reference['upper_delta_e']:.2f} → {where(reference['upper_delta_e'], 'a_gap_closest')}\n"
                     f"S↔B  ΔE00 {reference['lower_delta_e']:.2f} → {where(reference['lower_delta_e'], 'b_gap_closest')}",
                fg="#253946",
            )
        for index, cells in enumerate(self.standard_rows):
            if index >= len(references):
                for cell in cells:
                    cell.configure(text="", bg="white")
                continue
            record = references[index]
            cells[0].configure(text=record["label"], bg="white")
            cells[1].configure(text=f"{record['pair_delta_e']:.2f}", bg="white")
            for cell, key in ((cells[2], "a_gap"), (cells[3], "b_gap")):
                if rows is None:
                    cell.configure(text="—", bg="white", font=("Consolas", 9))
                else:
                    row = rows[index]
                    closest = row[f"{key}_closest"]
                    cell.configure(
                        text=f"{row[key]:+.2f}", bg=CLOSEST_BG if closest else "white",
                        font=("Consolas", 9, "bold" if closest else "normal"),
                    )

    def on_symmetric_switch(self, on: bool) -> None:
        """Keep A and B mirror-symmetric about the picture's centre line while dragging."""
        rois = self.sample_rois
        if on:
            try:
                rois = make_symmetric(rois, "upper")  # B follows A
            except ValueError:
                try:
                    rois = make_symmetric(rois, "lower")
                except ValueError:
                    messagebox.showwarning("對稱框", "A、B 框都跨過畫面中心線，無法對稱。\n請先把其中一個框移到中心線的一側。")
                    return
        self.symmetric_boxes = on
        self.symmetric_switch.set(on)
        try:
            save_roi_state(rois, symmetric=on)
        except OSError:
            logging.exception("Failed to save the measurement boxes")
        if rois is not self.sample_rois:
            if self.camera_mode == "live":
                self.sample_rois = rois
                self.draw_live_picture()
                self.measure_live(force=True)
            else:
                self.apply_rois(rois)

    def toggle_standard_box(self) -> None:
        rois = dict(self.sample_rois)
        if "standard" in rois:
            del rois["standard"]
        else:
            rois["standard"] = default_standard_roi(rois)
        if self.camera_mode == "live":
            # Live: just re-measure. (apply_rois would re-grade and re-save the last capture.)
            self.sample_rois = rois
            save_roi_state(rois)
            self.draw_live_picture()
            self.measure_live(force=True)
            self.show_standard_comparison(self.current_result)
        else:
            self.apply_rois(rois)  # re-grades the photo on screen, if any
            if self.current_image_path is None:
                self.show_standard_comparison(None)

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇樣品照片",
            initialdir=str(APP_DIR),
            filetypes=[("圖片", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("所有檔案", "*.*")],
        )
        if path:
            self.exit_batch_mode()
            self.freeze_live_view()
            self.analyse(Path(path))

    def choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="選擇樣品照片資料夾", initialdir=str(APP_DIR))
        if not folder:
            return
        files = sorted(
            path for path in Path(folder).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not files:
            messagebox.showinfo("資料夾內沒有照片", "這個資料夾裡找不到可辨識的圖片檔。")
            return
        self.freeze_live_view()
        self.batch_files = files
        self.batch_index = 0
        self.advance_batch(step=False)

    def exit_batch_mode(self) -> None:
        self.batch_files = None
        self.batch_index = 0
        self.batch_progress_label.configure(text="")
        self.previous_button.state(["disabled"])
        self.save_next_button.state(["disabled"])
        self.skip_button.state(["disabled"])

    def advance_batch(self, step: bool = True) -> None:
        """Move on to the next photo in the batch (or the first one, if step=False)."""
        if self.batch_files is None:
            return
        if step:
            self.batch_index += 1
        if self.batch_index >= len(self.batch_files):
            files_done = len(self.batch_files)
            self.exit_batch_mode()
            messagebox.showinfo("批次完成", f"這個資料夾的 {files_done} 張照片都處理完了。")
            return
        self.batch_progress_label.configure(text=f"第 {self.batch_index + 1} / {len(self.batch_files)} 張")
        self.analyse(self.batch_files[self.batch_index])

    def go_to_previous_photo(self) -> None:
        """Step back to re-check (and optionally re-save) an earlier photo in
        the batch. Re-saving it afterwards creates a new, separate record --
        it never overwrites the one already saved for that photo."""
        if self.batch_files is None or self.batch_index <= 0:
            return
        self.batch_index -= 1
        self.batch_progress_label.configure(text=f"第 {self.batch_index + 1} / {len(self.batch_files)} 張")
        self.analyse(self.batch_files[self.batch_index])

    def save_and_next(self) -> None:
        if not (self.current_image_path and self.current_result):
            return
        if not self.auto_save(self.current_image_path, self.current_result):
            return
        self.advance_batch()

    def skip_current(self) -> None:
        self.advance_batch()

    # ---- live camera -------------------------------------------------

    def on_camera_button(self) -> None:
        if self.camera_mode == "off":
            self.open_camera()
        elif self.camera_mode == "live":
            self.capture_and_analyse()
        else:
            self.resume_live()

    def open_camera(self) -> None:
        self.exit_batch_mode()
        self.show_camera_note("相機啟動中…")
        self.update_idletasks()
        camera = AravisCamera(load_camera_config(CAMERA_CONFIG_PATH))
        try:
            camera.open()
        except CameraError:
            logging.exception("Failed to open the camera")
            self.show_camera_note("")
            messagebox.showerror("無法開啟相機", CAMERA_UNAVAILABLE_MESSAGE)
            return
        self.camera = camera
        logging.info("Camera opened, streaming %s", camera.pixel_format)
        flat_field_problem = restore_flat_field(camera, FLAT_FIELD_PATH)
        self.resume_live()
        if flat_field_problem:
            messagebox.showwarning("平場校正", f"{flat_field_problem}。\n請到「相機設定」重新建立平場參考。")

    def close_camera(self) -> None:
        self.close_camera_settings()
        if self.live_job is not None:
            self.after_cancel(self.live_job)
            self.live_job = None
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        self.set_camera_mode("off")
        self.live_frame_image = None
        self.live_drag = None
        self.camera_button.state(["!disabled"])
        self.clear_result_display()
        self.preview_image = None
        self.preview_label.configure(image="", text="尚未選擇照片")
        self.show_camera_note("")

    def set_camera_mode(self, mode: str) -> None:
        self.camera_mode = mode
        self.camera_button.configure(text={"off": "開啟相機", "live": "拍照並檢測", "frozen": "再拍一張"}[mode])
        self.close_camera_button.state(["disabled"] if mode == "off" else ["!disabled"])
        self.camera_settings_button.state(["disabled"] if mode == "off" else ["!disabled"])
        if mode == "live":
            self.adjust_button.state(["!disabled"])
        elif self.current_image_path is None:
            self.adjust_button.state(["disabled"])

    def resume_live(self) -> None:
        """(Re)start the live preview, wiping the previous sample's result off the screen."""
        self.current_image_path = None
        self.clear_result_display()
        self.show_camera_note("")
        self.live_note = ""
        self.live_frame_image = None
        self.live_drag = None
        self.last_live_measure = 0.0
        self.last_shown_frame = -1
        self.set_camera_mode("live")
        self.show_live_frame()

    def freeze_live_view(self) -> None:
        """Stop the preview from overwriting a result that is about to be shown."""
        if self.camera_mode == "live":
            if self.live_job is not None:
                self.after_cancel(self.live_job)
                self.live_job = None
            self.set_camera_mode("frozen")
            self.live_frame_image = None
            self.live_drag = None
            self.camera_button.state(["!disabled"])
            self.show_camera_note("")

    def show_live_frame(self) -> None:
        """One tick of the preview loop: show the newest frame and re-arm itself."""
        self.live_job = None
        if self.camera_mode != "live" or self.camera is None:
            return
        try:
            frame = self.camera.latest()
            if frame is not None and frame.number != self.last_shown_frame:
                self.last_shown_frame = frame.number
                self.live_frame_image = frame.image
                self.draw_live_picture()
                self.measure_live()
            if self.camera_is_delivering(frame):
                self.show_camera_note(self.live_note or LIVE_IDLE_NOTE)
                self.camera_button.state(["!disabled"])
            else:
                self.show_camera_note("相機沒有影像，請確認相機連線", warning=True)
                self.camera_button.state(["disabled"])
        except Exception:
            # A bad frame must never stop the preview loop for good.
            logging.exception("Live preview tick failed")
        self.live_job = self.after(LIVE_INTERVAL_MS, self.show_live_frame)

    def draw_live_picture(self) -> None:
        if self.live_frame_image is None:
            return
        shown = render_live_frame(self.live_frame_image, self.sample_rois, LIVE_PREVIEW_SIZE, centre_line=True)
        self.live_display_size = (shown.shape[1], shown.shape[0])
        self.preview_image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))
        self.preview_label.configure(image=self.preview_image, text="")

    def measure_live(self, force: bool = False) -> None:
        """Grade the frame on screen with the current boxes, at most every LIVE_MEASURE_SECONDS."""
        if self.database is None or self.live_frame_image is None:
            return
        now = time.monotonic()
        if not force and now - self.last_live_measure < LIVE_MEASURE_SECONDS:
            return
        self.last_live_measure = now
        try:
            result = classify_frame(self.live_frame_image, self.database, self.sample_rois)
        except Exception:
            if not self.live_measure_failed:  # once per failing streak, not 4x a second
                logging.exception("Live measurement failed")
            self.live_measure_failed = True
            self.current_result = None
            self.grade_label.configure(text="⚠ 無法辨識", fg=FAIL_COLOUR)
            self.estimate_label.configure(text="即時量測：請確認框有對到樣品的兩個色塊")
            self.hint_label.configure(text="")
            self.draw_scale(None)
            self.show_standard_comparison(None)
            return
        self.live_measure_failed = False
        self.current_result = result
        self.show_success(result, live=True)

    # ---- dragging the boxes directly on the live picture -------------

    def live_box_to_screen(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        width, height = self.live_display_size
        offset_x = (self.preview_label.winfo_width() - width) / 2
        offset_y = (self.preview_label.winfo_height() - height) / 2
        return (
            offset_x + box[0] * width, offset_y + box[1] * height,
            offset_x + box[2] * width, offset_y + box[3] * height,
        )

    def can_drag_live_boxes(self) -> bool:
        return self.camera_mode == "live" and self.live_frame_image is not None

    def on_preview_press(self, event: tk.Event) -> None:
        if not self.can_drag_live_boxes():
            return
        position, mode, corner = hit_test_rois(self.sample_rois, event.x, event.y, self.live_box_to_screen)
        self.live_drag = (position, mode, corner, (event.x, event.y), self.sample_rois[position]) if position else None

    def on_preview_drag(self, event: tk.Event) -> None:
        if self.live_drag is None or not self.can_drag_live_boxes():
            return
        position, mode, corner, (start_x, start_y), start_box = self.live_drag
        width, height = self.live_display_size
        moved = drag_roi(start_box, mode, corner, (event.x - start_x) / width, (event.y - start_y) / height)
        candidate = {**self.sample_rois, position: moved}
        try:
            if self.symmetric_boxes and position in ("upper", "lower"):
                candidate = make_symmetric(candidate, position)  # the other box mirrors this one
            validate_sample_band_rois(candidate)
        except ValueError:
            return  # would overlap another box (or cross the centre line): stay where it was
        self.sample_rois = candidate
        self.draw_live_picture()
        self.measure_live()

    def on_preview_release(self, _event: tk.Event) -> None:
        if self.live_drag is None:
            return
        self.live_drag = None
        try:
            save_roi_state(self.sample_rois)
        except OSError:
            logging.exception("Failed to save the measurement boxes")
        self.measure_live(force=True)

    def on_preview_hover(self, event: tk.Event) -> None:
        cursor = ""
        if self.live_drag is None and self.can_drag_live_boxes():
            _position, mode, _corner = hit_test_rois(self.sample_rois, event.x, event.y, self.live_box_to_screen)
            cursor = {"move": "fleur", "resize": "sizing"}.get(mode or "", "")
        if self.preview_label.cget("cursor") != cursor:
            self.preview_label.configure(cursor=cursor)

    def show_camera_note(self, text: str, warning: bool = False) -> None:
        """Live-view message, shown above the picture (the status line at the
        bottom of the window is pushed off-screen once a photo is displayed).
        The same label shows the file name afterwards, so the colour is reset
        whenever something other than a live-view note takes it over."""
        self.preview_filename_label.configure(text=text, fg=FAIL_COLOUR if warning else FILENAME_COLOUR)

    @staticmethod
    def camera_is_delivering(frame) -> bool:
        return frame is not None and time.monotonic() - frame.received_at <= LIVE_STALE_SECONDS

    def capture_and_analyse(self) -> None:
        frame = self.camera.latest() if self.camera is not None else None
        if frame is None or not self.camera_is_delivering(frame):
            return
        try:
            path = save_capture(frame.image, CAPTURES_DIR)
        except (OSError, ValueError):
            logging.exception("Failed to save the captured frame")
            messagebox.showerror("保存失敗", "無法保存本次拍攝，請聯絡工程人員。")
            return
        # The preview keeps running: the result appears below it, and the next
        # sample can be shot straight away without a "再拍一張" step.
        self.analyse_capture(path)

    def analyse_capture(self, path: Path) -> None:
        self.analyse(path, live=True)
        if self.current_result is not None:
            self.live_note = (
                f"已保存 {path.name}（色段 {self.current_result['grade']}）。下方為即時量測；"
                "放好下一個樣品後按「拍照並檢測」"
            )
        else:
            self.live_note = f"{path.name} 無法辨識：請確認樣品位置後重新拍攝"
        self.show_camera_note(self.live_note)

    def clear_result_display(self) -> None:
        self.current_result = None
        self.grade_label.configure(text="—", fg=NEUTRAL_COLOUR)
        self.estimate_label.configure(text="")
        self.hint_label.configure(text="")
        self.status_label.configure(text="")
        self.draw_scale(None)
        self.show_standard_comparison(None)

    def open_camera_settings(self) -> None:
        if self.camera_settings is not None and self.camera_settings.winfo_exists():
            self.camera_settings.lift()
            self.camera_settings.focus_force()
            return
        if self.camera is None:
            return
        if self.camera_mode == "frozen":
            # Tuning only makes sense while watching the live picture.
            self.resume_live()
        try:
            self.camera_settings = CameraSettingsDialog(
                self, self.camera, CAMERA_CONFIG_PATH, on_colour_correction=self.reload_database,
            )
        except Exception:
            logging.exception("Failed to open the camera settings")
            messagebox.showerror("無法讀取相機設定", "無法讀取相機參數，請聯絡工程人員。")

    def close_camera_settings(self) -> None:
        if self.camera_settings is not None and self.camera_settings.winfo_exists():
            self.camera_settings.on_close()
            if self.camera_settings.winfo_exists():
                # Cancelled the save prompt; the camera is going away regardless.
                self.camera_settings.destroy()
        self.camera_settings = None

    def on_close(self) -> None:
        self.close_camera_settings()
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        self.destroy()

    def analyse(self, path: Path, live: bool = False) -> None:
        """Grade one photo. live=True: a camera capture whose preview area stays on the live picture."""
        if self.database is None:
            messagebox.showerror("尚未就緒", CANNOT_GRADE_MESSAGE)
            return
        self.current_image_path = path
        self.adjust_button.state(["!disabled"])
        if self.batch_files is not None:
            self.skip_button.state(["!disabled"])
            self.save_next_button.state(["disabled"])
            self.previous_button.state(["!disabled"] if self.batch_index > 0 else ["disabled"])
        try:
            # Any failure in this whole block -- classification itself, or
            # building/showing the preview -- reads as "can't grade this
            # photo" to the operator, not a bug to expose on this screen.
            # Widened deliberately so a crash after a successful
            # classify_image() can't leave a stale result from the previous
            # photo on screen.
            result = classify_image(path, self.database_path, self.sample_rois)
            self.current_result = result
            if not live:
                self.show_preview(path, result)
            self.show_success(result)
            if self.batch_files is None:
                self.auto_save(path, result)
            else:
                self.save_next_button.state(["!disabled"])
        except Exception:
            logging.exception("Failed to analyse %s", path)
            self.current_result = None
            self.show_failure(clear_preview=not live)

    def show_preview(self, path: Path, result: dict) -> None:
        image = read_image(path)
        annotated = render_annotated_preview(image, result)
        preview = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        preview.thumbnail((560, 420), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")
        self.preview_filename_label.configure(text=path.name)

    def show_success(self, result: dict, live: bool = False) -> None:
        self.grade_label.configure(text=f"色段：{result['grade']}", fg=NEUTRAL_COLOUR)
        self.estimate_label.configure(
            text=("即時　" if live else "")
            + f"換算約：{result['scale']['estimated_value']:.2f}　色差 ΔE00：{result['sample_delta_e']:.2f}"
        )
        self.hint_label.configure(text=operator_hint(result) or "")
        self.draw_scale(result)
        self.show_standard_comparison(result)

    def show_failure(self, clear_preview: bool = True) -> None:
        self.grade_label.configure(text="⚠ 無法辨識", fg=FAIL_COLOUR)
        self.estimate_label.configure(text="")
        self.hint_label.configure(text="請確認拍照方式後重新拍攝，或按「調整框位置」確認框有沒有對到樣品")
        self.status_label.configure(text="")
        self.draw_scale(None)
        self.show_standard_comparison(None)
        if not clear_preview:
            return
        # Clear any previously shown thumbnail so a failed photo never appears
        # next to a stale successful preview from an earlier, different photo.
        self.preview_image = None
        self.preview_label.configure(image="", text="尚未選擇照片")
        self.preview_filename_label.configure(text="")

    def draw_scale(self, result: dict | None) -> None:
        """Draw the same colour-block scale as the engineer screen, with a
        marker showing where this sample's own colour difference falls
        between the standard groups -- a quick visual "which interval",
        without any ΔE number."""
        canvas = self.scale_canvas
        canvas.delete("all")
        if not self.database:
            return
        records = sorted(self.database["references"], key=lambda item: item["value"])
        if not records:
            return
        width = max(300, canvas.winfo_width())
        left, right = 14, width - 14
        top, cell_height = 16, 26
        cell_width = (right - left) / len(records)

        # Highlight whichever cell the marker itself lands in, not the
        # separately-computed "grade" label -- the two can disagree when the
        # standards' own measured colour differences aren't perfectly
        # monotonic (e.g. one reference photo reads a bit noisier than its
        # neighbour), and a highlight that never matches its own marker
        # position would look broken rather than merely surprising.
        matched_index = None
        if result:
            estimated_value = float(result["scale"]["estimated_value"])
            matched_index = min(max(round((estimated_value - 1.0) / 0.5), 0), len(records) - 1)

        for index, record in enumerate(records):
            x1 = left + index * cell_width
            x2 = left + (index + 1) * cell_width
            matched = index == matched_index
            for row, block in enumerate(record["blocks"]):
                y1 = top + row * cell_height
                y2 = y1 + cell_height
                outline = "#ffffff" if matched else "#d8e0e5"
                canvas.create_rectangle(x1, y1, x2, y2, fill=block["hex"], outline=outline, width=3 if matched else 1)
            canvas.create_text(
                (x1 + x2) / 2, top + cell_height * 2 + 12, text=record["label"],
                fill="#50636f", font=("Microsoft JhengHei UI", 8),
            )
            canvas.create_text(
                (x1 + x2) / 2, top + cell_height * 2 + 25, text=f"ΔE {record['pair_delta_e']:.2f}",
                fill="#8a9399", font=("Consolas", 7),
            )

        if result:
            scale = result["scale"]
            first_center = left + cell_width / 2
            last_center = right - cell_width / 2
            marker_x = first_center + (float(scale["estimated_value"]) - 1.0) / 4.0 * (last_center - first_center)
            canvas.create_polygon(
                marker_x, top - 2, marker_x - 7, top - 13, marker_x + 7, top - 13,
                fill="#d65a3a", outline="",
            )

    def capture_scale_screenshot(self) -> Image.Image | None:
        """Grab the on-screen 色段/換算約/scale-bar area exactly as shown, for
        saving alongside the record. Returns None (never raises) if the grab
        fails for any reason -- the rest of the save must not be blocked by
        this best-effort extra."""
        try:
            self.update_idletasks()
            x1 = self.grade_label.winfo_rootx()
            y1 = self.grade_label.winfo_rooty()
            x2 = self.scale_canvas.winfo_rootx() + self.scale_canvas.winfo_width()
            y2 = self.scale_canvas.winfo_rooty() + self.scale_canvas.winfo_height()
            return ImageGrab.grab(bbox=(x1, y1, x2, y2))
        except Exception:
            logging.exception("Failed to capture the colour-segment screenshot")
            return None

    def auto_save(self, path: Path, result: dict) -> bool:
        """Save one record; returns whether it succeeded (used by save_and_next() to
        decide whether it's safe to advance to the next batch photo)."""
        scale_image = self.capture_scale_screenshot()
        try:
            folder = save_classification_record(
                path, result, self.database_path, "manual", TEST_RECORDS_DIR, scale_image=scale_image,
            )
        except (OSError, ValueError):
            logging.exception("Failed to save classification record")
            self.status_label.configure(text="")
            messagebox.showerror("保存失敗", "無法保存本次結果，請聯絡工程人員。")
            return False
        self.status_label.configure(text=f"已保存：{folder.name}")
        return True

    def open_roi_editor(self) -> None:
        if self.roi_editor is not None and self.roi_editor.winfo_exists():
            self.roi_editor.lift()
            self.roi_editor.focus_force()
            return
        if self.current_image_path is not None:
            # A chosen photo, or the last camera capture (the live preview
            # keeps running after a capture): adjust on it and re-grade it.
            image_path = self.current_image_path
        elif self.camera_mode == "live":
            # Nothing captured yet: drag the boxes over a real frame; the
            # preview keeps running behind the editor and picks up the new
            # boxes as soon as they apply.
            frame = self.camera.latest() if self.camera is not None else None
            if frame is None:
                return
            try:
                CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                write_image(ROI_SETUP_PATH, frame.image)
            except (OSError, ValueError):
                logging.exception("Failed to save the frame for box setup")
                return
            image_path = ROI_SETUP_PATH
        else:
            return
        self.roi_editor = SampleRoiEditor(self, image_path, self.sample_rois, self.apply_rois)

    def apply_rois(self, rois: dict[str, tuple[float, float, float, float]]) -> None:
        self.sample_rois = rois
        if self.symmetric_boxes and not is_symmetric(rois):
            # Boxes set in the box editor no longer mirror each other.
            self.symmetric_boxes = False
            self.symmetric_switch.set(False)
        save_roi_state(rois, symmetric=self.symmetric_boxes)
        if self.current_image_path is None:
            return
        if self.camera_mode == "live":
            self.analyse_capture(self.current_image_path)
        else:
            self.analyse(self.current_image_path)


def main() -> int:
    configure_logging()
    app = OperatorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
