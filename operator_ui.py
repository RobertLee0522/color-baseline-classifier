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
    CameraError,
    load_camera_config,
    render_live_frame,
    save_capture,
)
from color_classifier import (
    IMAGE_SUFFIXES,
    classify_image,
    operator_hint,
    read_image,
    render_annotated_preview,
    validate_sample_band_rois,
    write_image,
)
from color_ui import DATABASE_PATH, load_or_build_database
from result_recorder import save_classification_record
from sample_roi_editor import SampleRoiEditor


APP_DIR = Path(__file__).resolve().parent
ROI_STATE_PATH = APP_DIR / "operator_roi_state.json"
TEST_RECORDS_DIR = APP_DIR / "test_records"
LOG_PATH = APP_DIR / "operator_ui.log"
CAPTURES_DIR = APP_DIR / "captures"
CAMERA_CONFIG_PATH = APP_DIR / "camera_config.json"
# Single reusable still of the live view, handed to the box editor so it can
# be dragged over a real frame before any photo has been taken.
ROI_SETUP_PATH = CAPTURES_DIR / "_roi_setup.png"

LIVE_INTERVAL_MS = 40
LIVE_PREVIEW_SIZE = (560, 420)
# No new frame for this long while live = the camera has stopped delivering.
LIVE_STALE_SECONDS = 3.0

NEUTRAL_COLOUR = "#123b55"
FAIL_COLOUR = "#c23b2e"
STATUS_COLOUR = "#5c6973"
FILENAME_COLOUR = "#3f515d"
PAGE_BG = "#f4f6f8"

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


def load_roi_state() -> dict[str, tuple[float, float, float, float]]:
    """Load the last-remembered measurement box; fall back to the starting default."""
    if ROI_STATE_PATH.exists():
        try:
            data = json.loads(ROI_STATE_PATH.read_text(encoding="utf-8"))
            return validate_sample_band_rois(data)
        except (OSError, ValueError):
            logging.exception("Failed to load operator_roi_state.json; using default box")
    return dict(DEFAULT_SAMPLE_ROIS)


def save_roi_state(rois: dict[str, tuple[float, float, float, float]]) -> None:
    """Persist the current measurement box so the next run starts from it."""
    payload = {position: list(box) for position, box in rois.items()}
    ROI_STATE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class OperatorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("色差檢測")
        self.geometry("1000x920")
        self.minsize(920, 840)
        self.configure(bg=PAGE_BG)

        self.sample_rois = load_roi_state()
        self.current_image_path: Path | None = None
        self.current_result: dict | None = None
        self.preview_image: ImageTk.PhotoImage | None = None
        self.roi_editor: SampleRoiEditor | None = None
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
        self.live_job: str | None = None
        self.database: dict | None = None  # set below; declared first so an
        # early <Configure> (e.g. during create_layout's widget packing)
        # can safely call draw_scale() before load_database() has run.

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.create_layout()
        self.database = self.load_database()
        self.after_idle(lambda: self.draw_scale(self.current_result))

    def load_database(self) -> dict | None:
        try:
            return load_or_build_database()
        except (OSError, ValueError):
            logging.exception("Failed to load or build the colour database")
            messagebox.showerror("無法建立標準資料庫", CANNOT_GRADE_MESSAGE)
            return None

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
        ).pack(pady=(18, 4))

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

        self.preview_filename_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 11, "bold"), fg=FILENAME_COLOUR, bg=PAGE_BG)
        self.preview_filename_label.pack(pady=(0, 2))

        self.preview_label = tk.Label(self, text="尚未選擇照片", font=("Microsoft JhengHei UI", 12), fg="#60717d", bg=PAGE_BG)
        self.preview_label.pack(pady=(0, 6))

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
        self.resume_live()

    def close_camera(self) -> None:
        if self.live_job is not None:
            self.after_cancel(self.live_job)
            self.live_job = None
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        self.set_camera_mode("off")
        self.camera_button.state(["!disabled"])
        self.clear_result_display()
        self.preview_image = None
        self.preview_label.configure(image="", text="尚未選擇照片")
        self.show_camera_note("")

    def set_camera_mode(self, mode: str) -> None:
        self.camera_mode = mode
        self.camera_button.configure(text={"off": "開啟相機", "live": "拍照並檢測", "frozen": "再拍一張"}[mode])
        self.close_camera_button.state(["disabled"] if mode == "off" else ["!disabled"])
        if mode == "live":
            self.adjust_button.state(["!disabled"])
        elif self.current_image_path is None:
            self.adjust_button.state(["disabled"])

    def resume_live(self) -> None:
        """(Re)start the live preview, wiping the previous sample's result off the screen."""
        self.current_image_path = None
        self.clear_result_display()
        self.show_camera_note("")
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
                shown = render_live_frame(frame.image, self.sample_rois, LIVE_PREVIEW_SIZE)
                self.preview_image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))
                self.preview_label.configure(image=self.preview_image, text="")
            if self.camera_is_delivering(frame):
                self.show_camera_note("即時預覽中：放好樣品後按「拍照並檢測」")
                self.camera_button.state(["!disabled"])
            else:
                self.show_camera_note("相機沒有影像，請確認相機連線", warning=True)
                self.camera_button.state(["disabled"])
        except Exception:
            # A bad frame must never stop the preview loop for good.
            logging.exception("Live preview tick failed")
        self.live_job = self.after(LIVE_INTERVAL_MS, self.show_live_frame)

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
        self.freeze_live_view()
        self.analyse(path)

    def clear_result_display(self) -> None:
        self.current_result = None
        self.grade_label.configure(text="—", fg=NEUTRAL_COLOUR)
        self.estimate_label.configure(text="")
        self.hint_label.configure(text="")
        self.status_label.configure(text="")
        self.draw_scale(None)

    def on_close(self) -> None:
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        self.destroy()

    def analyse(self, path: Path) -> None:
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
            result = classify_image(path, DATABASE_PATH, self.sample_rois)
            self.current_result = result
            self.show_preview(path, result)
            self.show_success(result)
            if self.batch_files is None:
                self.auto_save(path, result)
            else:
                self.save_next_button.state(["!disabled"])
        except Exception:
            logging.exception("Failed to analyse %s", path)
            self.current_result = None
            self.show_failure()

    def show_preview(self, path: Path, result: dict) -> None:
        image = read_image(path)
        annotated = render_annotated_preview(image, result)
        preview = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        preview.thumbnail((560, 420), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")
        self.preview_filename_label.configure(text=path.name)

    def show_success(self, result: dict) -> None:
        self.grade_label.configure(text=f"色段：{result['grade']}", fg=NEUTRAL_COLOUR)
        self.estimate_label.configure(
            text=f"換算約：{result['scale']['estimated_value']:.2f}　色差 ΔE00：{result['sample_delta_e']:.2f}"
        )
        self.hint_label.configure(text=operator_hint(result) or "")
        self.draw_scale(result)

    def show_failure(self) -> None:
        self.grade_label.configure(text="⚠ 無法辨識", fg=FAIL_COLOUR)
        self.estimate_label.configure(text="")
        self.hint_label.configure(text="請確認拍照方式後重新拍攝，或按「調整框位置」確認框有沒有對到樣品")
        self.status_label.configure(text="")
        # Clear any previously shown thumbnail so a failed photo never appears
        # next to a stale successful preview from an earlier, different photo.
        self.preview_image = None
        self.preview_label.configure(image="", text="尚未選擇照片")
        self.preview_filename_label.configure(text="")
        self.draw_scale(None)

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
                path, result, DATABASE_PATH, "manual", TEST_RECORDS_DIR, scale_image=scale_image,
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
        if self.camera_mode == "live":
            # Drag the boxes over a real frame; the preview keeps running
            # behind the editor and picks up the new boxes as soon as they apply.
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
        elif self.current_image_path is not None:
            image_path = self.current_image_path
        else:
            return
        self.roi_editor = SampleRoiEditor(self, image_path, self.sample_rois, self.apply_rois)

    def apply_rois(self, rois: dict[str, tuple[float, float, float, float]]) -> None:
        self.sample_rois = rois
        save_roi_state(rois)
        if self.camera_mode != "live" and self.current_image_path is not None:
            self.analyse(self.current_image_path)


def main() -> int:
    configure_logging()
    app = OperatorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
