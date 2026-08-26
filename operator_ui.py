#!/usr/bin/env python3
"""Factory-floor HMI for the two-block colour grading check.

Shows only what an operator needs: the grade level, pass/fail, and a save
button. No ΔE numbers, no confidence scores, no manual ROI adjustment — those
stay in color_ui.py for engineers.
"""

from __future__ import annotations

import logging
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from color_classifier import (
    classify_image,
    grade_summary,
    load_grade_config,
    operator_hint,
    read_image,
    render_annotated_preview,
)
from color_ui import DATABASE_PATH, load_or_build_database
from result_recorder import save_classification_record


APP_DIR = Path(__file__).resolve().parent
GRADE_CONFIG_PATH = APP_DIR / "grade_config.json"
TEST_RECORDS_DIR = APP_DIR / "test_records"
LOG_PATH = APP_DIR / "operator_ui.log"

PASS_COLOUR = "#1f8a4c"
FAIL_COLOUR = "#c23b2e"
NEUTRAL_COLOUR = "#5c6973"
PAGE_BG = "#f4f6f8"

CANNOT_GRADE_MESSAGE = "目前無法辨識，請聯絡工程人員。"


def configure_logging() -> None:
    """Send real exception detail to a log file; the operator screen never shows it."""
    logging.basicConfig(
        filename=str(LOG_PATH),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


class OperatorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("色差檢測")
        self.geometry("900x700")
        self.minsize(820, 640)
        self.configure(bg=PAGE_BG)

        self.grade_config = load_grade_config(GRADE_CONFIG_PATH)
        self.current_image_path: Path | None = None
        self.current_result: dict | None = None
        self.current_grade_info: dict | None = None
        self.preview_image: ImageTk.PhotoImage | None = None

        self.create_layout()
        self.database = self.load_database()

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
            "Save.TButton", font=("Microsoft JhengHei UI", 16, "bold"),
            padding=(28, 16), background=PASS_COLOUR, foreground="white",
        )
        style.map(
            "Save.TButton",
            background=[("active", "#166238"), ("disabled", "#c7d0d4")],
            foreground=[("disabled", "#8a9399")],
        )

        tk.Label(
            self, text="色差檢測", font=("Microsoft JhengHei UI", 22, "bold"),
            bg=PAGE_BG, fg="#123b55",
        ).pack(pady=(18, 4))

        ttk.Button(self, text="選擇照片", style="Choose.TButton", command=self.choose_image).pack(pady=(2, 10))

        self.preview_label = tk.Label(self, text="尚未選擇照片", font=("Microsoft JhengHei UI", 12), fg="#60717d", bg=PAGE_BG)
        self.preview_label.pack(pady=(0, 6))

        result_frame = tk.Frame(self, bg=PAGE_BG)
        result_frame.pack(fill="both", expand=True, padx=30, pady=(4, 4))

        self.grade_label = tk.Label(
            result_frame, text="—", font=("Microsoft JhengHei UI", 60, "bold"),
            bg=PAGE_BG, fg=NEUTRAL_COLOUR,
        )
        self.grade_label.pack(pady=(6, 2))

        self.pass_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 36, "bold"),
            bg=PAGE_BG, fg="white",
        )
        self.pass_label.pack(fill="x", padx=40, pady=(2, 8), ipady=14)

        self.hint_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 14, "bold"),
            bg=PAGE_BG, fg="#a66c00",
        )
        self.hint_label.pack(pady=(0, 6))

        self.save_button = ttk.Button(self, text="保存結果", style="Save.TButton", command=self.save_result)
        self.save_button.pack(pady=(4, 20))
        self.save_button.state(["disabled"])

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇樣品照片",
            initialdir=str(APP_DIR),
            filetypes=[("圖片", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("所有檔案", "*.*")],
        )
        if path:
            self.analyse(Path(path))

    def analyse(self, path: Path) -> None:
        if self.database is None:
            messagebox.showerror("尚未就緒", CANNOT_GRADE_MESSAGE)
            return
        self.current_image_path = path
        try:
            # Any failure in this whole block — classification itself, grade
            # lookup (e.g. a malformed grade_config.json), or building/showing
            # the preview — reads as "can't grade this photo" to the operator,
            # not a bug to expose on this screen. Widened deliberately so a
            # crash after a successful classify_image() can't leave a stale
            # verdict from the previous photo on screen.
            result = classify_image(path, DATABASE_PATH)
            self.current_result = result
            self.current_grade_info = grade_summary(result["scale"], self.grade_config)
            self.show_preview(path, result)
            self.show_success(result, self.current_grade_info)
        except Exception:
            logging.exception("Failed to analyse %s", path)
            self.current_result = None
            self.current_grade_info = None
            self.show_failure()

    def show_preview(self, path: Path, result: dict) -> None:
        image = read_image(path)
        annotated = render_annotated_preview(image, result)
        preview = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        preview.thumbnail((360, 270), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")

    def show_success(self, result: dict, grade_info: dict) -> None:
        self.grade_label.configure(
            text=f"第 {grade_info['level']} 級｜{grade_info['level_name']}", fg="#123b55",
        )
        colour = PASS_COLOUR if grade_info["pass"] else FAIL_COLOUR
        text = "✓ 合格" if grade_info["pass"] else "✗ 不合格"
        self.pass_label.configure(text=text, bg=colour, fg="white")
        self.hint_label.configure(text=operator_hint(result) or "")
        self.save_button.state(["!disabled"])

    def show_failure(self) -> None:
        self.grade_label.configure(text="⚠ 無法辨識", fg=FAIL_COLOUR)
        self.pass_label.configure(text="請確認拍照方式後重新拍攝", bg=PAGE_BG, fg=FAIL_COLOUR)
        self.hint_label.configure(text="")
        self.save_button.state(["disabled"])
        # Clear any previously shown thumbnail so a failed photo never appears
        # next to a stale successful preview from an earlier, different photo.
        self.preview_image = None
        self.preview_label.configure(image="", text="尚未選擇照片")

    def save_result(self) -> None:
        if not (self.current_image_path and self.current_result and self.current_grade_info):
            return
        try:
            folder = save_classification_record(
                self.current_image_path,
                self.current_result,
                self.current_grade_info,
                self.grade_config,
                DATABASE_PATH,
                "automatic",
                TEST_RECORDS_DIR,
            )
        except (OSError, ValueError):
            logging.exception("Failed to save classification record")
            messagebox.showerror("保存失敗", "無法保存本次結果，請聯絡工程人員。")
            return
        messagebox.showinfo("已保存", f"本次辨識結果已保存：\n{folder}")


def main() -> int:
    configure_logging()
    app = OperatorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
