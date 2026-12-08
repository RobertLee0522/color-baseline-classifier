"""Window for fitting a colour correction from a still of a 24-patch colour chart.

The operator clicks the centres of the four corner patches in a fixed order
(by patch, not by screen position); the 24 sample squares are then drawn so
the placement can be checked before the fit is made.
"""

from __future__ import annotations

import logging
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from colour_correction import (
    CHART_PATCHES,
    CORNER_NAMES,
    POOR_FIT_DELTA_E,
    ColourCorrection,
    fit_colour_correction,
    patch_centres,
    sample_half_size,
    sample_patches,
)


MAX_DISPLAY = (960, 620)
PAGE_BG = "#f4f6f8"
HEADER_BG = "#123b55"
ERROR_COLOUR = "#c23b2e"
NOTE_COLOUR = "#657681"
CLICK_COLOUR = "#ffd400"
SQUARE_COLOUR = "#00e0ff"


def display_scale(width: int, height: int, limit: tuple[int, int] = MAX_DISPLAY) -> float:
    return min(limit[0] / width, limit[1] / height, 1.0)


class ColourChartDialog(tk.Toplevel):
    def __init__(
        self,
        master: tk.Misc,
        image: np.ndarray,
        camera_settings: dict,
        on_done: Callable[[ColourCorrection], None],
        reference_path: Path | None = None,
    ) -> None:
        super().__init__(master)
        self.image = image
        self.camera_settings = camera_settings
        self.on_done = on_done
        self.reference_path = reference_path
        self.corners: list[tuple[float, float]] = []   # image pixels
        height, width = image.shape[:2]
        self.scale = display_scale(width, height)
        shown = cv2.resize(image, (max(1, round(width * self.scale)), max(1, round(height * self.scale))), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))

        self.title("色卡色彩校正")
        self.configure(bg=PAGE_BG)
        self.transient(master)
        self.create_layout()
        self.show_step()
        self.grab_set()

    def create_layout(self) -> None:
        header = tk.Frame(self, bg=HEADER_BG)
        header.pack(fill="x")
        tk.Label(header, text="色卡色彩校正", font=("Microsoft JhengHei UI", 15, "bold"), bg=HEADER_BG, fg="white").pack(
            side="left", padx=16, pady=8,
        )
        self.step_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 13, "bold"), bg=PAGE_BG, fg=HEADER_BG)
        self.step_label.pack(anchor="w", padx=16, pady=(10, 0))
        tk.Label(
            self,
            text="依「色塊」點選，不是依畫面位置：色卡轉了方向也照樣點「深膚色 → 藍綠 → 黑 → 白」。\n點完會畫出 24 個取樣方框，確認每個方框都落在色塊中間再按「計算校正」。",
            font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left",
        ).pack(anchor="w", padx=16)
        self.canvas = tk.Canvas(self, width=self.photo.width(), height=self.photo.height(), highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=16, pady=8)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.bind("<Button-1>", self.on_click)
        self.status_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left")
        self.status_label.pack(anchor="w", padx=16)
        buttons = tk.Frame(self, bg=PAGE_BG)
        buttons.pack(fill="x", padx=16, pady=(4, 14))
        ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right", padx=4)
        self.fit_button = ttk.Button(buttons, text="計算校正", command=self.on_fit)
        self.fit_button.pack(side="right", padx=4)
        ttk.Button(buttons, text="重新點選", command=self.reset).pack(side="left", padx=4)

    def show_step(self) -> None:
        if len(self.corners) < len(CORNER_NAMES):
            step = len(self.corners)
            self.step_label.configure(text=f"第 {step + 1}/4 步：點擊 {CORNER_NAMES[step]} 色塊的中心")
            self.fit_button.state(["disabled"])
        else:
            self.step_label.configure(text="四個角落已點選，請檢查取樣方框")
            self.fit_button.state(["!disabled"])

    def on_click(self, event) -> None:
        if len(self.corners) >= len(CORNER_NAMES):
            return
        self.corners.append((event.x / self.scale, event.y / self.scale))
        self.status_label.configure(text="", fg=NOTE_COLOUR)
        self.draw_marks()
        self.show_step()

    def reset(self) -> None:
        self.corners = []
        self.status_label.configure(text="", fg=NOTE_COLOUR)
        self.draw_marks()
        self.show_step()

    def draw_marks(self) -> None:
        self.canvas.delete("mark")
        for number, (x, y) in enumerate(self.corners, start=1):
            cx, cy = x * self.scale, y * self.scale
            self.canvas.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline=CLICK_COLOUR, width=2, tags="mark")
            self.canvas.create_text(cx + 12, cy - 12, text=str(number), fill=CLICK_COLOUR, font=("Arial", 12, "bold"), tags="mark")
        if len(self.corners) == len(CORNER_NAMES):
            half = sample_half_size(self.corners) * self.scale
            for index, (x, y) in enumerate(patch_centres(self.corners)):
                cx, cy = x * self.scale, y * self.scale
                self.canvas.create_rectangle(cx - half, cy - half, cx + half, cy + half, outline=SQUARE_COLOUR, width=2, tags="mark")
                self.canvas.create_text(cx, cy - half - 7, text=str(index + 1), fill=SQUARE_COLOUR, font=("Arial", 9, "bold"), tags="mark")

    def on_fit(self) -> None:
        try:
            patches = sample_patches(self.image, self.corners)
            correction = fit_colour_correction(patches, self.camera_settings, self.reference_path)
        except ValueError as exc:
            self.status_label.configure(text=str(exc), fg=ERROR_COLOUR)
            return
        except Exception:
            logging.exception("Colour correction fit failed")
            self.status_label.configure(text="計算校正失敗，詳見 operator_ui.log", fg=ERROR_COLOUR)
            return
        logging.info(
            "Colour chart fit: exponent %.2f, ΔE00 mean/max %s -> %s; patches %s",
            correction.exponent, correction.delta_e_before, correction.delta_e_after,
            [f"{CHART_PATCHES[index][0]}={[round(float(v)) for v in patch]}" for index, patch in enumerate(patches)],
        )
        self.grab_release()
        self.destroy()
        self.on_done(correction)


def fit_quality_note(correction: ColourCorrection) -> str:
    mean_after, max_after = correction.delta_e_after
    if mean_after > POOR_FIT_DELTA_E:
        return "校正後偏差仍大：請確認色卡平整、無反光、光源均勻，且取樣方框都在色塊中間"
    return ""
