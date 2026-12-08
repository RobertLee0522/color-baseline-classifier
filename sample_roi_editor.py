#!/usr/bin/env python3
"""Integrated two-region selector for one test-sample image."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from color_classifier import DEFAULT_ROI, read_image, standard_block_rois, validate_sample_band_rois


MIN_ROI_SIZE = 0.025
STANDARD_ROI_SIZE = 0.12
STANDARD_ROI_MARGIN = 0.02
COLOURS = {"upper": "#20c45a", "lower": "#f0a31a", "standard": "#3f7bf0"}
NAMES = {"upper": "A", "lower": "B", "standard": "S"}
HANDLE_HIT_RADIUS = 11


def hit_test_rois(rois: dict, x: float, y: float, to_screen) -> tuple[str | None, str | None, str | None]:
    """Which box (and corner) a click at screen (x, y) grabs: (position, "move"/"resize", corner)."""
    for position in ("standard", "lower", "upper"):
        if position not in rois:
            continue
        x1, y1, x2, y2 = to_screen(rois[position])
        for name, (cx, cy) in {"nw": (x1, y1), "ne": (x2, y1), "sw": (x1, y2), "se": (x2, y2)}.items():
            if abs(x - cx) <= HANDLE_HIT_RADIUS and abs(y - cy) <= HANDLE_HIT_RADIUS:
                return position, "resize", name
        if x1 <= x <= x2 and y1 <= y <= y2:
            return position, "move", None
    return None, None, None


def _rois_overlap(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> bool:
    overlap_width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    overlap_height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    return overlap_width > 0 and overlap_height > 0


def default_standard_roi(rois: dict) -> tuple[float, float, float, float]:
    """Where a new S box goes: the first image corner clear of the A/B boxes."""
    size, margin = STANDARD_ROI_SIZE, STANDARD_ROI_MARGIN
    corners = [
        (margin, margin, margin + size, margin + size),
        (1 - margin - size, margin, 1 - margin, margin + size),
        (margin, 1 - margin - size, margin + size, 1 - margin),
        (1 - margin - size, 1 - margin - size, 1 - margin, 1 - margin),
    ]
    others = [rois["upper"], rois["lower"]]
    for corner in corners:
        if not any(_rois_overlap(corner, other) for other in others):
            return corner
    return corners[0]  # No free corner: placed anyway, user drags it clear.


def mirror_roi(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """The box reflected across the picture's vertical centre line (same size and height)."""
    x1, y1, x2, y2 = box
    return (1.0 - x2, y1, 1.0 - x1, y2)


def make_symmetric(rois: dict, anchor: str) -> dict:
    """A and B placed mirror-symmetric about the centre line, following the `anchor` box.

    Light usually falls off evenly to both sides of the centre, so two boxes
    at mirrored spots get the same light. Raises ValueError when the anchor
    box crosses the centre line (its mirror would overlap it).
    """
    other = "lower" if anchor == "upper" else "upper"
    result = {**rois, other: mirror_roi(rois[anchor])}
    validate_sample_band_rois(result)
    return result


def is_symmetric(rois: dict, tolerance: float = 1e-6) -> bool:
    mirrored = mirror_roi(rois["upper"])
    return all(abs(a - b) <= tolerance for a, b in zip(mirrored, rois["lower"]))


def drag_roi(
    start: tuple[float, float, float, float], mode: str, corner: str | None, dx: float, dy: float,
) -> tuple[float, float, float, float]:
    """The box after dragging it (or one corner) by (dx, dy) image fractions, kept inside the image."""
    x1, y1, x2, y2 = start
    if mode == "move":
        box_width, box_height = x2 - x1, y2 - y1
        x1 = min(max(0.0, x1 + dx), 1.0 - box_width)
        y1 = min(max(0.0, y1 + dy), 1.0 - box_height)
        return (x1, y1, x1 + box_width, y1 + box_height)
    corner = corner or ""
    if "w" in corner:
        x1 = min(max(0.0, x1 + dx), x2 - MIN_ROI_SIZE)
    if "e" in corner:
        x2 = max(min(1.0, x2 + dx), x1 + MIN_ROI_SIZE)
    if "n" in corner:
        y1 = min(max(0.0, y1 + dy), y2 - MIN_ROI_SIZE)
    if "s" in corner:
        y2 = max(min(1.0, y2 + dy), y1 + MIN_ROI_SIZE)
    return (x1, y1, x2, y2)


class SampleRoiEditor(tk.Toplevel):
    def __init__(self, master: tk.Misc, image_path: Path, initial_rois: dict, on_apply) -> None:
        super().__init__(master)
        self.image_path = image_path
        self.on_apply = on_apply
        self.rois = validate_sample_band_rois(initial_rois)
        self.image_origin = (0.0, 0.0)
        self.image_display_size = (1, 1)
        self.photo: ImageTk.PhotoImage | None = None
        self.drag_position: str | None = None
        self.drag_mode: str | None = None
        self.drag_corner: str | None = None
        self.drag_start = (0.0, 0.0)
        self.drag_start_roi = (0.0, 0.0, 0.0, 0.0)

        self.title("測試品量測區塊設定")
        self.geometry("1080x720")
        self.minsize(900, 620)
        self.configure(bg="#f4f6f8")
        self.transient(master)
        self.create_layout()
        self.after_idle(self.show_image)

    def create_layout(self) -> None:
        style = ttk.Style(self)
        style.configure("Sample.Primary.TButton", font=("Microsoft JhengHei UI", 11, "bold"), padding=(16, 10))

        header = tk.Frame(self, bg="#123b55", height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="選擇測試品的兩個比較區塊", font=("Microsoft JhengHei UI", 20, "bold"), bg="#123b55", fg="white").pack(anchor="w", padx=26, pady=(10, 0))
        tk.Label(header, text="拖曳框內可移動，拖曳四角可調整大小。計算方式固定為 A 區減 B 區；可另外加入標準 S 框，個別檢查 A、B 是否偏離標準。", font=("Microsoft JhengHei UI", 10), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=28)

        body = tk.Frame(self, bg="#f4f6f8")
        body.pack(fill="both", expand=True, padx=18, pady=18)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=235)
        body.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(body, bg="#20282d", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        self.canvas.bind("<Configure>", lambda _event: self.show_image())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        panel = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        panel.grid(row=0, column=1, sticky="nsew")
        tk.Label(panel, text=self.image_path.name, font=("Microsoft JhengHei UI", 12, "bold"), bg="white", fg="#253946", wraplength=195).pack(anchor="w", padx=18, pady=(22, 10))
        tk.Label(panel, text="A 區（綠色）", font=("Microsoft JhengHei UI", 11, "bold"), bg="white", fg="#16834e").pack(anchor="w", padx=18)
        tk.Label(panel, text="B 區（橘色）", font=("Microsoft JhengHei UI", 11, "bold"), bg="white", fg="#b66b12").pack(anchor="w", padx=18, pady=(2, 10))
        self.coordinate_label = tk.Label(panel, text="", font=("Consolas", 9), bg="white", fg="#465b68", justify="left")
        self.coordinate_label.pack(anchor="w", padx=18)
        tk.Label(panel, text="兩個框可以上下、左右或放在任意兩個不重疊的色帶上。", font=("Microsoft JhengHei UI", 9), bg="white", fg="#657681", justify="left", wraplength=195).pack(anchor="w", padx=18, pady=(14, 10))
        self.standard_toggle_button = ttk.Button(panel, text="加入標準 S 框", command=self.toggle_standard_roi)
        self.standard_toggle_button.pack(fill="x", padx=18, pady=(0, 5))
        tk.Label(panel, text="S 框（藍色，選用）：照片中實際拍到的標準色塊，用來個別檢查 A、B 是否偏離標準。", font=("Microsoft JhengHei UI", 9), bg="white", fg="#657681", justify="left", wraplength=195).pack(anchor="w", padx=18, pady=(0, 10))
        ttk.Button(panel, text="恢復自動框選", command=self.reset_automatic).pack(fill="x", padx=18, pady=5)
        ttk.Button(panel, text="套用並重新分析", style="Sample.Primary.TButton", command=self.apply).pack(side="bottom", fill="x", padx=18, pady=20)
        self.refresh_standard_button()

    def show_image(self) -> None:
        if not hasattr(self, "canvas") or self.canvas.winfo_width() <= 1:
            return
        rgb = cv2.cvtColor(read_image(self.image_path), cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        canvas_width = max(200, self.canvas.winfo_width())
        canvas_height = max(200, self.canvas.winfo_height())
        image.thumbnail((canvas_width - 28, canvas_height - 28), Image.Resampling.LANCZOS)
        display_width, display_height = image.size
        origin_x = (canvas_width - display_width) / 2
        origin_y = (canvas_height - display_height) / 2
        self.image_origin = (origin_x, origin_y)
        self.image_display_size = (display_width, display_height)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(origin_x, origin_y, image=self.photo, anchor="nw")
        self.draw_rois()
        self.update_coordinates()

    def roi_to_canvas(self, roi: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        origin_x, origin_y = self.image_origin
        width, height = self.image_display_size
        return (
            origin_x + roi[0] * width,
            origin_y + roi[1] * height,
            origin_x + roi[2] * width,
            origin_y + roi[3] * height,
        )

    def draw_rois(self) -> None:
        self.canvas.delete("roi")
        for position in self.rois:
            x1, y1, x2, y2 = self.roi_to_canvas(self.rois[position])
            colour = COLOURS[position]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=colour, width=4, tags="roi")
            self.canvas.create_text(x1 + 8, y1 + 8, text=NAMES[position], fill=colour, anchor="nw", font=("Microsoft JhengHei UI", 14, "bold"), tags="roi")
            for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                self.canvas.create_rectangle(x - 6, y - 6, x + 6, y + 6, fill=colour, outline="white", tags="roi")

    def hit_test(self, x: float, y: float) -> tuple[str | None, str | None, str | None]:
        return hit_test_rois(self.rois, x, y, self.roi_to_canvas)

    def on_press(self, event: tk.Event) -> None:
        self.drag_position, self.drag_mode, self.drag_corner = self.hit_test(event.x, event.y)
        self.drag_start = (event.x, event.y)
        if self.drag_position:
            self.drag_start_roi = self.rois[self.drag_position]

    def on_drag(self, event: tk.Event) -> None:
        if not self.drag_position or not self.drag_mode:
            return
        width, height = self.image_display_size
        dx = (event.x - self.drag_start[0]) / width
        dy = (event.y - self.drag_start[1]) / height
        self.rois[self.drag_position] = drag_roi(self.drag_start_roi, self.drag_mode, self.drag_corner, dx, dy)
        self.draw_rois()
        self.update_coordinates()

    def on_release(self, _event: tk.Event) -> None:
        self.drag_position = None
        self.drag_mode = None
        self.drag_corner = None

    def update_coordinates(self) -> None:
        a = self.rois["upper"]
        b = self.rois["lower"]
        text = (
            f"A: {a[0]:.3f}, {a[1]:.3f}\n   {a[2]:.3f}, {a[3]:.3f}\n\n"
            f"B: {b[0]:.3f}, {b[1]:.3f}\n   {b[2]:.3f}, {b[3]:.3f}"
        )
        if "standard" in self.rois:
            s = self.rois["standard"]
            text += f"\n\nS: {s[0]:.3f}, {s[1]:.3f}\n   {s[2]:.3f}, {s[3]:.3f}"
        self.coordinate_label.configure(text=text)

    def reset_automatic(self) -> None:
        _split_y, _score, rois = standard_block_rois(read_image(self.image_path), DEFAULT_ROI)
        self.rois = rois
        self.refresh_standard_button()
        self.draw_rois()
        self.update_coordinates()

    def pick_default_standard_roi(self) -> tuple[float, float, float, float]:
        return default_standard_roi(self.rois)

    def toggle_standard_roi(self) -> None:
        if "standard" in self.rois:
            del self.rois["standard"]
        else:
            self.rois["standard"] = self.pick_default_standard_roi()
        self.refresh_standard_button()
        self.draw_rois()
        self.update_coordinates()

    def refresh_standard_button(self) -> None:
        has_standard = "standard" in self.rois
        self.standard_toggle_button.configure(text="移除標準 S 框" if has_standard else "加入標準 S 框")

    def apply(self) -> None:
        try:
            rois = validate_sample_band_rois(self.rois)
        except ValueError as exc:
            messagebox.showerror("框選範圍錯誤", str(exc), parent=self)
            return
        self.on_apply(rois)
        self.destroy()
