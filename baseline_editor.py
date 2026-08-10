#!/usr/bin/env python3
"""Interactive editor for golden-baseline upper/lower measurement regions."""

from __future__ import annotations

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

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
    standard_block_rois,
    validate_block_rois,
)


APP_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = APP_DIR / "goldenbaseline"
DATABASE_PATH = APP_DIR / "color_database.json"
CANVAS_WIDTH = 820
CANVAS_HEIGHT = 590
MIN_ROI_SIZE = 0.025


class BaselineEditor(tk.Toplevel):
    def __init__(self, master: tk.Misc, on_database_rebuilt=None) -> None:
        super().__init__(master)
        self.on_database_rebuilt = on_database_rebuilt
        self.title("標準品量測框設定")
        self.geometry("1180x760")
        self.minsize(1000, 680)
        self.configure(bg="#f4f6f8")
        self.transient(master)

        self.files = sorted(
            (
                path for path in REFERENCE_DIR.iterdir()
                if path.suffix.lower() in IMAGE_SUFFIXES and GRADE_LABEL_PATTERN.fullmatch(path.stem)
            ),
            key=lambda path: grade_value(path.stem),
        ) if REFERENCE_DIR.exists() else []
        if not self.files:
            messagebox.showerror("找不到標準品", f"找不到標準圖：\n{REFERENCE_DIR}")
            self.after(0, self.destroy)
            return

        self.rois = self.load_all_rois()
        self.current_index = 0
        self.photo: ImageTk.PhotoImage | None = None
        self.image_origin = (0.0, 0.0)
        self.image_display_size = (1.0, 1.0)
        self.drag_position: str | None = None
        self.drag_mode: str | None = None
        self.drag_corner: str | None = None
        self.drag_start = (0.0, 0.0)
        self.drag_start_roi = (0.0, 0.0, 0.0, 0.0)
        self.dirty = False
        self.image_cache: tuple[str, object] | None = None

        self.create_layout()
        self.show_current()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def load_all_rois(self) -> dict[str, dict[str, tuple[float, float, float, float]]]:
        saved = load_roi_config(REFERENCE_DIR)
        result = {}
        for path in self.files:
            if path.name in saved:
                result[path.name] = saved[path.name]
            else:
                image = read_image(path)
                _, _, automatic = standard_block_rois(image, DEFAULT_ROI)
                result[path.name] = automatic
        return result

    def create_layout(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Primary.TButton", font=("Microsoft JhengHei UI", 12, "bold"), padding=(14, 10), background="#146c94", foreground="white")
        style.map("Primary.TButton", background=[("active", "#0d5272")])
        style.configure("Tool.TButton", font=("Microsoft JhengHei UI", 10), padding=(10, 7))

        header = tk.Frame(self, bg="#123b55", height=86)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="標準品量測框設定", font=("Microsoft JhengHei UI", 23, "bold"), bg="#123b55", fg="white").pack(anchor="w", padx=30, pady=(13, 0))
        tk.Label(header, text="拖曳框內可移動；拖曳四角可調整大小。綠色是上半，橘色是下半。", font=("Microsoft JhengHei UI", 10), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=32)

        body = tk.Frame(self, bg="#f4f6f8")
        body.pack(fill="both", expand=True, padx=24, pady=20)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        canvas_frame = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.canvas = tk.Canvas(canvas_frame, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, bg="#20262b", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Configure>", lambda _event: self.show_current())

        panel = tk.Frame(body, width=270, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)
        tk.Label(panel, text="標準圖", font=("Microsoft JhengHei UI", 13, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=20, pady=(22, 6))
        self.file_var = tk.StringVar()
        self.file_picker = ttk.Combobox(panel, state="readonly", textvariable=self.file_var, values=[path.name for path in self.files], font=("Microsoft JhengHei UI", 11))
        self.file_picker.pack(fill="x", padx=20)
        self.file_picker.bind("<<ComboboxSelected>>", self.on_file_selected)

        navigation = tk.Frame(panel, bg="white")
        navigation.pack(fill="x", padx=20, pady=10)
        ttk.Button(navigation, text="上一張", style="Tool.TButton", command=lambda: self.change_index(-1)).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ttk.Button(navigation, text="下一張", style="Tool.TButton", command=lambda: self.change_index(1)).pack(side="left", expand=True, fill="x", padx=(4, 0))

        ttk.Separator(panel).pack(fill="x", padx=20, pady=10)
        self.coordinate_label = tk.Label(panel, text="", justify="left", anchor="nw", font=("Consolas", 9), bg="white", fg="#465b68")
        self.coordinate_label.pack(fill="x", padx=20, pady=6)
        self.pair_delta_label = tk.Label(panel, text="", justify="left", anchor="nw", wraplength=220, font=("Microsoft JhengHei UI", 10, "bold"), bg="white", fg="#146c94")
        self.pair_delta_label.pack(fill="x", padx=20, pady=(2, 4))
        tk.Label(panel, text="框內最後仍會排除最異常的 15% 像素，再取 Lab 中位數。這兩框的色差就是這一色段的判斷刻度。", wraplength=220, justify="left", font=("Microsoft JhengHei UI", 9), bg="white", fg="#657681").pack(anchor="w", padx=20, pady=(4, 14))

        ttk.Button(panel, text="恢復這張自動框選", style="Tool.TButton", command=self.reset_automatic).pack(fill="x", padx=20, pady=4)
        ttk.Button(panel, text="儲存框選設定", style="Tool.TButton", command=self.save_config).pack(fill="x", padx=20, pady=4)
        ttk.Button(panel, text="儲存並重建標準資料庫", style="Primary.TButton", command=self.save_and_rebuild).pack(side="bottom", fill="x", padx=20, pady=22)

    @property
    def current_path(self) -> Path:
        return self.files[self.current_index]

    def current_image(self):
        if self.image_cache is None or self.image_cache[0] != self.current_path.name:
            self.image_cache = (self.current_path.name, read_image(self.current_path))
        return self.image_cache[1]

    def update_pair_delta(self) -> None:
        """Show the pair difference this framing produces; it is the grading scale."""
        try:
            _, pair_delta_e = measure_pair(self.current_image(), self.rois[self.current_path.name])
        except ValueError as exc:
            self.pair_delta_label.configure(text=f"無法量測：{exc}", fg="#b34a39")
            return
        self.pair_delta_label.configure(text=f"上下色差：ΔE00 {pair_delta_e:.2f}", fg="#146c94")

    def show_current(self) -> None:
        if not self.files or not hasattr(self, "canvas"):
            return
        image = cv2.cvtColor(self.current_image(), cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image)
        canvas_width = max(200, self.canvas.winfo_width())
        canvas_height = max(200, self.canvas.winfo_height())
        pil_image.thumbnail((canvas_width - 28, canvas_height - 28), Image.Resampling.LANCZOS)
        display_width, display_height = pil_image.size
        origin_x = (canvas_width - display_width) / 2
        origin_y = (canvas_height - display_height) / 2
        self.image_origin = (origin_x, origin_y)
        self.image_display_size = (display_width, display_height)
        self.photo = ImageTk.PhotoImage(pil_image)
        self.canvas.delete("all")
        self.canvas.create_image(origin_x, origin_y, image=self.photo, anchor="nw")
        self.draw_rois()
        self.file_var.set(self.current_path.name)
        self.update_coordinate_label()
        self.update_pair_delta()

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
        colours = {"upper": "#20c45a", "lower": "#f0a31a"}
        names = {"upper": "上半", "lower": "下半"}
        for position in ("upper", "lower"):
            x1, y1, x2, y2 = self.roi_to_canvas(self.rois[self.current_path.name][position])
            colour = colours[position]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=colour, width=4, tags="roi")
            self.canvas.create_text(x1 + 8, y1 + 8, text=names[position], fill=colour, anchor="nw", font=("Microsoft JhengHei UI", 12, "bold"), tags="roi")
            for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                self.canvas.create_rectangle(x - 6, y - 6, x + 6, y + 6, fill=colour, outline="white", width=1, tags="roi")

    def hit_test(self, x: float, y: float) -> tuple[str | None, str | None, str | None]:
        for position in ("lower", "upper"):
            x1, y1, x2, y2 = self.roi_to_canvas(self.rois[self.current_path.name][position])
            corners = {"nw": (x1, y1), "ne": (x2, y1), "sw": (x1, y2), "se": (x2, y2)}
            for name, (cx, cy) in corners.items():
                if abs(x - cx) <= 11 and abs(y - cy) <= 11:
                    return position, "resize", name
            if x1 <= x <= x2 and y1 <= y <= y2:
                return position, "move", None
        return None, None, None

    def on_press(self, event: tk.Event) -> None:
        position, mode, corner = self.hit_test(event.x, event.y)
        self.drag_position = position
        self.drag_mode = mode
        self.drag_corner = corner
        self.drag_start = (event.x, event.y)
        if position:
            self.drag_start_roi = self.rois[self.current_path.name][position]

    def on_drag(self, event: tk.Event) -> None:
        if not self.drag_position or not self.drag_mode:
            return
        width, height = self.image_display_size
        dx = (event.x - self.drag_start[0]) / width
        dy = (event.y - self.drag_start[1]) / height
        x1, y1, x2, y2 = self.drag_start_roi
        if self.drag_mode == "move":
            box_width, box_height = x2 - x1, y2 - y1
            new_x1 = min(max(0.0, x1 + dx), 1.0 - box_width)
            new_y1 = min(max(0.0, y1 + dy), 1.0 - box_height)
            updated = (new_x1, new_y1, new_x1 + box_width, new_y1 + box_height)
        else:
            if "w" in self.drag_corner:
                x1 = min(max(0.0, x1 + dx), x2 - MIN_ROI_SIZE)
            if "e" in self.drag_corner:
                x2 = max(min(1.0, x2 + dx), x1 + MIN_ROI_SIZE)
            if "n" in self.drag_corner:
                y1 = min(max(0.0, y1 + dy), y2 - MIN_ROI_SIZE)
            if "s" in self.drag_corner:
                y2 = max(min(1.0, y2 + dy), y1 + MIN_ROI_SIZE)
            updated = (x1, y1, x2, y2)
        self.rois[self.current_path.name][self.drag_position] = updated
        self.dirty = True
        self.draw_rois()
        self.update_coordinate_label()

    def on_release(self, _event: tk.Event) -> None:
        dragged = self.drag_position is not None
        self.drag_position = None
        self.drag_mode = None
        self.drag_corner = None
        if dragged:
            self.update_pair_delta()

    def update_coordinate_label(self) -> None:
        rois = self.rois[self.current_path.name]
        upper = rois["upper"]
        lower = rois["lower"]
        self.coordinate_label.configure(text=(
            f"上半：{upper[0]:.3f}, {upper[1]:.3f},\n"
            f"　　　{upper[2]:.3f}, {upper[3]:.3f}\n\n"
            f"下半：{lower[0]:.3f}, {lower[1]:.3f},\n"
            f"　　　{lower[2]:.3f}, {lower[3]:.3f}"
        ))

    def change_index(self, offset: int) -> None:
        self.current_index = (self.current_index + offset) % len(self.files)
        self.show_current()

    def on_file_selected(self, _event: tk.Event) -> None:
        selected = self.file_var.get()
        self.current_index = next(index for index, path in enumerate(self.files) if path.name == selected)
        self.show_current()

    def reset_automatic(self) -> None:
        _, _, rois = standard_block_rois(self.current_image(), DEFAULT_ROI)
        self.rois[self.current_path.name] = rois
        self.dirty = True
        self.draw_rois()
        self.update_coordinate_label()
        self.update_pair_delta()

    def save_config(self, show_message: bool = True) -> bool:
        try:
            validated = {name: validate_block_rois(rois) for name, rois in self.rois.items()}
        except ValueError as exc:
            messagebox.showerror("框選範圍錯誤", str(exc))
            return False
        data = {
            "schema_version": 1,
            "coordinate_system": "Normalized image fractions: x1, y1, x2, y2",
            "images": {
                name: {position: [round(value, 6) for value in roi] for position, roi in rois.items()}
                for name, rois in validated.items()
            },
        }
        (REFERENCE_DIR / ROI_CONFIG_FILENAME).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.dirty = False
        if show_message:
            messagebox.showinfo("已儲存", "所有標準圖的量測框設定已儲存。")
        return True

    def save_and_rebuild(self) -> None:
        if not self.save_config(show_message=False):
            return
        try:
            build_database(argparse.Namespace(
                references=str(REFERENCE_DIR), database=str(DATABASE_PATH), roi=DEFAULT_ROI
            ))
            if self.on_database_rebuilt:
                self.on_database_rebuilt()
            messagebox.showinfo("完成", "已使用手動量測框重新建立標準資料庫與預覽圖。")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("重建失敗", str(exc))

    def on_close(self) -> None:
        if self.dirty and not messagebox.askyesno("尚未儲存", "框選範圍尚未儲存，仍要關閉嗎？"):
            return
        self.destroy()
