#!/usr/bin/env python3
"""Interactive detector for multi-band samples: find the colour segments and frame them."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from color_classifier import (
    BAND_EDGE_SENSITIVITY,
    BAND_MERGE_DELTA_E,
    DEFAULT_BAND_ROI,
    detect_colour_bands,
    read_image,
    save_band_preview,
)


AXIS_CHOICES = {"自動偵測": "auto", "橫向並排（直條）": "x", "縱向堆疊（橫條）": "y"}
CANVAS_WIDTH = 760
CANVAS_HEIGHT = 560


class BandDetectorWindow(tk.Toplevel):
    def __init__(self, master: tk.Misc, initial_image: Path | None = None) -> None:
        super().__init__(master)
        self.title("樣品色段偵測")
        self.geometry("1240x780")
        self.minsize(1040, 700)
        self.configure(bg="#f4f6f8")
        self.transient(master)

        self.image_path: Path | None = None
        self.image = None
        self.detection: dict | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.image_origin = (0.0, 0.0)
        self.image_display_size = (1.0, 1.0)
        self.selected_band: int | None = None

        self.create_layout()
        if initial_image is not None:
            self.load(initial_image)

    def create_layout(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Band.TButton", font=("Microsoft JhengHei UI", 12, "bold"), padding=(14, 10), background="#146c94", foreground="white")
        style.map("Band.TButton", background=[("active", "#0d5272")])
        style.configure("BandTool.TButton", font=("Microsoft JhengHei UI", 10), padding=(10, 7))

        header = tk.Frame(self, bg="#123b55", height=86)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="樣品色段偵測", font=("Microsoft JhengHei UI", 23, "bold"), bg="#123b55", fg="white").pack(anchor="w", padx=30, pady=(13, 0))
        tk.Label(header, text="自動找出並排色段的分界，替每一段產生量測框並取出顏色。", font=("Microsoft JhengHei UI", 10), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=32)

        body = tk.Frame(self, bg="#f4f6f8")
        body.pack(fill="both", expand=True, padx=24, pady=20)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        canvas_frame = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.canvas = tk.Canvas(canvas_frame, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, bg="#20262b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _event: self.draw_canvas())
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        panel = tk.Frame(body, width=330, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)

        ttk.Button(panel, text="選擇樣品照片", style="Band.TButton", command=self.choose_image).pack(fill="x", padx=20, pady=(20, 12))

        tk.Label(panel, text="色段排列方向", font=("Microsoft JhengHei UI", 10, "bold"), bg="white", fg="#50636f").pack(anchor="w", padx=20)
        self.axis_var = tk.StringVar(value="自動偵測")
        axis_picker = ttk.Combobox(panel, state="readonly", textvariable=self.axis_var, values=list(AXIS_CHOICES), font=("Microsoft JhengHei UI", 10))
        axis_picker.pack(fill="x", padx=20, pady=(2, 10))
        axis_picker.bind("<<ComboboxSelected>>", lambda _event: self.redetect())

        tk.Label(panel, text="分界靈敏度（越小越容易切開，深淺相近時調小）", font=("Microsoft JhengHei UI", 9), bg="white", fg="#657681", wraplength=280, justify="left").pack(anchor="w", padx=20)
        self.sensitivity_var = tk.DoubleVar(value=BAND_EDGE_SENSITIVITY)
        ttk.Spinbox(panel, from_=2.0, to=40.0, increment=1.0, textvariable=self.sensitivity_var, width=8, font=("Consolas", 11), command=self.redetect).pack(anchor="w", padx=20, pady=(2, 8))

        tk.Label(panel, text="最小色差（低於此值的相鄰段視為同一段）", font=("Microsoft JhengHei UI", 9), bg="white", fg="#657681", wraplength=280, justify="left").pack(anchor="w", padx=20)
        self.min_delta_var = tk.DoubleVar(value=BAND_MERGE_DELTA_E)
        delta_row = tk.Frame(panel, bg="white")
        delta_row.pack(fill="x", padx=20, pady=(2, 10))
        ttk.Spinbox(delta_row, from_=0.1, to=20.0, increment=0.1, textvariable=self.min_delta_var, width=8, font=("Consolas", 11), command=self.redetect).pack(side="left")
        ttk.Button(delta_row, text="重新偵測", style="BandTool.TButton", command=self.redetect).pack(side="left", padx=(10, 0))

        self.auto_crop_var = tk.BooleanVar(value=True)
        tk.Checkbutton(panel, text="自動裁掉背景，只留樣品", variable=self.auto_crop_var, command=self.redetect, bg="white", fg="#3f515d", activebackground="white", font=("Microsoft JhengHei UI", 10), anchor="w").pack(fill="x", padx=18)

        ttk.Separator(panel).pack(fill="x", padx=20, pady=10)
        self.summary_label = tk.Label(panel, text="尚未載入照片", font=("Microsoft JhengHei UI", 11, "bold"), bg="white", fg="#146c94", justify="left", wraplength=290, anchor="w")
        self.summary_label.pack(fill="x", padx=20)
        self.quality_label = tk.Label(panel, text="", font=("Microsoft JhengHei UI", 9), bg="white", fg="#5c6973", justify="left", wraplength=290, anchor="w")
        self.quality_label.pack(fill="x", padx=20, pady=(4, 0))

        list_frame = tk.Frame(panel, bg="white")
        list_frame.pack(fill="both", expand=True, padx=16, pady=(8, 4))
        self.band_canvas = tk.Canvas(list_frame, bg="white", highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.band_canvas.yview)
        self.band_list = tk.Frame(self.band_canvas, bg="white")
        self.band_list.bind("<Configure>", lambda _event: self.band_canvas.configure(scrollregion=self.band_canvas.bbox("all")))
        self.band_canvas.create_window((0, 0), window=self.band_list, anchor="nw")
        self.band_canvas.configure(yscrollcommand=scrollbar.set)
        self.band_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        button_row = tk.Frame(panel, bg="white")
        button_row.pack(side="bottom", fill="x", padx=20, pady=16)
        ttk.Button(button_row, text="存出框選預覽圖", style="BandTool.TButton", command=self.save_preview).pack(fill="x", pady=3)
        ttk.Button(button_row, text="匯出色段資料 JSON", style="BandTool.TButton", command=self.export_json).pack(fill="x", pady=3)

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇樣品照片",
            filetypes=[("圖片", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("所有檔案", "*.*")],
        )
        if path:
            self.load(Path(path))

    def load(self, path: Path) -> None:
        try:
            self.image = read_image(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("無法讀取照片", f"{path.name}\n\n{exc}", parent=self)
            return
        self.image_path = path
        self.selected_band = None
        self.redetect()

    def redetect(self) -> None:
        if self.image is None:
            return
        try:
            self.detection = detect_colour_bands(
                self.image,
                DEFAULT_BAND_ROI,
                AXIS_CHOICES[self.axis_var.get()],
                float(self.min_delta_var.get()),
                auto_crop=bool(self.auto_crop_var.get()),
                sensitivity=float(self.sensitivity_var.get()),
            )
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("偵測失敗", str(exc), parent=self)
            return
        if self.selected_band is not None and self.selected_band > self.detection["band_count"]:
            self.selected_band = None
        self.draw_canvas()
        self.fill_band_list()

    def draw_canvas(self) -> None:
        self.canvas.delete("all")
        if self.image is None or self.detection is None:
            return
        preview = Image.fromarray(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        canvas_width = max(200, self.canvas.winfo_width())
        canvas_height = max(200, self.canvas.winfo_height())
        preview.thumbnail((canvas_width - 24, canvas_height - 24), Image.Resampling.LANCZOS)
        display_width, display_height = preview.size
        origin_x = (canvas_width - display_width) / 2
        origin_y = (canvas_height - display_height) / 2
        self.image_origin = (origin_x, origin_y)
        self.image_display_size = (display_width, display_height)
        self.photo = ImageTk.PhotoImage(preview)
        self.canvas.create_image(origin_x, origin_y, image=self.photo, anchor="nw")

        if self.detection["auto_cropped"]:
            sx1, sy1, sx2, sy2 = self.detection["sample_roi"]
            self.canvas.create_rectangle(
                origin_x + sx1 * display_width, origin_y + sy1 * display_height,
                origin_x + sx2 * display_width, origin_y + sy2 * display_height,
                outline="#8fa3b0", width=1, dash=(5, 4),
            )
        for band in self.detection["bands"]:
            x1, y1, x2, y2 = band["roi"]
            selected = self.selected_band == band["index"]
            self.canvas.create_rectangle(
                origin_x + x1 * display_width, origin_y + y1 * display_height,
                origin_x + x2 * display_width, origin_y + y2 * display_height,
                outline="#e34f32" if selected else "#20c45a", width=4 if selected else 3,
                tags=f"band{band['index']}",
            )
            self.canvas.create_text(
                origin_x + x1 * display_width + 7, origin_y + y1 * display_height + 7,
                text=str(band["index"]), anchor="nw", fill="#e34f32" if selected else "#20c45a",
                font=("Microsoft JhengHei UI", 13, "bold"), tags=f"band{band['index']}",
            )

    def on_canvas_click(self, event: tk.Event) -> None:
        if self.detection is None:
            return
        origin_x, origin_y = self.image_origin
        display_width, display_height = self.image_display_size
        for band in self.detection["bands"]:
            x1, y1, x2, y2 = band["roi"]
            if (origin_x + x1 * display_width <= event.x <= origin_x + x2 * display_width
                    and origin_y + y1 * display_height <= event.y <= origin_y + y2 * display_height):
                self.select_band(band["index"])
                return

    def select_band(self, index: int) -> None:
        self.selected_band = None if self.selected_band == index else index
        self.draw_canvas()
        self.fill_band_list()

    def fill_band_list(self) -> None:
        for child in self.band_list.winfo_children():
            child.destroy()
        if self.detection is None:
            return
        detection = self.detection
        summary = f"{detection['axis_name']}　共 {detection['band_count']} 段"
        if detection["auto_cropped"]:
            summary += "\n（虛線為自動裁出的樣品範圍）"
        self.summary_label.configure(text=summary)

        quality = detection["quality"]
        detail = f"最小段差 ΔE00 {quality['separation']:.2f}／段內漂移 {quality['drift']:.2f}／雜訊 {quality['grain']:.2f}"
        if quality["reliable"]:
            self.quality_label.configure(text=detail, fg="#5c6973")
        else:
            self.quality_label.configure(text=f"⚠ {quality['warning']}\n{detail}\n結果僅供參考，建議改善打光或改用無壓縮格式重拍。", fg="#b34a39")

        for band in detection["bands"]:
            selected = self.selected_band == band["index"]
            row = tk.Frame(self.band_list, bg="#fdf1ee" if selected else "white", highlightbackground="#e34f32" if selected else "#e4e9ec", highlightthickness=1)
            row.pack(fill="x", pady=2)
            row.bind("<Button-1>", lambda _event, index=band["index"]: self.select_band(index))
            swatch = tk.Frame(row, bg=band["hex"], width=44, height=44)
            swatch.pack(side="left", padx=8, pady=6)
            swatch.pack_propagate(False)
            text = (
                f"{band['name']}　{band['hex']}\n"
                f"RGB {', '.join(map(str, band['rgb']))}"
            )
            if band["delta_e_to_next"] is not None:
                text += f"\n與下一段：ΔE00 {band['delta_e_to_next']:.2f}"
            label = tk.Label(row, text=text, justify="left", anchor="w", font=("Consolas", 9), bg=row["bg"], fg="#3f515d")
            label.pack(side="left", fill="x", expand=True, padx=(4, 8))
            label.bind("<Button-1>", lambda _event, index=band["index"]: self.select_band(index))

    def save_preview(self) -> None:
        if self.detection is None or self.image_path is None:
            messagebox.showwarning("尚未偵測", "請先選擇樣品照片。", parent=self)
            return
        try:
            output = save_band_preview(self.image_path, self.image, self.detection)
        except (OSError, ValueError) as exc:
            messagebox.showerror("存檔失敗", str(exc), parent=self)
            return
        messagebox.showinfo("已存檔", f"框選預覽圖：\n{output}", parent=self)

    def export_json(self) -> None:
        if self.detection is None or self.image_path is None:
            messagebox.showwarning("尚未偵測", "請先選擇樣品照片。", parent=self)
            return
        path = filedialog.asksaveasfilename(
            title="匯出色段資料",
            defaultextension=".json",
            initialfile=f"{self.image_path.stem}_bands.json",
            filetypes=[("JSON", "*.json")],
            parent=self,
        )
        if not path:
            return
        payload = {"image": str(self.image_path), **self.detection}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        messagebox.showinfo("已匯出", f"色段資料：\n{path}", parent=self)
