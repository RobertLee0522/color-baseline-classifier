#!/usr/bin/env python3
"""Minimal desktop UI for the two-block colour standard classifier."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from color_classifier import (
    DEFAULT_ROI,
    GRADE_LABEL_PATTERN,
    IMAGE_SUFFIXES,
    ROI_CONFIG_FILENAME,
    build_database,
    classify_image,
)


APP_DIR = Path(__file__).resolve().parent
DATABASE_PATH = APP_DIR / "color_database.json"
REFERENCE_DIR = APP_DIR / "goldenbaseline"


def standard_source_files() -> list[Path]:
    if not REFERENCE_DIR.exists():
        return []
    files = [
        path for path in REFERENCE_DIR.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES and GRADE_LABEL_PATTERN.fullmatch(path.stem)
    ]
    roi_config = REFERENCE_DIR / ROI_CONFIG_FILENAME
    if roi_config.exists():
        files.append(roi_config)
    return files


def database_needs_rebuild(database: dict | None) -> bool:
    sources = standard_source_files()
    if not sources:
        return False
    if database is None or database.get("schema_version") != 2 or not DATABASE_PATH.exists():
        return True
    source_names = {path.name for path in sources if path.suffix.lower() in IMAGE_SUFFIXES}
    database_names = {record["source"] for record in database.get("references", [])}
    if source_names != database_names:
        return True
    database_time = DATABASE_PATH.stat().st_mtime_ns
    return any(path.stat().st_mtime_ns > database_time for path in sources)


class ColourGradeApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("顏色段判斷")
        self.geometry("1320x820")
        self.minsize(1180, 720)
        self.configure(bg="#f4f6f8")
        self.preview_image: ImageTk.PhotoImage | None = None
        self.standard_preview_image: ImageTk.PhotoImage | None = None
        self.current_scale: dict | None = None
        self.database = self.ensure_database()
        self.create_layout()

    def ensure_database(self) -> dict | None:
        try:
            database = None
            if DATABASE_PATH.exists():
                database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            if database_needs_rebuild(database):
                self.build_database()
                database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            return database
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("無法建立資料庫", str(exc))
            return None

    def build_database(self) -> None:
        build_database(argparse.Namespace(
            references=str(REFERENCE_DIR), database=str(DATABASE_PATH), roi=DEFAULT_ROI
        ))

    def create_layout(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Primary.TButton", font=("Microsoft JhengHei UI", 13, "bold"), padding=(24, 12), background="#146c94", foreground="white")
        style.map("Primary.TButton", background=[("active", "#0d5272")])
        style.configure("Secondary.TButton", font=("Microsoft JhengHei UI", 11), padding=(18, 10))

        header = tk.Frame(self, bg="#123b55", height=88)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="顏色段判斷", font=("Microsoft JhengHei UI", 24, "bold"), bg="#123b55", fg="white").pack(anchor="w", padx=30, pady=(12, 0))
        tk.Label(header, text="已連接 goldenbaseline；選擇樣品照片即可比對你建立的標準。", font=("Microsoft JhengHei UI", 11), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=38, pady=(1, 0))

        controls = tk.Frame(self, bg="white", height=74, highlightbackground="#d8e0e5", highlightthickness=1)
        controls.pack(side="bottom", fill="x")
        controls.pack_propagate(False)
        button_row = tk.Frame(controls, bg="white")
        button_row.pack(anchor="center", pady=10)
        ttk.Button(button_row, text="選擇樣品照片", style="Primary.TButton", command=self.choose_image).pack(side="left", padx=8)
        ttk.Button(button_row, text="調整標準品量測框", style="Secondary.TButton", command=self.open_baseline_editor).pack(side="left", padx=8)
        ttk.Button(button_row, text="重新建立標準資料庫", style="Secondary.TButton", command=self.rebuild_database).pack(side="left", padx=8)

        body = tk.Frame(self, bg="#f4f6f8")
        body.pack(fill="both", expand=True, padx=22, pady=18)
        body.columnconfigure(0, weight=5, minsize=430)
        body.columnconfigure(1, weight=3, minsize=300)
        body.columnconfigure(2, weight=4, minsize=330)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        tk.Label(left, text="待測樣品", font=("Microsoft JhengHei UI", 14, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=20, pady=(16, 0))
        self.preview_label = tk.Label(left, text="尚未選擇照片\n\n請按下方按鈕開始判斷", justify="center", font=("Microsoft JhengHei UI", 16), fg="#60717d", bg="white")
        self.preview_label.pack(fill="both", expand=True, padx=16, pady=12)
        tk.Label(left, text="綠框：新樣品實際量測區域", font=("Microsoft JhengHei UI", 10), fg="#5c6973", bg="white").pack(pady=(0, 12))

        result_panel = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        result_panel.grid(row=0, column=1, sticky="nsew", padx=(0, 12))
        tk.Label(result_panel, text="判斷結果", font=("Microsoft JhengHei UI", 14, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=20, pady=(16, 2))
        self.grade_label = tk.Label(result_panel, text="—", font=("Microsoft JhengHei UI", 43, "bold"), bg="white", fg="#146c94")
        self.grade_label.pack(anchor="w", padx=20)
        self.block_label = tk.Label(result_panel, text="", font=("Microsoft JhengHei UI", 16, "bold"), bg="white", fg="#146c94")
        self.block_label.pack(anchor="w", padx=22)
        self.swatch = tk.Frame(result_panel, bg="#ffffff", height=42, width=138, highlightbackground="#c5ced4", highlightthickness=1)
        self.swatch.pack(anchor="w", padx=22, pady=(8, 0))
        self.swatch.pack_propagate(False)
        self.swatch_text = tk.Label(self.swatch, text="", bg="#ffffff", fg="#253946", font=("Consolas", 11, "bold"))
        self.swatch_text.pack(fill="both", expand=True)
        self.status_label = tk.Label(result_panel, text="選擇照片後顯示結果", font=("Microsoft JhengHei UI", 11), bg="white", fg="#60717d", justify="left", wraplength=280)
        self.status_label.pack(anchor="w", padx=22, pady=(7, 8))
        self.scale_canvas = tk.Canvas(result_panel, height=82, bg="white", highlightthickness=0)
        self.scale_canvas.pack(fill="x", padx=14)
        self.scale_canvas.bind("<Configure>", lambda _event: self.draw_grade_scale(self.current_scale))
        self.range_label = tk.Label(result_panel, text="色段位置將顯示在此", font=("Microsoft JhengHei UI", 10, "bold"), bg="white", fg="#60717d")
        self.range_label.pack(anchor="w", padx=22, pady=(0, 9))
        ttk.Separator(result_panel).pack(fill="x", padx=20)
        self.detail_label = tk.Label(result_panel, text="", font=("Microsoft JhengHei UI", 10), bg="white", fg="#3f515d", justify="left", anchor="nw", wraplength=275)
        self.detail_label.pack(fill="both", expand=True, padx=22, pady=12)

        standard_panel = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        standard_panel.grid(row=0, column=2, sticky="nsew")
        tk.Label(standard_panel, text="匹配到的標準圖片", font=("Microsoft JhengHei UI", 14, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=20, pady=(16, 2))
        self.standard_name_label = tk.Label(standard_panel, text="尚未比對", font=("Microsoft JhengHei UI", 12, "bold"), bg="white", fg="#146c94")
        self.standard_name_label.pack(anchor="w", padx=20, pady=(0, 6))
        self.standard_preview_label = tk.Label(standard_panel, text="選擇樣品後\n會顯示匹配的標準圖", justify="center", font=("Microsoft JhengHei UI", 14), fg="#60717d", bg="#fafbfc")
        self.standard_preview_label.pack(fill="both", expand=True, padx=14, pady=8)
        self.standard_info_label = tk.Label(standard_panel, text="紅框會標出本次匹配的標準色塊", font=("Microsoft JhengHei UI", 10), bg="white", fg="#5c6973", justify="left", wraplength=330)
        self.standard_info_label.pack(anchor="w", padx=20, pady=(0, 12))
        self.after_idle(lambda: self.draw_grade_scale(None))

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇樣品照片",
            initialdir=str(APP_DIR),
            filetypes=[("圖片", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("所有檔案", "*.*")],
        )
        if path:
            self.analyse(Path(path))

    def rebuild_database(self) -> None:
        if not REFERENCE_DIR.exists():
            messagebox.showwarning("找不到標準品", f"請將標準品照片放在：\n{REFERENCE_DIR}")
            return
        try:
            self.build_database()
            self.database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            messagebox.showinfo("完成", "已分別量測每張標準圖的上半與下半色塊。")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("更新失敗", str(exc))

    def open_baseline_editor(self) -> None:
        editor = APP_DIR / "baseline_editor.py"
        if not editor.exists():
            messagebox.showerror("找不到設定工具", str(editor))
            return
        subprocess.Popen([sys.executable, str(editor)], cwd=str(APP_DIR))

    def analyse(self, path: Path) -> None:
        if self.database is None:
            messagebox.showerror("沒有資料庫", "找不到可用的標準資料庫，請確認 goldenbaseline 資料夾。")
            return
        try:
            result = classify_image(path, DATABASE_PATH)
            self.database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            self.show_preview(path)
            self.show_result(result)
        except Exception as exc:
            messagebox.showerror("無法分析照片", f"{path.name}\n\n{exc}")

    def show_preview(self, path: Path) -> None:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("無法讀取此圖片")
        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        width, height = preview.size
        x1, y1, x2, y2 = self.database["roi"]
        draw = ImageDraw.Draw(preview)
        draw.rectangle((round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)), outline="#20b86a", width=max(3, min(width, height) // 180))
        preview.thumbnail((610, 545), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")

    def show_result(self, result: dict) -> None:
        confidence_map = {
            "high": ("結果明確", "#16834e"),
            "medium": ("可判斷，但接近另一色塊", "#a66c00"),
            "low": ("與多個色塊接近，建議重新拍攝確認", "#b34a39"),
        }
        confidence_text, colour = confidence_map[result["confidence"]]
        self.grade_label.configure(text=result["grade"])
        self.block_label.configure(text=f"{result['block_position_name']}色塊")
        swatch_colour = result["standard_hex"]
        swatch_rgb = result["standard_rgb"]
        text_colour = "#ffffff" if sum(swatch_rgb) / 3 < 135 else "#172630"
        self.swatch.configure(bg=swatch_colour)
        self.swatch_text.configure(text=swatch_colour, bg=swatch_colour, fg=text_colour)
        self.status_label.configure(text=confidence_text, fg=colour)
        self.draw_grade_scale(result["scale"])
        self.show_standard_preview(result)
        details = [
            f"樣品 RGB：{', '.join(map(str, result['sample_rgb']))}",
            f"樣品 HEX：{result['sample_hex']}",
            f"標準 RGB：{', '.join(map(str, result['standard_rgb']))}",
            f"標準 HEX：{result['standard_hex']}",
            f"與標準色塊差距：ΔE {result['delta_e']:.2f}",
        ]
        if result["boundary_candidate"]:
            details.append(f"另一個接近結果：{result['boundary_candidate']}")
        details.append("\n最接近的五個標準色塊：")
        details.extend(f"{item['match_label']}　ΔE {item['delta_e']:.2f}" for item in result["nearest"])
        self.detail_label.configure(text="\n".join(details))

    def show_standard_preview(self, result: dict) -> None:
        record = next(
            (item for item in self.database["references"] if item["label"] == result["grade"]),
            None,
        )
        if record is None:
            self.standard_name_label.configure(text="找不到標準圖")
            return
        path = REFERENCE_DIR / record["source"]
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"無法讀取標準圖：{path.name}")
        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        width, height = preview.size
        draw = ImageDraw.Draw(preview)
        for block in record["blocks"]:
            x1, y1, x2, y2 = block["roi"]
            matched = block["position"] == result["block_position"]
            colour = "#e34f32" if matched else "#aebbc3"
            line_width = max(5 if matched else 2, min(width, height) // (140 if matched else 260))
            draw.rectangle(
                (round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)),
                outline=colour,
                width=line_width,
            )
        preview.thumbnail((385, 510), Image.Resampling.LANCZOS)
        self.standard_preview_image = ImageTk.PhotoImage(preview)
        self.standard_preview_label.configure(image=self.standard_preview_image, text="", bg="white")
        self.standard_name_label.configure(text=f"群組 {result['grade']}／{result['block_position_name']}色塊")
        self.standard_info_label.configure(text=(
            f"檔案：{record['source']}\n"
            f"紅框：本次匹配區域\n"
            f"標準 RGB：{', '.join(map(str, result['standard_rgb']))}　{result['standard_hex']}"
        ))

    def draw_grade_scale(self, scale: dict | None) -> None:
        self.current_scale = scale
        self.scale_canvas.delete("all")
        self.update_idletasks()
        width = max(300, self.scale_canvas.winfo_width())
        left, right, line_y = 14, width - 14, 34
        value_to_x = lambda value: left + (float(value) - 1.0) / 4.0 * (right - left)
        ticks = [
            (1.0, "1"), (1.5, "1-2"), (2.0, "2"), (2.5, "2-3"),
            (3.0, "3"), (3.5, "3-4"), (4.0, "4"), (4.5, "4-5"), (5.0, "5"),
        ]
        self.scale_canvas.create_line(left, line_y, right, line_y, fill="#aebbc3", width=3)
        if scale:
            interval_left = value_to_x(scale["lower_value"])
            interval_right = value_to_x(scale["upper_value"])
            self.scale_canvas.create_line(interval_left, line_y, interval_right, line_y, fill="#42a5c8", width=7)
        for value, label in ticks:
            x = value_to_x(value)
            self.scale_canvas.create_line(x, line_y - 7, x, line_y + 7, fill="#50636f", width=2)
            self.scale_canvas.create_text(x, line_y + 22, text=label, fill="#50636f", font=("Microsoft JhengHei UI", 8))
        if scale:
            marker_x = value_to_x(scale["estimated_value"])
            self.scale_canvas.create_polygon(marker_x, line_y - 8, marker_x - 7, line_y - 20, marker_x + 7, line_y - 20, fill="#d65a3a", outline="")
            self.scale_canvas.create_text(marker_x, line_y - 29, text=f"{scale['estimated_value']:.2f}", fill="#b4432b", font=("Consolas", 9, "bold"))
            if scale["lower_label"] == scale["upper_label"]:
                range_text = f"目前最接近：{scale['closest_group']}"
            else:
                range_text = f"推估介於：{scale['lower_label']} ～ {scale['upper_label']}"
            self.range_label.configure(text=range_text, fg="#275f78")
        else:
            self.range_label.configure(text="色段位置將顯示在此", fg="#60717d")


def main() -> int:
    app = ColourGradeApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
