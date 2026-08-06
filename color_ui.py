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
        self.geometry("1120x760")
        self.minsize(900, 620)
        self.configure(bg="#f4f6f8")
        self.preview_image: ImageTk.PhotoImage | None = None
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
        style.configure("Primary.TButton", font=("Microsoft JhengHei UI", 14, "bold"), padding=(22, 13), background="#146c94", foreground="white")
        style.map("Primary.TButton", background=[("active", "#0d5272")])
        style.configure("Secondary.TButton", font=("Microsoft JhengHei UI", 10), padding=(12, 8))

        header = tk.Frame(self, bg="#123b55", height=98)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="顏色段判斷", font=("Microsoft JhengHei UI", 25, "bold"), bg="#123b55", fg="white").pack(anchor="w", padx=36, pady=(18, 0))
        tk.Label(header, text="已連接 goldenbaseline；選擇樣品照片即可比對你建立的標準。", font=("Microsoft JhengHei UI", 11), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=38, pady=(1, 0))

        body = tk.Frame(self, bg="#f4f6f8")
        body.pack(fill="both", expand=True, padx=32, pady=26)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.preview_label = tk.Label(left, text="尚未選擇照片\n\n請按下方按鈕開始判斷", justify="center", font=("Microsoft JhengHei UI", 16), fg="#60717d", bg="white")
        self.preview_label.pack(fill="both", expand=True, padx=20, pady=20)
        tk.Label(left, text="綠框是新樣品實際量測區域", font=("Microsoft JhengHei UI", 10), fg="#5c6973", bg="white").pack(pady=(0, 16))

        right = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        tk.Label(right, text="最接近的標準群組", font=("Microsoft JhengHei UI", 15, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=28, pady=(28, 6))
        self.grade_label = tk.Label(right, text="—", font=("Microsoft JhengHei UI", 48, "bold"), bg="white", fg="#146c94")
        self.grade_label.pack(anchor="w", padx=28, pady=(4, 0))
        self.block_label = tk.Label(right, text="", font=("Microsoft JhengHei UI", 18, "bold"), bg="white", fg="#146c94")
        self.block_label.pack(anchor="w", padx=30)
        self.swatch = tk.Frame(right, bg="#ffffff", height=48, width=150, highlightbackground="#c5ced4", highlightthickness=1)
        self.swatch.pack(anchor="w", padx=30, pady=(10, 0))
        self.swatch.pack_propagate(False)
        self.swatch_text = tk.Label(self.swatch, text="", bg="#ffffff", fg="#253946", font=("Consolas", 11, "bold"))
        self.swatch_text.pack(fill="both", expand=True)
        self.status_label = tk.Label(right, text="選擇照片後顯示結果", font=("Microsoft JhengHei UI", 12), bg="white", fg="#60717d", justify="left", wraplength=300)
        self.status_label.pack(anchor="w", padx=30, pady=(8, 18))
        ttk.Separator(right).pack(fill="x", padx=28)
        self.detail_label = tk.Label(right, text="", font=("Microsoft JhengHei UI", 11), bg="white", fg="#3f515d", justify="left", anchor="nw", wraplength=310)
        self.detail_label.pack(fill="x", padx=30, pady=20)

        controls = tk.Frame(right, bg="white")
        controls.pack(side="bottom", fill="x", padx=28, pady=28)
        ttk.Button(controls, text="選擇樣品照片", style="Primary.TButton", command=self.choose_image).pack(fill="x")
        ttk.Button(controls, text="調整標準品量測框", style="Secondary.TButton", command=self.open_baseline_editor).pack(fill="x", pady=(10, 0))
        ttk.Button(controls, text="重新建立標準資料庫", style="Secondary.TButton", command=self.rebuild_database).pack(fill="x", pady=(10, 0))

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
        preview.thumbnail((640, 520), Image.Resampling.LANCZOS)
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


def main() -> int:
    app = ColourGradeApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
