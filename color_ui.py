#!/usr/bin/env python3
"""Simple desktop interface for the photo-based colour-grade classifier."""

from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from color_classifier import DEFAULT_ROI, build_database, classify_image


APP_DIR = Path(__file__).resolve().parent
DATABASE_PATH = APP_DIR / "color_database.json"
REFERENCE_DIR = APP_DIR / "clorbaseline"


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
        """Create the local database once when reference photos are present."""
        try:
            if not DATABASE_PATH.exists() and REFERENCE_DIR.exists():
                build_database(argparse.Namespace(
                    references=str(REFERENCE_DIR), database=str(DATABASE_PATH), roi=DEFAULT_ROI
                ))
            if DATABASE_PATH.exists():
                return json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("無法建立資料庫", str(exc))
        return None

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
        tk.Label(header, text="選一張樣品照片，系統立即比對基準色段。", font=("Microsoft JhengHei UI", 11), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=38, pady=(1, 0))

        body = tk.Frame(self, bg="#f4f6f8")
        body.pack(fill="both", expand=True, padx=32, pady=26)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.preview_label = tk.Label(left, text="尚未選擇照片\n\n請按下方按鈕開始判斷", justify="center", font=("Microsoft JhengHei UI", 16), fg="#60717d", bg="white")
        self.preview_label.pack(fill="both", expand=True, padx=20, pady=20)
        tk.Label(left, text="綠框是實際用來量測顏色的中央區域", font=("Microsoft JhengHei UI", 10), fg="#5c6973", bg="white").pack(pady=(0, 16))

        right = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        tk.Label(right, text="判斷結果", font=("Microsoft JhengHei UI", 15, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=28, pady=(28, 6))
        self.grade_label = tk.Label(right, text="—", font=("Microsoft JhengHei UI", 54, "bold"), bg="white", fg="#146c94")
        self.grade_label.pack(anchor="w", padx=28, pady=(4, 0))
        self.status_label = tk.Label(right, text="選擇照片後顯示結果", font=("Microsoft JhengHei UI", 12), bg="white", fg="#60717d", justify="left", wraplength=290)
        self.status_label.pack(anchor="w", padx=30, pady=(2, 18))
        ttk.Separator(right).pack(fill="x", padx=28)
        self.detail_label = tk.Label(right, text="", font=("Microsoft JhengHei UI", 11), bg="white", fg="#3f515d", justify="left", anchor="nw", wraplength=290)
        self.detail_label.pack(fill="x", padx=30, pady=20)

        controls = tk.Frame(right, bg="white")
        controls.pack(side="bottom", fill="x", padx=28, pady=28)
        ttk.Button(controls, text="選擇樣品照片", style="Primary.TButton", command=self.choose_image).pack(fill="x")
        ttk.Button(controls, text="重新建立基準資料庫", style="Secondary.TButton", command=self.rebuild_database).pack(fill="x", pady=(10, 0))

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
            messagebox.showwarning("找不到基準照片", f"請將基準照片放在：\n{REFERENCE_DIR}")
            return
        try:
            build_database(argparse.Namespace(
                references=str(REFERENCE_DIR), database=str(DATABASE_PATH), roi=DEFAULT_ROI
            ))
            self.database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            messagebox.showinfo("完成", "已由基準照片更新顏色資料庫。")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("更新失敗", str(exc))

    def analyse(self, path: Path) -> None:
        if self.database is None:
            messagebox.showerror("沒有資料庫", "找不到 color_database.json，也找不到可建立資料庫的 clorbaseline 資料夾。")
            return
        try:
            result = classify_image(path, DATABASE_PATH)
            self.show_preview(path)
            self.show_result(result)
        except Exception as exc:  # Surface bad/corrupt camera files in plain language.
            messagebox.showerror("無法分析照片", f"{path.name}\n\n{exc}")

    def show_preview(self, path: Path) -> None:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("無法讀取此圖片")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        preview = Image.fromarray(image)
        width, height = preview.size
        roi = self.database["roi"]
        draw = ImageDraw.Draw(preview)
        draw.rectangle((round(roi[0] * width), round(roi[1] * height), round(roi[2] * width), round(roi[3] * height)), outline="#20b86a", width=max(3, min(width, height) // 180))
        preview.thumbnail((640, 520), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")

    def show_result(self, result: dict) -> None:
        confidence_map = {
            "high": ("結果明確", "#16834e"),
            "medium": ("可判斷，接近色段交界", "#a66c00"),
            "low": ("接近色段交界，建議重新拍攝確認", "#b34a39"),
        }
        confidence_text, colour = confidence_map[result["confidence"]]
        self.grade_label.configure(text=result["grade"])
        self.status_label.configure(text=confidence_text, fg=colour)
        details = [f"與此色段差距：ΔE {result['delta_e']:.2f}"]
        if result["boundary_candidate"]:
            details.append(f"最接近的交界色段：{result['boundary_candidate']}")
        details.append("\n最接近的三個結果：")
        details.extend(f"{item['label']}　ΔE {item['delta_e']:.2f}" for item in result["nearest"])
        self.detail_label.configure(text="\n".join(details))


def main() -> int:
    app = ColourGradeApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
