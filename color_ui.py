#!/usr/bin/env python3
"""Minimal desktop UI for the two-block colour standard classifier."""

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

from band_detector import BandDetectorWindow
from baseline_editor import BaselineEditor
from sample_roi_editor import SampleRoiEditor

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
    if database is None or database.get("schema_version") != 3 or not DATABASE_PATH.exists():
        return True
    source_names = {path.name for path in sources if path.suffix.lower() in IMAGE_SUFFIXES}
    database_names = {record["source"] for record in database.get("references", [])}
    if source_names != database_names:
        return True
    database_time = DATABASE_PATH.stat().st_mtime_ns
    return any(path.stat().st_mtime_ns > database_time for path in sources)


class ColourGradeApp(tk.Tk):
    def __init__(self, initial_image: Path | None = None) -> None:
        super().__init__()
        self.title("顏色段判斷")
        self.geometry("1320x820")
        self.minsize(1180, 720)
        self.configure(bg="#f4f6f8")
        self.preview_image: ImageTk.PhotoImage | None = None
        self.standard_preview_image: ImageTk.PhotoImage | None = None
        self.current_scale: dict | None = None
        self.current_difference: dict | None = None
        self.current_result: dict | None = None
        self.current_image_path: Path | None = None
        self.sample_band_rois: dict[str, tuple[float, float, float, float]] | None = None
        self.selected_standard: tuple[str, str] | None = None
        self.scale_hitboxes: list[tuple[float, float, float, float, str, str]] = []
        self.baseline_editor: BaselineEditor | None = None
        self.sample_roi_editor: SampleRoiEditor | None = None
        self.band_detector: BandDetectorWindow | None = None
        self.database = self.ensure_database()
        self.create_layout()
        if initial_image and initial_image.exists():
            self.after(250, lambda: self.analyse(initial_image))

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
        tk.Label(header, text="以樣品自己上下兩塊的色差對照標準色差刻度，樣品顏色不必和標準相同。", font=("Microsoft JhengHei UI", 11), bg="#123b55", fg="#d9eaf2").pack(anchor="w", padx=38, pady=(1, 0))

        controls = tk.Frame(self, bg="white", height=74, highlightbackground="#d8e0e5", highlightthickness=1)
        controls.pack(side="bottom", fill="x")
        controls.pack_propagate(False)
        button_row = tk.Frame(controls, bg="white")
        button_row.pack(anchor="center", pady=10)
        ttk.Button(button_row, text="選擇樣品照片", style="Primary.TButton", command=self.choose_image).pack(side="left", padx=8)
        self.sample_roi_button = ttk.Button(button_row, text="調整測試品區塊", style="Secondary.TButton", command=self.open_sample_roi_editor)
        self.sample_roi_button.pack(side="left", padx=8)
        self.sample_roi_button.state(["disabled"])
        ttk.Button(button_row, text="偵測樣品色段", style="Secondary.TButton", command=self.open_band_detector).pack(side="left", padx=8)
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
        self.preview_caption_label = tk.Label(left, text="綠框：樣品上半量測區域（A 區）　橘框：樣品下半量測區域（B 區）", font=("Microsoft JhengHei UI", 10), fg="#5c6973", bg="white")
        self.preview_caption_label.pack(pady=(0, 12))

        result_panel = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        result_panel.grid(row=0, column=1, sticky="nsew", padx=(0, 12))
        tk.Label(result_panel, text="判斷結果", font=("Microsoft JhengHei UI", 14, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=20, pady=(16, 2))
        self.grade_label = tk.Label(result_panel, text="—", font=("Microsoft JhengHei UI", 43, "bold"), bg="white", fg="#146c94")
        self.grade_label.pack(anchor="w", padx=20)
        self.block_label = tk.Label(result_panel, text="", font=("Microsoft JhengHei UI", 16, "bold"), bg="white", fg="#146c94")
        self.block_label.pack(anchor="w", padx=22)
        self.swatch = tk.Frame(result_panel, bg="#ffffff", height=68, width=180, highlightbackground="#c5ced4", highlightthickness=1)
        self.swatch.pack(anchor="w", padx=22, pady=(8, 0))
        self.swatch.pack_propagate(False)
        self.swatch_rows = {}
        for position in ("upper", "lower"):
            row = tk.Label(self.swatch, text="", bg="#ffffff", fg="#253946", font=("Consolas", 10, "bold"), anchor="w", padx=8)
            row.pack(fill="both", expand=True)
            self.swatch_rows[position] = row
        self.status_label = tk.Label(result_panel, text="選擇照片後顯示結果", font=("Microsoft JhengHei UI", 11), bg="white", fg="#60717d", justify="left", wraplength=280)
        self.status_label.pack(anchor="w", padx=22, pady=(7, 8))
        tk.Label(result_panel, text="標準色段（點選色塊查看該組色差與數值）", font=("Microsoft JhengHei UI", 9, "bold"), bg="white", fg="#50636f").pack(anchor="w", padx=22, pady=(2, 0))
        self.scale_canvas = tk.Canvas(result_panel, height=122, bg="white", highlightthickness=0, cursor="hand2")
        self.scale_canvas.pack(fill="x", padx=14)
        self.scale_canvas.bind("<Configure>", lambda _event: self.draw_grade_scale(self.current_scale))
        self.scale_canvas.bind("<Button-1>", self.on_scale_click)
        self.range_label = tk.Label(result_panel, text="色段位置將顯示在此", font=("Microsoft JhengHei UI", 10, "bold"), bg="white", fg="#60717d")
        self.range_label.pack(anchor="w", padx=22, pady=(0, 9))
        ttk.Separator(result_panel).pack(fill="x", padx=20)

        difference_panel = tk.Frame(result_panel, bg="#f7fafb", highlightbackground="#d8e0e5", highlightthickness=1)
        difference_panel.pack(fill="x", padx=18, pady=(10, 2))
        difference_header = tk.Frame(difference_panel, bg="#f7fafb")
        difference_header.pack(fill="x", padx=10, pady=(7, 0))
        tk.Label(difference_header, text="樣品 A／B 區差值", font=("Microsoft JhengHei UI", 10, "bold"), bg="#f7fafb", fg="#50636f").pack(side="left")
        self.band_delta_label = tk.Label(difference_header, text="ΔE —", font=("Consolas", 15, "bold"), bg="#f7fafb", fg="#146c94")
        self.band_delta_label.pack(side="right")
        self.band_direction_label = tk.Label(difference_panel, text="選擇樣品後顯示", font=("Microsoft JhengHei UI", 9, "bold"), bg="#f7fafb", fg="#60717d")
        self.band_direction_label.pack(anchor="w", padx=10)
        self.difference_canvas = tk.Canvas(difference_panel, height=108, bg="#f7fafb", highlightthickness=0)
        self.difference_canvas.pack(fill="x", padx=8)
        self.difference_canvas.bind("<Configure>", lambda _event: self.draw_difference_scale(self.current_difference))
        self.band_values_label = tk.Label(difference_panel, text="", font=("Consolas", 9), bg="#f7fafb", fg="#3f515d", justify="left")
        self.band_values_label.pack(anchor="w", padx=10)
        self.band_standard_label = tk.Label(difference_panel, text="", font=("Microsoft JhengHei UI", 9), bg="#f7fafb", fg="#3f515d", justify="left", wraplength=260)
        self.band_standard_label.pack(anchor="w", padx=10, pady=(1, 3))
        self.reference_label = tk.Label(difference_panel, text="", font=("Microsoft JhengHei UI", 9), bg="#f7fafb", fg="#3f515d", justify="left", wraplength=260)
        self.reference_label.pack(anchor="w", padx=10, pady=(0, 7))

        self.detail_label = tk.Label(result_panel, text="", font=("Microsoft JhengHei UI", 10), bg="white", fg="#3f515d", justify="left", anchor="nw", wraplength=275)
        self.detail_label.pack(fill="both", expand=True, padx=22, pady=(7, 10))

        standard_panel = tk.Frame(body, bg="white", highlightbackground="#d8e0e5", highlightthickness=1)
        standard_panel.grid(row=0, column=2, sticky="nsew")
        tk.Label(standard_panel, text="標準色塊瀏覽", font=("Microsoft JhengHei UI", 14, "bold"), bg="white", fg="#253946").pack(anchor="w", padx=20, pady=(16, 2))
        self.standard_name_label = tk.Label(standard_panel, text="尚未比對", font=("Microsoft JhengHei UI", 12, "bold"), bg="white", fg="#146c94")
        self.standard_name_label.pack(anchor="w", padx=20, pady=(0, 2))
        self.standard_rgb_label = tk.Label(standard_panel, text="點選中間任一色塊", font=("Consolas", 13, "bold"), bg="white", fg="#253946")
        self.standard_rgb_label.pack(anchor="w", padx=20, pady=(0, 4))
        self.standard_preview_label = tk.Label(standard_panel, text="選擇樣品後\n會顯示匹配的標準圖", justify="center", font=("Microsoft JhengHei UI", 14), fg="#60717d", bg="#fafbfc")
        self.standard_preview_label.pack(fill="both", expand=True, padx=14, pady=8)
        self.standard_info_label = tk.Label(standard_panel, text="紅框會標出目前選取的標準色塊", font=("Microsoft JhengHei UI", 10), bg="white", fg="#5c6973", justify="left", wraplength=330)
        self.standard_info_label.pack(anchor="w", padx=20, pady=(0, 12))
        self.after_idle(lambda: self.draw_grade_scale(self.current_scale))

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇樣品照片",
            initialdir=str(APP_DIR),
            filetypes=[("圖片", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("所有檔案", "*.*")],
        )
        if path:
            self.current_image_path = None
            self.sample_band_rois = None
            self.analyse(Path(path))

    def open_sample_roi_editor(self) -> None:
        if self.current_image_path is None or self.current_result is None:
            messagebox.showinfo("尚未選擇測試品", "請先選擇一張測試品照片。")
            return
        if self.sample_roi_editor is not None and self.sample_roi_editor.winfo_exists():
            self.sample_roi_editor.lift()
            self.sample_roi_editor.focus_force()
            return
        if self.sample_band_rois:
            initial_rois = self.sample_band_rois
        else:
            initial_rois = {
                block["position"]: tuple(block["roi"])
                for block in self.current_result["band_comparison"]["blocks"]
            }
        self.sample_roi_editor = SampleRoiEditor(
            self,
            self.current_image_path,
            initial_rois,
            self.apply_sample_rois,
        )

    def apply_sample_rois(self, rois: dict[str, tuple[float, float, float, float]]) -> None:
        if self.current_image_path is None:
            return
        self.sample_band_rois = rois
        self.analyse(self.current_image_path)

    def rebuild_database(self) -> None:
        if not REFERENCE_DIR.exists():
            messagebox.showwarning("找不到標準品", f"請將標準品照片放在：\n{REFERENCE_DIR}")
            return
        try:
            self.build_database()
            self.database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            messagebox.showinfo("完成", "已重新量測每張標準圖的上下色塊，並更新各組的色差刻度。")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("更新失敗", str(exc))

    def open_band_detector(self) -> None:
        if self.band_detector is not None and self.band_detector.winfo_exists():
            self.band_detector.lift()
            self.band_detector.focus_force()
            return
        self.band_detector = BandDetectorWindow(self)

    def open_baseline_editor(self) -> None:
        if self.baseline_editor is not None and self.baseline_editor.winfo_exists():
            self.baseline_editor.lift()
            self.baseline_editor.focus_force()
            return
        self.baseline_editor = BaselineEditor(self, on_database_rebuilt=self.reload_database)

    def reload_database(self) -> None:
        self.database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
        self.draw_grade_scale(self.current_scale)
        if self.selected_standard:
            self.show_standard_selection(*self.selected_standard)

    def analyse(self, path: Path) -> None:
        if self.database is None:
            messagebox.showerror("沒有資料庫", "找不到可用的標準資料庫，請確認 goldenbaseline 資料夾。")
            return
        try:
            result = classify_image(path, DATABASE_PATH, self.sample_band_rois)
            self.database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
            self.current_image_path = path
            self.sample_roi_button.state(["!disabled"])
            self.show_preview(path, result)
            self.show_result(result)
        except Exception as exc:
            messagebox.showerror("無法分析照片", f"{path.name}\n\n{exc}")

    def show_preview(self, path: Path, result: dict | None = None) -> None:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("無法讀取此圖片")
        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        width, height = preview.size
        draw = ImageDraw.Draw(preview)
        standard_reference = result.get("band_comparison", {}).get("standard_reference") if result else None
        if result and result.get("blocks"):
            colours = {"upper": "#20b86a", "lower": "#e58b27", "standard": "#3f7bf0"}
            preview_blocks = list(result["blocks"])
            if standard_reference:
                preview_blocks.append(standard_reference["block"])
            for block in preview_blocks:
                x1, y1, x2, y2 = block["roi"]
                draw.rectangle(
                    (round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)),
                    outline=colours.get(block["position"], "#20b86a"),
                    width=max(4, min(width, height) // 160),
                )
        else:
            x1, y1, x2, y2 = self.database["roi"]
            draw.rectangle((round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)), outline="#20b86a", width=max(3, min(width, height) // 180))
        preview.thumbnail((610, 545), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")
        caption = "綠框：樣品上半量測區域（A 區）　橘框：樣品下半量測區域（B 區）"
        if standard_reference:
            caption += "　藍框：標準 S 區"
        self.preview_caption_label.configure(text=caption)

    def show_result(self, result: dict) -> None:
        confidence_map = {
            "high": ("結果明確", "#16834e"),
            "medium": ("可判斷，但接近相鄰色段", "#a66c00"),
            "low": ("與多個色段接近，建議重新拍攝確認", "#b34a39"),
        }
        out_of_range_map = {
            "below": "樣品色差小於整條標準刻度，實際等級可能優於 5",
            "above": "樣品色差大於整條標準刻度，實際等級可能低於 1",
        }
        confidence_text, colour = confidence_map[result["confidence"]]
        if result["out_of_range"]:
            confidence_text = out_of_range_map[result["out_of_range"]]
        if result["weak_boundary"]:
            confidence_text = "找不到明顯的上下分界：可能樣品本來就沒有色差，也可能照片沒有拍成上下兩塊，請確認"
        self.grade_label.configure(text=result["grade"])
        self.block_label.configure(text=f"樣品色差 ΔE00 {result['sample_delta_e']:.2f}")
        for block in result["blocks"]:
            row = self.swatch_rows[block["position"]]
            text_colour = "#ffffff" if sum(block["rgb"]) / 3 < 135 else "#172630"
            row.configure(
                text=f"{block['position_name']}　{block['hex']}",
                bg=block["hex"],
                fg=text_colour,
            )
        self.status_label.configure(text=confidence_text, fg=colour)
        self.current_result = result
        self.selected_standard = (result["grade"], "upper")
        self.draw_grade_scale(result["scale"])
        self.show_standard_selection(result["grade"], "upper", matched=True)
        if "band_comparison" in result:
            self.show_band_difference(result["band_comparison"], result["grade"])
        details = [
            f"樣品上下色差：ΔE00 {result['sample_delta_e']:.2f}",
            f"標準 {result['grade']} 色差：ΔE00 {result['standard_delta_e']:.2f}",
            f"與標準刻度差距：{result['delta_gap']:.2f}",
        ]
        details.extend(
            f"樣品{block['position_name']}：RGB {', '.join(map(str, block['rgb']))}　{block['hex']}"
            for block in result["blocks"]
        )
        if result["boundary_candidate"]:
            details.append(f"另一個接近色段：{result['boundary_candidate']}")
        details.append("\n色差最接近的三個色段：")
        details.extend(
            f"{item['label']}　標準 ΔE00 {item['standard_delta_e']:.2f}（差距 {item['gap']:.2f}）"
            for item in result["nearest"][:3]
        )
        colour_check = result.get("colour_check")
        if colour_check:
            details.append(f"\n樣品顏色最接近：{colour_check['match_label']}（ΔE00 {colour_check['delta_e']:.2f}）")
            details.append("此項僅供拍攝檢查，不影響判斷結果。")
        self.detail_label.configure(text="\n".join(details))

    def show_band_difference(self, comparison: dict, reference_label: str | None = None) -> None:
        difference = comparison["sample_difference"]
        standards = comparison["standard_comparisons"]
        standard = next(
            (item for item in standards if item["label"] == reference_label),
            comparison["matched_standard"],
        )
        upper, lower = comparison["blocks"]
        delta_lab = difference["delta_lab"]
        delta_rgb = difference["delta_rgb"]
        self.current_difference = comparison
        self.band_delta_label.configure(text=f"ΔE {difference['delta_e']:.2f}")
        self.band_direction_label.configure(
            text=f"{difference['lightness_direction']}・{difference['difference_level']}",
            fg="#b34a39" if difference["delta_e"] >= 3.5 else "#a66c00" if difference["delta_e"] >= 2.0 else "#16834e",
        )
        self.band_values_label.configure(text=(
            f"A RGB {', '.join(map(str, upper['rgb']))}  B RGB {', '.join(map(str, lower['rgb']))}\n"
            f"ΔRGB {delta_rgb[0]:+d}, {delta_rgb[1]:+d}, {delta_rgb[2]:+d}   "
            f"ΔLab {delta_lab[0]:+.2f}, {delta_lab[1]:+.2f}, {delta_lab[2]:+.2f}"
        ))
        contrast = standard["contrast_delta_e"]
        position_text = comparison["difference_scale"]["position_text"]
        source_text = "手動框選" if comparison.get("roi_source") == "manual" else "自動框選"
        self.band_standard_label.configure(text=(
            f"比較標準：群組 {standard['label']}　標準 ΔE {standard['difference']['delta_e']:.2f}\n"
            f"樣品對比差 {contrast:+.2f}　關係偏差 {standard['relationship_delta_e']:.2f}\n"
            f"差值位置：{position_text}　({source_text})"
        ))
        standard_reference = comparison.get("standard_reference")
        if standard_reference:
            block = standard_reference["block"]
            self.reference_label.configure(text=(
                f"標準 S：RGB {', '.join(map(str, block['rgb']))}　{block['hex']}\n"
                f"S－A ΔE00 {standard_reference['upper_delta_e']:.2f}　{standard_reference['upper_scale']['position_text']}\n"
                f"S－B ΔE00 {standard_reference['lower_delta_e']:.2f}　{standard_reference['lower_scale']['position_text']}"
            ))
        else:
            self.reference_label.configure(text="")
        self.draw_difference_scale(comparison)

    def draw_difference_scale(self, comparison: dict | None) -> None:
        self.difference_canvas.delete("all")
        width = max(240, self.difference_canvas.winfo_width())
        left, right, y = 10, width - 10, 23
        if not comparison:
            self.difference_canvas.create_line(left, y, right, y, fill="#aebbc3", width=3)
            return
        difference = comparison["sample_difference"]
        scale = comparison["difference_scale"]
        standards = scale["standards"]
        standard_reference = comparison.get("standard_reference")
        values = [float(difference["delta_e"]), *(float(item["delta_e"]) for item in standards)]
        if standard_reference:
            values += [float(standard_reference["upper_delta_e"]), float(standard_reference["lower_delta_e"])]
        max_value = max(3.0, *values) * 1.12
        value_to_x = lambda value: left + float(value) / max_value * (right - left)
        self.difference_canvas.create_line(left, y, right, y, fill="#aebbc3", width=3)
        for item in standards:
            x = value_to_x(item["delta_e"])
            self.difference_canvas.create_line(x, y - 6, x, y + 7, fill="#42a5c8", width=2)
        neighbours = []
        for key in ("lower_standard", "upper_standard"):
            item = scale.get(key)
            if item and item["label"] not in {entry["label"] for entry in neighbours}:
                neighbours.append(item)
        for index, item in enumerate(neighbours):
            x = value_to_x(item["delta_e"])
            anchor = "e" if x > width * 0.72 else "w" if x < width * 0.28 else "center"
            self.difference_canvas.create_text(
                x, y + 17 + index * 11,
                text=f"{item['label']} ({item['delta_e']:.2f})",
                fill="#275f78", font=("Microsoft JhengHei UI", 7), anchor=anchor,
            )
        marker_x = value_to_x(difference["delta_e"])
        self.difference_canvas.create_polygon(marker_x, y - 8, marker_x - 6, y - 17, marker_x + 6, y - 17, fill="#d65a3a", outline="")
        self.difference_canvas.create_text(marker_x, 3, text=f"A－B {difference['delta_e']:.2f}", fill="#b4432b", font=("Consolas", 8, "bold"))

        # S-A / S-B: how far each sample region drifts from the physically
        # measured standard S, plotted on the same ΔE00 axis as everything
        # else so their colour-segment position reads directly off the ruler.
        if standard_reference:
            markers = (
                ("upper_delta_e", "S－A", "#7a3fc4", 0),
                ("lower_delta_e", "S－B", "#0f8f6b", 1),
            )
            for key, label, colour, row in markers:
                x = value_to_x(standard_reference[key])
                top = y + 42 + row * 23
                self.difference_canvas.create_line(x, y + 8, x, top - 6, fill=colour, width=2)
                self.difference_canvas.create_polygon(x, top - 6, x - 5, top, x + 5, top, fill=colour, outline="")
                anchor = "e" if x > width * 0.72 else "w" if x < width * 0.28 else "center"
                self.difference_canvas.create_text(
                    x, top + 8, text=f"{label} {standard_reference[key]:.2f}",
                    fill=colour, font=("Consolas", 8, "bold"), anchor=anchor,
                )

    def show_standard_selection(self, label: str, position: str, matched: bool = False) -> None:
        record = next(
            (item for item in self.database["references"] if item["label"] == label),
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
        selected_block = None
        for block in record["blocks"]:
            x1, y1, x2, y2 = block["roi"]
            selected = block["position"] == position
            if selected:
                selected_block = block
            colour = "#e34f32" if selected else "#aebbc3"
            line_width = max(5 if selected else 2, min(width, height) // (140 if selected else 260))
            draw.rectangle(
                (round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)),
                outline=colour,
                width=line_width,
            )
        preview.thumbnail((385, 510), Image.Resampling.LANCZOS)
        self.standard_preview_image = ImageTk.PhotoImage(preview)
        self.standard_preview_label.configure(image=self.standard_preview_image, text="", bg="white")
        if selected_block is None:
            return
        prefix = "判斷命中" if matched else "目前選取"
        self.standard_name_label.configure(text=f"{prefix}：群組 {label}／{selected_block['position_name']}色塊")
        self.standard_rgb_label.configure(
            text=f"RGB({', '.join(map(str, selected_block['rgb']))})  {selected_block['hex']}",
            fg=selected_block["hex"],
        )
        self.standard_info_label.configure(text=(
            f"檔案：{record['source']}\n"
            f"紅框：目前選取區域\n"
            f"本組上下色差：ΔE00 {record['pair_delta_e']:.2f}（判斷刻度）\n"
            f"Lab：{', '.join(f'{value:.2f}' for value in selected_block['lab'])}\n"
            f"ROI：{', '.join(f'{value:.3f}' for value in selected_block['roi'])}"
        ))

    def draw_grade_scale(self, scale: dict | None) -> None:
        self.current_scale = scale
        self.scale_canvas.delete("all")
        self.scale_hitboxes = []
        self.update_idletasks()
        width = max(300, self.scale_canvas.winfo_width())
        if not self.database:
            self.scale_canvas.create_text(width / 2, 54, text="尚未建立標準資料庫", fill="#60717d", font=("Microsoft JhengHei UI", 10))
            return

        records = sorted(self.database["references"], key=lambda item: item["value"])
        left, right = 28, width - 8
        top, cell_height = 27, 27
        total_width = right - left
        cell_width = total_width / len(records)
        self.scale_canvas.create_text(11, top + cell_height / 2, text="上", fill="#50636f", font=("Microsoft JhengHei UI", 8, "bold"))
        self.scale_canvas.create_text(11, top + cell_height * 1.5, text="下", fill="#50636f", font=("Microsoft JhengHei UI", 8, "bold"))

        for index, record in enumerate(records):
            x1 = left + index * cell_width
            x2 = left + (index + 1) * cell_width
            for row, block in enumerate(record["blocks"]):
                y1 = top + row * cell_height
                y2 = y1 + cell_height
                selected = self.selected_standard == (record["label"], block["position"])
                result_match = bool(self.current_result and self.current_result["grade"] == record["label"])
                outline = "#e34f32" if selected else "#ffffff" if result_match else "#d8e0e5"
                line_width = 4 if selected else 3 if result_match else 1
                self.scale_canvas.create_rectangle(x1, y1, x2, y2, fill=block["hex"], outline=outline, width=line_width)
                self.scale_hitboxes.append((x1, y1, x2, y2, record["label"], block["position"]))
            self.scale_canvas.create_text((x1 + x2) / 2, top + cell_height * 2 + 14, text=record["label"], fill="#50636f", font=("Microsoft JhengHei UI", 7))

        if scale:
            first_center = left + cell_width / 2
            last_center = right - cell_width / 2
            marker_x = first_center + (float(scale["estimated_value"]) - 1.0) / 4.0 * (last_center - first_center)
            lower_x = first_center + (float(scale["lower_value"]) - 1.0) / 4.0 * (last_center - first_center)
            upper_x = first_center + (float(scale["upper_value"]) - 1.0) / 4.0 * (last_center - first_center)
            self.scale_canvas.create_line(lower_x, 17, upper_x, 17, fill="#42a5c8", width=5)
            self.scale_canvas.create_polygon(marker_x, top - 1, marker_x - 6, top - 11, marker_x + 6, top - 11, fill="#d65a3a", outline="")
            self.scale_canvas.create_text(marker_x, 7, text=f"{scale['estimated_value']:.2f}", fill="#b4432b", font=("Consolas", 8, "bold"))
            if scale["lower_label"] == scale["upper_label"]:
                range_text = f"目前最接近：{scale['closest_group']}"
            else:
                range_text = f"推估介於：{scale['lower_label']} ～ {scale['upper_label']}"
            self.range_label.configure(text=range_text, fg="#275f78")
        else:
            self.range_label.configure(text="點選任一色塊可查看標準 RGB", fg="#60717d")

    def on_scale_click(self, event: tk.Event) -> None:
        for x1, y1, x2, y2, label, position in self.scale_hitboxes:
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                self.selected_standard = (label, position)
                matched = bool(self.current_result and self.current_result["grade"] == label)
                self.draw_grade_scale(self.current_scale)
                self.show_standard_selection(label, position, matched=matched)
                if self.current_result:
                    self.show_band_difference(self.current_result["band_comparison"], label)
                return


def main() -> int:
    initial_image = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    app = ColourGradeApp(initial_image)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
