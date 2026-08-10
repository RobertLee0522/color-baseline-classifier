#!/usr/bin/env python3
"""Generate the project presentation for the colour standard classifier."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from color_classifier import classify_image


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "顏色標準品辨識系統_專案簡報.pptx"
FONT = "Microsoft JhengHei"

NAVY = "123B55"
TEAL = "146C94"
CYAN = "42A5C8"
ORANGE = "F0A31A"
RED = "E34F32"
GREEN = "16834E"
INK = "253946"
MUTED = "60717D"
LIGHT = "F4F6F8"
WHITE = "FFFFFF"
LINE = "D8E0E5"


def rgb(hex_value: str) -> RGBColor:
    return RGBColor.from_string(hex_value)


def add_text(slide, text, x, y, w, h, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return box


def add_box(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line)
    shape.line.width = Pt(1)
    return shape


def add_picture_fit(slide, path: Path, x, y, w, h):
    with Image.open(path) as image:
        source_ratio = image.width / image.height
    box_ratio = w / h
    if source_ratio >= box_ratio:
        final_w = w
        final_h = w / source_ratio
    else:
        final_h = h
        final_w = h * source_ratio
    return slide.shapes.add_picture(
        str(path),
        Inches(x + (w - final_w) / 2),
        Inches(y + (h - final_h) / 2),
        width=Inches(final_w),
        height=Inches(final_h),
    )


def add_title(slide, title, subtitle=None):
    add_text(slide, title, 0.55, 0.34, 12.1, 0.55, 26, NAVY, True)
    if subtitle:
        add_text(slide, subtitle, 0.58, 0.90, 12.0, 0.34, 11, MUTED)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.56), Inches(1.23), Inches(0.86), Inches(0.05))
    line.fill.solid(); line.fill.fore_color.rgb = rgb(CYAN); line.line.fill.background()


def add_footer(slide, number):
    add_text(slide, f"顏色標準品辨識系統  |  {number:02d}", 9.7, 7.12, 3.05, 0.2, 8, MUTED, align=PP_ALIGN.RIGHT)


def add_bullet_list(slide, items, x, y, w, h, size=16, color=INK, spacing=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear(); frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.name = FONT
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = rgb(color)
        paragraph.space_after = Pt(spacing)
        paragraph.text = "•  " + paragraph.text
    return box


def add_card(slide, x, y, w, h, number, title, body, accent=TEAL):
    add_box(slide, x, y, w, h)
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.22), Inches(y + 0.22), Inches(0.5), Inches(0.5))
    circle.fill.solid(); circle.fill.fore_color.rgb = rgb(accent); circle.line.fill.background()
    add_text(slide, str(number), x + 0.22, y + 0.22, 0.5, 0.5, 16, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    add_text(slide, title, x + 0.86, y + 0.22, w - 1.08, 0.42, 17, INK, True)
    add_text(slide, body, x + 0.26, y + 0.88, w - 0.52, h - 1.05, 12, MUTED)


def add_scale(slide, x, y, w, estimated, low_label, high_label):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.04))
    line.fill.solid(); line.fill.fore_color.rgb = rgb("AEBBC3"); line.line.fill.background()
    ticks = [(1.0, "1"), (1.5, "1-2"), (2.0, "2"), (2.5, "2-3"), (3.0, "3"), (3.5, "3-4"), (4.0, "4"), (4.5, "4-5"), (5.0, "5")]
    for value, label in ticks:
        px = x + (value - 1) / 4 * w
        tick = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(px - 0.01), Inches(y - 0.08), Inches(0.02), Inches(0.20))
        tick.fill.solid(); tick.fill.fore_color.rgb = rgb(MUTED); tick.line.fill.background()
        add_text(slide, label, px - 0.23, y + 0.16, 0.46, 0.24, 8, MUTED, align=PP_ALIGN.CENTER)
    marker_x = x + (estimated - 1) / 4 * w
    marker = slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(marker_x - 0.10), Inches(y - 0.38), Inches(0.20), Inches(0.22))
    marker.rotation = 180
    marker.fill.solid(); marker.fill.fore_color.rgb = rgb(RED); marker.line.fill.background()
    add_text(slide, f"{estimated:.2f}", marker_x - 0.3, y - 0.65, 0.6, 0.22, 9, RED, True, PP_ALIGN.CENTER)
    add_text(slide, f"推估介於 {low_label} ～ {high_label}", x, y + 0.52, w, 0.3, 12, TEAL, True, PP_ALIGN.CENTER)


def build_presentation() -> Path:
    result = classify_image(ROOT / "samples" / "sample_mid.png", ROOT / "color_database.json")
    database = json.loads((ROOT / "color_database.json").read_text(encoding="utf-8"))
    standard = next(item for item in database["references"] if item["label"] == result["grade"])
    standard_image = ROOT / "goldenbaseline" / f"preview_{standard['source']}"

    deck = Presentation()
    deck.slide_width = Inches(13.333)
    deck.slide_height = Inches(7.5)
    blank = deck.slide_layouts[6]

    # 1. Cover
    slide = deck.slides.add_slide(blank)
    background = slide.background.fill
    background.solid(); background.fore_color.rgb = rgb(NAVY)
    add_text(slide, "顏色標準品\n辨識系統", 0.75, 1.25, 6.3, 1.8, 32, WHITE, True)
    add_text(slide, "專案需求與結果呈現設計", 0.8, 3.28, 5.8, 0.45, 18, "D9EAF2")
    add_text(slide, "從標準框選、Lab／RGB 量測，到可快速理解的區間結果", 0.82, 3.86, 6.3, 0.7, 12, "AFC9D6")
    add_box(slide, 7.45, 0.65, 5.15, 6.15, fill=WHITE, line=WHITE)
    add_picture_fit(slide, ROOT / "goldenbaseline" / "preview_1-2.png", 7.68, 0.86, 4.7, 5.72)
    add_text(slide, "2026 / 08 / 06", 0.82, 6.75, 2.5, 0.25, 9, "AFC9D6")

    # 2. Requirement focus
    slide = deck.slides.add_slide(blank); add_title(slide, "需求焦點：結果必須在 3 秒內被理解", "使用者不需要理解色彩科學，也能知道樣品落在哪個區間")
    add_card(slide, 0.65, 1.65, 3.85, 4.55, 1, "辨識", "指出最接近的標準群組，以及命中標準圖的上半或下半色塊。", TEAL)
    add_card(slide, 4.74, 1.65, 3.85, 4.55, 2, "定位", "用 1～5 刻度與指標呈現位置，直接說明介於哪兩個群組之間。", CYAN)
    add_card(slide, 8.83, 1.65, 3.85, 4.55, 3, "佐證", "同時顯示樣品、匹配標準圖、RGB／HEX、Lab、Delta E 與信心度。", ORANGE)
    add_footer(slide, 2)

    # 3. Standard creation
    slide = deck.slides.add_slide(blank); add_title(slide, "標準品建立方式", "一張檔名群組圖片，保存上半與下半兩筆獨立標準")
    add_box(slide, 0.55, 1.52, 6.1, 5.35)
    add_picture_fit(slide, ROOT / "goldenbaseline" / "preview_1-2.png", 0.72, 1.68, 5.76, 5.02)
    add_text(slide, "量測規則", 7.08, 1.60, 2.4, 0.38, 18, NAVY, True)
    add_bullet_list(slide, [
        "標準圖按檔名分群：1、1-2、2…5",
        "綠框量上半，橘框量下半",
        "框選座標可由使用者拖曳調整",
        "排除最異常 15% 像素，再取 Lab 中位數",
        "18 個色塊均保存 Lab、RGB、HEX 與 ROI",
    ], 7.05, 2.08, 5.3, 2.75, 15, INK, 10)
    add_box(slide, 7.10, 5.08, 5.15, 1.22, fill="EAF5F9", line="B8DCE9")
    add_text(slide, "關鍵設計", 7.34, 5.29, 1.2, 0.3, 12, TEAL, True)
    add_text(slide, "預覽框只供人工確認；資料庫只讀原始標準圖，避免框線污染顏色。", 8.52, 5.23, 3.45, 0.7, 12, INK)
    add_footer(slide, 3)

    # 4. Pipeline
    slide = deck.slides.add_slide(blank); add_title(slide, "辨識流程", "新樣品是一個色塊，與所有標準圖的上下色塊逐一比對")
    steps = [
        ("01", "選擇樣品照片", "固定拍攝條件"),
        ("02", "取得中央 ROI", "樣品完整覆蓋"),
        ("03", "計算代表色", "Lab 中位數"),
        ("04", "比對 18 色塊", "CIE76 Delta E"),
        ("05", "輸出結果", "群組＋區間＋信心"),
    ]
    for index, (num, title, body) in enumerate(steps):
        x = 0.55 + index * 2.55
        add_box(slide, x, 2.15, 2.18, 2.42, fill=WHITE, line="BFD0D9")
        add_text(slide, num, x + 0.18, 2.34, 0.55, 0.32, 15, CYAN, True)
        add_text(slide, title, x + 0.18, 2.88, 1.82, 0.62, 16, INK, True)
        add_text(slide, body, x + 0.18, 3.64, 1.82, 0.5, 11, MUTED)
        if index < len(steps) - 1:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.21), Inches(3.04), Inches(0.30), Inches(0.42))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = rgb(CYAN); arrow.line.fill.background()
    add_box(slide, 1.27, 5.28, 10.78, 0.92, fill="FFF5E7", line="F5D8A7")
    add_text(slide, "辨識結果不是單一標籤：必須同時回答『最接近誰、位於哪裡、差多少、是否可信』。", 1.55, 5.55, 10.25, 0.32, 15, "8A5B12", True, PP_ALIGN.CENTER)
    add_footer(slide, 4)

    # 5. Result information hierarchy
    slide = deck.slides.add_slide(blank); add_title(slide, "結果呈現必須回答 5 件事", "由最重要的判斷開始，再提供顏色數值與證據")
    items = [
        ("A", "最接近哪個群組？", "大字顯示 3-4", TEAL),
        ("B", "命中哪個色塊？", "上半／下半", CYAN),
        ("C", "目前落在哪個區間？", "刻度與推估指標", ORANGE),
        ("D", "樣品與標準差多少？", "RGB、HEX、Lab、Delta E", GREEN),
        ("E", "是否需要重拍？", "高／中／低信心", RED),
    ]
    for index, (letter, title, body, accent) in enumerate(items):
        row = index // 3; col = index % 3
        if index >= 3:
            x = 2.65 + (index - 3) * 4.15
        else:
            x = 0.62 + col * 4.17
        y = 1.65 + row * 2.38
        add_box(slide, x, y, 3.75, 1.85)
        add_text(slide, letter, x + 0.22, y + 0.22, 0.48, 0.45, 18, accent, True, PP_ALIGN.CENTER)
        add_text(slide, title, x + 0.78, y + 0.22, 2.72, 0.52, 15, INK, True)
        add_text(slide, body, x + 0.25, y + 0.98, 3.2, 0.45, 12, MUTED)
    add_footer(slide, 5)

    # 6. Three-column result layout
    slide = deck.slides.add_slide(blank); add_title(slide, "結果頁資訊架構", "樣品、判斷、標準證據同時出現在一個畫面")
    add_box(slide, 0.45, 1.48, 5.0, 5.28)
    add_text(slide, "待測樣品", 0.70, 1.70, 1.5, 0.3, 14, INK, True)
    add_picture_fit(slide, ROOT / "samples" / "sample_mid.png", 0.72, 2.05, 4.46, 4.38)
    add_box(slide, 5.66, 1.48, 2.76, 5.28)
    add_text(slide, "判斷結果", 5.91, 1.70, 1.4, 0.3, 14, INK, True)
    add_text(slide, result["grade"], 5.93, 2.12, 1.6, 0.62, 30, TEAL, True)
    add_text(slide, f"{result['block_position_name']}色塊", 5.95, 2.70, 1.5, 0.3, 14, TEAL, True)
    add_box(slide, 5.95, 3.12, 1.37, 0.48, fill=result["standard_hex"].lstrip("#"), line="AEBBC3")
    add_text(slide, result["standard_hex"], 5.95, 3.23, 1.37, 0.22, 10, WHITE, True, PP_ALIGN.CENTER)
    add_scale(slide, 5.90, 4.15, 2.22, result["scale"]["estimated_value"], result["scale"]["lower_label"], result["scale"]["upper_label"])
    add_text(slide, f"Delta E {result['delta_e']:.2f}\n信心度：{result['confidence']}", 5.95, 5.42, 2.0, 0.7, 12, MUTED)
    add_box(slide, 8.63, 1.48, 4.25, 5.28)
    add_text(slide, "匹配標準圖片", 8.88, 1.70, 1.8, 0.3, 14, INK, True)
    add_text(slide, f"群組 {result['match_label']}", 8.88, 2.05, 2.8, 0.3, 12, TEAL, True)
    add_picture_fit(slide, standard_image, 8.86, 2.42, 3.78, 3.9)
    add_footer(slide, 6)

    # 7. Example
    slide = deck.slides.add_slide(blank); add_title(slide, "實際判斷案例", "同一筆結果同時提供位置、數值與可信度")
    add_box(slide, 0.60, 1.55, 4.15, 4.95)
    add_picture_fit(slide, ROOT / "samples" / "sample_mid.png", 0.78, 1.74, 3.8, 4.55)
    add_box(slide, 5.02, 1.55, 7.65, 4.95)
    add_text(slide, f"最接近：{result['match_label']}", 5.38, 1.93, 3.5, 0.5, 23, TEAL, True)
    add_scale(slide, 5.40, 2.90, 6.68, result["scale"]["estimated_value"], result["scale"]["lower_label"], result["scale"]["upper_label"])
    metrics = [
        ("樣品 RGB", f"{tuple(result['sample_rgb'])}  {result['sample_hex']}"),
        ("標準 RGB", f"{tuple(result['standard_rgb'])}  {result['standard_hex']}"),
        ("色差", f"Delta E {result['delta_e']:.2f}"),
        ("信心度", result["confidence"].upper()),
    ]
    for index, (label, value) in enumerate(metrics):
        x = 5.40 + (index % 2) * 3.35; y = 4.17 + (index // 2) * 0.90
        add_text(slide, label, x, y, 1.15, 0.24, 10, MUTED, True)
        add_text(slide, value, x, y + 0.28, 2.9, 0.35, 14, INK, True)
    add_text(slide, "低信心表示多個標準色塊距離相近；此時介面不只給答案，也提醒需要重新拍攝或人工複核。", 5.40, 5.97, 6.55, 0.42, 12, RED, True)
    add_footer(slide, 7)

    # 8. Confidence and limits
    slide = deck.slides.add_slide(blank); add_title(slide, "信心度與使用限制", "系統要明確區分『照片判斷』與『實驗室色彩量測』")
    add_card(slide, 0.60, 1.62, 3.92, 3.95, "H", "高信心", "第一名與第二名差距 ≥ 2.0 Delta E。結果較明確，可直接採用。", GREEN)
    add_card(slide, 4.70, 1.62, 3.92, 3.95, "M", "中信心", "差距介於 0.7～2.0。接近另一群組，需要留意區間位置。", ORANGE)
    add_card(slide, 8.80, 1.62, 3.92, 3.95, "L", "低信心", "差距 < 0.7。多個標準接近，建議重拍或人工複核。", RED)
    add_box(slide, 1.15, 5.88, 11.05, 0.65, fill="FFF0EE", line="F2B9AF")
    add_text(slide, "RGB 會受燈光、曝光與白平衡影響；若要主張絕對色準，必須加入灰卡／ColorChecker 與固定拍攝條件。", 1.42, 6.08, 10.55, 0.28, 12, "8E3324", True, PP_ALIGN.CENTER)
    add_footer(slide, 8)

    # 9. Acceptance
    slide = deck.slides.add_slide(blank); add_title(slide, "驗收標準與下一步", "以結果可理解性、可追溯性與重複性作為專案成功條件")
    add_text(slide, "結果呈現驗收", 0.72, 1.56, 2.5, 0.38, 18, NAVY, True)
    add_bullet_list(slide, [
        "3 秒內看懂群組與上／下色塊",
        "刻度清楚標示所在區間",
        "樣品與標準圖可同畫面核對",
        "RGB／HEX／Lab／Delta E 完整可追溯",
        "低信心時提出重拍或人工複核提醒",
    ], 0.70, 2.07, 5.65, 3.55, 15, INK, 12)
    add_text(slide, "建議下一步", 6.95, 1.56, 2.5, 0.38, 18, NAVY, True)
    add_bullet_list(slide, [
        "每個群組增加多張標準照片，建立真實容許範圍",
        "固定相機、燈源、曝光與白平衡",
        "用已知樣品進行盲測，確認分群正確率",
        "依現場誤判成本調整信心度門檻",
        "評估導入灰卡校正，提升跨批次一致性",
    ], 6.93, 2.07, 5.65, 3.55, 15, INK, 12)
    add_box(slide, 2.20, 6.05, 8.92, 0.60, fill="EAF5F9", line="B8DCE9")
    add_text(slide, "核心目標：讓結果不只是『一個數字』，而是可以被理解、比較與追溯的判斷。", 2.42, 6.22, 8.48, 0.25, 13, TEAL, True, PP_ALIGN.CENTER)
    add_footer(slide, 9)

    deck.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build_presentation())
