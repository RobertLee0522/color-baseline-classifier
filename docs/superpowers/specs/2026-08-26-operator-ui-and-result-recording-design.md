# 現場操作介面與辨識結果保存 — 設計文件

日期：2026-08-26

## 背景與目標

現有的 [color_ui.py](../../../color_ui.py) 是給工程師使用的分析工具，畫面上同時顯示 ΔE00、Lab、RGB、信心度、色差刻度等大量技術資訊，且每次辨識結果不會被保存，重複測試會互相覆蓋（或根本沒有存檔機制）。

現場作業員實際需要的只有三件事：這次測起來是第幾級、合不合格、需不需要處理。他們不需要理解色差演算法或任何數值。同時，每一次測試的完整細節（原圖、辨識框、原始數值、使用的參數等）需要被獨立保存下來，供工程師事後分析、追蹤、除錯，且不能因為重複用同一個檔名測試而覆蓋掉之前的紀錄。

本設計新增一支現場專用的簡易操作介面，並在共用的辨識邏輯上加一層「等級／合格」判定與結果保存機制，同時完全不影響現有工程師畫面的行為。

## 架構總覽

```
color_classifier.py   既有辨識邏輯（classify_image 等），新增 grade_summary()
grade_config.json     新增：合格等級範圍與等級顯示名稱（工程師可直接編輯）
result_recorder.py    新增：把一次辨識的完整資訊寫成一個獨立資料夾
operator_ui.py        新增：現場人員用的簡易視窗
start_operator_ui.bat 新增：現場一鍵啟動捷徑
color_ui.py           不變，繼續給工程師用
```

`operator_ui.py` 和 `color_ui.py` 都呼叫同一份 `color_classifier.classify_image()`，兩邊看到的判定邏輯保證一致；差別只在於「顯示什麼」與「有沒有保存功能」。

## 元件設計

### 1. `grade_config.json`（新增，專案根目錄）

工程師可直接編輯的設定檔，決定「等級 1～5 分別合不合格」與「等級要顯示什麼名稱」。找不到檔案時使用內建預設值，不會報錯中斷。

```json
{
  "pass_min_level": 1,
  "pass_max_level": 3,
  "level_names": {
    "1": "優良",
    "2": "正常",
    "3": "普通",
    "4": "品質較差",
    "5": "不良"
  }
}
```

### 2. `color_classifier.py`：新增 `grade_summary()`

```python
def grade_summary(scale: dict, grade_config: dict) -> dict:
    """Turn the continuous 1.0-5.0 estimate into an operator-facing level and pass/fail."""
```

- 輸入 `classify_image()` 回傳值裡的 `scale["estimated_value"]`（連續值 1.0～5.0）。
- 四捨五入（round-half-up）夾到整數 1～5，作為「第 X 級」。
- 依 `grade_config["level_names"]` 查出等級名稱。
- 依 `grade_config["pass_min_level"]` / `pass_max_level"` 判斷合格／不合格。
- 回傳 `{"level": int, "level_name": str, "pass": bool}`。

這個函式是本設計唯一會被 `color_ui.py` 和 `operator_ui.py` 共用的新邏輯，不改動 `classify_image()` 既有行為與回傳格式。

### 3. `result_recorder.py`（新增模組）

```python
def save_classification_record(
    image_path: Path,
    image: np.ndarray,
    result: dict,       # classify_image() 的完整回傳值
    grade_info: dict,   # grade_summary() 的回傳值
    grade_config: dict, # 當下使用的 grade_config 內容，一併存進去做追蹤
    output_root: Path = APP_DIR / "test_records",
) -> Path:
```

**資料夾命名**：`{原始檔名主體}_{yyyyMMdd_HHMMSS}`，例如 `ABC_20260826_095201`。若同一秒內重複保存造成資料夾已存在（極端情況），自動加 `_2`、`_3`… 後綴，保證絕不覆蓋既有紀錄。

**每個資料夾內容**：

| 檔案 | 內容 |
|---|---|
| `original.<原副檔名>` | 原始照片的完整複本 |
| `annotated.png` | 畫好 A／B（及可能的標準 S）量測框的辨識後影像；框線繪製邏輯從 [color_ui.py:291-320](../../../color_ui.py) 的 `show_preview()` 抽出為共用函式，兩邊共用同一份繪圖邏輯 |
| `result.json` | 完整原始數值（`classify_image()` 整包回傳：grade、ΔE00、Lab、RGB、confidence、nearest 等）＋ 現場判定（`grade_info`：等級、等級名稱、合格與否）＋ 使用的參數（資料庫路徑、ROI 來源手動/自動、當下 `grade_config` 內容）＋ 保存時間（ISO 時間戳） |
| `summary.txt` | 給工程師快速掃過的純文字摘要，不需要另外解析 JSON |

### 4. `operator_ui.py`（新增，現場操作介面）

單一 tkinter 視窗，流程：**選擇照片 → 自動立即辨識 → 看分級結果 → 保存結果**。

**畫面配置**：
- 頂部：大按鈕「選擇照片」
- 中段：小張照片縮圖（含辨識框），讓操作員能確認拍到正確的樣品，視覺上明顯次要
- 正中央、佔最大版面：
  - 超大字「第 X 級｜{等級名稱}」（60～80pt）
  - 正下方大字「✓ 合格」／「✗ 不合格」，整塊背景綠／紅，直接對應 `grade_info["pass"]`
  - 必要時一行橘字提示：僅在 `confidence == "low"`、`weak_boundary`、`out_of_range` 任一為真時顯示「⚠ 建議重新拍攝確認」；平時完全不顯示
- 底部：大按鈕「保存結果」，辨識前呈現灰階不可按，辨識成功後才亮起，按下後呼叫 `save_classification_record()` 並用簡短訊息確認「已保存」

**辨識失敗時**（`classify_image()` 拋出例外，例如兩色塊沒抓到）：
- 不顯示等級／合格區塊，改成清楚的紅色提示：「⚠ 無法辨識，請確認拍照方式後重新拍攝」
- 不曝露原始英文例外訊息
- 「保存結果」按鈕維持不可按（沒有結果可存）

**database 準備邏輯**（是否需要自動重建 `color_database.json`）沿用 [color_ui.py](../../../color_ui.py) 現有的 `standard_source_files()` / `database_needs_rebuild()`，直接從 `color_ui` import，不重複實作。

### 5. `start_operator_ui.bat`（新增）

比照現有 [start_color_ui.bat](../../../start_color_ui.bat) 的環境檢查邏輯，改成啟動 `operator_ui.py`。

## 資料流

```
操作員選擇照片
  → classify_image(image_path, DATABASE_PATH)          [既有邏輯，不變]
  → grade_summary(result["scale"], grade_config)         [新增]
  → 畫面顯示大字等級／合格／必要提示
  → 操作員按「保存結果」
  → save_classification_record(...)                      [新增]
      → test_records/{檔名}_{時間戳}/ 建資料夾（防重複覆蓋）
      → 複製原圖、輸出標註圖、寫 result.json、寫 summary.txt
```

## 錯誤處理

- `classify_image()` 拋出的例外（含「Sample photo must show two colour blocks like the reference cards」這類技術訊息）在 `operator_ui.py` 一律轉譯成同一句友善提示，不把原始例外文字顯示給操作員。
- 資料庫不存在或無法建立時，顯示「目前無法辨識，請聯絡工程人員」，不假裝有結果。
- 保存資料夾寫入失敗（例如磁碟權限問題）時彈出簡短錯誤訊息，不讓程式無聲失敗。

## 不在本次範圍內

- 不修改 `classify_image()` 的既有回傳格式或判斷邏輯本身。
- 不在 `operator_ui.py` 提供手動調整 ROI／校準標準品等工程功能，這些維持只在 `color_ui.py`。
- 失敗（辨識不出來）的嘗試不會寫入 `test_records/`，因為沒有結果可保存；只有成功辨識後才有「保存結果」可按。
