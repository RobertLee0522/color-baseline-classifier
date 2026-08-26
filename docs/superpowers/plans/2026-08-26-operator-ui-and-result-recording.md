# 現場操作介面與辨識結果保存 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a factory-floor-simple operator UI (`operator_ui.py`) that shows only the grade level, pass/fail, and a save button, backed by a new result-recording system that writes every classification run to its own never-overwritten folder — without changing any behaviour of the existing engineer tool `color_ui.py`.

**Architecture:** Two small pieces of shared, pure logic go into `color_classifier.py` (grade rounding/pass-fail, a hint sentence, and the shared box-drawing function). A new `result_recorder.py` module turns one classification result into a self-contained folder on disk. A new `operator_ui.py` script wires these together into a minimal Tkinter window. `color_ui.py` gets two small internal refactors (reuse the shared drawing function; expose its database-loading logic as top-level functions) so `operator_ui.py` can reuse them without duplicating code — its own behaviour and output do not change.

**Tech Stack:** Python 3.9+, OpenCV (`cv2`), NumPy, Pillow (`PIL`), Tkinter, stdlib `unittest` for tests (no third-party test framework is installed in this project).

## Global Constraints

- Do not change `classify_image()`'s existing return shape or grading logic (spec: "不修改 classify_image() 的既有回傳格式或判斷邏輯本身").
- `operator_ui.py` never exposes raw exception text or ΔE/Lab/RGB numbers to the user — only level, name, pass/fail, and a single optional hint line.
- `operator_ui.py` provides no manual ROI adjustment or calibration — that stays exclusive to `color_ui.py`.
- A save must never overwrite an earlier saved record, even when triggered twice for the same source filename.
- Every new pure-logic function (not the Tkinter widgets themselves) must have a passing `unittest` test written before its implementation.
- Run all test commands from the repository root: `C:\Users\54-0461100-01\Desktop\img_process\115\color diffrient`.
- Use the project's existing Python environment (the one `start_color_ui.bat` finds) to run anything that imports `cv2`/`numpy`/`PIL`. On this machine that is `C:\Users\54-0461100-01\anaconda3\python.exe`; the plan below writes commands as plain `python`, matching `start_color_ui.bat`'s own convention — if your shell's `python` doesn't resolve to an environment with `cv2` installed, substitute the full Anaconda path.

---

## File Structure

```
color_classifier.py     Modify: add render_annotated_preview(), DEFAULT_GRADE_CONFIG,
                         load_grade_config(), grade_summary(), operator_hint()
color_ui.py              Modify: reuse render_annotated_preview() in show_preview();
                         expose rebuild_colour_database() / load_or_build_database()
                         as top-level functions (no behaviour change)
result_recorder.py       Create: save_classification_record(), _unique_folder()
operator_ui.py           Create: OperatorApp (Tkinter HMI window), main()
grade_config.json        Create: default pass range + level display names
start_operator_ui.bat    Create: launcher mirroring start_color_ui.bat
.gitignore               Modify: ignore test_records/ and start_operator_ui.bat
README.md                Modify: document the operator UI and grade_config.json
tests/test_grading.py               Create
tests/test_render_annotated_preview.py  Create
tests/test_result_recorder.py       Create
```

---

### Task 1: Shared annotation drawing function

**Files:**
- Modify: `color_classifier.py` (insert after `save_band_preview`, which currently ends at line 787 with `return output`, before `def detect_bands(args: argparse.Namespace) -> int:` at line 790)
- Test: `tests/test_render_annotated_preview.py`

**Interfaces:**
- Produces: `render_annotated_preview(image: np.ndarray, result: dict) -> np.ndarray` — takes a BGR image and a `classify_image()`-shaped result dict (needs only `result["blocks"]`, each `{"position": str, "roi": (x1, y1, x2, y2)}`, and optionally `result["band_comparison"]["standard_reference"]["block"]`), returns a **new** annotated BGR image (input is not mutated).

- [ ] **Step 1: Create the tests directory and write the failing test**

Create `tests/test_render_annotated_preview.py`:

```python
import unittest

import numpy as np

from color_classifier import render_annotated_preview


class RenderAnnotatedPreviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 200, 3), dtype=np.uint8)
        self.result = {
            "blocks": [
                {"position": "upper", "roi": (0.05, 0.05, 0.35, 0.35)},
                {"position": "lower", "roi": (0.55, 0.55, 0.9, 0.9)},
            ],
            "band_comparison": {},
        }

    def test_draws_upper_block_in_green(self):
        canvas = render_annotated_preview(self.image, self.result)
        self.assertEqual(tuple(canvas[10, 10]), (106, 184, 32))

    def test_draws_lower_block_in_orange(self):
        canvas = render_annotated_preview(self.image, self.result)
        self.assertEqual(tuple(canvas[110, 110]), (39, 139, 229))

    def test_draws_standard_reference_when_present(self):
        self.result["band_comparison"] = {
            "standard_reference": {"block": {"position": "standard", "roi": (0.6, 0.05, 0.95, 0.15)}}
        }
        canvas = render_annotated_preview(self.image, self.result)
        self.assertEqual(tuple(canvas[10, 120]), (240, 123, 63))

    def test_does_not_mutate_the_input_image(self):
        original = self.image.copy()
        render_annotated_preview(self.image, self.result)
        self.assertTrue(np.array_equal(self.image, original))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

Run:
```bash
python -m unittest tests.test_render_annotated_preview -v
```
Expected: `ImportError: cannot import name 'render_annotated_preview'` (or similar).

- [ ] **Step 3: Implement `render_annotated_preview()` in `color_classifier.py`**

Insert this new function directly after `save_band_preview` (after the line `return output`, before the blank lines that precede `def detect_bands(...)`):

```python
def render_annotated_preview(image: np.ndarray, result: dict) -> np.ndarray:
    """Draw the measured A/B blocks (and the standard S reference, if present) on a copy of the sample photo.

    Shared by the engineer UI, the operator UI, and the result recorder so
    every displayed or saved annotation comes from the same drawing code.
    """
    canvas = image.copy()
    height, width = canvas.shape[:2]
    colours = {"upper": (106, 184, 32), "lower": (39, 139, 229), "standard": (240, 123, 63)}
    thickness = max(4, min(width, height) // 160)
    standard_reference = result.get("band_comparison", {}).get("standard_reference")
    blocks = list(result["blocks"])
    if standard_reference:
        blocks = blocks + [standard_reference["block"]]
    for block in blocks:
        x1, y1, x2, y2 = block["roi"]
        colour = colours.get(block["position"], (106, 184, 32))
        cv2.rectangle(
            canvas,
            (round(x1 * width), round(y1 * height)),
            (round(x2 * width), round(y2 * height)),
            colour,
            thickness,
        )
    return canvas
```

- [ ] **Step 4: Run the test to verify it passes**

Run:
```bash
python -m unittest tests.test_render_annotated_preview -v
```
Expected: `OK` (4 tests passed).

- [ ] **Step 5: Commit**

```bash
git add color_classifier.py tests/test_render_annotated_preview.py
git commit -m "feat: add shared render_annotated_preview() drawing helper

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 2: Grade rounding, pass/fail, and operator hint

**Files:**
- Modify: `color_classifier.py` (insert after `ROI_CONFIG_FILENAME = "roi_config.json"` at line 24 for the constant; insert after `classify_image()`'s closing `}` at line 1004, before `def classify(args: argparse.Namespace) -> int:` at line 1007, for the three functions)
- Test: `tests/test_grading.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces:
  - `DEFAULT_GRADE_CONFIG: dict` — module constant, shape `{"pass_min_level": int, "pass_max_level": int, "level_names": {"1".."5": str}}`.
  - `load_grade_config(path: Path) -> dict` — same shape, merged with file contents if present and valid.
  - `grade_summary(scale: dict, grade_config: dict) -> dict` — takes `result["scale"]` (needs only `scale["estimated_value"]`, a float 1.0-5.0) and a grade config; returns `{"level": int, "level_name": str, "pass": bool}`.
  - `operator_hint(result: dict) -> str | None` — takes a full `classify_image()` result (needs `confidence`, `weak_boundary`, `out_of_range`); returns a warning sentence or `None`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_grading.py`:

```python
import tempfile
import unittest
from pathlib import Path

from color_classifier import DEFAULT_GRADE_CONFIG, grade_summary, load_grade_config, operator_hint


class GradeSummaryTests(unittest.TestCase):
    def setUp(self):
        self.config = load_grade_config(Path("does_not_exist.json"))

    def test_rounds_half_up_not_banker_style(self):
        info = grade_summary({"estimated_value": 2.5}, self.config)
        self.assertEqual(info["level"], 3)

    def test_rounds_down_below_half(self):
        info = grade_summary({"estimated_value": 1.49}, self.config)
        self.assertEqual(info["level"], 1)

    def test_clamps_to_five(self):
        info = grade_summary({"estimated_value": 6.0}, self.config)
        self.assertEqual(info["level"], 5)

    def test_clamps_to_one(self):
        info = grade_summary({"estimated_value": -3.0}, self.config)
        self.assertEqual(info["level"], 1)

    def test_default_pass_range_is_one_to_three(self):
        self.assertTrue(grade_summary({"estimated_value": 3.0}, self.config)["pass"])
        self.assertFalse(grade_summary({"estimated_value": 4.0}, self.config)["pass"])

    def test_level_name_from_config(self):
        info = grade_summary({"estimated_value": 2.0}, self.config)
        self.assertEqual(info["level_name"], "正常")


class LoadGradeConfigTests(unittest.TestCase):
    def test_missing_file_returns_defaults(self):
        config = load_grade_config(Path("does_not_exist.json"))
        self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_missing_file_returns_independent_copy(self):
        config = load_grade_config(Path("does_not_exist.json"))
        config["pass_max_level"] = 99
        self.assertEqual(DEFAULT_GRADE_CONFIG["pass_max_level"], 3)

    def test_partial_override_merges_with_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('{"pass_max_level": 4, "level_names": {"4": "注意"}}', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config["pass_max_level"], 4)
            self.assertEqual(config["pass_min_level"], 1)
            self.assertEqual(config["level_names"]["4"], "注意")
            self.assertEqual(config["level_names"]["1"], "優良")

    def test_malformed_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text("{not valid json", encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)


class OperatorHintTests(unittest.TestCase):
    def _result(self, **overrides):
        base = {"confidence": "high", "weak_boundary": False, "out_of_range": None}
        base.update(overrides)
        return base

    def test_clean_result_has_no_hint(self):
        self.assertIsNone(operator_hint(self._result()))

    def test_low_confidence_has_hint(self):
        self.assertIsNotNone(operator_hint(self._result(confidence="low")))

    def test_weak_boundary_has_hint(self):
        self.assertIsNotNone(operator_hint(self._result(weak_boundary=True)))

    def test_out_of_range_has_hint(self):
        self.assertIsNotNone(operator_hint(self._result(out_of_range="above")))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:
```bash
python -m unittest tests.test_grading -v
```
Expected: `ImportError` — `DEFAULT_GRADE_CONFIG`, `grade_summary`, `load_grade_config`, `operator_hint` don't exist yet.

- [ ] **Step 3: Add `DEFAULT_GRADE_CONFIG` constant**

Insert directly after line 24 (`ROI_CONFIG_FILENAME = "roi_config.json"`):

```python
DEFAULT_GRADE_CONFIG: dict = {
    "pass_min_level": 1,
    "pass_max_level": 3,
    "level_names": {
        "1": "優良",
        "2": "正常",
        "3": "普通",
        "4": "品質較差",
        "5": "不良",
    },
}
```

- [ ] **Step 4: Add `load_grade_config()`, `grade_summary()`, `operator_hint()`**

Insert directly after `classify_image()`'s closing `}` (after the line that ends with `"band_comparison": band_comparison,` and the following `}`), before `def classify(args: argparse.Namespace) -> int:`:

```python
def load_grade_config(path: Path) -> dict:
    """Load the operator-facing grade config, falling back to defaults if missing or broken."""
    config = json.loads(json.dumps(DEFAULT_GRADE_CONFIG))  # deep copy; never mutate the default
    if not path.exists():
        return config
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return config
    for key in ("pass_min_level", "pass_max_level"):
        if key in data:
            config[key] = data[key]
    if isinstance(data.get("level_names"), dict):
        config["level_names"].update(data["level_names"])
    return config


def grade_summary(scale: dict, grade_config: dict) -> dict:
    """Turn the continuous 1.0-5.0 grade estimate into an operator-facing level and pass/fail.

    Rounds half up (2.5 -> 3), not Python's banker's rounding, so the level an
    operator sees matches what the number itself would suggest.
    """
    level = min(5, max(1, int(float(scale["estimated_value"]) + 0.5)))
    level_name = grade_config["level_names"].get(str(level), f"第{level}級")
    passed = grade_config["pass_min_level"] <= level <= grade_config["pass_max_level"]
    return {"level": level, "level_name": level_name, "pass": passed}


def operator_hint(result: dict) -> str | None:
    """One-line warning for the operator screen; None when the result is clean."""
    if result["confidence"] == "low" or result["weak_boundary"] or result["out_of_range"]:
        return "建議重新拍攝確認"
    return None
```

- [ ] **Step 5: Run the tests to verify they pass**

Run:
```bash
python -m unittest tests.test_grading -v
```
Expected: `OK` (14 tests passed).

- [ ] **Step 6: Commit**

```bash
git add color_classifier.py tests/test_grading.py
git commit -m "feat: add grade_summary/load_grade_config/operator_hint for the operator UI

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 3: Refactor `color_ui.py` to expose shared helpers

No new user-facing behaviour. This prepares `color_ui.py` so `operator_ui.py` (Task 6) can reuse its database-loading logic and so both UIs share one drawing implementation. Tested by manual regression since this project has no GUI test harness.

**Files:**
- Modify: `color_ui.py`

**Interfaces:**
- Consumes: `render_annotated_preview` from Task 1 (`color_classifier.py`).
- Produces (new top-level functions in `color_ui.py`, importable by `operator_ui.py` in Task 6):
  - `rebuild_colour_database() -> None`
  - `load_or_build_database() -> dict | None` — raises `OSError`/`ValueError`/`json.JSONDecodeError` on failure (same exceptions `ensure_database()` used to catch); does not itself show a message box.

- [ ] **Step 1: Add `render_annotated_preview` to the color_classifier import**

In `color_ui.py`, change:

```python
from color_classifier import (
    DEFAULT_ROI,
    GRADE_LABEL_PATTERN,
    IMAGE_SUFFIXES,
    ROI_CONFIG_FILENAME,
    build_database,
    classify_image,
)
```

to:

```python
from color_classifier import (
    DEFAULT_ROI,
    GRADE_LABEL_PATTERN,
    IMAGE_SUFFIXES,
    ROI_CONFIG_FILENAME,
    build_database,
    classify_image,
    render_annotated_preview,
)
```

- [ ] **Step 2: Extract `rebuild_colour_database()` and `load_or_build_database()` as top-level functions**

Add these two functions directly after `database_needs_rebuild()` (after its closing line `return any(path.stat().st_mtime_ns > database_time for path in sources)`), before `class ColourGradeApp(tk.Tk):`:

```python
def rebuild_colour_database() -> None:
    build_database(argparse.Namespace(
        references=str(REFERENCE_DIR), database=str(DATABASE_PATH), roi=DEFAULT_ROI
    ))


def load_or_build_database() -> dict | None:
    """Load the colour database, rebuilding it first if the standards changed."""
    database = None
    if DATABASE_PATH.exists():
        database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
    if database_needs_rebuild(database):
        rebuild_colour_database()
        database = json.loads(DATABASE_PATH.read_text(encoding="utf-8"))
    return database
```

- [ ] **Step 3: Update `ColourGradeApp.ensure_database` and `.build_database` to use them**

Replace:

```python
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
```

with:

```python
    def ensure_database(self) -> dict | None:
        try:
            return load_or_build_database()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("無法建立資料庫", str(exc))
            return None

    def build_database(self) -> None:
        rebuild_colour_database()
```

- [ ] **Step 4: Replace `show_preview`'s manual drawing with `render_annotated_preview`**

Replace the whole method body:

```python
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
```

with:

```python
    def show_preview(self, path: Path, result: dict | None = None) -> None:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("無法讀取此圖片")
        standard_reference = result.get("band_comparison", {}).get("standard_reference") if result else None
        if result and result.get("blocks"):
            canvas = render_annotated_preview(image, result)
        else:
            canvas = image.copy()
            height, width = canvas.shape[:2]
            x1, y1, x2, y2 = self.database["roi"]
            cv2.rectangle(
                canvas,
                (round(x1 * width), round(y1 * height)),
                (round(x2 * width), round(y2 * height)),
                (106, 184, 32),
                max(3, min(width, height) // 180),
            )
        preview = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        preview.thumbnail((610, 545), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")
        caption = "綠框：樣品上半量測區域（A 區）　橘框：樣品下半量測區域（B 區）"
        if standard_reference:
            caption += "　藍框：標準 S 區"
        self.preview_caption_label.configure(text=caption)
```

- [ ] **Step 5: Manual regression check**

Run:
```bash
python color_ui.py
```
- Click "選擇樣品照片" and pick any sample photo (e.g. one under `samples/` or `goldenbaseline/`).
- Confirm: the preview still shows a green box (A/upper), an orange box (B/lower), and — if the result includes a standard-S comparison — a blue box, in the same positions as before this task. Confirm grade, ΔE, and all other panels still populate normally.
- Close the window.

Expected: visually identical to before the refactor; no traceback in the terminal.

- [ ] **Step 6: Commit**

```bash
git add color_ui.py
git commit -m "refactor: extract shared database-loading and drawing helpers in color_ui.py

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 4: Default `grade_config.json`

**Files:**
- Create: `grade_config.json`

**Interfaces:**
- Consumes: none.
- Produces: a file at the project root matching `color_classifier.DEFAULT_GRADE_CONFIG`'s shape exactly, so `load_grade_config(GRADE_CONFIG_PATH)` in Task 6 returns these exact values (editable later by an engineer without touching code).

- [ ] **Step 1: Create the file**

Create `grade_config.json`:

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

- [ ] **Step 2: Verify it loads correctly**

Run:
```bash
python -c "from pathlib import Path; from color_classifier import load_grade_config; print(load_grade_config(Path('grade_config.json')))"
```
Expected: prints a dict with `'pass_min_level': 1, 'pass_max_level': 3` and the five level names, with no exception.

- [ ] **Step 3: Commit**

```bash
git add grade_config.json
git commit -m "feat: add default grade_config.json for the operator UI

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 5: `result_recorder.py` — save one run to its own folder

**Files:**
- Create: `result_recorder.py`
- Test: `tests/test_result_recorder.py`
- Modify: `.gitignore` (ignore the runtime `test_records/` output folder)

**Interfaces:**
- Consumes: `read_image`, `write_image`, `render_annotated_preview` from `color_classifier.py` (Task 1 and pre-existing).
- Produces:
  - `_unique_folder(root: Path, base_name: str) -> Path` — returns the first `root/base_name` (or `root/base_name_2`, `_3`, ...) that does not yet exist. Does not create it.
  - `save_classification_record(image_path: Path, result: dict, grade_info: dict, grade_config: dict, database_path: Path, roi_source: str, output_root: Path) -> Path` — writes `original.<ext>`, `annotated.png`, `result.json`, `summary.txt` into a new folder under `output_root` and returns that folder's `Path`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_result_recorder.py`:

```python
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from color_classifier import write_image
from result_recorder import _unique_folder, save_classification_record


class UniqueFolderTests(unittest.TestCase):
    def test_returns_base_name_when_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = _unique_folder(root, "ABC_20260826_095201")
            self.assertEqual(folder, root / "ABC_20260826_095201")

    def test_adds_suffix_when_taken(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ABC_20260826_095201").mkdir()
            folder = _unique_folder(root, "ABC_20260826_095201")
            self.assertEqual(folder, root / "ABC_20260826_095201_2")

    def test_keeps_incrementing_past_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ABC_1").mkdir()
            (root / "ABC_1_2").mkdir()
            folder = _unique_folder(root, "ABC_1")
            self.assertEqual(folder, root / "ABC_1_3")


class SaveClassificationRecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.image_path = root / "ABC.png"
        write_image(self.image_path, np.zeros((40, 60, 3), dtype=np.uint8))
        self.output_root = root / "test_records"
        self.result = {
            "grade": "1-2",
            "sample_delta_e": 1.85,
            "standard_delta_e": 1.8,
            "confidence": "high",
            "weak_boundary": False,
            "out_of_range": None,
            "blocks": [
                {"position": "upper", "roi": (0.1, 0.1, 0.4, 0.4)},
                {"position": "lower", "roi": (0.6, 0.6, 0.9, 0.9)},
            ],
            "band_comparison": {},
        }
        self.grade_info = {"level": 2, "level_name": "正常", "pass": True}
        self.grade_config = {"pass_min_level": 1, "pass_max_level": 3, "level_names": {"2": "正常"}}
        self.database_path = root / "color_database.json"

    def _save(self):
        return save_classification_record(
            self.image_path, self.result, self.grade_info, self.grade_config,
            self.database_path, "automatic", self.output_root,
        )

    def test_creates_all_expected_files(self):
        folder = self._save()
        self.assertTrue((folder / "original.png").exists())
        self.assertTrue((folder / "annotated.png").exists())
        self.assertTrue((folder / "result.json").exists())
        self.assertTrue((folder / "summary.txt").exists())

    def test_original_copy_matches_source_bytes(self):
        folder = self._save()
        self.assertEqual((folder / "original.png").read_bytes(), self.image_path.read_bytes())

    def test_result_json_has_expected_shape(self):
        folder = self._save()
        record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(record["source_image"], "ABC.png")
        self.assertEqual(record["roi_source"], "automatic")
        self.assertEqual(record["operator_view"], self.grade_info)
        self.assertEqual(record["classification"]["grade"], "1-2")
        self.assertIn("saved_at", record)

    def test_summary_mentions_level_and_pass(self):
        folder = self._save()
        summary = (folder / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("第 2 級", summary)
        self.assertIn("正常", summary)
        self.assertIn("合格：是", summary)

    def test_repeated_save_does_not_overwrite(self):
        folder_one = self._save()
        folder_two = self._save()
        self.assertNotEqual(folder_one, folder_two)
        self.assertTrue(folder_one.exists())
        self.assertTrue(folder_two.exists())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:
```bash
python -m unittest tests.test_result_recorder -v
```
Expected: `ModuleNotFoundError: No module named 'result_recorder'`.

- [ ] **Step 3: Implement `result_recorder.py`**

Create `result_recorder.py`:

```python
#!/usr/bin/env python3
"""Persist one classification result as a self-contained, never-overwritten folder."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from color_classifier import read_image, render_annotated_preview, write_image


def _unique_folder(root: Path, base_name: str) -> Path:
    """Return the first `root/base_name[_N]` that does not exist yet."""
    candidate = root / base_name
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = root / f"{base_name}_{suffix}"
    return candidate


def save_classification_record(
    image_path: Path,
    result: dict,
    grade_info: dict,
    grade_config: dict,
    database_path: Path,
    roi_source: str,
    output_root: Path,
) -> Path:
    """Write one classification run to its own timestamped folder under output_root.

    Never overwrites an earlier run: if the timestamped name is already taken
    (two saves within the same second), a numeric suffix is added instead.
    """
    now = datetime.now()
    base_name = f"{image_path.stem}_{now.strftime('%Y%m%d_%H%M%S')}"
    output_root.mkdir(parents=True, exist_ok=True)
    folder = _unique_folder(output_root, base_name)
    folder.mkdir(parents=True)

    shutil.copy2(image_path, folder / f"original{image_path.suffix}")

    image = read_image(image_path)
    annotated = render_annotated_preview(image, result)
    write_image(folder / "annotated.png", annotated)

    record = {
        "saved_at": now.isoformat(timespec="seconds"),
        "source_image": image_path.name,
        "source_path": str(image_path),
        "database_path": str(database_path),
        "roi_source": roi_source,
        "grade_config": grade_config,
        "operator_view": grade_info,
        "classification": result,
    }
    (folder / "result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary_lines = [
        "辨識結果摘要",
        "============",
        f"保存時間：{now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"原始照片：{image_path.name}",
        f"等級：第 {grade_info['level']} 級｜{grade_info['level_name']}",
        f"合格：{'是' if grade_info['pass'] else '否'}",
        f"樣品上下色差 ΔE00：{result['sample_delta_e']:.2f}",
        f"標準 {result['grade']} 色差 ΔE00：{result['standard_delta_e']:.2f}",
        f"信心度：{result['confidence']}",
    ]
    (folder / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return folder
```

- [ ] **Step 4: Run the tests to verify they pass**

Run:
```bash
python -m unittest tests.test_result_recorder -v
```
Expected: `OK` (8 tests passed).

- [ ] **Step 5: Ignore the runtime output folder**

In `.gitignore`, add a new section at the end:

```
# Saved operator classification records (generated at runtime)
test_records/
```

- [ ] **Step 6: Commit**

```bash
git add result_recorder.py tests/test_result_recorder.py .gitignore
git commit -m "feat: add result_recorder to save one classification run per folder

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 6: `operator_ui.py` — the simple HMI window

**Files:**
- Create: `operator_ui.py`

**Interfaces:**
- Consumes:
  - `classify_image`, `grade_summary`, `load_grade_config`, `operator_hint`, `read_image`, `render_annotated_preview` from `color_classifier.py`.
  - `DATABASE_PATH`, `load_or_build_database` from `color_ui.py` (Task 3).
  - `save_classification_record` from `result_recorder.py` (Task 5).
- Produces: `OperatorApp` (a `tk.Tk` subclass), `main() -> int`.

This is a Tkinter GUI file; there is no automated test harness for it in this project (same as `color_ui.py`, `band_detector.py`, etc.), so verification is a manual checklist at the end of this task.

- [ ] **Step 1: Create `operator_ui.py`**

```python
#!/usr/bin/env python3
"""Factory-floor HMI for the two-block colour grading check.

Shows only what an operator needs: the grade level, pass/fail, and a save
button. No ΔE numbers, no confidence scores, no manual ROI adjustment — those
stay in color_ui.py for engineers.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from color_classifier import (
    classify_image,
    grade_summary,
    load_grade_config,
    operator_hint,
    read_image,
    render_annotated_preview,
)
from color_ui import DATABASE_PATH, load_or_build_database
from result_recorder import save_classification_record


APP_DIR = Path(__file__).resolve().parent
GRADE_CONFIG_PATH = APP_DIR / "grade_config.json"
TEST_RECORDS_DIR = APP_DIR / "test_records"

PASS_COLOUR = "#1f8a4c"
FAIL_COLOUR = "#c23b2e"
NEUTRAL_COLOUR = "#5c6973"
PAGE_BG = "#f4f6f8"


class OperatorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("色差檢測")
        self.geometry("900x700")
        self.minsize(820, 640)
        self.configure(bg=PAGE_BG)

        self.grade_config = load_grade_config(GRADE_CONFIG_PATH)
        self.current_image_path: Path | None = None
        self.current_result: dict | None = None
        self.current_grade_info: dict | None = None
        self.preview_image: ImageTk.PhotoImage | None = None

        self.create_layout()
        self.database = self.load_database()

    def load_database(self) -> dict | None:
        try:
            return load_or_build_database()
        except (OSError, ValueError) as exc:
            messagebox.showerror("無法建立標準資料庫", str(exc))
            return None

    def create_layout(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Choose.TButton", font=("Microsoft JhengHei UI", 16, "bold"),
            padding=(28, 16), background="#146c94", foreground="white",
        )
        style.map("Choose.TButton", background=[("active", "#0d5272")])
        style.configure(
            "Save.TButton", font=("Microsoft JhengHei UI", 16, "bold"),
            padding=(28, 16), background=PASS_COLOUR, foreground="white",
        )
        style.map(
            "Save.TButton",
            background=[("active", "#166238"), ("disabled", "#c7d0d4")],
            foreground=[("disabled", "#8a9399")],
        )

        tk.Label(
            self, text="色差檢測", font=("Microsoft JhengHei UI", 22, "bold"),
            bg=PAGE_BG, fg="#123b55",
        ).pack(pady=(18, 4))

        ttk.Button(self, text="選擇照片", style="Choose.TButton", command=self.choose_image).pack(pady=(2, 10))

        self.preview_label = tk.Label(self, text="尚未選擇照片", font=("Microsoft JhengHei UI", 12), fg="#60717d", bg=PAGE_BG)
        self.preview_label.pack(pady=(0, 6))

        result_frame = tk.Frame(self, bg=PAGE_BG)
        result_frame.pack(fill="both", expand=True, padx=30, pady=(4, 4))

        self.grade_label = tk.Label(
            result_frame, text="—", font=("Microsoft JhengHei UI", 60, "bold"),
            bg=PAGE_BG, fg=NEUTRAL_COLOUR,
        )
        self.grade_label.pack(pady=(6, 2))

        self.pass_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 36, "bold"),
            bg=PAGE_BG, fg="white",
        )
        self.pass_label.pack(fill="x", padx=40, pady=(2, 8), ipady=14)

        self.hint_label = tk.Label(
            result_frame, text="", font=("Microsoft JhengHei UI", 14, "bold"),
            bg=PAGE_BG, fg="#a66c00",
        )
        self.hint_label.pack(pady=(0, 6))

        self.save_button = ttk.Button(self, text="保存結果", style="Save.TButton", command=self.save_result)
        self.save_button.pack(pady=(4, 20))
        self.save_button.state(["disabled"])

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇樣品照片",
            initialdir=str(APP_DIR),
            filetypes=[("圖片", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("所有檔案", "*.*")],
        )
        if path:
            self.analyse(Path(path))

    def analyse(self, path: Path) -> None:
        if self.database is None:
            messagebox.showerror("尚未就緒", "目前無法辨識，請聯絡工程人員。")
            return
        self.current_image_path = path
        try:
            result = classify_image(path, DATABASE_PATH)
        except Exception:
            # Any failure here means "can't grade this photo" from the
            # operator's point of view, not a bug to expose on this screen.
            self.current_result = None
            self.current_grade_info = None
            self.show_failure()
            return
        self.current_result = result
        self.current_grade_info = grade_summary(result["scale"], self.grade_config)
        self.show_preview(path, result)
        self.show_success(result, self.current_grade_info)

    def show_preview(self, path: Path, result: dict) -> None:
        image = read_image(path)
        annotated = render_annotated_preview(image, result)
        preview = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        preview.thumbnail((360, 270), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_image, text="")

    def show_success(self, result: dict, grade_info: dict) -> None:
        self.grade_label.configure(
            text=f"第 {grade_info['level']} 級｜{grade_info['level_name']}", fg="#123b55",
        )
        colour = PASS_COLOUR if grade_info["pass"] else FAIL_COLOUR
        text = "✓ 合格" if grade_info["pass"] else "✗ 不合格"
        self.pass_label.configure(text=text, bg=colour, fg="white")
        self.hint_label.configure(text=operator_hint(result) or "")
        self.save_button.state(["!disabled"])

    def show_failure(self) -> None:
        self.grade_label.configure(text="⚠ 無法辨識", fg=FAIL_COLOUR)
        self.pass_label.configure(text="請確認拍照方式後重新拍攝", bg=PAGE_BG, fg=FAIL_COLOUR)
        self.hint_label.configure(text="")
        self.save_button.state(["disabled"])

    def save_result(self) -> None:
        if not (self.current_image_path and self.current_result and self.current_grade_info):
            return
        try:
            folder = save_classification_record(
                self.current_image_path,
                self.current_result,
                self.current_grade_info,
                self.grade_config,
                DATABASE_PATH,
                "automatic",
                TEST_RECORDS_DIR,
            )
        except OSError as exc:
            messagebox.showerror("保存失敗", str(exc))
            return
        messagebox.showinfo("已保存", f"本次辨識結果已保存：\n{folder}")


def main() -> int:
    app = OperatorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Manual verification checklist**

Run:
```bash
python operator_ui.py
```

Walk through each case and confirm:

1. **Happy path**: Click "選擇照片", pick a sample photo that classifies cleanly (e.g. from `samples/`). Confirm: a small annotated thumbnail appears, a large "第 X 級｜{name}" line appears, a green "✓ 合格" or red "✗ 不合格" block appears matching `grade_config.json`'s pass range, no ΔE/RGB/Lab numbers are visible anywhere on screen, and the "保存結果" button becomes clickable.
2. **Low-confidence path**: Pick a photo you know produces `confidence: "low"` in `color_ui.py` (or temporarily lower `pass_max_level`/inspect via `color_ui.py` first to find one). Confirm the orange "建議重新拍攝確認" hint line appears under the pass/fail block.
3. **Failure path**: Pick a photo that is not laid out as two blocks (or any file that makes `color_ui.py` raise the "Sample photo must show two colour blocks..." error). Confirm: the screen shows "⚠ 無法辨識" / "請確認拍照方式後重新拍攝" in red, no raw exception text appears anywhere, and "保存結果" stays disabled.
4. **Save path**: From the happy-path result, click "保存結果". Confirm a confirmation dialog names the new folder under `test_records/`, and that folder now contains `original.<ext>`, `annotated.png`, `result.json`, `summary.txt` (open `result.json` and `summary.txt` to sanity-check the content).
5. **Repeat save**: Click "保存結果" again for the same photo without re-selecting it. Confirm a second, differently-named folder is created and the first one is untouched.

- [ ] **Step 3: Commit**

```bash
git add operator_ui.py
git commit -m "feat: add operator_ui.py, the simplified factory-floor HMI

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 7: Launcher script

**Files:**
- Create: `start_operator_ui.bat`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: nothing (shell script).
- Produces: a double-clickable Windows launcher for `operator_ui.py`, matching `start_color_ui.bat`'s environment-check behaviour exactly.

- [ ] **Step 1: Create `start_operator_ui.bat`**

```bat
@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM Require Python 3.9+ (needed by NumPy and this application's type syntax).
REM Prefer PATH, then fall back to common Anaconda locations. Do not use
REM `py -3`: this workstation's Windows Python launcher has no registered version.
set "PYTHON_EXE=python"

call :is_python_39_or_newer "%PYTHON_EXE%"
if not errorlevel 1 goto python_ready

for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe") do (
  if exist "%%~fP" (
    set "PYTHON_EXE=%%~fP"
    call :is_python_39_or_newer "%%~fP"
    if not errorlevel 1 goto python_ready
  )
)

echo.
echo Python 3.9 or newer was not found.
echo Install a supported Python version, then run this file again.
pause
exit /b 1

:python_ready
%PYTHON_EXE% --version

%PYTHON_EXE% -c "import cv2, numpy, PIL, tkinter" >nul 2>&1
if errorlevel 1 (
  echo.
  echo First-time setup: installing required packages...
  %PYTHON_EXE% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo Setup failed. Check your internet connection and Python installation, then try again.
    pause
    exit /b 1
  )
)

if /I "%~1"=="--check" (
  echo Environment check passed.
  exit /b 0
)

%PYTHON_EXE% operator_ui.py
set "APP_EXIT_CODE=%ERRORLEVEL%"

if not "%APP_EXIT_CODE%"=="0" (
  echo.
  echo The application stopped with error code %APP_EXIT_CODE%.
  pause
)

exit /b %APP_EXIT_CODE%

:is_python_39_or_newer
"%~1" -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
exit /b %ERRORLEVEL%
```

- [ ] **Step 2: Ignore it, matching `start_color_ui.bat`'s existing treatment**

In `.gitignore`, find the line:

```
# Local convenience launcher (kept in the project but not versioned)
start_color_ui.bat
```

and change it to:

```
# Local convenience launcher (kept in the project but not versioned)
start_color_ui.bat
start_operator_ui.bat
```

- [ ] **Step 3: Verify it launches**

Run:
```bash
start_operator_ui.bat --check
```
Expected: prints the Python version and `Environment check passed.`, exit code 0.

- [ ] **Step 4: Commit**

Only `.gitignore` changes are tracked (the `.bat` file itself is intentionally untracked, same as `start_color_ui.bat`):

```bash
git add .gitignore
git commit -m "chore: ignore the new operator UI launcher script

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 8: Document the operator UI in README.md

**Files:**
- Modify: `README.md`

**Interfaces:** none (documentation only).

- [ ] **Step 1: Add a new section**

Append this new section at the end of `README.md` (after the existing final paragraph about grade names):

```markdown
## 現場操作介面（給作業員用）

```powershell
python operator_ui.py
```

畫面只顯示三件事：這次是第幾級（例如「第 2 級｜正常」）、合不合格（綠色「✓ 合格」或紅色「✗ 不合格」），以及必要時一行提示（例如「建議重新拍攝確認」）。不會顯示 ΔE、Lab、RGB 或任何技術數值；也不提供手動調整量測框——那些功能維持在 `color_ui.py` 給工程師使用。

流程固定是：選擇照片 → 自動辨識 → 看結果 → 按「保存結果」。

合格範圍與各等級要顯示的名稱寫在專案根目錄的 `grade_config.json`，工程師可以直接編輯這個檔案調整，不需要改程式碼：

```json
{
  "pass_min_level": 1,
  "pass_max_level": 3,
  "level_names": { "1": "優良", "2": "正常", "3": "普通", "4": "品質較差", "5": "不良" }
}
```

按下「保存結果」後，這次測試的完整資訊會寫進 `test_records/{檔名}_{時間戳記}/`，即使用同一個檔名重複測試也不會覆蓋掉之前的紀錄（時間相同時會自動加上 `_2`、`_3`… 後綴）。每個資料夾內容：

- `original.<副檔名>`：原始照片
- `annotated.png`：畫好量測框的辨識後影像
- `result.json`：完整原始數值、現場判定的等級與合格結果、當時使用的參數與資料庫路徑、保存時間
- `summary.txt`：給工程師快速掃過的純文字摘要

在 Windows 也可以直接雙擊 `start_operator_ui.bat` 一鍵開啟，環境檢查邏輯與 `start_color_ui.bat` 相同。
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: document operator_ui.py and grade_config.json in README

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

## Final Full-Suite Check

- [ ] Run every automated test together:

```bash
python -m unittest discover -s tests -t . -v
```
Expected: `OK` (26 tests: 4 render + 14 grading + 8 result_recorder).

- [ ] Re-run Task 6 Step 2's manual checklist once more end-to-end (happy path, low-confidence path, failure path, save, repeat save) to confirm nothing regressed after the later tasks' commits.
