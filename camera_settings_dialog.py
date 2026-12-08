#!/usr/bin/env python3
"""Engineer-facing window for tuning exposure, gain, frame rate, white balance and flat-field correction live.

Every change is sent to the camera straight away (after a short debounce) so
its effect shows in the operator UI's live preview. Nothing is written to
camera_config.json until 儲存設定 is pressed; the saved values are then
applied every time the camera is opened.
"""

from __future__ import annotations

import logging
import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from camera_source import (
    BALANCE_CHANNELS,
    COLOUR_TEMPERATURE_RANGE,
    FLAT_FIELD_FILENAME,
    FLAT_FIELD_FRAMES,
    FRAME_RATE_RANGE,
    REFERENCE_COLOUR_TEMPERATURE,
    AravisCamera,
    balance_for_temperature,
    base_for_temperature,
    build_flat_field,
    describe_flat_field,
    load_camera_config,
    load_flat_field,
    save_camera_config,
    save_flat_field,
)
import colour_correction
from colour_chart_dialog import ColourChartDialog, fit_quality_note
from colour_correction import (
    COLOUR_CORRECTION_FILENAME,
    describe_colour_correction,
    load_colour_correction,
    save_colour_correction,
    settings_drift,
)


EXPOSURE_SLIDER_STEPS = 1000
APPLY_DELAY_MS = 150
# The camera's one-shot auto modes need a few frames to settle.
AUTO_REFRESH_DELAYS_MS = (800, 2000, 3500)
# How often the measured (actually received) frame rate is refreshed.
MEASURE_FPS_MS = 1000
DEFAULT_FRAME_RATE_LIMIT = 10.0
FLAT_FIELD_POLL_MS = 50
FLAT_FIELD_TIMEOUT_S = 10.0
# A measured chart (24 Lab values) next to the config replaces the published ones.
CHART_REFERENCE_FILENAME = "colour_chart_reference.json"

PAGE_BG = "#f4f6f8"
HEADER_BG = "#123b55"
ERROR_COLOUR = "#c23b2e"
NOTE_COLOUR = "#657681"
CHANNEL_NAMES = {"red": "紅 R", "green": "綠 G", "blue": "藍 B"}
CHANNEL_COLOURS = {"red": "#b8322a", "green": "#2a7f3f", "blue": "#2a55b8"}


class ToggleSwitch(tk.Canvas):
    """An on/off slide switch (Tk has none): click anywhere on it to flip it."""

    WIDTH, HEIGHT = 52, 26
    ON_COLOUR, OFF_COLOUR, DISABLED_COLOUR = "#2a7f3f", "#aab4bb", "#dde3e7"

    def __init__(self, master: tk.Misc, command, background: str) -> None:
        super().__init__(master, width=self.WIDTH, height=self.HEIGHT, bg=background, highlightthickness=0, cursor="hand2")
        self.command = command
        self.on = False
        self.enabled = True
        self.bind("<Button-1>", self._clicked)
        self._draw()

    def set(self, on: bool) -> None:
        self.on = bool(on)
        self._draw()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._draw()

    def _clicked(self, _event) -> None:
        if self.enabled:
            self.command(not self.on)

    def _draw(self) -> None:
        self.delete("all")
        w, h, r = self.WIDTH, self.HEIGHT, self.HEIGHT / 2
        fill = self.DISABLED_COLOUR if not self.enabled else (self.ON_COLOUR if self.on else self.OFF_COLOUR)
        self.create_oval(1, 1, h - 1, h - 1, fill=fill, outline=fill)
        self.create_oval(w - h + 1, 1, w - 1, h - 1, fill=fill, outline=fill)
        self.create_rectangle(r, 1, w - r, h - 1, fill=fill, outline=fill)
        knob_x = w - r if self.on else r
        self.create_oval(knob_x - r + 3, 4, knob_x + r - 3, h - 4, fill="white", outline="white")


def frame_rate_slider_range(bounds: tuple[float, float]) -> tuple[float, float]:
    """The 幀率 slider's ends: FRAME_RATE_RANGE, narrowed to what the camera allows."""
    low = max(FRAME_RATE_RANGE[0], bounds[0])
    high = min(FRAME_RATE_RANGE[1], bounds[1])
    return (low, max(low, high))


def measured_fps(previous: tuple[int, float] | None, current: tuple[int, float]) -> float | None:
    """Frames per second between two (frame count, monotonic time) samples."""
    if previous is None or current[1] <= previous[1]:
        return None
    return max(current[0] - previous[0], 0) / (current[1] - previous[1])


def exposure_from_position(position: float, bounds: tuple[float, float]) -> float:
    """Slider position (0..EXPOSURE_SLIDER_STEPS) to exposure in µs, on a log scale.

    The usable range spans several decades (e.g. 14 µs to 1 s), so a linear
    slider would put everything below 10 ms in its first pixel.
    """
    low, high = max(bounds[0], 1e-3), bounds[1]
    fraction = min(max(position / EXPOSURE_SLIDER_STEPS, 0.0), 1.0)
    return low * (high / low) ** fraction


def position_from_exposure(exposure_us: float, bounds: tuple[float, float]) -> float:
    low, high = max(bounds[0], 1e-3), bounds[1]
    value = min(max(exposure_us, low), high)
    return EXPOSURE_SLIDER_STEPS * math.log(value / low) / math.log(high / low)


class CameraSettingsDialog(tk.Toplevel):
    def __init__(self, master: tk.Misc, camera: AravisCamera, config_path: Path, on_colour_correction=None) -> None:
        super().__init__(master)
        self.camera = camera
        self.config_path = config_path
        # Called after the colour correction is switched or rebuilt, so the
        # standards can be re-measured with it.
        self.on_colour_correction = on_colour_correction
        self.colour_correction_path = config_path.parent / COLOUR_CORRECTION_FILENAME
        self.chart_dialog: ColourChartDialog | None = None
        self.pending: dict[str, object] = {}
        self.apply_job: str | None = None
        self.refresh_jobs: list[str] = []
        # Set while widgets are moved from code. Tk may still run a slider's
        # callback later (on redraw), so each callback also ignores a value
        # that matches what is already set.
        self.updating = False
        self.dirty = False
        self.fps_job: str | None = None
        self.fps_sample: tuple[int, float] | None = None
        self.flat_field_path = config_path.parent / FLAT_FIELD_FILENAME
        self.flat_field_job: str | None = None

        self.settings = camera.read_settings()
        saved_kelvin = load_camera_config(config_path).get("colour_temperature_k")
        self.kelvin = float(saved_kelvin) if saved_kelvin else float(REFERENCE_COLOUR_TEMPERATURE)
        self.ratios = dict(self.settings["balance_ratio"]) if self.settings["balance_ratio"] else None
        self.balance_base = base_for_temperature(self.ratios, self.kelvin) if self.ratios else None
        self.initial = {
            "exposure_us": self.settings["exposure_us"],
            "gain": self.settings["gain"],
            "balance_ratio": dict(self.ratios) if self.ratios else None,
            "kelvin": self.kelvin,
            "frame_rate": self.settings["frame_rate"],
            "frame_rate_limited": self.settings["frame_rate_limited"],
        }

        self.title("相機參數設定")
        self.geometry("620x990")
        self.minsize(560, 940)
        self.configure(bg=PAGE_BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.create_layout()
        self.show_values()
        self.measure_frame_rate()

    # ---- layout ------------------------------------------------------

    def create_layout(self) -> None:
        header = tk.Frame(self, bg=HEADER_BG)
        header.pack(fill="x")
        tk.Label(header, text="相機參數設定", font=("Microsoft JhengHei UI", 18, "bold"), bg=HEADER_BG, fg="white").pack(anchor="w", padx=22, pady=(10, 0))
        tk.Label(
            header, text="調整會立即套用到預覽畫面；按「儲存設定」後，下次開啟相機也會使用。\n調好之後請固定不要再改，否則量到的色差無法互相比較。",
            font=("Microsoft JhengHei UI", 9), bg=HEADER_BG, fg="#d9eaf2", justify="left",
        ).pack(anchor="w", padx=24, pady=(2, 10))

        body = tk.Frame(self, bg=PAGE_BG)
        body.pack(fill="both", expand=True, padx=18, pady=10)
        body.columnconfigure(1, weight=1)
        row = 0

        # Exposure
        row = self.section(body, row, "曝光")
        tk.Label(body, text="曝光時間 (µs)", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG).grid(row=row, column=0, sticky="w")
        self.exposure_scale = tk.Scale(
            body, from_=0, to=EXPOSURE_SLIDER_STEPS, orient="horizontal", showvalue=False,
            command=self.on_exposure_slider, bg=PAGE_BG, highlightthickness=0,
        )
        self.exposure_scale.grid(row=row, column=1, sticky="ew", padx=8)
        self.exposure_var = tk.StringVar()
        exposure_entry = ttk.Entry(body, textvariable=self.exposure_var, width=10, justify="right")
        exposure_entry.grid(row=row, column=2, sticky="e")
        exposure_entry.bind("<Return>", self.on_exposure_entry)
        exposure_entry.bind("<FocusOut>", self.on_exposure_entry)
        row += 1
        self.auto_exposure_button = ttk.Button(body, text="自動曝光一次", command=self.on_auto_exposure)
        self.auto_exposure_button.grid(row=row, column=1, sticky="w", padx=8, pady=(2, 0))
        if not self.settings["exposure_auto_available"]:
            self.auto_exposure_button.state(["disabled"])
        row += 1

        # Gain
        row = self.section(body, row, "增益")
        tk.Label(body, text="增益", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG).grid(row=row, column=0, sticky="w")
        self.gain_scale = None
        self.gain_value_label = tk.Label(body, text="", font=("Consolas", 10), bg=PAGE_BG, width=10, anchor="e")
        self.gain_value_label.grid(row=row, column=2, sticky="e")
        if self.settings["gain_bounds"] is not None:
            low, high = self.settings["gain_bounds"]
            self.gain_scale = tk.Scale(
                body, from_=low, to=high, resolution=max((high - low) / 1000, 0.001), orient="horizontal",
                showvalue=False, command=self.on_gain_slider, bg=PAGE_BG, highlightthickness=0,
            )
            self.gain_scale.grid(row=row, column=1, sticky="ew", padx=8)
        else:
            tk.Label(body, text="此相機不支援", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, fg=NOTE_COLOUR).grid(row=row, column=1, sticky="w", padx=8)
        row += 1

        # Frame rate
        row = self.section(body, row, "幀率")
        self.frame_rate_scale = None
        self.frame_rate_limit_var = tk.BooleanVar(value=False)
        self.frame_rate_value_label = tk.Label(body, text="", font=("Consolas", 10), bg=PAGE_BG, width=10, anchor="e")
        self.measured_fps_label = tk.Label(body, text="", font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR)
        if self.settings["frame_rate_bounds"] is not None:
            ttk.Checkbutton(
                body, text="限制幀率", variable=self.frame_rate_limit_var, command=self.on_frame_rate_limit,
            ).grid(row=row, column=0, sticky="w")
            low, high = frame_rate_slider_range(self.settings["frame_rate_bounds"])
            self.frame_rate_scale = tk.Scale(
                body, from_=low, to=high, resolution=1, orient="horizontal", showvalue=False,
                command=self.on_frame_rate_slider, bg=PAGE_BG, highlightthickness=0,
            )
            self.frame_rate_scale.grid(row=row, column=1, sticky="ew", padx=8)
            self.frame_rate_value_label.grid(row=row, column=2, sticky="e")
            row += 1
            self.measured_fps_label.grid(row=row, column=1, sticky="w", padx=8)
            row += 1
            tk.Label(
                body, text="預覽與檢測每秒 5～10 張就夠用；降低幀率可減輕網路負擔、減少斷線。\n曝光時間越長，相機能達到的最高幀率越低。",
                font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left",
            ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 2))
        else:
            tk.Label(body, text="此相機不支援", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, fg=NOTE_COLOUR).grid(row=row, column=1, sticky="w", padx=8)
        row += 1

        # White balance
        row = self.section(body, row, "白平衡 / 色溫")
        self.kelvin_scale = None
        self.balance_scales: dict[str, tk.Scale] = {}
        self.balance_labels: dict[str, tk.Label] = {}
        if self.ratios is None:
            tk.Label(body, text="此相機不支援白平衡調整", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, fg=NOTE_COLOUR).grid(row=row, column=0, columnspan=3, sticky="w")
            row += 1
        else:
            tk.Label(body, text="色溫 (K)", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG).grid(row=row, column=0, sticky="w")
            self.kelvin_scale = tk.Scale(
                body, from_=COLOUR_TEMPERATURE_RANGE[0], to=COLOUR_TEMPERATURE_RANGE[1], resolution=100,
                orient="horizontal", showvalue=False, command=self.on_kelvin_slider, bg=PAGE_BG, highlightthickness=0,
            )
            self.kelvin_scale.grid(row=row, column=1, sticky="ew", padx=8)
            self.kelvin_label = tk.Label(body, text="", font=("Consolas", 10), bg=PAGE_BG, width=10, anchor="e")
            self.kelvin_label.grid(row=row, column=2, sticky="e")
            row += 1
            tk.Label(
                body, text="設成照明燈的色溫（暖白燈約 3000K、白光燈約 5000～6500K）。\n此相機沒有原生色溫設定，這裡換算成紅／藍比例，是近似值。",
                font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left",
            ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 6))
            row += 1
            low, high = self.settings["balance_bounds"]
            resolution = 0.001 if self.settings["balance_is_float"] else 1
            for channel in BALANCE_CHANNELS:
                tk.Label(body, text=CHANNEL_NAMES[channel], font=("Microsoft JhengHei UI", 10, "bold"), bg=PAGE_BG, fg=CHANNEL_COLOURS[channel]).grid(row=row, column=0, sticky="w")
                scale = tk.Scale(
                    body, from_=low, to=high, resolution=resolution, orient="horizontal", showvalue=False,
                    command=lambda _value, channel=channel: self.on_balance_slider(channel),
                    bg=PAGE_BG, highlightthickness=0, troughcolor="#dde3e7",
                )
                scale.grid(row=row, column=1, sticky="ew", padx=8)
                self.balance_scales[channel] = scale
                label = tk.Label(body, text="", font=("Consolas", 10), bg=PAGE_BG, width=10, anchor="e")
                label.grid(row=row, column=2, sticky="e")
                self.balance_labels[channel] = label
                row += 1
            self.auto_balance_button = ttk.Button(body, text="自動白平衡一次", command=self.on_auto_white_balance)
            self.auto_balance_button.grid(row=row, column=1, sticky="w", padx=8, pady=(2, 0))
            if not self.settings["balance_auto_available"]:
                self.auto_balance_button.state(["disabled"])
            row += 1
            tk.Label(
                body, text="自動白平衡前，先在畫面中放白色或灰色卡。",
                font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR,
            ).grid(row=row, column=1, sticky="w", padx=8)
            row += 1

        # Flat-field correction
        row = self.section(body, row, "平場校正")
        tk.Label(body, text="補正照明不均", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG).grid(row=row, column=0, sticky="w")
        switch_row = tk.Frame(body, bg=PAGE_BG)
        switch_row.grid(row=row, column=1, sticky="w", padx=8)
        self.flat_field_switch = ToggleSwitch(switch_row, self.on_flat_field_switch, PAGE_BG)
        self.flat_field_switch.pack(side="left")
        self.flat_field_state_label = tk.Label(switch_row, text="", font=("Microsoft JhengHei UI", 10, "bold"), bg=PAGE_BG)
        self.flat_field_state_label.pack(side="left", padx=(8, 0))
        self.flat_field_button = ttk.Button(body, text="建立平場參考", command=self.on_build_flat_field)
        self.flat_field_button.grid(row=row, column=2, sticky="e")
        row += 1
        self.flat_field_info_label = tk.Label(body, text="", font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR)
        self.flat_field_info_label.grid(row=row, column=1, columnspan=2, sticky="w", padx=8)
        row += 1
        tk.Label(
            body, text="建立參考：放一張均勻的白卡或灰卡蓋滿整個畫面（不反光、不過曝），再按「建立平場參考」。\n開關平場校正或重建參考後，請重拍標準品，否則標準品與檢測的條件不一致。",
            font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left",
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(2, 0))
        row += 1
        self.show_flat_field()

        # Colour-checker correction
        row = self.section(body, row, "色彩校正")
        tk.Label(body, text="色卡校正", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG).grid(row=row, column=0, sticky="w")
        switch_row = tk.Frame(body, bg=PAGE_BG)
        switch_row.grid(row=row, column=1, sticky="w", padx=8)
        self.correction_switch = ToggleSwitch(switch_row, self.on_correction_switch, PAGE_BG)
        self.correction_switch.pack(side="left")
        self.correction_state_label = tk.Label(switch_row, text="", font=("Microsoft JhengHei UI", 10, "bold"), bg=PAGE_BG)
        self.correction_state_label.pack(side="left", padx=(8, 0))
        self.correction_button = ttk.Button(body, text="拍攝色卡校正", command=self.on_shoot_chart)
        self.correction_button.grid(row=row, column=2, sticky="e")
        row += 1
        self.correction_info_label = tk.Label(body, text="", font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left")
        self.correction_info_label.grid(row=row, column=1, columnspan=2, sticky="w", padx=8)
        row += 1
        tk.Label(
            body, text="先調好曝光、白平衡並儲存，再把 24 色標準色卡放在樣品位置拍攝。\n之後改曝光、增益或白平衡，都要重拍色卡。標準品會自動重新量測，不必重拍。",
            font=("Microsoft JhengHei UI", 9), bg=PAGE_BG, fg=NOTE_COLOUR, justify="left",
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(2, 0))
        row += 1
        self.show_colour_correction()

        self.status_label = tk.Label(self, text="", font=("Microsoft JhengHei UI", 10), bg=PAGE_BG, fg=NOTE_COLOUR)
        self.status_label.pack(pady=(0, 4))

        buttons = tk.Frame(self, bg=PAGE_BG)
        buttons.pack(fill="x", padx=18, pady=(0, 16))
        ttk.Button(buttons, text="關閉", command=self.on_close).pack(side="right", padx=4)
        ttk.Button(buttons, text="儲存設定", command=self.save).pack(side="right", padx=4)
        ttk.Button(buttons, text="還原", command=self.revert).pack(side="left", padx=4)

    @staticmethod
    def section(body: tk.Frame, row: int, title: str) -> int:
        tk.Label(body, text=title, font=("Microsoft JhengHei UI", 12, "bold"), bg=PAGE_BG, fg=HEADER_BG).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(12, 2),
        )
        return row + 1

    # ---- showing values ----------------------------------------------

    def show_values(self) -> None:
        """Move every widget to self.settings / self.ratios / self.kelvin without re-sending them."""
        self.updating = True
        try:
            bounds = self.settings["exposure_bounds"]
            self.exposure_scale.set(round(position_from_exposure(self.settings["exposure_us"], bounds)))
            self.exposure_var.set(f"{self.settings['exposure_us']:.0f}")
            if self.gain_scale is not None and self.settings["gain"] is not None:
                self.gain_scale.set(self.settings["gain"])
                self.gain_value_label.configure(text=f"{self.settings['gain']:.2f}")
            if self.frame_rate_scale is not None:
                self.show_frame_rate()
            if self.kelvin_scale is not None:
                self.kelvin_scale.set(self.kelvin)
                self.kelvin_label.configure(text=f"{self.kelvin:.0f} K")
                self.show_ratios()
        finally:
            self.updating = False

    def show_frame_rate(self) -> None:
        limited = bool(self.settings["frame_rate_limited"])
        self.frame_rate_limit_var.set(limited)
        if self.settings["frame_rate"] is not None:
            self.frame_rate_scale.set(round(self.settings["frame_rate"]))
        self.frame_rate_scale.configure(state="normal" if limited else "disabled")
        self.frame_rate_value_label.configure(
            text=f"{self.settings['frame_rate']:.0f} fps" if limited and self.settings["frame_rate"] is not None else "不限制",
        )

    def measure_frame_rate(self) -> None:
        """Show how many frames a second really arrive (the network can deliver fewer than set)."""
        self.fps_job = None
        try:
            sample = (self.camera.received_frame_count(), time.monotonic())
        except Exception:
            logging.exception("Failed to count received frames")
            return
        fps = measured_fps(self.fps_sample, sample)
        self.fps_sample = sample
        if fps is not None:
            self.measured_fps_label.configure(text=f"實際收到：每秒 {fps:.1f} 張")
        self.fps_job = self.after(MEASURE_FPS_MS, self.measure_frame_rate)

    def show_ratios(self) -> None:
        for channel, scale in self.balance_scales.items():
            scale.set(self.ratios[channel])
            text = f"{self.ratios[channel]:.3f}" if self.settings["balance_is_float"] else f"{round(self.ratios[channel])}"
            self.balance_labels[channel].configure(text=text)

    def show_status(self, text: str, error: bool = False) -> None:
        self.status_label.configure(text=text, fg=ERROR_COLOUR if error else NOTE_COLOUR)

    # ---- widget callbacks --------------------------------------------

    def on_exposure_slider(self, value: str) -> None:
        bounds = self.settings["exposure_bounds"]
        if self.updating or round(float(value)) == round(position_from_exposure(self.settings["exposure_us"], bounds)):
            return
        exposure = exposure_from_position(float(value), bounds)
        self.settings["exposure_us"] = exposure
        self.exposure_var.set(f"{exposure:.0f}")
        self.queue("exposure_us", exposure)

    def on_exposure_entry(self, _event=None) -> None:
        try:
            exposure = float(self.exposure_var.get())
        except ValueError:
            self.exposure_var.set(f"{self.settings['exposure_us']:.0f}")
            return
        low, high = self.settings["exposure_bounds"]
        exposure = min(max(exposure, low), high)
        if abs(exposure - self.settings["exposure_us"]) < 0.5:
            return
        self.settings["exposure_us"] = exposure
        self.show_values()
        self.queue("exposure_us", exposure)

    def on_gain_slider(self, value: str) -> None:
        gain = float(value)
        if self.updating or abs(gain - self.settings["gain"]) <= float(self.gain_scale.cget("resolution")) / 2:
            return
        self.settings["gain"] = gain
        self.gain_value_label.configure(text=f"{gain:.2f}")
        self.queue("gain", gain)

    def on_frame_rate_limit(self) -> None:
        limited = bool(self.frame_rate_limit_var.get())
        if self.updating or limited == bool(self.settings["frame_rate_limited"]):
            return
        self.settings["frame_rate_limited"] = limited
        if limited:
            # Start from a light load rather than whatever the camera ran free at.
            low, high = frame_rate_slider_range(self.settings["frame_rate_bounds"])
            current = self.settings["frame_rate"] or DEFAULT_FRAME_RATE_LIMIT
            self.settings["frame_rate"] = float(min(max(round(min(current, DEFAULT_FRAME_RATE_LIMIT)), low), high))
        self.updating = True
        try:
            self.show_frame_rate()
        finally:
            self.updating = False
        self.queue("frame_rate", self.settings["frame_rate"] if limited else None)

    def on_frame_rate_slider(self, value: str) -> None:
        fps = float(value)
        if self.updating or not self.settings["frame_rate_limited"] or (
            self.settings["frame_rate"] is not None and round(self.settings["frame_rate"]) == round(fps)
        ):
            return
        self.settings["frame_rate"] = fps
        self.frame_rate_value_label.configure(text=f"{fps:.0f} fps")
        self.queue("frame_rate", fps)

    # ---- flat field --------------------------------------------------

    def saved_flat_field(self):
        """The reference on disk, or None (missing or unreadable)."""
        if not self.flat_field_path.exists():
            return None
        try:
            return load_flat_field(self.flat_field_path)
        except (OSError, ValueError, KeyError):
            logging.exception("Failed to read %s", self.flat_field_path)
            return None

    def show_flat_field(self) -> None:
        active = self.camera.flat_field
        saved = active or self.saved_flat_field()
        self.flat_field_switch.set(active is not None)
        self.flat_field_switch.set_enabled(saved is not None)
        self.flat_field_state_label.configure(
            text="開" if active is not None else "關", fg="#2a7f3f" if active is not None else NOTE_COLOUR,
        )
        if saved is None:
            self.flat_field_info_label.configure(text="尚未建立平場參考，開關無法使用")
        else:
            warning = "（覆蓋率偏低，白卡可能沒有蓋滿畫面）" if saved.coverage < 0.9 else ""
            self.flat_field_info_label.configure(text=f"參考{describe_flat_field(saved)}{warning}")

    def on_flat_field_switch(self, on: bool) -> None:
        flat_field = self.saved_flat_field() if on else None
        if on and flat_field is None:
            self.show_status("找不到平場參考，請先建立", error=True)
            self.show_flat_field()
            return
        self.camera.set_flat_field(flat_field)
        self.remember_flat_field(on)
        self.show_flat_field()
        self.show_status("平場校正已開啟，請重拍標準品" if on else "平場校正已關閉，請重拍標準品")

    def remember_flat_field(self, on: bool) -> None:
        """The switch takes effect and is saved at once: it is not a value to tune and revert."""
        config = load_camera_config(self.config_path)
        config["flat_field"] = bool(on)
        try:
            save_camera_config(self.config_path, config)
        except OSError:
            logging.exception("Failed to save %s", self.config_path)
            self.show_status("儲存失敗，詳見 operator_ui.log", error=True)

    def on_build_flat_field(self) -> None:
        if self.flat_field_job is not None:
            return
        if not messagebox.askokcancel(
            "建立平場參考", "請確認白卡或灰卡已蓋滿整個畫面、光源已開啟，且不要移動。\n\n要開始拍攝平場參考嗎？", parent=self,
        ):
            return
        self.flat_field_button.state(["disabled"])
        self.show_status("拍攝平場參考中，請勿移動白卡…")
        self.collect_flat_field_frames([], -1, time.monotonic())

    def collect_flat_field_frames(self, frames: list, last_number: int, started: float) -> None:
        """Gather distinct uncorrected frames without blocking the window."""
        self.flat_field_job = None
        frame = self.camera.latest()
        if frame is not None and frame.number != last_number and frame.raw is not None:
            frames.append(frame.raw)
            last_number = frame.number
        if len(frames) >= FLAT_FIELD_FRAMES:
            self.finish_flat_field(frames)
            return
        if time.monotonic() - started > FLAT_FIELD_TIMEOUT_S:
            self.flat_field_button.state(["!disabled"])
            self.show_status("相機沒有送出足夠的影像，無法建立平場參考", error=True)
            return
        self.flat_field_job = self.after(FLAT_FIELD_POLL_MS, lambda: self.collect_flat_field_frames(frames, last_number, started))

    def finish_flat_field(self, frames: list) -> None:
        self.flat_field_button.state(["!disabled"])
        try:
            flat_field = build_flat_field(frames)
        except ValueError as exc:
            self.show_status(str(exc), error=True)
            return
        try:
            save_flat_field(self.flat_field_path, flat_field)
        except OSError:
            logging.exception("Failed to save %s", self.flat_field_path)
            self.show_status("平場參考儲存失敗，詳見 operator_ui.log", error=True)
            return
        logging.info("Built flat-field reference: %s", describe_flat_field(flat_field))
        self.camera.set_flat_field(flat_field)
        self.remember_flat_field(True)
        self.show_flat_field()
        self.show_status("平場參考已建立並開啟，請拿開白卡並重拍標準品")

    # ---- colour correction ---------------------------------------------

    def saved_colour_correction(self):
        if not self.colour_correction_path.exists():
            return None
        try:
            return load_colour_correction(self.colour_correction_path)
        except (OSError, ValueError, KeyError, TypeError):
            logging.exception("Failed to read %s", self.colour_correction_path)
            return None

    def show_colour_correction(self) -> None:
        active = colour_correction.active()
        saved = active or self.saved_colour_correction()
        self.correction_switch.set(active is not None)
        self.correction_switch.set_enabled(saved is not None)
        self.correction_state_label.configure(
            text="開" if active is not None else "關", fg="#2a7f3f" if active is not None else NOTE_COLOUR,
        )
        if saved is None:
            self.correction_info_label.configure(text="尚未拍攝色卡，開關無法使用", fg=NOTE_COLOUR)
            return
        text = f"校正{describe_colour_correction(saved)}"
        drift = settings_drift(saved, {**self.settings, "balance_ratio": self.ratios})
        if drift:
            text += f"\n目前{'、'.join(drift)}與拍色卡時不同，請重拍色卡"
        self.correction_info_label.configure(text=text, fg=ERROR_COLOUR if drift else NOTE_COLOUR)

    def on_correction_switch(self, on: bool) -> None:
        correction = self.saved_colour_correction() if on else None
        if on and correction is None:
            self.show_status("找不到色彩校正檔，請先拍攝色卡", error=True)
            self.show_colour_correction()
            return
        self.apply_colour_correction(correction)
        self.show_status("色彩校正已開啟，標準品已重新量測" if on else "色彩校正已關閉，標準品已重新量測")

    def apply_colour_correction(self, correction) -> None:
        colour_correction.set_active(correction)
        config = load_camera_config(self.config_path)
        config["colour_correction"] = correction is not None
        try:
            save_camera_config(self.config_path, config)
        except OSError:
            logging.exception("Failed to save %s", self.config_path)
            self.show_status("儲存失敗，詳見 operator_ui.log", error=True)
        self.show_colour_correction()
        if self.on_colour_correction is not None:
            self.config(cursor="watch")
            self.update_idletasks()
            try:
                self.on_colour_correction()
            finally:
                self.config(cursor="")

    def on_shoot_chart(self) -> None:
        if self.chart_dialog is not None and self.chart_dialog.winfo_exists():
            self.chart_dialog.lift()
            return
        frame = self.camera.latest()
        if frame is None:
            self.show_status("相機沒有影像，無法拍攝色卡", error=True)
            return
        if self.dirty:
            self.show_status("請先按「儲存設定」，色卡校正要配合儲存後的曝光與白平衡", error=True)
            return
        self.settings = self.camera.read_settings()
        self.chart_dialog = ColourChartDialog(
            self, frame.image.copy(), self.settings, self.finish_colour_correction,
            self.config_path.parent / CHART_REFERENCE_FILENAME,
        )

    def finish_colour_correction(self, correction) -> None:
        self.chart_dialog = None
        try:
            save_colour_correction(self.colour_correction_path, correction)
        except OSError:
            logging.exception("Failed to save %s", self.colour_correction_path)
            self.show_status("色彩校正儲存失敗，詳見 operator_ui.log", error=True)
            return
        self.apply_colour_correction(correction)
        note = fit_quality_note(correction)
        if note:
            self.show_status(note, error=True)
        else:
            self.show_status("色彩校正已建立並開啟，標準品已重新量測")

    def on_kelvin_slider(self, value: str) -> None:
        if self.updating or float(value) == self.kelvin:
            return
        self.kelvin = float(value)
        self.kelvin_label.configure(text=f"{self.kelvin:.0f} K")
        low, high = self.settings["balance_bounds"]
        shifted = balance_for_temperature(self.balance_base, self.kelvin)
        self.ratios = {channel: min(max(ratio, low), high) for channel, ratio in shifted.items()}
        self.updating = True
        try:
            self.show_ratios()
        finally:
            self.updating = False
        self.queue("balance_ratio", dict(self.ratios))

    def on_balance_slider(self, channel: str) -> None:
        value = float(self.balance_scales[channel].get())
        if self.updating or abs(value - self.ratios[channel]) <= float(self.balance_scales[channel].cget("resolution")) / 2:
            return
        self.ratios[channel] = value
        # Keep the 色溫 slider where it is: fold the manual change into the base instead.
        self.balance_base = base_for_temperature(self.ratios, self.kelvin)
        text = f"{self.ratios[channel]:.3f}" if self.settings["balance_is_float"] else f"{round(self.ratios[channel])}"
        self.balance_labels[channel].configure(text=text)
        self.queue("balance_ratio", dict(self.ratios))

    def on_auto_exposure(self) -> None:
        self.flush()
        if self.call(self.camera.auto_exposure_once):
            self.dirty = True
            self.start_auto_refresh("自動曝光中…", self.auto_exposure_button)

    def on_auto_white_balance(self) -> None:
        self.flush()
        if self.call(self.camera.auto_white_balance_once):
            self.dirty = True
            # The camera's result is a neutral balance, i.e. the reference temperature.
            self.kelvin = float(REFERENCE_COLOUR_TEMPERATURE)
            self.start_auto_refresh("自動白平衡中…", self.auto_balance_button)

    # ---- talking to the camera ---------------------------------------

    def queue(self, key: str, value) -> None:
        """Send a change after a short pause, so dragging a slider doesn't flood the camera."""
        self.pending[key] = value
        self.dirty = True
        if self.apply_job is not None:
            self.after_cancel(self.apply_job)
        self.apply_job = self.after(APPLY_DELAY_MS, self.flush)

    def flush(self) -> None:
        if self.apply_job is not None:
            self.after_cancel(self.apply_job)
            self.apply_job = None
        pending, self.pending = self.pending, {}
        setters = {
            "exposure_us": self.camera.set_exposure,
            "gain": self.camera.set_gain,
            "balance_ratio": self.camera.set_balance_ratios,
            "frame_rate": self.camera.set_frame_rate,
        }
        ok = all([self.call(setters[key], value) for key, value in pending.items()])
        if pending and ok:
            self.show_status("")

    def call(self, function, *args) -> bool:
        try:
            function(*args)
            return True
        except Exception:
            logging.exception("Camera setting failed: %s", getattr(function, "__name__", function))
            self.show_status("無法套用設定，詳見 operator_ui.log", error=True)
            return False

    def start_auto_refresh(self, message: str, button: ttk.Button) -> None:
        self.show_status(message)
        button.state(["disabled"])
        for job in self.refresh_jobs:
            self.after_cancel(job)
        self.refresh_jobs = [self.after(delay, self.refresh_from_camera) for delay in AUTO_REFRESH_DELAYS_MS]
        self.refresh_jobs.append(self.after(AUTO_REFRESH_DELAYS_MS[-1] + 50, lambda: self.finish_auto_refresh(button)))

    def finish_auto_refresh(self, button: ttk.Button) -> None:
        self.refresh_jobs = []
        button.state(["!disabled"])
        self.show_status("自動調整完成，數值已更新")

    def refresh_from_camera(self) -> None:
        try:
            fresh = self.camera.read_settings()
        except Exception:
            logging.exception("Failed to read camera settings")
            self.show_status("無法讀取相機設定，詳見 operator_ui.log", error=True)
            return
        self.settings.update(fresh)
        if fresh["balance_ratio"]:
            self.ratios = dict(fresh["balance_ratio"])
            self.balance_base = base_for_temperature(self.ratios, self.kelvin)
        self.show_values()

    def revert(self) -> None:
        """Put the camera back to how it was when this window opened."""
        self.pending = {}
        self.settings["exposure_us"] = self.initial["exposure_us"]
        self.pending["exposure_us"] = self.initial["exposure_us"]
        if self.initial["gain"] is not None:
            self.settings["gain"] = self.initial["gain"]
            self.pending["gain"] = self.initial["gain"]
        if self.settings["frame_rate_bounds"] is not None:
            self.settings["frame_rate"] = self.initial["frame_rate"]
            self.settings["frame_rate_limited"] = self.initial["frame_rate_limited"]
            self.pending["frame_rate"] = self.initial["frame_rate"] if self.initial["frame_rate_limited"] else None
        if self.initial["balance_ratio"] is not None:
            self.ratios = dict(self.initial["balance_ratio"])
            self.kelvin = self.initial["kelvin"]
            self.balance_base = base_for_temperature(self.ratios, self.kelvin)
            self.pending["balance_ratio"] = dict(self.ratios)
        self.flush()
        self.show_values()
        self.dirty = False
        self.show_status("已還原為開啟視窗時的設定")

    def save(self) -> bool:
        self.flush()
        # Read back what the camera actually holds (it may have clamped or
        # rounded a value, or an auto mode may have just settled).
        self.refresh_from_camera()
        config = load_camera_config(self.config_path)
        config["exposure_us"] = round(self.settings["exposure_us"], 1)
        if self.settings["gain"] is not None:
            config["gain"] = round(self.settings["gain"], 3)
        if self.settings["frame_rate_bounds"] is not None:
            limited = self.settings["frame_rate_limited"] and self.settings["frame_rate"] is not None
            config["frame_rate"] = round(self.settings["frame_rate"], 1) if limited else None
        if self.ratios is not None:
            config["balance_ratio"] = {
                channel: (round(value, 4) if self.settings["balance_is_float"] else round(value))
                for channel, value in self.ratios.items()
            }
            config["colour_temperature_k"] = round(self.kelvin)
        try:
            save_camera_config(self.config_path, config)
        except OSError:
            logging.exception("Failed to save %s", self.config_path)
            self.show_status("儲存失敗，詳見 operator_ui.log", error=True)
            return False
        logging.info("Saved camera settings: %s", config)
        self.dirty = False
        self.show_colour_correction()
        self.show_status(f"已儲存到 {self.config_path.name}")
        return True

    def on_close(self) -> None:
        self.flush()
        if self.dirty:
            answer = messagebox.askyesnocancel("尚未儲存", "相機設定已變更，要儲存嗎？\n（選「否」會保留目前畫面設定，但下次開啟相機不會使用）", parent=self)
            if answer is None:
                return
            if answer and not self.save():
                return
        for job in self.refresh_jobs:
            self.after_cancel(job)
        if self.fps_job is not None:
            self.after_cancel(self.fps_job)
            self.fps_job = None
        if self.flat_field_job is not None:
            self.after_cancel(self.flat_field_job)
            self.flat_field_job = None
        self.destroy()
