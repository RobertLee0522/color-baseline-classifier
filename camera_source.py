#!/usr/bin/env python3
"""Live camera input for the operator UI, via the Aravis GenICam library.

Aravis (https://github.com/AravisProject/aravis) drives GigE Vision and
USB3 Vision industrial cameras. Its Python access is the GObject
introspection binding (`gi.repository.Aravis`), installed on Raspberry Pi OS
from apt (python3-gi, gir1.2-aravis-0.8) -- not from pip.

Everything that does not need a camera (pixel-format conversion, the preview
overlay, saving a capture, the config file) is a plain function so it can be
tested without hardware. Only AravisCamera touches the library, and it
imports it lazily so the rest of the application still starts on a machine
that has no Aravis.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from color_classifier import write_image


class CameraError(Exception):
    """Anything that stops the camera from delivering usable colour frames."""


# Colour formats we know how to turn into BGR, most direct first. Mono is
# deliberately absent: a colour-difference check on a grey image is meaningless.
PREFERRED_PIXEL_FORMATS = ("RGB8", "BGR8", "BayerRG8", "BayerGR8", "BayerGB8", "BayerBG8")

# GenICam names the Bayer pattern by the top-left 2x2 cell of the sensor;
# OpenCV names the same layouts the other way round, so RG maps to BG etc.
_BAYER_TO_BGR = {
    "bayerrg8": cv2.COLOR_BayerBG2BGR,
    "bayergr8": cv2.COLOR_BayerGB2BGR,
    "bayergb8": cv2.COLOR_BayerGR2BGR,
    "bayerbg8": cv2.COLOR_BayerRG2BGR,
}

CONFIG_DEFAULTS: dict = {
    "camera": None,        # Aravis device id; None = first camera found
    "pixel_format": None,  # e.g. "BayerRG8"; None = best colour format offered
    "exposure_us": None,   # fixed exposure in microseconds; None = leave as the camera has it
    "gain": None,          # fixed gain; None = leave as the camera has it
    "frame_rate": None,    # frames per second; None = leave as the camera has it
    "balance_ratio": None,  # {"red": .., "green": .., "blue": ..}; None = leave as the camera has it
    # What the 色溫 slider showed when the settings were saved. Informational:
    # balance_ratio already includes it, it only lets the slider start there.
    "colour_temperature_k": None,
}

BALANCE_CHANNELS = ("red", "green", "blue")
_BALANCE_SELECTORS = {"red": "Red", "green": "Green", "blue": "Blue"}

# The 色溫 slider's range and its neutral point (no change to the ratios).
COLOUR_TEMPERATURE_RANGE = (2500, 10000)
REFERENCE_COLOUR_TEMPERATURE = 6500

ROI_COLOURS_BGR = {"upper": (106, 184, 32), "lower": (39, 139, 229), "standard": (240, 123, 63)}


def _normalise_format(name: str) -> str:
    lowered = name.strip().lower()
    return lowered[: -len("packed")] if lowered.endswith("packed") else lowered


def frame_to_bgr(data: bytes, width: int, height: int, pixel_format: str) -> np.ndarray:
    """Turn one raw camera buffer into a BGR image (what OpenCV and the rest of the app use)."""
    name = _normalise_format(pixel_format)
    if name in ("rgb8", "bgr8"):
        channels = 3
    elif name in _BAYER_TO_BGR:
        channels = 1
    else:
        raise CameraError(f"Unsupported pixel format for colour grading: {pixel_format}")

    expected = width * height * channels
    if len(data) < expected:
        raise CameraError(f"Short frame: got {len(data)} bytes, expected {expected} for {width}x{height} {pixel_format}")
    raw = np.frombuffer(data, dtype=np.uint8, count=expected)

    if name == "bgr8":
        return raw.reshape(height, width, 3).copy()
    if name == "rgb8":
        return cv2.cvtColor(raw.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(raw.reshape(height, width), _BAYER_TO_BGR[name])


def choose_pixel_format(available: list[str], requested: str | None = None) -> str:
    """Pick the pixel format to stream: the requested one, else the best colour one on offer."""
    offered = {_normalise_format(item): item for item in available}
    if requested:
        key = _normalise_format(requested)
        if key not in offered:
            raise CameraError(f"Camera does not offer pixel format {requested}; it offers: {', '.join(available)}")
        return offered[key]
    for candidate in PREFERRED_PIXEL_FORMATS:
        if _normalise_format(candidate) in offered:
            return offered[_normalise_format(candidate)]
    raise CameraError(f"Camera offers no usable colour format; it offers: {', '.join(available)}")


def render_live_frame(
    frame: np.ndarray,
    rois: dict[str, tuple[float, float, float, float]],
    max_size: tuple[int, int],
) -> np.ndarray:
    """A copy of the frame, shrunk to fit max_size, with the measurement boxes drawn on it.

    Shrinking first keeps the per-tick cost small on a Raspberry Pi even with
    a multi-megapixel sensor. The boxes are fractions of the image, so they
    land on the same spot the classifier will measure on the full-size capture.
    """
    height, width = frame.shape[:2]
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    if scale < 1.0:
        shown = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    else:
        shown = frame.copy()
    shown_height, shown_width = shown.shape[:2]
    for position, (x1, y1, x2, y2) in rois.items():
        colour = ROI_COLOURS_BGR.get(position, (255, 255, 255))
        left, top = round(x1 * shown_width), round(y1 * shown_height)
        right, bottom = round(x2 * shown_width), round(y2 * shown_height)
        cv2.rectangle(shown, (left, top), (right, bottom), colour, 2)
        # Corner handles: the boxes can be dragged and resized on the preview.
        for x, y in ((left, top), (right, top), (left, bottom), (right, bottom)):
            cv2.rectangle(shown, (x - 4, y - 4), (x + 4, y + 4), colour, -1)
    return shown


def save_capture(frame: np.ndarray, directory: Path) -> Path:
    """Write a captured frame as a lossless PNG that never overwrites an earlier capture."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    path = directory / f"{stem}.png"
    suffix = 1
    while path.exists():
        suffix += 1
        path = directory / f"{stem}_{suffix}.png"
    write_image(path, frame)
    return path


def _planckian_rgb(kelvin: float) -> np.ndarray:
    """Linear sRGB of a black body at this temperature, scaled so green is 1.

    Uses the Kim et al. cubic fit of the Planckian locus (valid 1667-25000 K).
    """
    t = float(kelvin)
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    xyz = np.array([x / y, 1.0, (1.0 - x - y) / y])
    rgb = np.array([
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ]) @ xyz
    return rgb / rgb[1]


def colour_temperature_multipliers(kelvin: float, reference: float = REFERENCE_COLOUR_TEMPERATURE) -> dict[str, float]:
    """How much to scale each white-balance ratio to neutralise light of this temperature.

    The camera has no colour-temperature setting of its own, so the slider is
    translated into red/blue ratio changes relative to the reference
    temperature. Set it to the lamp's temperature: a warm (low K) lamp gets
    less red and more blue. Approximate -- the sensor's own response is not
    modelled -- so it is a starting point, not a calibration.
    """
    light = _planckian_rgb(kelvin)
    neutral = _planckian_rgb(reference)
    return {channel: float(neutral[index] / light[index]) for index, channel in enumerate(BALANCE_CHANNELS)}


def balance_for_temperature(base: dict[str, float], kelvin: float) -> dict[str, float]:
    """The white-balance ratios for `base` (ratios at the reference temperature) shifted to `kelvin`."""
    multipliers = colour_temperature_multipliers(kelvin)
    return {channel: base[channel] * multipliers[channel] for channel in BALANCE_CHANNELS}


def base_for_temperature(ratios: dict[str, float], kelvin: float) -> dict[str, float]:
    """Inverse of balance_for_temperature: which reference-temperature ratios give `ratios` at `kelvin`."""
    multipliers = colour_temperature_multipliers(kelvin)
    return {channel: ratios[channel] / multipliers[channel] for channel in BALANCE_CHANNELS}


def save_camera_config(path: Path, config: dict) -> None:
    """Write the per-machine camera settings (only the known keys)."""
    payload = {key: config.get(key, default) for key, default in CONFIG_DEFAULTS.items()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_camera_config(path: Path) -> dict:
    """Read the per-machine camera settings; a missing or broken file means 'all defaults'."""
    config = dict(CONFIG_DEFAULTS)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in CONFIG_DEFAULTS:
                if key in data:
                    config[key] = data[key]
        except (OSError, ValueError, AttributeError):
            logging.exception("Failed to read %s; using camera defaults", path)
    return config


class Frame(NamedTuple):
    number: int          # increases with every new frame, so a poller can skip ones it has shown
    image: np.ndarray    # BGR, never modified after publication
    received_at: float   # time.monotonic()


class AravisCamera:
    """Streams from one Aravis camera on a background thread, keeping only the newest frame."""

    BUFFER_COUNT = 8
    POP_TIMEOUT_US = 200_000

    def __init__(self, config: dict | None = None) -> None:
        self.config = {**CONFIG_DEFAULTS, **(config or {})}
        self.pixel_format: str | None = None
        self._camera = None
        self._aravis = None
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._number = 0

    def open(self) -> None:
        try:
            import gi

            gi.require_version("Aravis", "0.8")
            from gi.repository import Aravis
        except (ImportError, ValueError) as exc:
            raise CameraError(
                "Aravis Python bindings are not installed (apt: python3-gi gir1.2-aravis-0.8)"
            ) from exc

        try:
            self._aravis = Aravis
            self._camera = Aravis.Camera.new(self.config["camera"])
            self._configure(self._camera, Aravis)
            self._stream = self._camera.create_stream(None, None)
            payload = self._camera.get_payload()
            for _ in range(self.BUFFER_COUNT):
                self._stream.push_buffer(Aravis.Buffer.new_allocate(payload))
            self._camera.start_acquisition()
        except CameraError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise CameraError(f"Could not open the camera: {exc}") from exc

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._grab_loop, args=(Aravis, self._stream, self.pixel_format), name="aravis-grab", daemon=True,
        )
        self._thread.start()

    def _configure(self, camera, aravis) -> None:
        available = self._available_pixel_formats(camera)
        try:
            self.pixel_format = choose_pixel_format(available, self.config["pixel_format"])
        except CameraError:
            if not self.config["pixel_format"]:
                raise
            # A saved format from a previous camera must not stop a newly fitted one from streaming.
            logging.warning(
                "Saved pixel format %s is not offered by this camera; choosing automatically", self.config["pixel_format"],
            )
            self.pixel_format = choose_pixel_format(available)
        camera.set_pixel_format_from_string(self.pixel_format)
        camera.set_acquisition_mode(aravis.AcquisitionMode.CONTINUOUS)

        # Free-run: a camera left in hardware-trigger mode would wait forever for a pulse
        # and the preview would never get a frame.
        if camera.is_feature_available("TriggerMode"):
            camera.clear_triggers()

        # Hikvision-based cameras ship with "HB" compression on: frames then arrive as a
        # vendor-encoded payload only their own SDK can decode, so Aravis gets nothing usable.
        if camera.is_feature_available("ImageCompressionMode"):
            camera.set_string("ImageCompressionMode", "Off")

        # GigE cameras drop frames or stay black until the packet size fits the link.
        if camera.is_gv_device():
            camera.gv_auto_packet_size()

        # Only touch exposure/gain when the config pins them: colour readings
        # need them fixed, but silently overriding a tuned camera would be worse.
        if self.config["exposure_us"] is not None:
            camera.set_exposure_time_auto(aravis.Auto.OFF)
            camera.set_exposure_time(float(self.config["exposure_us"]))
        if self.config["gain"] is not None:
            camera.set_gain_auto(aravis.Auto.OFF)
            camera.set_gain(float(self.config["gain"]))
        if self.config["frame_rate"] is not None:
            camera.set_frame_rate(float(self.config["frame_rate"]))
        if self.config["balance_ratio"] and self._balance_available(camera):
            self._write_balance_ratios(camera, self.config["balance_ratio"])

    # ---- live adjustment, called from the UI thread while streaming ----

    def _require_camera(self):
        if self._camera is None:
            raise CameraError("The camera is not open")
        return self._camera

    @staticmethod
    def _balance_available(camera) -> bool:
        return camera.is_feature_available("BalanceRatio") and camera.is_feature_available("BalanceRatioSelector")

    def _is_float_feature(self, camera, name: str) -> bool:
        return isinstance(camera.get_device().get_feature(name), self._aravis.GcFloat)

    def _write_balance_ratios(self, camera, ratios: dict) -> None:
        if camera.is_feature_available("BalanceWhiteAuto"):
            camera.set_string("BalanceWhiteAuto", "Off")
        is_float = self._is_float_feature(camera, "BalanceRatio")
        low, high = camera.get_float_bounds("BalanceRatio") if is_float else camera.get_integer_bounds("BalanceRatio")
        for channel in BALANCE_CHANNELS:
            if ratios.get(channel) is None:
                continue
            value = min(max(float(ratios[channel]), low), high)
            camera.set_string("BalanceRatioSelector", _BALANCE_SELECTORS[channel])
            if is_float:
                camera.set_float("BalanceRatio", value)
            else:
                camera.set_integer("BalanceRatio", round(value))

    def read_settings(self) -> dict:
        """Current exposure, gain and white balance, with the ranges the camera allows."""
        camera = self._require_camera()
        settings = {
            "exposure_us": camera.get_exposure_time(),
            "exposure_bounds": tuple(camera.get_exposure_time_bounds()),
            "exposure_auto_available": camera.is_exposure_auto_available(),
            "gain": None,
            "gain_bounds": None,
            "balance_ratio": None,
            "balance_bounds": None,
            "balance_is_float": False,
            "balance_auto_available": camera.is_feature_available("BalanceWhiteAuto"),
        }
        if camera.is_gain_available():
            settings["gain"] = camera.get_gain()
            settings["gain_bounds"] = tuple(camera.get_gain_bounds())
        if self._balance_available(camera):
            is_float = self._is_float_feature(camera, "BalanceRatio")
            ratios = {}
            for channel in BALANCE_CHANNELS:
                camera.set_string("BalanceRatioSelector", _BALANCE_SELECTORS[channel])
                ratios[channel] = camera.get_float("BalanceRatio") if is_float else camera.get_integer("BalanceRatio")
            settings["balance_ratio"] = ratios
            settings["balance_is_float"] = is_float
            settings["balance_bounds"] = tuple(
                camera.get_float_bounds("BalanceRatio") if is_float else camera.get_integer_bounds("BalanceRatio")
            )
        return settings

    def set_exposure(self, exposure_us: float) -> None:
        camera = self._require_camera()
        camera.set_exposure_time_auto(self._aravis.Auto.OFF)
        low, high = camera.get_exposure_time_bounds()
        camera.set_exposure_time(min(max(float(exposure_us), low), high))

    def set_gain(self, gain: float) -> None:
        camera = self._require_camera()
        camera.set_gain_auto(self._aravis.Auto.OFF)
        low, high = camera.get_gain_bounds()
        camera.set_gain(min(max(float(gain), low), high))

    def set_balance_ratios(self, ratios: dict) -> None:
        camera = self._require_camera()
        if not self._balance_available(camera):
            raise CameraError("This camera has no white-balance ratio control")
        self._write_balance_ratios(camera, ratios)

    def auto_exposure_once(self) -> None:
        """Let the camera find an exposure once; it then holds it (reads back as Off when done)."""
        self._require_camera().set_exposure_time_auto(self._aravis.Auto.ONCE)

    def auto_white_balance_once(self) -> None:
        """Let the camera balance white once on what it currently sees, then hold it."""
        self._require_camera().set_string("BalanceWhiteAuto", "Once")

    @staticmethod
    def _available_pixel_formats(camera) -> list[str]:
        getter = getattr(camera, "dup_available_pixel_formats_as_strings", None) or camera.get_available_pixel_formats_as_strings
        return list(getter())

    def _grab_loop(self, aravis, stream, pixel_format: str) -> None:
        # Everything is passed in rather than read from self: close() clears
        # the attributes while this thread may still be finishing a frame.
        while not self._stop.is_set():
            buffer = stream.timeout_pop_buffer(self.POP_TIMEOUT_US)
            if buffer is None:
                continue
            try:
                if buffer.get_status() == aravis.BufferStatus.SUCCESS:
                    image = frame_to_bgr(
                        buffer.get_data(), buffer.get_image_width(), buffer.get_image_height(), pixel_format,
                    )
                    with self._lock:
                        self._number += 1
                        self._frame = Frame(self._number, image, time.monotonic())
            except Exception:
                # One bad frame must not end the stream; a camera that only
                # ever produces bad frames shows up as a stale preview instead.
                logging.exception("Dropped an unusable camera frame")
            finally:
                stream.push_buffer(buffer)

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._camera is not None:
            try:
                self._camera.stop_acquisition()
            except Exception:
                logging.exception("Failed to stop camera acquisition")
        self._stream = None
        self._camera = None
        self._aravis = None
        with self._lock:
            self._frame = None
