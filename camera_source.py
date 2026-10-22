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
}

ROI_COLOURS_BGR = {"upper": (106, 184, 32), "lower": (39, 139, 229)}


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
        cv2.rectangle(
            shown,
            (round(x1 * shown_width), round(y1 * shown_height)),
            (round(x2 * shown_width), round(y2 * shown_height)),
            ROI_COLOURS_BGR.get(position, (255, 255, 255)),
            2,
        )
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
        self.pixel_format = choose_pixel_format(available, self.config["pixel_format"])
        camera.set_pixel_format_from_string(self.pixel_format)
        camera.set_acquisition_mode(aravis.AcquisitionMode.CONTINUOUS)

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
        with self._lock:
            self._frame = None
