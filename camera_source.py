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
import os
import threading
import time
from collections import Counter
from datetime import datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, NamedTuple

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
    "frame_rate": None,    # frames per second the camera is limited to; None = no limit (as fast as it can)
    "balance_ratio": None,  # {"red": .., "green": .., "blue": ..}; None = leave as the camera has it
    # What the 色溫 slider showed when the settings were saved. Informational:
    # balance_ratio already includes it, it only lets the slider start there.
    "colour_temperature_k": None,
    # Flat-field (shading) correction on/off. The reference itself lives in
    # flat_field.npz next to the config.
    "flat_field": False,
    # Colour-checker colour correction on/off; the fit lives in
    # colour_correction.json next to the config.
    "colour_correction": False,
}

# The 幀率 slider's range. A colour check needs only a few frames a second;
# fewer frames also means less load on the GigE link.
FRAME_RATE_RANGE = (1.0, 30.0)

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
    centre_line: bool = False,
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
    if centre_line:
        draw_centre_line(shown)
    for position, (x1, y1, x2, y2) in rois.items():
        colour = ROI_COLOURS_BGR.get(position, (255, 255, 255))
        left, top = round(x1 * shown_width), round(y1 * shown_height)
        right, bottom = round(x2 * shown_width), round(y2 * shown_height)
        cv2.rectangle(shown, (left, top), (right, bottom), colour, 2)
        # Corner handles: the boxes can be dragged and resized on the preview.
        for x, y in ((left, top), (right, top), (left, bottom), (right, bottom)):
            cv2.rectangle(shown, (x - 4, y - 4), (x + 4, y + 4), colour, -1)
    return shown


CENTRE_LINE_BGR = (0, 215, 255)


def draw_centre_line(image: np.ndarray, dash: int = 10, gap: int = 6) -> None:
    """A dashed vertical line through the middle of the picture (drawn in place).

    Lining the card up on it, and placing A and B mirror-symmetric about it,
    gives both boxes the same light.
    """
    height, width = image.shape[:2]
    x = width // 2
    for top in range(0, height, dash + gap):
        bottom = min(top + dash, height - 1)
        cv2.line(image, (x, top), (x, bottom), (0, 0, 0), 3)  # dark edge keeps it visible on white
        cv2.line(image, (x, top), (x, bottom), CENTRE_LINE_BGR, 1)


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


# ---- camera event log -------------------------------------------------
#
# A separate, plain-language log of what happened to the camera connection
# (opened, frames stopped, frames came back, control lost, closed), so a
# disconnect on the line can be explained afterwards without reading
# tracebacks. Records also reach the main application log.

camera_events = logging.getLogger("camera_events")

# Aravis buffer status nick -> what it means for the operator.
BUFFER_STATUS_TEXT = {
    "timeout": "逾時",
    "missing-packets": "封包遺失",
    "wrong-packet-id": "封包順序錯誤",
    "size-mismatch": "大小不符",
    "filling": "未收完",
    "aborted": "被中止",
    "cleared": "被清除",
    "payload-not-supported": "格式無法解讀",
    "unknown": "未知錯誤",
    "convert-failed": "無法轉換",
}


def configure_camera_event_log(path: Path, max_bytes: int = 1_000_000, backups: int = 5) -> None:
    """Write camera events to `path` (rotated, so it never grows without bound)."""
    target = str(Path(path).resolve())
    for handler in camera_events.handlers:
        if isinstance(handler, RotatingFileHandler) and handler.baseFilename == target:
            return
    handler = RotatingFileHandler(target, maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
    camera_events.addHandler(handler)
    camera_events.setLevel(logging.INFO)


def describe_bad_frames(counts: Counter) -> str:
    if not counts:
        return "無"
    return "、".join(f"{BUFFER_STATUS_TEXT.get(status, status)} {count} 張" for status, count in counts.most_common())


def describe_network_links(net_dir: Path = Path("/sys/class/net")) -> str:
    """Cable state of the wired interfaces, e.g. 'eth0 已連線' or 'eth0 網路線未連接'."""
    parts = []
    try:
        names = sorted(name for name in os.listdir(net_dir) if name.startswith(("eth", "en")))
    except OSError:
        return "網路介面狀態無法讀取"
    for name in names:
        try:
            carrier = (net_dir / name / "carrier").read_text().strip()
        except OSError:  # reading carrier fails while the interface is down
            carrier = "0"
        parts.append(f"{name} {'已連線' if carrier == '1' else '網路線未連接'}")
    return "，".join(parts) if parts else "找不到有線網路介面"


def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} 小時 {minutes} 分 {secs} 秒"
    if minutes:
        return f"{minutes} 分 {secs} 秒"
    return f"{secs} 秒"


class StreamHealth:
    """Watches the stream from the grab thread and writes outages to the camera event log.

    Pure bookkeeping on monotonic timestamps, so it can be tested without a camera.
    """

    STALL_SECONDS = 3.0      # no complete frame for this long = the stream has stopped
    SUMMARY_SECONDS = 60.0   # how often incomplete frames and ongoing outages are reported

    def __init__(self, now: float, diagnostics: Callable[[], str] = lambda: "") -> None:
        self.diagnostics = diagnostics
        self.opened_at = now
        self.last_good = now
        self.stalled = False
        self.good = 0
        self.bad: Counter = Counter()
        self.window_bad: Counter = Counter()
        self.window_start = now
        self.bad_since_good: Counter = Counter()
        self.outages = 0
        self.outage_seconds = 0.0

    def frame_ok(self, now: float) -> None:
        self.good += 1
        if self.stalled:
            gap = now - self.last_good
            self.stalled = False
            self.outage_seconds += gap
            camera_events.info("影像恢復：中斷 %s後重新收到影像", _format_duration(gap))
        self.last_good = now
        self.bad_since_good.clear()

    def frame_bad(self, status: str, now: float) -> None:
        self.bad[status] += 1
        self.window_bad[status] += 1
        self.bad_since_good[status] += 1

    def tick(self, now: float) -> None:
        silent = now - self.last_good
        if not self.stalled and silent > self.STALL_SECONDS:
            self.stalled = True
            self.outages += 1
            last_at = (datetime.now() - timedelta(seconds=silent)).strftime("%H:%M:%S")
            camera_events.warning(
                "影像中斷：已 %s沒有收到完整影像（最後一張在 %s）。這段期間的異常影像：%s。%s",
                _format_duration(silent), last_at, describe_bad_frames(self.bad_since_good), self.diagnostics(),
            )
        if now - self.window_start >= self.SUMMARY_SECONDS:
            if self.stalled:
                camera_events.warning("影像仍中斷：已持續 %s。%s", _format_duration(silent), self.diagnostics())
            elif self.window_bad:
                camera_events.warning(
                    "過去 %s 有 %d 張影像不完整：%s（偶發可忽略，持續出現請檢查網路線與網卡）",
                    _format_duration(now - self.window_start), sum(self.window_bad.values()),
                    describe_bad_frames(self.window_bad),
                )
            self.window_bad.clear()
            self.window_start = now

    def summary(self, now: float) -> str:
        outage = self.outage_seconds + (now - self.last_good if self.stalled else 0.0)
        return (
            f"本次連線 {_format_duration(now - self.opened_at)}，收到 {self.good} 張影像，"
            f"不完整 {sum(self.bad.values())} 張，中斷 {self.outages} 次共 {_format_duration(outage)}"
        )


# ---- flat-field (shading) correction ----------------------------------
#
# Uneven lighting and lens fall-off make one uniform card read brighter in
# the middle than at the sides, which shows up as a colour difference between
# two boxes that sit on the same colour. A flat field is a photo of a
# uniform white/grey card filling the view; dividing every frame by its
# (smoothed, centre-normalised) brightness evens the picture out.

FLAT_FIELD_FILENAME = "flat_field.npz"
FLAT_FIELD_FRAMES = 8              # frames averaged into one reference (beats sensor noise)
FLAT_FIELD_DOWNSCALE = 8           # the shading is smooth; a small map is enough and loads fast
FLAT_FIELD_GAIN_LIMITS = (0.5, 2.5)
FLAT_FIELD_MAX_CLIPPED = 0.005     # share of over-exposed pixels a reference may have
FLAT_FIELD_MIN_LEVEL = 30          # centre brightness (0-255) a reference must reach


class FlatField(NamedTuple):
    gain: np.ndarray                 # float32, small (downscaled) H x W x 3 multiplier map
    frame_size: tuple[int, int]      # (width, height) of the frames it was built from
    created_at: str                  # local time, ISO format
    coverage: float                  # share of the view lit at least half as bright as the centre


def build_flat_field(frames: list[np.ndarray]) -> FlatField:
    """Turn photos of a uniform card into a per-pixel, per-channel gain map.

    The gain brings every part of the view to the brightness and colour of
    the centre, so the centre (where the white balance was set) is unchanged.
    """
    if not frames:
        raise ValueError("沒有影像可以建立平場參考")
    mean = np.mean(np.stack([frame.astype(np.float32) for frame in frames]), axis=0)
    height, width = mean.shape[:2]
    clipped = float(np.mean(np.max(mean, axis=2) >= 250))
    if clipped > FLAT_FIELD_MAX_CLIPPED:
        raise ValueError(f"參考影像有 {clipped:.1%} 過曝，請降低曝光或光源亮度後再建立")

    small = cv2.resize(mean, (max(1, width // FLAT_FIELD_DOWNSCALE), max(1, height // FLAT_FIELD_DOWNSCALE)), interpolation=cv2.INTER_AREA)
    # Smooth away the card's texture and dust: only the slow shading should remain.
    smooth = cv2.GaussianBlur(small, (0, 0), max(small.shape[:2]) / 40)
    small_height, small_width = smooth.shape[:2]
    centre = smooth[int(small_height * 0.4):int(small_height * 0.6) + 1, int(small_width * 0.4):int(small_width * 0.6) + 1]
    target = np.median(centre.reshape(-1, 3), axis=0)
    if float(target.min()) < FLAT_FIELD_MIN_LEVEL:
        raise ValueError("參考影像中央太暗，請確認白卡在畫面中且光源已開啟")

    coverage = float(np.mean(np.min(smooth / target, axis=2) >= 0.5))
    gain = np.clip(target / np.maximum(smooth, 1.0), *FLAT_FIELD_GAIN_LIMITS).astype(np.float32)
    return FlatField(gain, (width, height), datetime.now().isoformat(timespec="seconds"), coverage)


def save_flat_field(path: Path, flat_field: FlatField) -> None:
    with open(path, "wb") as handle:  # a file handle stops numpy from renaming the file
        np.savez(
            handle, gain=flat_field.gain, frame_size=np.array(flat_field.frame_size),
            created_at=np.array(flat_field.created_at), coverage=np.array(flat_field.coverage),
        )


def load_flat_field(path: Path) -> FlatField:
    with np.load(path, allow_pickle=False) as data:
        gain = data["gain"].astype(np.float32)
        if gain.ndim != 3 or gain.shape[2] != 3:
            raise ValueError(f"{path} is not a flat-field reference")
        return FlatField(gain, tuple(int(v) for v in data["frame_size"]), str(data["created_at"]), float(data["coverage"]))


def flat_field_gain_map(flat_field: FlatField, width: int, height: int) -> np.ndarray:
    """The gain map at full frame size (smooth, so linear upscaling is exact enough)."""
    return cv2.resize(flat_field.gain, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_flat_field(image: np.ndarray, gain_map: np.ndarray) -> np.ndarray:
    """A corrected copy of a BGR frame (about 20 ms for 2200x2048 on a Raspberry Pi 5)."""
    return cv2.multiply(image, gain_map, dtype=cv2.CV_8U)


def describe_flat_field(flat_field: FlatField) -> str:
    created = flat_field.created_at.replace("T", " ")[:16]
    return f"建立於 {created}，白卡覆蓋率 {flat_field.coverage:.0%}"


def restore_flat_field(camera: "AravisCamera", path: Path) -> str | None:
    """Switch the saved flat field on if the config asks for it. Returns a problem to show, or None."""
    if not camera.config.get("flat_field"):
        return None
    try:
        camera.set_flat_field(load_flat_field(path))
    except (OSError, ValueError, KeyError) as exc:
        logging.exception("Could not load the flat-field reference %s", path)
        camera_events.warning("平場校正設定為開啟，但無法讀取參考檔 %s（%s），本次未補正", Path(path).name, exc)
        return "平場校正參考檔無法讀取，本次未補正"
    return None


class Frame(NamedTuple):
    number: int          # increases with every new frame, so a poller can skip ones it has shown
    image: np.ndarray    # BGR (flat-field corrected when that is on), never modified after publication
    received_at: float   # time.monotonic()
    raw: np.ndarray | None = None  # the frame before flat-field correction


class AravisCamera:
    """Streams from one Aravis camera on a background thread, keeping only the newest frame."""

    BUFFER_COUNT = 8
    POP_TIMEOUT_US = 200_000
    # Kernel receive buffer for the GigE stream socket. Aravis' default (about
    # one frame) overflows on a Raspberry Pi 5 at full rate: thousands of
    # packets a second then have to be re-sent. 32 MB brought that to zero.
    # The kernel caps it at net.core.rmem_max (set in /etc/sysctl.d/60-aravis-gige.conf).
    SOCKET_BUFFER_BYTES = 32 * 1024 * 1024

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
        self._health: StreamHealth | None = None
        self._control_lost = False
        self._flat_field: FlatField | None = None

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
            self._tune_stream(self._stream, Aravis)
            payload = self._camera.get_payload()
            for _ in range(self.BUFFER_COUNT):
                self._stream.push_buffer(Aravis.Buffer.new_allocate(payload))
            self._camera.start_acquisition()
        except CameraError as exc:
            camera_events.error("無法開啟相機：%s。%s", exc, describe_network_links())
            self.close()
            raise
        except Exception as exc:
            camera_events.error("無法開啟相機：%s。%s", exc, describe_network_links())
            self.close()
            raise CameraError(f"Could not open the camera: {exc}") from exc

        self._watch_control(self._camera)
        camera_events.info("相機已開啟：%s，格式 %s", self._describe_camera(self._camera), self.pixel_format)
        self._control_lost = False
        self._health = StreamHealth(time.monotonic(), self._diagnostics)
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._grab_loop, args=(Aravis, self._stream, self.pixel_format), name="aravis-grab", daemon=True,
        )
        self._thread.start()

    def _tune_stream(self, stream, aravis) -> None:
        if not isinstance(stream, aravis.GvStream):
            return
        try:
            stream.set_property("socket-buffer", aravis.GvStreamSocketBuffer.FIXED)
            stream.set_property("socket-buffer-size", self.SOCKET_BUFFER_BYTES)
        except Exception:
            logging.exception("Could not enlarge the camera stream's socket buffer")

    def _watch_control(self, camera) -> None:
        """Log the GigE heartbeat failing: after that the camera stops listening to us."""
        try:
            camera.get_device().connect("control-lost", self._on_control_lost)
        except Exception:
            logging.exception("Could not watch the camera for control loss")

    def _on_control_lost(self, *_args) -> None:
        # Called from an Aravis thread.
        self._control_lost = True
        camera_events.error(
            "相機控制連線中斷（心跳逾時）：相機已不再接受本程式控制，請按「關閉相機」後重新開啟。%s",
            describe_network_links(),
        )

    @staticmethod
    def _describe_camera(camera) -> str:
        parts = []
        for label, getter in (("型號", "get_model_name"), ("序號", "get_device_serial_number")):
            try:
                parts.append(f"{label} {getattr(camera, getter)()}")
            except Exception:
                pass
        try:
            parts.append(f"IP {camera.get_device().get_device_address().to_string()}")
        except Exception:
            pass
        return "，".join(parts) or "未知相機"

    def _diagnostics(self) -> str:
        """Context written next to an outage. Runs on the grab thread: no camera feature access here."""
        parts = [describe_network_links(), "相機控制：" + ("已失去（心跳逾時）" if self._control_lost else "正常")]
        stream = self._stream
        if stream is not None:
            try:
                completed, failures, underruns = self._aravis.Stream.get_statistics(stream)
                parts.append(f"串流統計：完成 {completed}、失敗 {failures}、緩衝不足 {underruns}")
            except Exception:
                pass
            try:
                resent, missing = self._aravis.GvStream.get_statistics(stream)
                parts.append(f"重送封包 {resent}、遺失封包 {missing}")
            except Exception:
                pass
        return "；".join(parts)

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
            self._auto_off(camera, "ExposureAuto")
            camera.set_exposure_time(float(self.config["exposure_us"]))
        if self.config["gain"] is not None:
            self._auto_off(camera, "GainAuto")
            camera.set_gain(float(self.config["gain"]))
        if camera.is_frame_rate_available():
            try:
                self._write_frame_rate(camera, self.config["frame_rate"])
            except Exception:
                logging.exception("Could not apply the frame-rate setting")
        if self.config["balance_ratio"] and self._balance_available(camera):
            self._write_balance_ratios(camera, self.config["balance_ratio"])

    # ---- live adjustment, called from the UI thread while streaming ----

    def _require_camera(self):
        if self._camera is None:
            raise CameraError("The camera is not open")
        return self._camera

    @staticmethod
    def _auto_off(camera, feature: str) -> None:
        """Switch an automatic mode (ExposureAuto, GainAuto, ...) off, writing only if it is not already off.

        Some cameras (Hikvision-based ones among them) refuse writes to these
        features while streaming, even when the value would not change. Skipping
        the redundant write keeps manual adjustment working on them.
        """
        if camera.is_feature_available(feature) and camera.get_string(feature) != "Off":
            camera.set_string(feature, "Off")

    @staticmethod
    def _balance_available(camera) -> bool:
        return camera.is_feature_available("BalanceRatio") and camera.is_feature_available("BalanceRatioSelector")

    def _is_float_feature(self, camera, name: str) -> bool:
        return isinstance(camera.get_device().get_feature(name), self._aravis.GcFloat)

    def _write_balance_ratios(self, camera, ratios: dict) -> None:
        self._auto_off(camera, "BalanceWhiteAuto")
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

    @staticmethod
    def _write_frame_rate(camera, fps: float | None) -> None:
        """Limit the camera to `fps` frames a second; None lets it run as fast as it can."""
        if fps is None:
            camera.set_frame_rate_enable(False)
            return
        low, high = camera.get_frame_rate_bounds()
        camera.set_frame_rate(min(max(float(fps), low), high))  # also switches the limit on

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
            "frame_rate": None,
            "frame_rate_bounds": None,
            "frame_rate_limited": False,
        }
        if camera.is_frame_rate_available():
            settings["frame_rate"] = camera.get_frame_rate()
            settings["frame_rate_bounds"] = tuple(camera.get_frame_rate_bounds())
            try:
                settings["frame_rate_limited"] = bool(camera.get_frame_rate_enable())
            except Exception:  # no enable switch: a set rate always applies
                settings["frame_rate_limited"] = True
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
        self._auto_off(camera, "ExposureAuto")
        low, high = camera.get_exposure_time_bounds()
        camera.set_exposure_time(min(max(float(exposure_us), low), high))

    def set_gain(self, gain: float) -> None:
        camera = self._require_camera()
        self._auto_off(camera, "GainAuto")
        low, high = camera.get_gain_bounds()
        camera.set_gain(min(max(float(gain), low), high))

    def set_frame_rate(self, fps: float | None) -> None:
        camera = self._require_camera()
        if not camera.is_frame_rate_available():
            raise CameraError("This camera has no frame-rate control")
        self._write_frame_rate(camera, fps)

    @property
    def flat_field(self) -> FlatField | None:
        return self._flat_field

    def set_flat_field(self, flat_field: FlatField | None) -> None:
        """Correct every following frame with this flat field (None = no correction)."""
        self._flat_field = flat_field  # one reference swap: the grab thread sees old or new, never half
        if flat_field is None:
            camera_events.info("平場校正：關閉")
        else:
            camera_events.info("平場校正：開啟（%s）", describe_flat_field(flat_field))

    def received_frame_count(self) -> int:
        """How many good frames have arrived since opening (for measuring the real frame rate)."""
        with self._lock:
            return self._number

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
        health = self._health
        gain_key, gain_map = None, None
        while not self._stop.is_set():
            buffer = stream.timeout_pop_buffer(self.POP_TIMEOUT_US)
            if buffer is not None:
                try:
                    status = buffer.get_status()
                    if status == aravis.BufferStatus.SUCCESS:
                        raw = frame_to_bgr(
                            buffer.get_data(), buffer.get_image_width(), buffer.get_image_height(), pixel_format,
                        )
                        image = raw
                        flat_field = self._flat_field
                        if flat_field is not None:
                            key = (id(flat_field), raw.shape[1], raw.shape[0])
                            if key != gain_key:
                                if flat_field.frame_size != (raw.shape[1], raw.shape[0]):
                                    logging.warning("Flat field built at %s, frames are %sx%s; scaling it", flat_field.frame_size, raw.shape[1], raw.shape[0])
                                gain_key, gain_map = key, flat_field_gain_map(flat_field, raw.shape[1], raw.shape[0])
                            image = apply_flat_field(raw, gain_map)
                        with self._lock:
                            self._number += 1
                            self._frame = Frame(self._number, image, time.monotonic(), raw)
                        health.frame_ok(time.monotonic())
                    else:
                        health.frame_bad(getattr(status, "value_nick", str(status)), time.monotonic())
                except Exception:
                    # One bad frame must not end the stream; a camera that only
                    # ever produces bad frames shows up as a stale preview instead.
                    logging.exception("Dropped an unusable camera frame")
                    health.frame_bad("convert-failed", time.monotonic())
                finally:
                    stream.push_buffer(buffer)
            try:
                health.tick(time.monotonic())
            except Exception:
                logging.exception("Camera health check failed")

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._health is not None:
            camera_events.info("相機已關閉：%s", self._health.summary(time.monotonic()))
            self._health = None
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
