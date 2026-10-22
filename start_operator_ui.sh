#!/usr/bin/env bash
# Linux / Raspberry Pi counterpart of start_operator_ui.bat.
#
#   bash start_operator_ui.sh          start the operator UI
#   bash start_operator_ui.sh --check  only verify the environment
#
# First time on a new machine, run setup_linux.sh once (needs sudo).
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

VENV_DIR=".venv"
PYTHON_BIN="${PYTHON:-python3}"

if ! "$PYTHON_BIN" -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" 2>/dev/null; then
  echo "Python 3.9 or newer was not found. Install it (sudo apt install python3) and run this again." >&2
  exit 1
fi

# --system-site-packages is required: the Aravis Python bindings (gi) come
# from apt and are not on PyPI, so the virtualenv must be able to see them.
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "Creating virtual environment in $VENV_DIR ..."
  "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
fi
PY="$VENV_DIR/bin/python"

if ! "$PY" -c "import tkinter; from PIL import ImageTk" 2>/dev/null; then
  echo "Tk or Pillow's Tk support is missing. Run: bash setup_linux.sh" >&2
  exit 1
fi

if ! "$PY" -c "import cv2, numpy, PIL" 2>/dev/null; then
  echo "First-time setup: installing required packages..."
  "$PY" -m pip install -r requirements.txt
fi

# The camera is optional: without Aravis the photo / folder modes still work.
if "$PY" -c "import gi; gi.require_version('Aravis', '0.8'); from gi.repository import Aravis" 2>/dev/null; then
  echo "Camera support: Aravis found."
else
  echo "Camera support: Aravis NOT found (photo and folder modes still work; run setup_linux.sh to enable the camera)." >&2
fi

if [ "${1:-}" = "--check" ]; then
  echo "Environment check passed."
  exit 0
fi

# Started from SSH or a service there is no DISPLAY; use the Pi's own screen.
if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
  export DISPLAY=":0"
fi

exec "$PY" operator_ui.py
