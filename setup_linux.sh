#!/usr/bin/env bash
# One-time system setup for Raspberry Pi OS / Debian / Ubuntu.
# Installs what pip cannot: Tk, the Aravis camera library with its Python
# (GObject) bindings, and a CJK font for the on-screen Chinese text.
#
#   bash setup_linux.sh
#
# Afterwards, start the application with: bash start_operator_ui.sh
set -euo pipefail

if [ "$(id -u)" -eq 0 ]; then
  SUDO=""
else
  SUDO="sudo"
fi

$SUDO apt-get update
$SUDO apt-get install -y \
  python3 python3-venv python3-tk python3-pil.imagetk \
  python3-gi gir1.2-aravis-0.8 aravis-tools \
  fonts-noto-cjk

echo
echo "Checking that the camera library is visible from Python..."
if python3 -c "import gi; gi.require_version('Aravis', '0.8'); from gi.repository import Aravis; Aravis.update_device_list(); print('Aravis OK,', Aravis.get_n_devices(), 'camera(s) found')"; then
  echo "Run 'arv-tool-0.8' to list cameras and 'arv-viewer-0.8' to look at one."
else
  echo "Aravis is not usable from Python yet. If apt could not find gir1.2-aravis-0.8," >&2
  echo "build it from https://github.com/AravisProject/aravis (meson, with -Dintrospection=enabled)." >&2
  exit 1
fi
