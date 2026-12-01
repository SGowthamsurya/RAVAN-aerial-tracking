#!/usr/bin/env bash
# Start RAVAN RF-DETR on the Raspberry Pi. All arguments go to main.py, e.g.:
#   ./run.sh                     live camera + window      ./run.sh --no-display        headless
#   ./run.sh --benchmark         measured FPS on this Pi   ./run.sh --source clip.mp4   replay a video
#   ./run.sh --set CAMERA_INDEX=1                          ./run.sh --help
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [ ! -x .venv/bin/python ]; then
    echo "Not set up yet: run ./setup.sh once (chmod +x setup.sh first if needed)."
    exit 1
fi

ARGS=("$@")
# no desktop session (SSH, Raspberry Pi OS Lite): run headless instead of failing to open a window
if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
    case " $* " in
        *" --no-display "*|*" --selftest "*|*" --benchmark "*|*" --check "*|*" --list-cameras "*|*" --help "*|*" -h "*) ;;
        *) echo "No desktop session found: running headless (status line every 5 s, Ctrl+C to stop)."; ARGS+=(--no-display) ;;
    esac
fi
# OpenCV's window is Qt/X11: on the Wayland desktop it runs through XWayland
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"

exec .venv/bin/python main.py "${ARGS[@]}"
