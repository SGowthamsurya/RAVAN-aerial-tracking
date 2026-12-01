#!/usr/bin/env bash
# One-time setup of RAVAN RF-DETR on a Raspberry Pi 5 (64-bit Raspberry Pi OS). Run from anywhere:   chmod +x setup.sh && ./setup.sh
# Creates ./.venv inside this folder, installs requirements.txt (prebuilt aarch64 wheels, nothing is compiled), checks the model file,
# then runs the selftest (the model on bundled frames vs the PC app's results). Re-running it is safe.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

say() { printf '\n== %s\n' "$*"; }

say "System"
ARCH="$(uname -m)"
MODEL="$(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo unknown)"
echo "board: $MODEL | arch: $ARCH | $(nproc) CPUs | RAM $(awk '/MemTotal/ {printf "%.1f GB", $2/1048576}' /proc/meminfo)"
if [ "$ARCH" != "aarch64" ]; then
    echo "ERROR: this needs the 64-bit (aarch64) Raspberry Pi OS; this system is '$ARCH'. ONNX Runtime has no 32-bit ARM wheels."
    exit 1
fi
PY="$(command -v python3 || true)"
if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "ERROR: Python 3.11 or newer is required (Raspberry Pi OS Bookworm has 3.11, Trixie 3.13)."
    exit 1
fi
echo "python: $("$PY" --version)"

# system packages: venv support, and the two libraries OpenCV's window needs (missing on Raspberry Pi OS Lite)
NEED=()
"$PY" -c 'import ensurepip, venv' 2>/dev/null || NEED+=(python3-venv)
for pkg in libgl1 libglib2.0-0; do
    dpkg -s "$pkg" >/dev/null 2>&1 || NEED+=("$pkg")
done
if [ ${#NEED[@]} -gt 0 ]; then
    say "Installing system packages: ${NEED[*]} (sudo)"
    sudo apt-get update
    sudo apt-get install -y "${NEED[@]}"
fi

say "Python environment (.venv)"
if [ ! -x .venv/bin/python ]; then
    "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt

say "Model file"
.venv/bin/python - <<'EOF'
import hashlib, json, os, sys
m = os.path.join("models", "ravan_model_b.onnx")
meta = json.load(open(os.path.splitext(m)[0] + ".json"))
h = hashlib.sha256()
with open(m, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
ok = h.hexdigest() == meta["onnx_sha256"]
print(f"{m}: {os.path.getsize(m) / 2**20:.1f} MiB, SHA-256 {'OK' if ok else 'MISMATCH (incomplete copy?)'}")
sys.exit(0 if ok else 1)
EOF

chmod +x run.sh setup.sh 2>/dev/null || true
mkdir -p logs output

say "Selftest (model on bundled held-out frames vs the PC app's detections)"
.venv/bin/python main.py --selftest

say "Setup complete. Start the application with:  ./run.sh      (measured benchmark: ./run.sh --benchmark)"
