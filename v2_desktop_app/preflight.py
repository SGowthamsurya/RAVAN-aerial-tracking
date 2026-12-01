"""RAVAN launch preflight. RAVAN.bat runs this BEFORE the desktop app starts.

  1. Frees the Arduino port and the camera from a stale RAVAN backend left behind by a crashed / half-closed run.
  2. Scans the serial ports, identifies the Arduino and checks that it runs the RAVAN servo firmware. If it does not (or runs a
     different version) it is flashed with firmware/RAVAN_Servo through arduino-cli, then verified again.
  3. Scans the cameras, picks the one RAVAN uses (CAMERA_AUTO) and proves that it delivers frames (retries while it is busy).
  4. Checks for a usable CUDA GPU; if there is none, forces DEVICE=cpu / ALLOW_CPU=true / DETECTOR=A so the app still runs
     (Model B needs CUDA unconditionally and is never selected automatically).
  5. Writes the verified settings for the launcher (output/preflight_args.txt) so the app starts on exactly what was tested.

Safety:
  * Only a board that answers the RAVAN HELLO is trusted as RAVAN. Any other Arduino is flashed only when it is the single
    candidate, was chosen by the user at the prompt, or is the board the user chose last time (remembered by USB serial number).
  * Auto-flash needs a positive ATmega328P signature read (read-only) first; any other chip is never written.
  * Only python processes started from THIS virtual environment that run a ``main.py`` are treated as stale RAVAN backends.
  * Opening the serial port resets the Arduino (trigger servo goes to its 90 deg rest pose), exactly as the app itself does.

Exit code: 0 = everything verified, 2 = something is missing or failed (the launcher then asks whether to start anyway).
Options: --check-only (change nothing: no kill, no flash)  --no-flash  --no-camera  --port COMx  --force-flash
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SKETCH = ROOT / "firmware" / "RAVAN_Servo"
BUILD = ROOT / "output" / "firmware_build"
ARGS_FILE = ROOT / "output" / "preflight_args.txt"
STATE_FILE = ROOT / "output" / "preflight_state.json"
REPORT_FILE = ROOT / "output" / "preflight.json"
CLI_FALLBACK = r"C:\Program Files\Arduino CLI\arduino-cli.exe"
CAMERA_HOLDERS = ("WindowsCamera", "Teams", "ms-teams", "Zoom", "obs64", "Skype", "Discord", "chrome", "msedge", "firefox", "CameraHost")


def say(level: str, msg: str) -> None:
    tag = {"ok": "[ OK ]", "info": "[ .. ]", "warn": "[WARN]", "fail": "[FAIL]", "ask": "[ ?? ]"}[level]
    print(f"{tag} {msg}", flush=True)


def head(title: str) -> None:
    print(f"\n--- {title} " + "-" * max(4, 58 - len(title)), flush=True)


# ------------------------------------------------------------------------------------------------ state
def load_state() -> Dict[str, str]:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: Dict[str, str]) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def source_version() -> str:
    try:
        text = (SKETCH / "ravan_core.h").read_text(encoding="utf-8", errors="replace")
        m = re.search(r'#define\s+RAVAN_FW_VERSION\s+"([^"]+)"', text)
        return m.group(1) if m else "?"
    except OSError:
        return "?"


# ------------------------------------------------------------------------------------------------ stale backends
def find_stale_backends() -> List[Tuple[int, str]]:
    """RAVAN backends (``main.py`` run by this venv's python) that nobody is using any more. Never matches other python programs."""
    script = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
              "Select-Object ProcessId,ExecutablePath,CommandLine | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30).stdout.strip()
        rows = json.loads(out) if out else []
    except Exception:
        return []
    rows = rows if isinstance(rows, list) else [rows]
    mine = os.path.normcase(os.path.abspath(sys.executable))
    found = []
    for r in rows:
        exe = os.path.normcase(os.path.abspath(r.get("ExecutablePath") or ""))
        cmd = r.get("CommandLine") or ""
        if exe == mine and r.get("ProcessId") != os.getpid() and re.search(r"(^|[\s\\\"])main\.py\b", cmd):
            found.append((int(r["ProcessId"]), cmd.strip()))
    return found


def stage_stale(check_only: bool) -> None:
    head("Leftover RAVAN processes")
    stale = find_stale_backends()
    if not stale:
        say("ok", "no stale RAVAN backend is holding the Arduino port or the camera")
        return
    for pid, cmd in stale:
        short = cmd if len(cmd) < 90 else cmd[:87] + "..."
        if check_only:
            say("warn", f"stale RAVAN backend, pid {pid}: {short} (not stopped: --check-only)")
            continue
        r = subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, text=True)
        say("ok" if r.returncode == 0 else "warn", f"stopped stale RAVAN backend, pid {pid}" if r.returncode == 0
            else f"could not stop pid {pid}: {(r.stderr or r.stdout).strip()}")
    if not check_only:
        time.sleep(1.5)                                  # let Windows release the COM port and the camera


# ------------------------------------------------------------------------------------------------ serial
@dataclasses.dataclass
class Probe:
    kind: str                       # ravan | other | silent | busy
    firmware: str = ""
    text: str = ""


@dataclasses.dataclass
class Port:
    device: str
    desc: str
    vid: Optional[int]
    serial_number: str
    role: str                       # arduino | bluetooth | other
    probe: Optional[Probe] = None


def scan_ports() -> List[Port]:
    from serial.tools import list_ports
    from servo_controller import ARDUINO_VIDS
    ports = []
    for p in list_ports.comports():
        hwid, desc = (p.hwid or ""), (p.description or "")
        if "BTHENUM" in hwid.upper() or "bluetooth" in desc.lower():
            role = "bluetooth"
        elif p.vid in ARDUINO_VIDS or "arduino" in desc.lower() or "ch340" in desc.lower():
            role = "arduino"
        else:
            role = "other"
        ports.append(Port(p.device, desc, p.vid, p.serial_number or "", role))
    return sorted(ports, key=lambda x: int(re.sub(r"\D", "", x.device) or 0))


def probe_port(device: str, baud: int, listen_s: float = 5.0) -> Probe:
    """Open the port (this resets the Arduino) and listen for the RAVAN HELLO; ask for it again after the boot delay."""
    import serial
    import protocol as proto
    try:
        ser = serial.Serial(device, baud, timeout=0.05, write_timeout=1.0)
    except Exception as exc:
        return Probe("busy", text=str(exc).splitlines()[0][:120])
    reader, raw = proto.LineReader(), bytearray()
    t0, asked = time.monotonic(), 0
    try:
        while time.monotonic() - t0 < listen_s:
            data = ser.read(256)
            raw += data
            for line in reader.feed(data):
                try:
                    msg = proto.parse_line(line)
                except Exception:
                    continue
                if isinstance(msg, proto.Hello):
                    return Probe("ravan", firmware=msg.firmware)
            if time.monotonic() - t0 > 2.2 + 1.4 * asked and asked < 2:
                try:
                    ser.write(proto.encode_hello())
                except Exception:
                    pass
                asked += 1
    finally:
        try:
            ser.close()
        except Exception:
            pass
    text = bytes(raw).decode("utf-8", "replace").strip().replace("\r", " ").replace("\n", " ")
    return Probe("other" if text else "silent", text=text[:90])


def describe(p: Port) -> str:
    vid = f"VID {p.vid:04X}" if p.vid else "no USB id"
    return f"{p.device}  {p.desc}  ({vid}{', SN ' + p.serial_number if p.serial_number else ''})"


def ask_choice(prompt: str, options: List[str]) -> Optional[int]:
    if not sys.stdin or not sys.stdin.isatty():
        return None
    print(prompt)
    for i, o in enumerate(options, 1):
        print(f"      {i}) {o}")
    try:
        raw = input("      number, or Enter to skip: ").strip()
    except EOFError:
        return None
    return int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(options) else None


# ------------------------------------------------------------------------------------------------ flashing
def arduino_cli() -> Optional[str]:
    return shutil.which("arduino-cli") or (CLI_FALLBACK if os.path.exists(CLI_FALLBACK) else None)


def avrdude_tool() -> Optional[Tuple[Path, Path]]:
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Arduino15" / "packages" / "arduino" / "tools" / "avrdude"
    exes = sorted(base.glob("*/bin/avrdude.exe"))
    if not exes:
        return None
    exe = exes[-1]
    return exe, exe.parent.parent / "etc" / "avrdude.conf"


def identify_chip(device: str) -> Optional[Tuple[str, str]]:
    """Read-only: ask the bootloader for the chip signature. Returns (fqbn, label) for an ATmega328P board, else None."""
    tool = avrdude_tool()
    if tool is None:
        return None
    exe, conf = tool
    for baud, fqbn, label in ((115200, "arduino:avr:uno", "Uno / Nano with the standard bootloader"),
                              (57600, "arduino:avr:nano:cpu=atmega328old", "Nano with the old bootloader")):
        try:
            r = subprocess.run([str(exe), "-C", str(conf), "-p", "atmega328p", "-c", "arduino", "-P", device, "-b", str(baud), "-n", "-v"],
                               capture_output=True, text=True, timeout=75)
        except subprocess.TimeoutExpired:
            continue
        if re.search(r"Device signature = 1E 95 0F", (r.stdout or "") + (r.stderr or "")):
            return fqbn, label
    return None


def tail(text: str, n: int = 8) -> str:
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return "\n".join("        " + ln for ln in lines[-n:])


def flash(device: str) -> bool:
    cli = arduino_cli()
    if cli is None:
        say("fail", "arduino-cli was not found (looked on PATH and in C:\\Program Files\\Arduino CLI) - cannot flash")
        return False
    say("info", f"{device}: reading the chip signature (read-only) ...")
    chip = identify_chip(device)
    if chip is None:
        say("fail", f"{device}: not an ATmega328P board with an Arduino bootloader (or the port is busy) - RAVAN will NOT write to it")
        return False
    fqbn, label = chip
    say("ok", f"{device}: ATmega328P, {label}")
    out_dir = BUILD / re.sub(r"[^A-Za-z0-9]+", "_", fqbn)
    say("info", f"compiling RAVAN_Servo {source_version()} for {fqbn} ...")
    r = subprocess.run([cli, "compile", "--fqbn", fqbn, "--output-dir", str(out_dir), str(SKETCH)], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        say("fail", "compile failed:\n" + tail(r.stdout + "\n" + r.stderr))
        return False
    say("info", f"uploading to {device} (the Arduino resets) ...")
    r = subprocess.run([cli, "upload", "-p", device, "--fqbn", fqbn, "--input-dir", str(out_dir), "--verify"],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        say("fail", "upload failed:\n" + tail(r.stdout + "\n" + r.stderr))
        return False
    say("ok", "firmware uploaded and verified by the bootloader")
    return True


def stage_arduino(cfg, args, report: Dict) -> Optional[str]:
    """Returns the verified serial port, or None."""
    head("Arduino")
    want = source_version()
    ports = scan_ports()
    if not ports:
        say("fail", "Windows reports no serial ports at all - is the Arduino plugged in (USB cable with data lines)?")
        return None
    for p in ports:
        say("info", ("skipped, Bluetooth link: " if p.role == "bluetooth" else "candidate Arduino: " if p.role == "arduino"
                     else "skipped, not an Arduino: ") + describe(p))
    cands = [p for p in ports if p.role == "arduino" and (not args.port or p.device.upper() == args.port.upper())]
    if args.port and not cands:
        say("fail", f"--port {args.port}: no Arduino-like port with that name")
        return None
    if not cands:
        say("fail", "no Arduino-like USB serial port found - plug the Arduino in, then run RAVAN.bat again")
        return None

    for p in cands:
        say("info", f"{p.device}: opening and listening for the RAVAN firmware (the board resets, ~5 s) ...")
        p.probe = probe_port(p.device, cfg.baud_rate)
        pr = p.probe
        if pr.kind == "ravan":
            say("ok", f"{p.device}: RAVAN firmware {pr.firmware} (this launcher carries {want})")
        elif pr.kind == "busy":
            say("warn", f"{p.device}: cannot be opened ({pr.text}) - another program is using it (Arduino IDE / Serial Monitor / PuTTY / another RAVAN?)")
        elif pr.kind == "other":
            say("warn", f"{p.device}: NOT the RAVAN firmware - it says: \"{pr.text}\"")
        else:
            say("warn", f"{p.device}: no answer - not the RAVAN firmware (or no sketch / wrong speed)")

    state = load_state()
    ravan = [p for p in cands if p.probe.kind == "ravan"]
    target: Optional[Port] = None
    if len(ravan) == 1:
        target = ravan[0]
    elif len(ravan) > 1:
        known = [p for p in ravan if p.serial_number and p.serial_number == state.get("arduino_sn")]
        target = known[0] if known else ravan[0]
        say("warn", f"several boards run the RAVAN firmware, using {target.device}" + ("" if known else " (the first; use --port COMx to choose)"))
    else:
        flashable = [p for p in cands if p.probe.kind in ("other", "silent")]
        if not flashable:
            say("fail", "no usable Arduino: every candidate port is busy or unreadable")
            return None
        known = [p for p in flashable if p.serial_number and p.serial_number == state.get("arduino_sn")]
        if len(flashable) == 1:
            target = flashable[0]
        elif known:
            target = known[0]
            say("info", f"{target.device} is the board you chose last time")
        else:
            i = ask_choice("[ ?? ] several Arduino-like boards, none runs RAVAN. Which one is the RAVAN gimbal "
                           "(it will be OVERWRITTEN with the RAVAN firmware)?", [describe(p) for p in flashable])
            if i is None:
                say("fail", "not flashing anything: several boards and no choice made (run again and pick one, or use --port COMx)")
                return None
            target = flashable[i]

    needs = target.probe.kind != "ravan" or target.probe.firmware != want or args.force_flash
    if needs:
        if args.check_only or args.no_flash:
            say("warn", f"{target.device} needs the RAVAN firmware {want} but flashing is disabled (--check-only / --no-flash)")
            return None
        why = ("runs another sketch" if target.probe.kind != "ravan" else f"runs {target.probe.firmware}, expected {want}")
        say("info", f"{target.device} {why}: flashing RAVAN_Servo {want}")
        if not flash(target.device):
            return None
        time.sleep(1.0)
        say("info", f"{target.device}: checking the new firmware ...")
        target.probe = probe_port(target.device, cfg.baud_rate)
        if target.probe.kind != "ravan" or target.probe.firmware != want:
            say("fail", f"{target.device}: after flashing it still does not answer as RAVAN {want} (got: {target.probe.kind} {target.probe.firmware or target.probe.text})")
            return None
        say("ok", f"{target.device}: RAVAN firmware {target.probe.firmware} verified after flashing")
        report["flashed"] = True
    if target.serial_number:
        state["arduino_sn"] = target.serial_number
    state["arduino_port"] = target.device
    if not args.check_only:
        save_state(state)
    report["arduino"] = {"port": target.device, "firmware": target.probe.firmware, "serial_number": target.serial_number}
    return target.device


# ------------------------------------------------------------------------------------------------ camera
def try_open(idx: int, api: int, cfg) -> Optional[Tuple[int, int]]:
    import cv2
    cap = cv2.VideoCapture(idx, api)
    try:
        if not cap.isOpened():
            return None
        if cfg.camera_fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*cfg.camera_fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera_height)
        end = time.monotonic() + 4.0
        while time.monotonic() < end:
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame.shape[1], frame.shape[0]
            time.sleep(0.05)
        return None
    finally:
        cap.release()


def possible_holders() -> List[str]:
    try:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=20).stdout.lower()
    except Exception:
        return []
    return [n for n in CAMERA_HOLDERS if f'"{n.lower()}.exe"' in out]


def stage_camera(cfg, report: Dict) -> Optional[str]:
    """Returns the camera backend that delivered a frame, or None."""
    head("Camera")
    import cv2
    import camera_discovery as cd
    try:
        devs = cd.enumerate_devices()
    except Exception as exc:
        say("fail", f"cannot list the cameras: {str(exc).splitlines()[0]}")
        return None
    for d in devs:
        say("info", f"{d.name}  [{d.kind}]  DirectShow {d.dshow_index}, MSMF {d.msmf_index}")
    try:
        dev = cd.choose_kind(devs, cfg.camera_auto)
    except cd.CameraSetupError as exc:
        say("fail", str(exc).splitlines()[0])
        return None
    say("info", f"RAVAN uses the {cfg.camera_auto} camera: {dev.name}")
    order = [cfg.camera_backend] + [b for b in ("dshow", "msmf") if b != cfg.camera_backend]
    api = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    rounds = 3
    for rnd in range(1, rounds + 1):
        for be in order:
            idx = dev.index_for(be)
            if idx is None:
                continue
            got = try_open(idx, api[be], cfg)
            if got:
                say("ok", f"{dev.name}: {got[0]}x{got[1]} frames received (backend {be}, index {idx})")
                if be != cfg.camera_backend:
                    say("warn", f"the configured backend '{cfg.camera_backend}' failed; the app will use '{be}' this time")
                report["camera"] = {"name": dev.name, "backend": be, "index": idx, "width": got[0], "height": got[1]}
                time.sleep(0.5)                                # let DirectShow release it before the app opens it
                return be
        if rnd < rounds:
            say("warn", f"{dev.name} did not deliver a frame (attempt {rnd}/{rounds}) - it is busy or still releasing, retrying ...")
            time.sleep(2.0)
    say("fail", f"{dev.name} would not open or give frames after {rounds} attempts")
    holders = possible_holders()
    if holders:
        say("info", "programs that may be holding the camera (close them): " + ", ".join(holders))
    say("info", "also try: unplug the camera USB cable, wait 3 s, plug it into another USB port, then run RAVAN.bat again")
    return None


# ------------------------------------------------------------------------------------------------ main
def stage_gpu() -> List[str]:
    """Returns --set overrides so the app runs on whatever this PC actually has. Model B is never forced on; it stays off
    unless the launcher/user explicitly asks for it (needs CUDA + the training deps, which a shared/CPU-only PC lacks)."""
    try:
        import torch
        if torch.cuda.is_available():
            say("ok", f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
            return []
        if torch.version.cuda is None:
            say("warn", "torch has no CUDA support built in (a CPU-only wheel got installed) - re-run setup.bat")
        else:
            say("warn", f"torch has CUDA {torch.version.cuda} support but found no usable GPU - "
                        "update the NVIDIA driver (nvidia-smi should list the GPU) and check Windows 'Graphics settings' "
                        "hasn't forced this app onto the integrated/AMD GPU")
    except Exception as exc:
        say("warn", f"could not check for a GPU ({exc}); assuming none")
    say("info", "running on CPU (Model A)")
    return ["--set", "DEVICE=cpu", "--set", "ALLOW_CPU=true", "--set", "DETECTOR=A"]


def main() -> int:
    ap = argparse.ArgumentParser(description="RAVAN launch preflight")
    ap.add_argument("--check-only", action="store_true", help="change nothing: do not stop processes, do not flash")
    ap.add_argument("--no-flash", action="store_true", help="never flash the Arduino")
    ap.add_argument("--no-camera", action="store_true", help="skip the camera stage")
    ap.add_argument("--port", help="use this COM port instead of scanning for the Arduino")
    ap.add_argument("--force-flash", action="store_true", help="flash even if the board already runs the right firmware")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):                     # device names contain characters (R) a legacy console code page lacks
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    ARGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        ARGS_FILE.unlink()
    except FileNotFoundError:
        pass

    print("=" * 62)
    print(" RAVAN preflight: Arduino and camera check")
    print("=" * 62, flush=True)
    t0 = time.monotonic()
    report: Dict = {"flashed": False}
    from config import load_config
    cfg = load_config()
    port = backend = None
    try:
        stage_stale(args.check_only)
        port = stage_arduino(cfg, args, report)
        backend = None if args.no_camera else stage_camera(cfg, report)
    except Exception as exc:                                    # a preflight bug must never be mistaken for a hardware verdict
        import traceback
        say("fail", f"preflight crashed: {exc!r}")
        print(tail(traceback.format_exc(), 6))

    head("Result")
    ok = port is not None and (backend is not None or args.no_camera)
    say("ok" if port else "fail", f"Arduino: {port or 'NOT READY'}")
    if not args.no_camera:
        say("ok" if backend else "fail", f"Camera : {report['camera']['name'] + ' (' + backend + ')' if backend else 'NOT READY'}")
    print(f" took {time.monotonic() - t0:.1f} s", flush=True)

    extra = stage_gpu()
    if port:
        extra += ["--set", f"SERIAL_PORT={port}"]
    if backend:
        extra += ["--set", f"CAMERA_BACKEND={backend}"]
    if not args.check_only:
        ARGS_FILE.write_text(" ".join(extra), encoding="ascii")
        report["extra_args"] = extra
        REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
