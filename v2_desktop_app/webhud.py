"""Web HUD bridge: the RAVAN interface is a web frontend (webui/) shown in the RAVAN desktop shell (desktop/, Electron).
The Python backend only serves data.

    GET  /               webui/index.html (+ /hud.css, /hud.js, ...)
    GET  /stream.mjpg    the RAW camera feed as MJPEG (the HUD is drawn by the frontend, never into the frame)
    GET  /events         Server-Sent Events: "init" events = start-up self-test state, default events = one telemetry
                         snapshot per processed frame
    GET  /api/health     liveness for the desktop shell
    POST /api/key        {"key": "a" | "f" | "r" | "m" | "enter" | "q" | "e" | "h"}  -> the same actions as the old window keys;
                         arrows: "left" | "up" | "right" | "down" (+ "_fine" with SHIFT, "_release" on key up) for manual control
    POST /api/live       the frontend finished the power-up transition (starts the trigger loading countdown)

Security: the commands drive real hardware (including the trigger), so every POST needs the per-session token (header
``X-RAVAN-Token``, handed to the desktop shell only), a JSON content type and a same-origin request, and every request must
carry a loopback Host header (defeats DNS rebinding). A web page open in an ordinary browser cannot press F.

Standard library only (http.server, threads). JPEG encoding happens once per new frame on the server side and is shared by all
viewers, so the vision loop never waits on the network.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import queue
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional

import numpy as np

log = logging.getLogger("ravan.web")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")
DESKTOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "desktop")
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8",
        ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2"}
KEYS = {"a": ord("a"), "f": ord("f"), "enter": 13, "q": ord("q"), "e": ord("e"), "h": ord("h"), "r": ord("r"), "m": ord("m")}
for _name, _code in (("left", 0x2190), ("up", 0x2191), ("right", 0x2192), ("down", 0x2193)):     # manual control (manual.py codes)
    KEYS.update({_name: _code, _name + "_fine": _code | 0x10000, _name + "_release": _code | 0x20000})


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False          # Windows SO_REUSEADDR would silently share a port another app already owns
    daemon_threads = True

    def handle_error(self, request, client_address):     # a viewer closing its window is normal, not an error worth a traceback
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class WebHUD:
    def __init__(self, host: str, port: int, jpeg_quality: int = 80, token: Optional[str] = None) -> None:
        self.host, self.port, self.quality = host, port, jpeg_quality
        self.token = token or secrets.token_urlsafe(24)
        self.keys: "queue.Queue[int]" = queue.Queue()
        self.on_first_client: Callable[[], None] = lambda: None
        self.on_live: Callable[[], None] = lambda: None
        self._cv = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._jpeg: bytes = b""
        self._jpeg_seq = -1
        self._jpeg_lock = threading.Lock()
        self._snap: bytes = b""
        self._snap_seq = 0
        self._init: bytes = b""
        self._init_seq = 0
        self._clients = 0
        self._first = False
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    # ------------------------------------------------------------------ producer side: never blocks
    def publish(self, frame: np.ndarray, snapshot: Dict[str, Any]) -> None:
        data = json.dumps(snapshot, separators=(",", ":"), default=float).encode()
        with self._cv:
            self._frame = frame
            self._frame_seq += 1
            self._snap = data
            self._snap_seq += 1
            self._cv.notify_all()

    def publish_frame(self, frame: np.ndarray) -> None:
        """Camera preview without a telemetry snapshot (start-up: the vision core stage shows first light)."""
        with self._cv:
            self._frame = frame
            self._frame_seq += 1
            self._cv.notify_all()

    def publish_init(self, state: Dict[str, Any]) -> None:
        data = json.dumps(state, separators=(",", ":"), default=float).encode()
        with self._cv:
            self._init = data
            self._init_seq += 1
            self._cv.notify_all()

    # ------------------------------------------------------------------ consumer helpers (server threads)
    def _wait_frame(self, last: int, timeout: float = 1.0) -> int:
        with self._cv:
            if self._frame_seq == last:
                self._cv.wait(timeout)
            return self._frame_seq

    def _wait_events(self, last_snap: int, last_init: int, timeout: float = 0.5):
        with self._cv:
            if self._snap_seq == last_snap and self._init_seq == last_init:
                self._cv.wait(timeout)
            return self._snap_seq, self._snap, self._init_seq, self._init

    def jpeg(self) -> bytes:
        import cv2
        with self._jpeg_lock:
            with self._cv:
                frame, seq = self._frame, self._frame_seq
            if frame is not None and seq != self._jpeg_seq:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    self._jpeg, self._jpeg_seq = buf.tobytes(), seq
            return self._jpeg

    def snapshot(self) -> bytes:
        with self._cv:
            return self._snap

    def client_connected(self) -> None:
        self._clients += 1
        if not self._first:
            self._first = True
            try:
                self.on_first_client()
            except Exception:
                log.exception("on_first_client failed")

    # ------------------------------------------------------------------ request validation
    def _host_ok(self, host: Optional[str]) -> bool:
        return host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}")

    def _origin_ok(self, origin: Optional[str]) -> bool:
        return origin in (None, "", f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}")

    def _token_ok(self, token: Optional[str]) -> bool:
        return bool(token) and hmac.compare_digest(str(token), self.token)

    # ------------------------------------------------------------------ server
    def start(self) -> None:
        hud = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):            # keep the console clean
                return

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not hud._host_ok(self.headers.get("Host")):
                    return self._send(403, b"forbidden", "text/plain")
                path = self.path.split("?")[0]
                if path == "/stream.mjpg":
                    return self._stream()
                if path == "/events":
                    return self._events()
                if path == "/api/health":
                    return self._send(200, b'{"ok":true}', "application/json")
                name = "index.html" if path in ("/", "") else path.lstrip("/")
                full = os.path.normpath(os.path.join(ROOT, name))
                if not full.startswith(ROOT + os.sep) or not os.path.isfile(full):
                    return self._send(404, b"not found", "text/plain")
                with open(full, "rb") as fh:
                    self._send(200, fh.read(), MIME.get(os.path.splitext(full)[1], "application/octet-stream"))

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(min(n, 4096)) if n > 0 else b""
                if (not hud._host_ok(self.headers.get("Host")) or not hud._origin_ok(self.headers.get("Origin"))
                        or not hud._token_ok(self.headers.get("X-RAVAN-Token"))
                        or not (self.headers.get("Content-Type") or "").startswith("application/json")):
                    return self._send(403, b'{"ok":false}', "application/json")
                if self.path == "/api/live":
                    try:
                        hud.on_live()
                    except Exception:
                        log.exception("on_live failed")
                    return self._send(200, b'{"ok":true}', "application/json")
                if self.path != "/api/key":
                    return self._send(404, b"not found", "text/plain")
                try:
                    key = json.loads(body or b"{}").get("key", "")
                except (ValueError, AttributeError):
                    key = ""
                code = KEYS.get(str(key).lower())
                if code is None:
                    return self._send(400, b'{"ok":false}', "application/json")
                hud.keys.put(code)
                self._send(200, b'{"ok":true}', "application/json")

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ravanframe")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                last = -1
                try:
                    while not hud._stopping.is_set():
                        last = hud._wait_frame(last)
                        jpg = hud.jpeg()
                        if not jpg:
                            continue
                        self.wfile.write(b"--ravanframe\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (ConnectionError, OSError):
                    return

            def _events(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                hud.client_connected()
                ls, li = 0, 0
                try:
                    while not hud._stopping.is_set():
                        ss, snap, si, init = hud._wait_events(ls, li)
                        sent = False
                        if si != li and init:
                            self.wfile.write(b"event: init\ndata: " + init + b"\n\n")
                            sent = True
                        if ss != ls and snap:
                            self.wfile.write(b"data: " + snap + b"\n\n")
                            sent = True
                        if not sent:
                            self.wfile.write(b": keep-alive\n\n")
                        ls, li = ss, si
                        self.wfile.flush()
                except (ConnectionError, OSError):
                    return

        for port in range(self.port, self.port + 10):          # another local app may already own the port: take the next free one
            try:
                self._httpd = _Server((self.host, port), Handler)
                self.port = port
                break
            except OSError:
                continue
        else:
            raise OSError(f"no free port for the HUD in {self.port}-{self.port + 9}")
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="web-hud", daemon=True)
        self._thread.start()
        log.warning("RAVAN HUD at http://%s:%d/", self.host, self.port)

    def stop(self) -> None:
        self._stopping.set()
        with self._cv:
            self._cv.notify_all()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


def electron_exe() -> Optional[str]:
    exe = os.path.join(DESKTOP, "node_modules", "electron", "dist", "electron.exe" if os.name == "nt" else "electron")
    return exe if os.path.isfile(exe) else None


def open_app_window(url: str, token: str) -> Optional[subprocess.Popen]:
    """Open the HUD in the RAVAN desktop shell (fullscreen, no browser chrome). The shell watches this process and closes
    itself when the backend exits. Fallback: a chromeless Chrome / Edge --app window (the token travels in the URL fragment,
    which is never sent to any server)."""
    import shutil
    import webbrowser
    exe = electron_exe()
    env = dict(os.environ, RAVAN_HUD_TOKEN=token)
    if exe:
        try:
            return subprocess.Popen([exe, DESKTOP, f"--url={url}", f"--backend-pid={os.getpid()}"], env=env)
        except OSError as exc:
            log.error("cannot start the RAVAN desktop shell (%s): falling back to a browser app window", exc)
    else:
        log.warning("RAVAN desktop shell not installed (run `npm install` in desktop/): falling back to a browser app window")
    cands = [shutil.which("chrome"), shutil.which("msedge"),
             r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
    for c in cands:
        if c and os.path.isfile(c):
            try:
                return subprocess.Popen([c, f"--app={url}#token={token}", "--start-fullscreen", "--disable-features=Translate"])
            except OSError:
                continue
    webbrowser.open(f"{url}#token={token}")
    return None
