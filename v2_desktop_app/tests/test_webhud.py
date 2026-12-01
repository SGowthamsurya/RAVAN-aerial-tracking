"""Web HUD bridge: static page, MJPEG frame, SSE snapshot + init events, authenticated commands, busy-port fallback."""
import http.client
import json
import socket

import numpy as np
import pytest

from webhud import WebHUD


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def hud():
    h = WebHUD("127.0.0.1", _free_port(), token="test-token")
    h.start()
    yield h
    h.stop()


def _conn(h):
    return http.client.HTTPConnection("127.0.0.1", h.port, timeout=5)


def _post(h, path, payload, **headers):
    c = _conn(h)
    hdr = {"Content-Type": "application/json", "X-RAVAN-Token": h.token, **headers}
    hdr = {k: v for k, v in hdr.items() if v is not None}
    c.request("POST", path, body=json.dumps(payload), headers=hdr)
    r = c.getresponse()
    return r.status, r.read()


def test_serves_the_page(hud):
    c = _conn(hud)
    c.request("GET", "/")
    r = c.getresponse()
    assert r.status == 200 and b"RAVAN" in r.read()
    c.request("GET", "/../config.py")
    r = c.getresponse()
    r.read()
    assert r.status == 404


def test_foreign_host_is_refused(hud):
    """DNS rebinding: evil.example resolving to 127.0.0.1 must not be able to read the feed or the telemetry."""
    c = _conn(hud)
    c.request("GET", "/events", headers={"Host": f"evil.example:{hud.port}"})
    assert c.getresponse().status == 403


def test_mjpeg_and_events_carry_the_published_frame(hud):
    frame = np.zeros((72, 128, 3), np.uint8)
    hud.publish(frame, {"t": 1.0, "state": "TRACKING"})
    c = _conn(hud)
    c.request("GET", "/stream.mjpg")
    r = c.getresponse()
    assert r.status == 200 and "multipart/x-mixed-replace" in r.getheader("Content-Type")
    head = r.fp.read(120)
    assert b"--ravanframe" in head and b"image/jpeg" in head
    c.close()

    first = []
    hud.on_first_client = lambda: first.append(True)
    hud.publish_init({"phase": "stages", "stage": "tilt"})
    c = _conn(hud)
    c.request("GET", "/events")
    r = c.getresponse()
    got = {}
    while len(got) < 2:
        line = r.fp.readline()
        if line.startswith(b"event: init"):
            got["init"] = json.loads(r.fp.readline()[6:])
        elif line.startswith(b"data: "):
            got["snap"] = json.loads(line[6:])
    assert got["init"]["stage"] == "tilt" and got["snap"]["state"] == "TRACKING"
    assert first == [True]
    c.close()


def test_keys_are_queued_only_with_the_session_token(hud):
    for key, code in (("f", ord("f")), ("enter", 13), ("A", ord("a"))):
        assert _post(hud, "/api/key", {"key": key}) == (200, b'{"ok":true}')
        assert hud.keys.get(timeout=1) == code
    assert _post(hud, "/api/key", {"key": "x"})[0] == 400
    assert hud.keys.empty()


@pytest.mark.parametrize("bad", [
    {"X-RAVAN-Token": None},                                   # no token (any web page could otherwise press F)
    {"X-RAVAN-Token": "guess"},
    {"Origin": "https://evil.example"},                        # cross-site request
    {"Content-Type": "text/plain"},                            # a "simple" request that skips the CORS preflight
])
def test_commands_without_proof_are_refused(hud, bad):
    status, _ = _post(hud, "/api/key", {"key": "f"}, **bad)
    assert status == 403 and hud.keys.empty()


def test_live_handoff(hud):
    seen = []
    hud.on_live = lambda: seen.append(1)
    assert _post(hud, "/api/live", {})[0] == 200 and seen == [1]
    assert _post(hud, "/api/live", {}, **{"X-RAVAN-Token": None})[0] == 403 and seen == [1]


def test_busy_port_falls_back_to_the_next(hud):
    other = WebHUD("127.0.0.1", hud.port)
    other.start()
    try:
        assert other.port != hud.port
    finally:
        other.stop()
