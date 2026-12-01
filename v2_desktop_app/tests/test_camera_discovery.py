"""Camera identification logic with FAKE devices: nothing here opens a camera or touches Windows."""
from __future__ import annotations

import dataclasses

import pytest

import camera
import camera_discovery as cd
import config as C


def dev(name, vid=0x174F, pid=0x11B5, dshow=0, msmf=0):
    return cd.CamDevice(name=name, vid=vid, pid=pid, dshow_index=dshow, msmf_index=msmf)


POLICIES = {"VID_174F&PID_11B5": 1, "VID_045E&PID_075D": 3}


def fleet():
    return cd.classify([
        dev("Integrated Camera", 0x174F, 0x11B5, 0, 0),
        dev("Smart Connect Camera", None, None, 1, 1),
        dev("Microsoft LifeCam Cinema", 0x045E, 0x075D, 2, 2),
        dev("OBS Virtual Camera", None, None, 3, None),
    ], POLICIES)


def test_classification():
    kinds = {d.name: d.kind for d in fleet()}
    assert kinds == {"Integrated Camera": "integrated", "Smart Connect Camera": "virtual",
                     "Microsoft LifeCam Cinema": "external", "OBS Virtual Camera": "virtual"}


def test_chooses_integrated_never_external_or_virtual():
    assert cd.choose_integrated(fleet()).name == "Integrated Camera"


def test_index_is_order_independent():
    """Plugging cameras in a different order changes OpenCV indices; the chosen DEVICE must not change."""
    devs = cd.classify([dev("Microsoft LifeCam Cinema", 0x045E, 0x075D, 0, 0), dev("Integrated Camera", 0x174F, 0x11B5, 1, 1)], POLICIES)
    chosen = cd.choose_integrated(devs)
    assert chosen.name == "Integrated Camera" and chosen.index_for("msmf") == 1


def test_virtual_camera_with_builtin_looking_name_is_not_integrated():
    d = cd.classify([dev("Integrated Webcam Virtual", None, None, 0, 0)], {})
    assert d[0].kind == "virtual"
    with pytest.raises(cd.CameraSetupError):
        cd.choose_integrated(d)


def test_refuses_to_guess_when_none_or_several():
    with pytest.raises(cd.CameraSetupError, match="no integrated"):
        cd.choose_integrated(cd.classify([dev("Microsoft LifeCam Cinema", 0x045E, 0x075D, 0, 0)], POLICIES))
    two = cd.classify([dev("Integrated Camera", 0x174F, 0x11B5, 0, 0), dev("Laptop Webcam", 0x1111, 0x2222, 1, 1)], {"VID_174F&PID_11B5": 1, "VID_1111&PID_2222": 1})
    with pytest.raises(cd.CameraSetupError, match="several"):
        cd.choose_integrated(two)


def test_name_fallback_when_policy_unknown_but_external_policy_wins():
    # PnP query failed (no policies): a real USB webcam called "Integrated Camera" is still recognised by name ...
    assert cd.classify([dev("Integrated Camera")], {})[0].kind == "integrated"
    # ... but a device Windows says is removable is never integrated, whatever it is called
    assert cd.classify([dev("Integrated Camera", 0x045E, 0x075D)], POLICIES)[0].kind == "external"


def test_resolve_uses_backend_specific_index(monkeypatch):
    devs = cd.classify([dev("Integrated Camera", 0x174F, 0x11B5, dshow=4, msmf=7)], POLICIES)
    monkeypatch.setattr(cd, "enumerate_devices", lambda: devs)
    assert cd.resolve_camera_index("msmf")[0] == 7
    assert cd.resolve_camera_index("dshow")[0] == 4
    devs[0].msmf_index = None
    with pytest.raises(cd.CameraSetupError):
        cd.resolve_camera_index("msmf")


def test_auto_index_is_resolved_on_open_and_failure_is_a_camera_error(monkeypatch):
    opened = []

    class FakeCap:
        def __init__(self, idx, backend):
            opened.append((idx, backend))

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(camera.cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(camera.CvCameraSource, "OPEN_RETRY_S", 0.0)
    devs = cd.classify([dev("Integrated Camera", 0x174F, 0x11B5, dshow=4, msmf=7)], POLICIES)
    monkeypatch.setattr(cd, "enumerate_devices", lambda: devs)
    cfg = dataclasses.replace(C.Config(), camera_auto="integrated", camera_backend="msmf")
    assert cfg.camera_index == -1
    with pytest.raises(camera.CameraError, match="cannot open camera index 7"):
        camera.CvCameraSource(cfg).open()
    # a busy camera is retried (index re-resolved every time), never swapped for another device
    assert opened == [(7, camera.CvCameraSource.BACKENDS["msmf"])] * camera.CvCameraSource.OPEN_ATTEMPTS

    # nothing identifiable: no camera at all is opened (never fall back to index 0/1/2)
    opened.clear()
    monkeypatch.setattr(cd, "enumerate_devices", lambda: cd.classify([dev("Microsoft LifeCam Cinema", 0x045E, 0x075D, 2, 2)], POLICIES))
    with pytest.raises(camera.CameraError, match="auto"):
        camera.CvCameraSource(cfg).open()
    assert opened == []


def test_default_auto_camera_is_the_single_external_webcam(monkeypatch):
    assert C.Config().camera_auto == "external"
    assert cd.choose_kind(fleet(), "external").name == "Microsoft LifeCam Cinema"
    monkeypatch.setattr(cd, "enumerate_devices", fleet)
    assert cd.resolve_camera_index("msmf", "external")[0] == 2
    with pytest.raises(cd.CameraSetupError, match="no external"):                 # never falls back to the laptop or a virtual camera
        cd.choose_external(cd.classify([dev("Integrated Camera"), dev("OBS Virtual Camera", None, None, 3, None)], POLICIES))
    two = cd.classify([dev("Microsoft LifeCam Cinema", 0x045E, 0x075D, 2, 2), dev("USB Camera", 0x045E, 0x075D, 4, 4)], POLICIES)
    with pytest.raises(cd.CameraSetupError, match="several"):
        cd.choose_external(two)


def test_explicit_index_skips_discovery(monkeypatch):
    monkeypatch.setattr(cd, "enumerate_devices", lambda: pytest.fail("discovery must not run for an explicit index"))
    seen = []

    class FakeCap:
        def __init__(self, idx, backend):
            seen.append(idx)

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(camera.cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(camera.CvCameraSource, "OPEN_RETRY_S", 0.0)
    with pytest.raises(camera.CameraError):
        camera.CvCameraSource(dataclasses.replace(C.Config(), camera_index=2)).open()
    assert seen == [2] * camera.CvCameraSource.OPEN_ATTEMPTS


def test_config_validation_of_camera_index():
    assert not [p for p in C.validate(dataclasses.replace(C.Config(), camera_index=-1)) if "CAMERA_INDEX" in p]
    assert any("CAMERA_INDEX" in p for p in C.validate(dataclasses.replace(C.Config(), camera_index=-2)))
