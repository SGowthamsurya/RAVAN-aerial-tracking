import dataclasses
import os

import pytest

import config as C


def test_toml_matches_code_defaults():
    """The shipped TOML must not drift away from the dataclass defaults (single source of truth for docs)."""
    from_file = C.load_config()
    assert dataclasses.asdict(from_file) == dataclasses.asdict(C.Config())


def test_every_field_is_documented_in_toml():
    text = open(C.DEFAULT_CONFIG_PATH, encoding="utf-8").read()
    for f in dataclasses.fields(C.Config):
        assert f.name.upper() in text, f"{f.name.upper()} missing from config/ravan.toml"


def test_required_setting_names_exist():
    required = ["MODEL_PATH", "CAMERA_INDEX", "CAMERA_WIDTH", "CAMERA_HEIGHT", "INFERENCE_WIDTH", "INFERENCE_HEIGHT", "CONFIDENCE_THRESHOLD", "IOU_THRESHOLD", "SERIAL_PORT", "BAUD_RATE", "SERVO_X_MIN", "SERVO_X_MAX", "SERVO_X_CENTER", "SERVO_Y1_MIN", "SERVO_Y1_MAX", "SERVO_Y1_CENTER", "SERVO_Y2_MIN", "SERVO_Y2_MAX", "SERVO_Y2_CENTER", "KP_X", "KP_Y", "DEADBAND_X", "DEADBAND_Y", "MAX_SERVO_SPEED", "MAX_SERVO_ACCELERATION", "TRACKER_TYPE", "DISPLAY_ENABLED", "DEBUG_ENABLED"]
    d = C.Config().to_dict()
    for k in required:
        assert k in d, k


def test_unknown_key_is_an_error():
    with pytest.raises(C.ConfigError, match="KP_Z"):
        C.config_from_mapping({"KP_Z": 1.0})


def test_type_errors_are_reported_together():
    with pytest.raises(C.ConfigError) as e:
        C.config_from_mapping({"KP_X": "fast", "BAUD_RATE": 115200.5, "DISPLAY_ENABLED": "yes"})
    msg = str(e.value)
    assert "KP_X" in msg and "BAUD_RATE" in msg and "DISPLAY_ENABLED" in msg


@pytest.mark.parametrize("override", [
    {"INFERENCE_WIDTH": 650},                       # not a multiple of 32
    {"SERVO_X_MIN": 120.0, "SERVO_X_MAX": 100.0},   # inverted limits
    {"SERVO_Y1_CENTER": 10.0},                      # centre outside limits
    {"DEVICE": "cpu"},                              # CPU refused by default
    {"CONFIDENCE_THRESHOLD": 0.2},                  # below retain/floor
    {"TRACKER_TYPE": "magic"},
    {"KEEPALIVE_INTERVAL_S": 2.0},                  # must stay under the firmware watchdog
    {"SERVO_X_DIRECTION": 0},
    {"TRIGGER_SEQUENCE_DEG": [10, 200]},
    {"MAX_SERVO_SPEED": 0},
])
def test_invalid_values_rejected(override):
    with pytest.raises(C.ConfigError):
        C.config_from_mapping(override)


def test_cpu_allowed_only_when_explicit():
    assert C.config_from_mapping({"DEVICE": "cpu", "ALLOW_CPU": True}).device == "cpu"


def test_parse_override_types():
    assert C.parse_override("KP_X=2.5") == ("KP_X", 2.5)
    assert C.parse_override("DISPLAY_ENABLED=false") == ("DISPLAY_ENABLED", False)
    assert C.parse_override("SERIAL_PORT=COM5") == ("SERIAL_PORT", "COM5")
    assert C.parse_override('SERIAL_PORT="COM7"') == ("SERIAL_PORT", "COM7")
    with pytest.raises(C.ConfigError):
        C.parse_override("nonsense")


def test_overrides_apply():
    cfg = C.load_config(overrides={"KP_X": 1.5, "SERIAL_PORT": "COM9"})
    assert cfg.kp_x == 1.5 and cfg.serial_port == "COM9"


def test_missing_explicit_file_is_error(tmp_path):
    with pytest.raises(C.ConfigError):
        C.load_config(str(tmp_path / "nope.toml"))


def test_bad_toml_reported(tmp_path):
    f = tmp_path / "bad.toml"
    f.write_text("KP_X = = 3", encoding="utf-8")
    with pytest.raises(C.ConfigError, match="invalid TOML"):
        C.load_config(str(f))


def test_paths_resolve_against_project_not_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = C.Config().resolved_model_path()
    assert p.startswith(C.PROJECT_ROOT) and p.endswith(os.path.join("models", "ravan_custom", "ravan_model.pt"))
