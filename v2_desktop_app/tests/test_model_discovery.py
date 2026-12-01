import io
import os
import pickle
import zipfile

import pytest

import model_discovery as md
from config import PROJECT_ROOT

SHIPPED = os.path.join(PROJECT_ROOT, "models", "ravan_custom", "ravan_model.pt")


def test_shipped_model_matches_provenance_and_has_expected_classes():
    c = md.check_configured_model(SHIPPED, "Foe")
    assert c.is_known_ravan
    assert c.names == {0: "Foe", 1: "Friendly"}
    assert c.task == "detect" and c.base_model == "yolo11n.pt"


def test_wrong_target_class_is_rejected(tmp_path):
    with pytest.raises(md.ModelNotFoundError, match="does not contain the target class"):
        md.check_configured_model(SHIPPED, "Hostile")


def test_missing_model_raises_with_candidates_and_never_picks_one():
    with pytest.raises(md.ModelNotFoundError, match="Nothing was chosen automatically"):
        md.check_configured_model(os.path.join(PROJECT_ROOT, "models", "nope.pt"), "Foe")


def test_inspector_does_not_execute_code_in_a_malicious_pickle(tmp_path):
    marker = tmp_path / "pwned.txt"

    class Evil:
        def __reduce__(self):
            return (open, (str(marker), "w"))             # would create the file if the pickle were executed

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"model": Evil(), "version": "x", "date": "d"}))
    p = tmp_path / "evil.pt"
    p.write_bytes(buf.getvalue())
    c = md.ModelCandidate(path=str(p), kind="pt")
    md._inspect_pt_bytes(c, p.read_bytes())
    assert not marker.exists()                            # nothing was imported or run
    assert c.version == "x"


def test_garbage_files_do_not_crash_the_scan(tmp_path):
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    (tmp_path / "bad.zip").write_bytes(b"PK\x03\x04garbage")
    found = md.discover_models(extra_roots=[str(tmp_path)], max_depth=2)
    junk = [c for c in found if c.path.endswith("junk.pt")]
    assert junk and any("not a torch zip" in n or "unreadable" in n for n in junk[0].notes)


def test_adopt_never_overwrites_and_copies(tmp_path):
    src = tmp_path / "a.pt"
    src.write_bytes(b"abc")
    dst = tmp_path / "models" / "ravan_custom" / "ravan_model.pt"
    assert md.adopt_model(str(src), str(dst)) == str(dst) and dst.read_bytes() == b"abc"
    src.write_bytes(b"different")
    with pytest.raises(md.ModelNotFoundError, match="refusing to overwrite"):
        md.adopt_model(str(src), str(dst))
    assert dst.read_bytes() == b"abc" and src.exists()          # copy, not move
    md.adopt_model(str(src), str(dst), force=True)
    assert dst.read_bytes() == b"different"


def test_workspace_scan_finds_and_ranks_the_known_model_first():
    found = md.discover_models()
    if not any(c.is_known_ravan for c in found):
        pytest.skip("workspace models not present")
    assert found[0].is_known_ravan
    assert any(c.kind == "ncnn" and c.derived_from_known for c in found) or not any(c.kind == "ncnn" for c in found)
