import functools
import math
import random

import pytest

import protocol as p


def xor(b: bytes) -> int:
    return functools.reduce(lambda a, c: a ^ c, b, 0)


def test_frame_and_checksum_known_vector():
    payload = "M,1,1000,800,1000"
    framed = p.frame(payload)
    assert framed == payload.encode() + b"*" + f"{xor(payload.encode()):02X}".encode() + b"\n"
    assert framed.endswith(b"\n") and framed.count(b"\n") == 1


@pytest.mark.parametrize("deg,wire", [(0, 0), (90, 900), (105.04, 1050), (105.06, 1051), (180, 1800)])
def test_deg_to_wire(deg, wire):
    assert p.deg_to_wire(deg) == wire


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -0.1, 180.06, 1000, None, "90"])
def test_never_encode_garbage(bad):
    with pytest.raises(p.ProtocolError):
        p.deg_to_wire(bad)  # type: ignore[arg-type]
    with pytest.raises(p.ProtocolError):
        p.encode_motion(1, bad, 80, 100)  # type: ignore[arg-type]


def test_motion_packet_shape_and_seq_wrap():
    pkt = p.encode_motion(65537, 100.0, 80.0, 100.0)
    assert pkt.startswith(b"M,1,1000,800,1000*")
    assert len(pkt) < 32          # tiny: ~2 ms at 115200 baud


def test_roundtrip_messages():
    hello = p.frame("HELLO,RAVAN,2,2.0.0,50,1750,250,1550,250,1550,0").strip()
    h = p.parse_line(hello)
    assert isinstance(h, p.Hello) and h.limits == ((50, 1750), (250, 1550), (250, 1550)) and not h.trigger_enabled
    assert h.limits_deg()[0] == (5.0, 175.0)
    s = p.parse_line(p.frame("S,12,1000,800,1000,50,1,0,123456").strip())
    assert s == p.Status(12, 1000, 800, 1000, 50, 1, False, 123456)
    assert p.parse_line(p.frame("R,7,99").strip()) == p.Pong(7, 99)
    assert p.parse_line(p.frame("E,RANGE").strip()) == p.Err("RANGE")


@pytest.mark.parametrize("line", [
    b"", b"S,1,2,3*", b"S,1,2,3*ZZ", b"S,1,1000,800,1000,50,1,0,123456*00",   # wrong checksum
    b"X" * 500, b"\xff\xfe\x00garbage*12", b"HELLO,RAVAN,2*00", b"S,a,b,c,d,e,f,g,h*00",
])
def test_parse_rejects_garbage(line):
    with pytest.raises(p.ProtocolError):
        p.parse_line(line)


def test_parse_rejects_valid_checksum_but_bad_fields():
    with pytest.raises(p.ProtocolError):
        p.parse_line(p.frame("S,1,2,3").strip())
    with pytest.raises(p.ProtocolError):
        p.parse_line(p.frame("S,1,2,3,x,5,6,7").strip())
    with pytest.raises(p.ProtocolError):
        p.parse_line(p.frame("NOPE,1").strip())


def test_line_reader_chunking_and_crlf():
    r = p.LineReader()
    data = b"A*00\r\nB*00\nC*00\r\n"
    out = []
    for i in range(0, len(data), 3):                    # arbitrary chunk boundaries
        out += list(r.feed(data[i:i + 3]))
    assert out == [b"A*00", b"B*00", b"C*00"]


def test_line_reader_bounded_and_recovers():
    r = p.LineReader(max_line=50)
    out = list(r.feed(b"X" * 1000))
    assert out == [] and r.overflows >= 1
    out = list(r.feed(b"\nGOOD*00\n"))
    assert out == [b"GOOD*00"]                           # overflowed line dropped, next one fine


def test_fuzz_parser_only_raises_protocol_error():
    rng = random.Random(1234)
    for _ in range(3000):
        blob = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 60)))
        try:
            p.parse_line(blob)
        except p.ProtocolError:
            pass


def test_legacy_encoding():
    assert p.encode_legacy(1, 123.4) == b"1123\a"
    with pytest.raises(p.ProtocolError):
        p.encode_legacy(9, 10)


def test_hello_validation():
    h = p.Hello("2.0.0", 2, ((50, 1750), (250, 1550), (250, 1550)), False)
    assert p.hello_expected_limits(h) is None
    assert "protocol" in p.hello_expected_limits(p.Hello("x", 1, h.limits, False))
    assert "nonsensical" in p.hello_expected_limits(p.Hello("x", 2, ((900, 100),) + h.limits[1:], False))
    assert math.isclose(p.wire_to_deg(1234), 123.4)
