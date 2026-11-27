import pytest

from beatagent.edit import ops as O
from beatagent.edit.resolve import EditError, resolve_position, resolve_range
from tests.conftest import make_state


def R(ref, s):
    return resolve_range(ref, s.grid, s.audio.n_samples)


def test_conventions_beat_half_open_bar_inclusive():
    s = make_state(n_beats=64)
    r = R(O.Absolute(unit="beat", start=16, end=32), s)
    assert (r.beat_start, r.beat_end, r.n_beats) == (16, 32, 16) and (r.bar_start, r.bar_end) == (5, 8)
    r = R(O.Absolute(unit="bar", start=5, end=7), s)
    assert (r.beat_start, r.beat_end) == (16, 28)
    r = R(O.Absolute(unit="bar", start=5), s)
    assert (r.beat_start, r.beat_end) == (16, 20)
    r = R(O.Absolute(unit="beat", start=3), s)
    assert r.n_beats == 1


def test_relative_refs():
    s = make_state(n_beats=64)
    assert R(O.FromStart(unit="bar", count=4), s).beat_end == 16
    assert (R(O.FromEnd(unit="beat", count=8), s).beat_start) == 56
    assert (R(O.FromEnd(unit="bar", count=2), s).beat_start) == 56
    w = R(O.WholeTrack(), s)
    assert (w.beat_start, w.beat_end, w.s_start, w.s_end) == (0, 64, 0, s.audio.n_samples)


def test_pre_roll_and_end_notes():
    s = make_state(n_beats=64)
    r = R(O.Absolute(unit="beat", start=0, end=8), s)
    assert r.s_start == 0 and any("pre-roll" in n for n in r.notes)
    assert any("end of the file" in n for n in R(O.FromEnd(unit="beat", count=4), s).notes)


def test_pickup_bar_zero():
    s = make_state(n_beats=64, pickup=2)
    r = R(O.Absolute(unit="bar", start=0), s)
    assert (r.beat_start, r.beat_end) == (0, 2)
    assert R(O.Absolute(unit="bar", start=1), s).beat_start == 2
    t = make_state(n_beats=64)
    with pytest.raises(EditError, match="no pickup"):
        R(O.Absolute(unit="bar", start=0), t)


def test_errors():
    s = make_state(n_beats=64)
    for ref, msg in [(O.Absolute(unit="beat", start=60, end=70), "beats 0-63"),
                     (O.Absolute(unit="bar", start=200, end=210), "bars 1-16"),
                     (O.Absolute(unit="beat", start=5, end=2), "after the end"),
                     (O.FromStart(unit="bar", count=99), "only has 16 bars"),
                     (O.AtEvent(side="after", unit="bar", count=1), "no tempo change")]:
        with pytest.raises(EditError, match=msg):
            R(ref, s)
    with pytest.raises(EditError):
        R(O.Absolute(unit="beat", start=4, end=4), s)  # empty


def test_at_event_with_tempo_change():
    from testpack.build_synthetic import step_timeline
    s = make_state(times=step_timeline(120, 128, 128, 256, 0.3))
    b = R(O.AtEvent(side="before", unit="bar", count=1), s)
    a = R(O.AtEvent(side="after", unit="bar", count=2), s)
    assert (b.beat_start, b.beat_end) == (124, 128) and (a.beat_start, a.beat_end) == (128, 136)
    assert any("tempo change" in n for n in b.notes)
    with pytest.raises(EditError, match="does not exist"):
        R(O.AtEvent(side="before", unit="bar", count=1, event_index=3), s)


def test_positions():
    s = make_state(n_beats=64)
    assert resolve_position(O.Position(unit="beat", index=-1), s.grid) == 64
    assert resolve_position(O.Position(unit="bar", index=3, side="after"), s.grid) == 12
    assert resolve_position(O.Position(unit="bar", index=16, side="after"), s.grid) == 64
    with pytest.raises(EditError):
        resolve_position(O.Position(unit="bar", index=99), s.grid)


def test_ops_roundtrip_discriminated_union():
    from pydantic import TypeAdapter
    ta = TypeAdapter(O.EditOp)
    op = ta.validate_python({"op": "repeat", "range": {"kind": "absolute", "unit": "beat", "start": 16, "end": 32},
                             "total_plays": 2})
    assert isinstance(op, O.Repeat) and isinstance(op.range, O.Absolute)
    with pytest.raises(Exception):
        ta.validate_python({"op": "repeat", "range": {"kind": "whole"}, "total_plays": 1})
    with pytest.raises(Exception):
        ta.validate_python({"op": "gain", "range": {"kind": "whole"}, "db": 99})
