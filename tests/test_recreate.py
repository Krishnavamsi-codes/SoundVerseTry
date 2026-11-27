import json
import hashlib

import numpy as np
import pytest

from beatagent.recreate import pitched as PT
from beatagent.recreate.build_score import beat_mapper, extended_beats, loop_bars
from beatagent.recreate.page import build_page, safe_json, CSP
from beatagent.recreate.score_model import Score
from beatagent.recreate.service import RecreateService
from beatagent.edit.resolve import EditError


def tiny_score(**kw):
    s = {"source": {"file": "x.wav", "bars": 1}, "tempo_bpm": 120, "loop_beats": 4,
         "tracks": [{"id": "drums", "kind": "drums", "instruments": {"kick": {"synth": "kick", "params": {"base_hz": 55, "start_hz": 160, "pitch_decay_s": 0.045, "amp_decay_s": 0.3}}},
                     "notes": [{"start_beat": 0, "duration_beats": 0.25, "pitch": 36, "velocity": 100, "instrument": "kick"}]},
                    {"id": "bass", "kind": "pitched", "synth": {"type": "subtractive", "osc": "sawtooth", "cutoff_hz": 700, "resonance": 2, "env_amount_hz": 600, "decay_s": 0.2},
                     "notes": [{"start_beat": 1, "duration_beats": 1, "pitch": 40, "velocity": 90}]}]}
    s.update(kw)
    return Score.model_validate(s)


def test_quantize_only_within_30_percent_of_a_sixteenth():
    assert PT.quantize_beat(1.02) == 1.0       # 0.02 beat off: snapped
    assert PT.quantize_beat(1.10) == 1.10      # 0.10 off (> 0.075): kept raw
    assert PT.quantize_beat(1.24) == 1.25


def test_make_mono_keeps_strongest_and_truncates_overlap():
    notes = [PT.PNote(0.0, 1.0, 40, 0.5), PT.PNote(0.01, 0.9, 52, 0.9), PT.PNote(0.5, 1.5, 43, 0.6)]
    out = PT.make_mono(notes)
    assert [n.pitch for n in out] == [52, 43]
    assert out[0].end <= out[1].start + 1e-9


def test_page_is_self_contained_and_escapes_script_breakout():
    sc = json.loads(tiny_score().model_dump_json())
    sc["provenance"] = {"x": "</script><script>alert(1)</script> & <b>"}
    html = build_page(sc)
    assert "default-src 'none'" in html and "connect-src 'none'" in html
    assert "</script><script>alert(1)" not in html
    for banned in ("fetch(", "decodeAudioData", "MediaElementSource", "<audio", "XMLHttpRequest", "src=\"http"):
        assert banned not in html, banned
    assert json.loads(html.split('id="score">')[1].split("</script>")[0])["provenance"]["x"].startswith("</script>")
    assert "<" not in safe_json({"a": "<>&"})


class _FakeAgent:
    def _plain(self, kind, text, **extra):
        return {"kind": kind, "reply": text, **extra}


def _svc(tmp_path):
    s = RecreateService(None, tmp_path)
    s.score = json.loads(tiny_score().model_dump_json()); s.track_id = "X"
    return s


def test_tools_clamp_and_report_before_after(tmp_path):
    s, a = _svc(tmp_path), _FakeAgent()
    r = s.handle("set_gain", {"track": "bass", "db": 99}, a)
    assert r["kind"] == "chat" and "clamped" in r["reply"] and s.score["tracks"][1]["gain_db"] == 6.0
    r = s.handle("set_tempo", {"bpm": 500}, a)
    assert r["kind"] == "error" and s.score["tempo_bpm"] == 120
    r = s.handle("adjust_param", {"track": "bass", "param": "cutoff_hz", "relative_pct": 40}, a)
    assert "700 → 980" in r["reply"]
    r = s.handle("adjust_param", {"track": "bass", "param": "cutoff_hz", "relative_pct": 1e6}, a)
    assert s.score["tracks"][1]["synth"]["cutoff_hz"] == 12000
    assert s.handle("adjust_param", {"track": "bass", "param": "exec_js", "absolute": 1}, a)["kind"] == "error"
    assert s.handle("set_mute", {"track": "nope", "mute": True}, a)["kind"] == "error"
    r = s.handle("set_solo", {"track": "drums"}, a)
    assert s.score["tracks"][0]["solo"] is True
    assert (tmp_path / "page.html").exists()


def test_first_beat_recovery_and_incomplete_bar_dropped():
    from beatagent.analysis.grid import assemble_grid  # noqa: F401  (import check only)
    from tests.conftest import make_state
    st = make_state(n_beats=16, bpm=100.0, t0=0.0)
    g = st.grid
    bt, dn = extended_beats(g)
    assert len(bt) >= 16 and dn[0]
    assert loop_bars(g) == 4
    f, t0 = beat_mapper(g)
    assert abs(float(f(g.beats[4].time)) - 4.0) < 1e-6


@pytest.mark.slow
def test_offline_render_is_deterministic_and_makes_no_requests(tmp_path):
    pytest.importorskip("playwright")
    from beatagent.render.offline import render_page
    p = tmp_path / "p.html"
    p.write_text(build_page(json.loads(tiny_score().model_dump_json())), encoding="utf-8")
    a = render_page(p, tmp_path / "a.wav", loops=2)
    render_page(p, tmp_path / "b.wav", loops=2)
    assert a["network_requests"] == 0
    assert hashlib.sha256((tmp_path / "a.wav").read_bytes()).hexdigest() == hashlib.sha256((tmp_path / "b.wav").read_bytes()).hexdigest()
    import soundfile as sf
    x, sr = sf.read(str(tmp_path / "a.wav"))
    # the engine snaps the loop to whole 128-frame render blocks (identical loops), so 2 s -> 88192 frames per loop
    assert len(x) == 2 * round(4 * 0.5 * sr / 128) * 128 and np.abs(x).max() > 0.05
