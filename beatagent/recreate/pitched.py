"""Basic Pitch (ONNX) transcription of the bass and melodic stems."""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


PARAMS_PATH = Path(__file__).with_name("pitched_params.json")
DEFAULTS = {"bass": {"onset_thr": 0.5, "frame_thr": 0.3, "min_amp": 0.0},
            "keys": {"onset_thr": 0.5, "frame_thr": 0.3, "min_amp": 0.0}}


def load_params() -> dict:
    p = {k: dict(v) for k, v in DEFAULTS.items()}
    if PARAMS_PATH.exists():
        for k, v in json.loads(PARAMS_PATH.read_text()).items():
            if k in p:
                p[k].update(v)
    return p


@dataclass
class PNote:
    start: float
    end: float
    pitch: int
    amp: float


def _bp_model():
    import basic_pitch
    from basic_pitch import ICASSP_2022_MODEL_PATH
    return ICASSP_2022_MODEL_PATH


def transcribe(x: np.ndarray, sr: int, onset_thr: float = 0.5, frame_thr: float = 0.3, min_len_ms: float = 50.0,
               fmin: float | None = None, fmax: float | None = None) -> list[PNote]:
    from basic_pitch.inference import predict
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "stem.wav"
        sf.write(str(p), x, sr, subtype="PCM_16")
        _, _, events = predict(str(p), _bp_model(), onset_threshold=onset_thr, frame_threshold=frame_thr,
                               minimum_note_length=min_len_ms, minimum_frequency=fmin, maximum_frequency=fmax,
                               multiple_pitch_bends=False, melodia_trick=True)
    return [PNote(float(s), float(e), int(p_), float(a)) for s, e, p_, a, *_ in events]


def make_mono(notes: list[PNote], min_len_s: float = 0.06, simult_s: float = 0.03) -> list[PNote]:
    """Keep the strongest note when several start together; truncate overlaps so the line is monophonic."""
    notes = sorted(notes, key=lambda n: (n.start, -n.amp))
    out: list[PNote] = []
    for n in notes:
        if out and abs(n.start - out[-1].start) < simult_s:
            if n.amp > out[-1].amp:
                out[-1] = n
            continue
        if out and out[-1].end > n.start:
            out[-1] = PNote(out[-1].start, n.start, out[-1].pitch, out[-1].amp)
        out.append(n)
    return [n for n in out if n.end - n.start >= min_len_s]


def bass_notes(x: np.ndarray, sr: int, p: dict | None = None) -> list[PNote]:
    p = {**load_params()["bass"], **(p or {})}
    raw = transcribe(x, sr, p["onset_thr"], p["frame_thr"], 60.0, fmin=38.0, fmax=210.0)  # ~D1..G#3
    raw = [n for n in raw if 28 <= n.pitch <= 55 and n.amp >= p["min_amp"]]  # E1..G3
    return make_mono(raw)


def melody_notes(x: np.ndarray, sr: int, p: dict | None = None) -> list[PNote]:
    p = {**load_params()["keys"], **(p or {})}
    return [n for n in transcribe(x, sr, p["onset_thr"], p["frame_thr"], 50.0) if n.amp >= p["min_amp"]]


def quantize_beat(beat: float, grid: float = 0.25, frac: float = 0.30) -> float:
    """Snap to the 1/16 grid only if within `frac` of a sixteenth, else keep the raw position (PLAN 8.1 step 4)."""
    nearest = round(beat / grid) * grid
    return float(nearest) if abs(beat - nearest) <= frac * grid else float(beat)
