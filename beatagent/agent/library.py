"""Track library: every uploaded / test-pack track with its grid and per-track edit history."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from beatagent import audio_io
from beatagent.analysis.beats import RawBeats, track_beats
from beatagent.analysis.grid_model import Grid
from beatagent.analysis.pipeline import analyze_doc
from beatagent.audio_io import AudioDoc
from beatagent.edit.engine import State
from beatagent.edit.history import History


def file_key(path: Path) -> str:
    h = hashlib.sha256()
    h.update(str(path.stat().st_size).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(1 << 20))
    return h.hexdigest()[:20]


def analyze_cached(path: Path, cache_dir: Path, name: str | None = None, on_stage=None) -> tuple[AudioDoc, Grid]:
    """Beat tracking is the slow step; its raw output is cached on disk by file content.
    on_stage(label, fraction) reports progress for the UI."""
    say = on_stage or (lambda *_: None)
    cache_dir.mkdir(parents=True, exist_ok=True)
    say("Loading audio", 0.05)
    doc = audio_io.load(path)
    f = cache_dir / f"raw_{file_key(path)}.npz"
    if f.exists():
        z = np.load(f)
        raw = RawBeats(z["beats"], z["downbeats"], z["bp"], z["dp"], float(z["runtime"]), str(z["tracker"]))
    else:
        say("Tracking beats and downbeats (Beat This!)", 0.15)
        raw = track_beats(doc)
        np.savez(f, beats=raw.beats, downbeats=raw.downbeats, bp=raw.beat_prob, dp=raw.downbeat_prob,
                 runtime=raw.runtime_s, tracker=raw.tracker)
    say("Building the beat grid", 0.75)
    grid, _ = analyze_doc(doc, raw=raw, refine=True, name=name or path.stem)
    say("Done", 1.0)
    return doc, grid


@dataclass
class TrackEntry:
    id: str
    path: Path
    original: State
    history: History
    origin: str = "UPLOAD"


class Library:
    def __init__(self, data_dir: Path, session_id: str = "default"):
        self.data_dir = Path(data_dir)
        self.cache_dir = self.data_dir / "cache"
        self.session_root = self.data_dir / "sessions" / session_id
        self.tracks: dict[str, TrackEntry] = {}
        self.active: str | None = None

    def add(self, track_id: str, path: str | Path, origin: str = "UPLOAD", activate: bool = True,
            on_stage=None) -> TrackEntry:
        path = Path(path)
        doc, grid = analyze_cached(path, self.cache_dir, track_id, on_stage)
        st = State(doc, grid)
        e = TrackEntry(track_id, path, st, History(self.session_root / track_id, st), origin)
        self.tracks[track_id] = e
        if activate or self.active is None:
            self.active = track_id
        return e

    def get(self, track_id: str) -> TrackEntry:
        for k, v in self.tracks.items():
            if k.lower() == track_id.lower():
                return v
        raise KeyError(f"No track '{track_id}' in the library (have: {', '.join(self.tracks) or 'none'}).")

    def reset(self, track_id: str):
        e = self.get(track_id)
        e.history = History(self.session_root / e.id, e.original)

    def summary(self) -> list[dict]:
        out = []
        for k, e in self.tracks.items():
            g = e.history.state.grid
            out.append({"id": k, "active": k == self.active, "origin": e.origin, "tempo_bpm": round(g.tempo_bpm, 2),
                        "tempo_type": g.tempo_type, "bars": g.n_bars, "beats": g.n_beats,
                        "duration_s": round(e.history.state.audio.duration_s, 2), "edited": e.history.pointer > 0})
        return out
