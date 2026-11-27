"""score.json model (PLAN 8.2). Notes are in beats; measured seconds are kept for evals."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Note(BaseModel):
    start_beat: float = Field(ge=0)
    duration_beats: float = Field(gt=0)
    pitch: int = Field(ge=0, le=127)
    velocity: int = Field(ge=1, le=127)
    instrument: str | None = None
    start_s_measured: float | None = None
    start_beat_raw: float | None = None  # before 1/16 snapping


class Track(BaseModel):
    id: str
    kind: Literal["drums", "pitched"]
    gain_db: float = 0.0
    mute: bool = False
    solo: bool = False
    instruments: dict[str, dict[str, Any]] | None = None  # drums
    synth: dict[str, Any] | None = None  # pitched
    notes: list[Note] = []


class Source(BaseModel):
    file: str
    clip_start_s: float = 0.0
    bars: int
    analysis: dict[str, Any] = {}


class Score(BaseModel):
    schema_version: str = "1.0"
    source: Source
    tempo_bpm: float = Field(ge=40, le=240)
    time_signature: tuple[int, int] = (4, 4)
    loop_beats: int = Field(ge=1)
    master: dict[str, float] = {"gain_db": -3.0}
    tracks: list[Track]
    provenance: dict[str, str] = {}


# adjust_param whitelist: (track kind) -> {param: (path, lo, hi)}; relative changes are clamped.
PITCHED_PARAMS = {"cutoff_hz": (60, 12000), "resonance": (0.1, 18), "env_amount_hz": (0, 8000), "attack_s": (0.001, 1.5),
                  "decay_s": (0.02, 2.0), "sustain": (0.0, 1.0), "release_s": (0.01, 2.0)}
DRUM_PARAMS = {"base_hz": (30, 120), "start_hz": (60, 400), "pitch_decay_s": (0.01, 0.2), "amp_decay_s": (0.05, 1.0),
               "tone_hz": (100, 400), "noise_bp_hz": (800, 8000), "decay_s": (0.01, 0.8), "hp_hz": (2000, 12000)}
