"""Pydantic Grid model (PLAN 5.6). Analysis output and edit-engine state."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

CONVENTIONS = {
    "time": "seconds from file start (float)",
    "beat_index": "0-based; beat 0 = first grid beat",
    "bar_number": "1-based; bar 1 starts at first downbeat; earlier beats are bar 0 (pickup)",
    "position_in_bar": "1-based; 1 = downbeat",
    "beat_ranges": "half-open [start beat, end beat)",
    "bar_ranges": "inclusive",
}


class Beat(BaseModel):
    index: int
    time: float
    sample: int
    bar: int
    position: int
    is_downbeat: bool
    local_tempo_bpm: float
    src: str = "detected"  # detected | interpolated | edited


class Segment(BaseModel):
    start_beat: int
    end_beat: int  # inclusive index of the last beat in the segment
    start_s: float
    end_s: float
    tempo_bpm: float


class TempoChange(BaseModel):
    beat: int
    bar: int
    time: float
    from_bpm: float
    to_bpm: float


class TimeSig(BaseModel):
    string: str = "4/4"
    beats_per_bar: int = 4
    meter_note: str = ""
    confidence: float = 0.0


class Track(BaseModel):
    file: str
    duration_s: float
    sample_rate: int
    channels: int
    subtype: str


class Grid(BaseModel):
    schema_version: str = "1.0"
    track: Track
    conventions: dict[str, str] = Field(default_factory=lambda: dict(CONVENTIONS))
    tempo_bpm: float
    tempo_type: Literal["constant", "piecewise", "variable"]
    segments: list[Segment] = []
    tempo_changes: list[TempoChange] = []
    time_signature: TimeSig = TimeSig()
    confidence: float = 0.0
    confidence_components: dict[str, float] = {}
    grid_start_s: float = 0.0
    grid_end_s: float = 0.0
    beats: list[Beat]
    downbeats: list[float] = []
    extrapolated_beats: list[float] = []
    irregular_bars: list[int] = []
    warnings: list[str] = []
    analysis: dict[str, Any] = {}

    # ---- convenience accessors (not serialised) ----
    @property
    def n_beats(self) -> int:
        return len(self.beats)

    @property
    def beats_per_bar(self) -> int:
        return self.time_signature.beats_per_bar

    def bar_starts(self) -> list[int]:
        """Beat index of the first beat of bars 1..N (ordered)."""
        return [b.index for b in self.beats if b.is_downbeat]

    @property
    def n_bars(self) -> int:
        return len(self.bar_starts())

    def beat_times(self) -> list[float]:
        return [b.time for b in self.beats]

    def pickup_beats(self) -> int:
        bs = self.bar_starts()
        return bs[0] if bs else 0

    def summary(self) -> dict:
        d = {
            "duration_s": round(self.track.duration_s, 3),
            "tempo_type": self.tempo_type,
            "tempo_bpm": round(self.tempo_bpm, 3),
            "time_signature": self.time_signature.string,
            "beats_per_bar": self.beats_per_bar,
            "n_beats": self.n_beats,
            "n_bars": self.n_bars,
            "valid_beat_indices": [0, self.n_beats - 1] if self.n_beats else None,
            "valid_bars": [1, self.n_bars] if self.n_bars else None,
            "pickup_beats": self.pickup_beats(),
            "confidence": round(self.confidence, 3),
        }
        if self.tempo_changes:
            d["tempo_changes"] = [
                {"bar": c.bar, "beat": c.beat, "from_bpm": round(c.from_bpm, 3), "to_bpm": round(c.to_bpm, 3)}
                for c in self.tempo_changes]
        if self.warnings:
            d["warnings"] = self.warnings
        return d
