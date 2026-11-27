"""RangeRef -> concrete half-open beat interval + samples, with validation (PLAN 6.3).
Every failure is a typed EditError whose message names the valid range for the CURRENT state."""
from __future__ import annotations

from dataclasses import dataclass, field

from beatagent.analysis.grid_model import Grid
from beatagent.edit.ops import AtEvent, Absolute, FromEnd, FromStart, Position, WholeTrack

MAX_DURATION_S = 30 * 60


class EditError(Exception):
    """User-facing failure; the state is unchanged."""

    def __init__(self, message: str, kind: str = "error", data: dict | None = None):
        super().__init__(message)
        self.message, self.kind, self.data = message, kind, data or {}


class NeedsClarification(EditError):
    def __init__(self, message: str, options: list[str] | None = None):
        super().__init__(message, "clarify", {"options": options or []})


@dataclass
class Resolved:
    beat_start: int
    beat_end: int  # half-open
    bar_start: int
    bar_end: int  # inclusive; bar of the last beat in range
    t_start: float
    t_end: float
    s_start: int
    s_end: int
    n_beats: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.t_end - self.t_start


def bar_first_beat(grid: Grid, bar: int) -> int:
    """First beat index of bar `bar`; bar n_bars+1 -> n_beats (one past the end). bar 0 -> 0 (pickup)."""
    starts = grid.bar_starts()
    if bar == 0:
        return 0
    if bar == len(starts) + 1:
        return grid.n_beats
    return starts[bar - 1]


def _bar_range_to_beats(grid: Grid, b0: int, b1: int, what: str) -> tuple[int, int]:
    nb = grid.n_bars
    has_pickup = grid.pickup_beats() > 0
    lo_ok = 0 if has_pickup else 1
    if b0 > b1:
        raise EditError(f"{what}: the start bar ({b0}) is after the end bar ({b1}).")
    if b0 < lo_ok or b1 > nb:
        valid = f"bars {lo_ok}-{nb}" + (" (bar 0 is the pickup)" if has_pickup else " (this track has no pickup bar 0)")
        which = f"bar {b0}" if b0 == b1 else f"bars {b0}-{b1}"
        raise EditError(f"{what}: this track has {valid}; {which} {'is' if b0 == b1 else 'are'} out of range.",
                        data={"valid_bars": [lo_ok, nb]})
    return bar_first_beat(grid, b0), bar_first_beat(grid, b1 + 1)


def _wrap(grid: Grid, lo: int, hi: int, n_samples: int, notes: list[str]) -> Resolved:
    n = grid.n_beats
    if hi <= lo:
        raise EditError("That range is empty (it contains no beats).")
    s0 = 0 if lo == 0 else grid.beats[lo].sample
    s1 = n_samples if hi >= n else grid.beats[hi].sample
    if lo == 0 and grid.beats[0].sample > 0:
        notes.append(f"includes {grid.beats[0].time:.3f} s of pre-roll before the first beat")
    if hi >= n:
        notes.append("runs to the end of the file")
    t0 = 0.0 if lo == 0 else grid.beats[lo].time
    t1 = n_samples / grid.track.sample_rate if hi >= n else grid.beats[hi].time
    bar_start = grid.beats[lo].bar
    bar_end = grid.beats[hi - 1].bar
    return Resolved(lo, hi, bar_start, bar_end, t0, t1, s0, s1, hi - lo, notes)


def resolve_range(ref, grid: Grid, n_samples: int) -> Resolved:
    n = grid.n_beats
    notes: list[str] = []
    if isinstance(ref, WholeTrack):
        return _wrap(grid, 0, n, n_samples, notes)
    if isinstance(ref, Absolute):
        if ref.unit == "beat":
            lo = ref.start
            hi = ref.start + 1 if ref.end is None else ref.end
            if ref.end is not None and ref.start > ref.end:
                raise EditError(f"The start beat ({ref.start}) is after the end beat ({ref.end}).")
            if lo < 0 or hi > n or lo >= n:
                raise EditError(f"This track has beats 0-{n - 1} ({n} beats); beats {lo}-{hi} are out of range.",
                                data={"valid_beats": [0, n - 1]})
            if ref.end is not None:
                notes.append(f"beats {lo}-{hi - 1} ({hi - lo} beats; the start of beat {hi} is excluded)")
        else:
            b0, b1 = ref.start, ref.start if ref.end is None else ref.end
            lo, hi = _bar_range_to_beats(grid, b0, b1, "Bar range")
        return _wrap(grid, lo, hi, n_samples, notes)
    if isinstance(ref, FromStart):
        if ref.unit == "beat":
            if ref.count > n:
                raise EditError(f"The track only has {n} beats; cannot take the first {ref.count}.")
            lo, hi = 0, ref.count
        else:
            if ref.count > grid.n_bars:
                raise EditError(f"The track only has {grid.n_bars} bars; cannot take the first {ref.count}.")
            lo, hi = _bar_range_to_beats(grid, 1, ref.count, "First bars")
        return _wrap(grid, lo, hi, n_samples, notes)
    if isinstance(ref, FromEnd):
        if ref.unit == "beat":
            if ref.count > n:
                raise EditError(f"The track only has {n} beats; cannot take the last {ref.count}.")
            lo, hi = n - ref.count, n
        else:
            if ref.count > grid.n_bars:
                raise EditError(f"The track only has {grid.n_bars} bars; cannot take the last {ref.count}.")
            lo, hi = _bar_range_to_beats(grid, grid.n_bars - ref.count + 1, grid.n_bars, "Last bars")
        return _wrap(grid, lo, hi, n_samples, notes)
    if isinstance(ref, AtEvent):
        ch = grid.tempo_changes
        if not ch:
            raise EditError(f"This track has no tempo change; its tempo is a constant {grid.tempo_bpm:.1f} BPM."
                            if grid.tempo_type == "constant" else
                            "No tempo change was detected in this track (its tempo drifts continuously).")
        if ref.event_index >= len(ch):
            raise EditError(f"This track has {len(ch)} tempo change(s); change #{ref.event_index + 1} does not exist.")
        c = ch[ref.event_index]
        if ref.unit == "beat":
            lo, hi = (c.beat - ref.count, c.beat) if ref.side == "before" else (c.beat, c.beat + ref.count)
            if lo < 0 or hi > n:
                raise EditError(f"Not enough beats {ref.side} the tempo change (beat {c.beat}).")
        else:
            cb = c.bar
            if ref.side == "before":
                b0, b1 = cb - ref.count, cb - 1
            else:
                b0, b1 = cb, cb + ref.count - 1
            lo, hi = _bar_range_to_beats(grid, b0, b1, f"Bars {ref.side} the tempo change")
        notes.append(f"{ref.side} the tempo change at bar {c.bar} ({c.from_bpm:.2f} -> {c.to_bpm:.2f} BPM)")
        return _wrap(grid, lo, hi, n_samples, notes)
    raise EditError("Unsupported range reference.")


def resolve_position(pos: Position, grid: Grid) -> int:
    """Insertion point as a beat index in 0..n_beats."""
    n = grid.n_beats
    if pos.index == -1:
        return n
    if pos.unit == "beat":
        if pos.index < 0 or pos.index >= n:
            raise EditError(f"This track has beats 0-{n - 1}; beat {pos.index} does not exist.")
        return pos.index + (1 if pos.side == "after" else 0)
    nb = grid.n_bars
    if pos.index < 1 or pos.index > nb:
        raise EditError(f"This track has bars 1-{nb}; bar {pos.index} does not exist.")
    return bar_first_beat(grid, pos.index + (1 if pos.side == "after" else 0))
