"""Pure edit engine: apply(op, state) -> state (PLAN 6.4).

State = (audio, grid). Structural ops are expressed as ordered lists of beat segments
over the CURRENT audio; `render_segments` builds the audio (pre-rolled equal-power splices,
exact total length) and the matching beat list.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from beatagent import audio_io
from beatagent.analysis import grid as G
from beatagent.analysis.grid_model import Grid
from beatagent.audio_io import AudioDoc
from beatagent.edit import ops as O
from beatagent.edit.resolve import (MAX_DURATION_S, EditError, NeedsClarification, Resolved, resolve_position,
                                    resolve_range)

PRE_S = 0.007
XFADE_S = 0.010
EDGE_FADE_S = 0.002
RAMP_S = 0.005


@dataclass
class State:
    audio: AudioDoc
    grid: Grid


@dataclass
class Applied:
    state: State
    splices: list[int] = field(default_factory=list)  # output sample positions of splice centres
    resolved: Resolved | None = None
    notes: list[str] = field(default_factory=list)
    expected_len: int | None = None
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- segments
def _bounds(grid: Grid, n_samples: int):
    n = grid.n_beats
    B = [b.sample for b in grid.beats] + [n_samples]
    def s_start(lo): return 0 if lo == 0 else B[lo]
    def s_end(hi): return n_samples if hi >= n else B[hi]
    return B, s_start, s_end


def _merge(segs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for lo, hi in segs:
        if hi <= lo:
            continue
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def render_segments(state: State, segs: list[tuple[int, int]], pre_s: float = PRE_S, xf_s: float = XFADE_S,
                    dither: bool = False) -> tuple[AudioDoc, Grid, list[int], int]:
    """Concatenate beat segments [(lo,hi)...] of the current state. Returns (audio, grid, splice positions, expected_len)."""
    audio, grid = state.audio, state.grid
    sr, x = audio.sr, audio.samples
    N, n = audio.n_samples, grid.n_beats
    segs = _merge(segs)
    if not segs:
        raise EditError("That edit would remove everything.")
    B, s_start, s_end = _bounds(grid, N)
    pre, h = int(round(pre_s * sr)), int(round(xf_s * sr / 2))
    k = len(segs)
    # pre-roll at the start of segment i
    pre_i = [pre if (i > 0 or segs[0][0] > 0) else 0 for i in range(k)]
    L = [s_end(hi) - s_start(lo) for lo, hi in segs]
    Q0 = pre_i[0]
    Q = [Q0]
    for i in range(k - 1):
        Q.append(Q[-1] + L[i])
    total = Q0 + sum(L)
    if total / sr > MAX_DURATION_S:
        raise EditError(f"That edit would make the track {total / sr / 60:.0f} minutes long (limit 30 minutes).")
    out = np.zeros((total, audio.channels), np.float32)

    def src(a, b):
        """Source samples [a, b) with zero padding outside the file."""
        piece = np.zeros((max(b - a, 0), audio.channels), np.float32)
        a0, b0 = max(a, 0), min(b, N)
        if b0 > a0:
            piece[a0 - a:b0 - a] = x[a0:b0]
        return piece

    for i, (lo, hi) in enumerate(segs):
        pre_next = pre_i[i + 1] if i + 1 < k else 0
        a, b = s_start(lo) - pre_i[i], s_end(hi) - pre_next
        o0 = Q[i] - pre_i[i]
        out[o0:o0 + (b - a)] = src(a, b)
    splices = []
    th = np.linspace(0, np.pi / 2, 2 * h, dtype=np.float32)
    w_in, w_out = np.sin(th)[:, None], np.cos(th)[:, None]
    for i in range(k - 1):
        c = Q[i + 1] - pre
        ea = s_end(segs[i][1]) - pre
        sb = s_start(segs[i + 1][0]) - pre
        zone_a, zone_b = src(ea - h, ea + h), src(sb - h, sb + h)
        out[c - h:c + h] = zone_a * w_out + zone_b * w_in
        splices.append(c)
    ef = int(round(EDGE_FADE_S * sr))
    if segs[0][0] > 0 and ef < len(out):
        out[:ef] *= np.linspace(0, 1, ef, dtype=np.float32)[:, None]
    if segs[-1][1] < n and ef < len(out):
        out[-ef:] *= np.linspace(1, 0, ef, dtype=np.float32)[:, None]
    # new beat list
    times, flags, srcs = [], [], []
    for i, (lo, hi) in enumerate(segs):
        shift = Q[i] - s_start(lo)
        for bi in range(lo, hi):
            bt = grid.beats[bi]
            times.append((bt.sample + shift) / sr)
            flags.append(bt.is_downbeat)
            srcs.append(bt.src)
    q = audio_io.quantize(out, audio.subtype, dither=dither)
    new_audio = audio.replace(q)
    new_grid = G.rebuild_after_edit(grid, np.array(times), np.array(flags, bool), srcs, total / sr)
    return new_audio, new_grid, splices, total


# ----------------------------------------------------------------------------- amplitude ops
def _curve(kind: str, u: np.ndarray, direction: str) -> np.ndarray:
    if kind == "logarithmic":
        # level falls evenly in dB (-48 dB at the far end) and reaches exactly 0 there: the ear hears this as a steady
        # fade. Equal-power/linear stay near full level for most of the range and only drop at the very end.
        floor = 10 ** (-48 / 20)
        g = (10 ** (-48 * (1 - u) / 20) - floor) / (1 - floor)
    elif kind == "linear":
        g = u
    elif kind == "exponential":
        k = 4.0
        g = (np.exp(k * u) - 1) / (np.exp(k) - 1)
    else:  # equal_power
        g = np.sin(u * np.pi / 2)
    return g if direction == "in" else g[::-1]


def _apply_fade(state: State, op: O.Fade, r: Resolved) -> AudioDoc:
    x = state.audio.samples.copy()
    n_total = len(x)
    s0, s1 = r.s_start, r.s_end
    u = np.linspace(0, 1, s1 - s0, dtype=np.float32)
    g = _curve(op.curve, u, op.direction).astype(np.float32)
    x[s0:s1] *= g[:, None]
    if op.direction == "out":
        x[s1:] = 0.0
    else:
        x[:s0] = 0.0
    return state.audio.replace(audio_io.quantize(x, state.audio.subtype, dither=True))


def max_safe_gain_db(x: np.ndarray) -> float:
    peak = float(np.abs(x).max())
    return float("inf") if peak <= 0 else 20 * np.log10(1.0 / peak)


def _apply_gain(state: State, op: O.Gain, r: Resolved) -> AudioDoc:
    x = state.audio.samples.copy()
    s0, s1 = r.s_start, r.s_end
    sr = state.audio.sr
    seg = x[s0:s1]
    lin = 10 ** (op.db / 20)
    if op.db > 0:
        over = int(np.sum(np.abs(seg * lin) > 1.0))
        if over:
            safe = np.floor(max_safe_gain_db(seg) * 10) / 10
            raise EditError(f"{op.db:+g} dB would clip {over:,} samples; the maximum safe gain for that range is "
                            f"{safe:+.1f} dB. Nothing was changed.", "clip", {"max_safe_db": safe, "clipped": over})
    env = np.full(len(seg), lin, np.float32)
    ramp = min(int(RAMP_S * sr), len(seg) // 2)
    if ramp > 1:
        up = np.linspace(1.0, lin, ramp, dtype=np.float32)
        if s0 > 0:
            env[:ramp] = up
        if s1 < len(x):
            env[-ramp:] = up[::-1]
    x[s0:s1] = seg * env[:, None]
    return state.audio.replace(audio_io.quantize(x, state.audio.subtype, dither=True))


# ----------------------------------------------------------------------------- dispatch
def apply_op(op, state: State) -> Applied:
    grid, audio = state.grid, state.audio
    N, n = audio.n_samples, grid.n_beats
    r = resolve_range(op.range, grid, N)
    lo, hi = r.beat_start, r.beat_end
    notes = list(r.notes)
    if isinstance(op, O.Remove):
        if lo == 0 and hi == n:
            raise EditError("That would remove the whole track.")
        segs = [(0, lo), (hi, n)]
    elif isinstance(op, O.KeepOnly):
        segs = [(lo, hi)]
    elif isinstance(op, O.Repeat):
        segs = [(0, hi)] + [(lo, hi)] * (op.total_plays - 1) + [(hi, n)]
    elif isinstance(op, (O.Move, O.Copy)):
        p = resolve_position(op.to, grid)
        if isinstance(op, O.Move):
            if lo < p < hi:
                raise EditError("The target position is inside the section being moved.")
            if p in (lo, hi):
                raise EditError("The section is already at that position; nothing to move.")
            segs = ([(0, p), (lo, hi), (p, lo), (hi, n)] if p <= lo else [(0, lo), (hi, p), (lo, hi), (p, n)])
        else:
            segs = [(0, p), (lo, hi), (p, n)]
    elif isinstance(op, O.Fade):
        if op.direction == "out" and hi < n:
            raise NeedsClarification(
                f"A fade-out silences everything after it, but that range ends at beat {hi} (bar {r.bar_end}), "
                f"not at the end of the track ({n} beats). Do you want to (a) fade out over the last "
                f"{hi - lo} beats of the track instead, or (b) fade out here and silence the rest?",
                ["fade out over the last beats of the track", "fade out here and silence the rest"])
        if op.direction == "in" and lo > 0:
            raise NeedsClarification(
                f"A fade-in silences everything before it, but that range starts at beat {lo}, not at the start "
                f"of the track. Do you want to (a) fade in over the first {hi - lo} beats instead, or "
                f"(b) fade in here and silence the beginning?",
                ["fade in over the first beats of the track", "fade in here and silence the beginning"])
        if op.direction == "out" and hi >= n and n >= 2:
            # 'the last N beats' ends where the last beat ends, not at the end of the file: the tail after the final
            # beat (silence/ring-out) is not part of the N beats, so the fade is exactly N beats long, then silence.
            last = grid.beats[n - 1].sample
            end = min(r.s_end, last + (last - grid.beats[n - 2].sample))
            if end < r.s_end:
                r = replace(r, s_end=end, t_end=end / state.audio.sr)
                notes.append("the fade covers exactly those beats; the tail after the final beat is silenced")
        new_audio = _apply_fade(state, op, r)
        return Applied(State(new_audio, grid), [], r, notes, N)
    elif isinstance(op, O.Gain):
        new_audio = _apply_gain(state, op, r)
        return Applied(State(new_audio, grid), [], r, notes, N)
    else:
        raise EditError("Unsupported operation.")
    new_audio, new_grid, splices, total = render_segments(state, segs)
    info = {"segments": _merge(segs)}
    # bar-alignment warning (A: shifts the downbeat phase)
    bpb = grid.beats_per_bar
    if isinstance(op, (O.Remove, O.Repeat, O.Move, O.Copy, O.KeepOnly)):
        aligned = (hi - lo) % bpb == 0 and (grid.beats[lo].is_downbeat or lo == 0 and grid.pickup_beats() == 0)
        if not aligned:
            notes.append(f"this edit is not bar-aligned (it spans {hi - lo} beats and does not start on a downbeat): "
                         "it shifts the downbeat phase, so bar numbers after beat "
                         f"{lo} will move")
        if r.bar_start != r.bar_end and any(b in grid.irregular_bars for b in range(r.bar_start, r.bar_end + 1)):
            notes.append("the range includes an irregular bar")
    return Applied(State(new_audio, new_grid), splices, r, notes, total, info)
