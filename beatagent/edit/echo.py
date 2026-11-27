"""Deterministic, code-generated echo (PLAN 6.6 step 7). All numbers come from code; the LLM only
supplies the 'reading' sentence."""
from __future__ import annotations

from beatagent.analysis.grid_model import Grid
from beatagent.edit import ops as O
from beatagent.edit.engine import Applied, State
from beatagent.edit.resolve import Resolved


def fmt_t(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m)}:{s:06.3f}"


def _rng(r: Resolved) -> str:
    beats = (f"beat {r.beat_start}" if r.n_beats == 1 else
             f"beats {r.beat_start}–{r.beat_end - 1} ({r.n_beats} beats)")
    bars = f"bar {r.bar_start}" if r.bar_start == r.bar_end else f"bars {r.bar_start}–{r.bar_end}"
    return f"{beats} ({bars}, {fmt_t(r.t_start)}–{fmt_t(r.t_end)})"


def describe_op(op, ap: Applied, before: State, after: State) -> str:
    r = ap.resolved
    dn = after.grid.n_beats - before.grid.n_beats
    dt = after.audio.duration_s - before.audio.duration_s
    delta = f"{dn:+d} beats, {dt:+.3f} s"
    if isinstance(op, O.Remove):
        return f"remove {_rng(r)} ({delta})"
    if isinstance(op, O.KeepOnly):
        return f"keep only {_rng(r)} ({delta})"
    if isinstance(op, O.Repeat):
        return (f"repeat {_rng(r)} so the section plays **{op.total_plays}× in total** "
                f"({op.total_plays - 1} added cop{'y' if op.total_plays == 2 else 'ies'}, {delta})")
    if isinstance(op, (O.Move, O.Copy)):
        verb = "move" if isinstance(op, O.Move) else "copy"
        tgt = ("the end of the track" if op.to.index == -1 else
               f"{op.to.side} {op.to.unit} {op.to.index}")
        return f"{verb} {_rng(r)} to {tgt} ({delta})"
    if isinstance(op, O.Fade):
        extra = " (everything after it is silenced)" if op.direction == "out" else " (everything before it is silenced)"
        return f"fade {op.direction} ({op.curve.replace('_', '-')}) over {_rng(r)}{extra}"
    if isinstance(op, O.Gain):
        return f"change gain by {op.db:+g} dB over {_rng(r)}"
    return str(op)


def tempo_text(g: Grid) -> str:
    if g.tempo_type == "constant":
        return f"{g.tempo_bpm:.3f} BPM constant"
    if g.tempo_type == "piecewise":
        parts = ", ".join(f"{s.tempo_bpm:.2f}" for s in g.segments)
        return f"piecewise tempo ({parts} BPM)"
    return f"variable tempo (median {g.tempo_bpm:.1f} BPM)"


def build_echo(plan_steps: list[tuple], before: State, after: State, interpretation: str = "",
               alternatives: list[str] | None = None, checks: dict | None = None) -> str:
    """plan_steps: [(op, Applied, state_before_this_op, state_after_this_op)]"""
    lines = []
    if len(plan_steps) == 1:
        op, ap, sb, sa = plan_steps[0]
        lines.append(f"**Understood as:** {describe_op(op, ap, sb, sa)}.")
    else:
        lines.append("**Understood as:**")
        for i, (op, ap, sb, sa) in enumerate(plan_steps, 1):
            lines.append(f"{i}. {describe_op(op, ap, sb, sa)}.")
    if interpretation:
        alt = (" Alternative: " + " / ".join(alternatives)) if alternatives else ""
        lines.append(f"*Reading:* {interpretation}{alt}")
    notes = [n for _, ap, _, _ in plan_steps for n in ap.notes if "pre-roll" in n or "not bar-aligned" in n
             or "irregular" in n]
    for n in notes:
        lines.append(f"⚠ {n}")
    g = after.grid
    res = (f"**Result:** {fmt_t(after.audio.duration_s)} long, {g.n_beats} beats, {g.n_bars} bars, "
           f"{tempo_text(g)}")
    if g.tempo_changes:
        res += "; tempo change at bar " + ", ".join(str(c.bar) for c in g.tempo_changes)
    lines.append(res + ".")
    if checks:
        spl = checks.get("splices", 0)
        mx = checks.get("max_click_score")
        clicks = "no clicks detected" if not checks.get("clicks_flagged") else \
            f"{checks['clicks_flagged']} possible click(s) flagged (max score {mx:.1f})"
        fmt = "kept" if checks.get("format_ok") else "CHANGED"
        sr = after.audio.sr / 1000
        sub = after.audio.subtype if after.audio.subtype != "MP3" else "PCM_16 (MP3 in)"
        lines.append(f"Splices: {spl}, {clicks}. Format: {sr:g} kHz / {sub} {fmt}.")
    return "\n".join(lines)
