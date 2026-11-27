"""Audio + beat grid -> score.json (PLAN 8.1)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from beatagent import __version__
from beatagent.analysis.grid_model import Grid
from beatagent.audio_io import AudioDoc
from beatagent.recreate import drums as D
from beatagent.recreate import pitched as PT
from beatagent.recreate import timbre as TB
from beatagent.recreate.score_model import Note, Score, Source, Track
from beatagent.recreate.separate import rel_db, separate

DRUMS_ONLY_DB = -30.0   # bass+other energy relative to the mix: below this the clip is "drums-only"
MIN_STEM_DB = -35.0     # a stem quieter than this relative to the mix is not transcribed
DEFAULT_GAIN = {"drums": 0.0, "bass": -2.0, "keys": -4.0}


BACK_TOL_S = 0.02  # a beat located up to 20 ms before t=0 is still on the clip's grid (the tracker cannot see it)


def extended_beats(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Grid beat times and downbeat flags, back-extrapolated to include beats at t >= -20 ms that the tracker missed
    at the very start of a clip (it needs context before a beat; see DECISIONS: Part 3 first-beat recovery)."""
    bt = np.array([b.time for b in grid.beats], float)
    dn = np.array([b.is_downbeat for b in grid.beats], bool)
    bpb = grid.beats_per_bar
    p0 = float(np.median(np.diff(bt[:8]))) if len(bt) > 8 else 60.0 / grid.tempo_bpm
    k = int(np.floor((bt[0] + BACK_TOL_S) / p0))
    if k <= 0:
        return bt, dn
    first_pos = grid.beats[0].position  # 1-based position of the first detected beat
    extra_t = bt[0] - p0 * np.arange(k, 0, -1)
    extra_d = np.array([((first_pos - 1 - (k - i)) % bpb) == 0 for i in range(k)], bool)
    return np.concatenate([extra_t, bt]), np.concatenate([extra_d, dn])


def beat_mapper(grid: Grid):
    """seconds -> beats since the first downbeat, interpolated on the detected grid (extrapolated at the ends)."""
    bt, dn = extended_beats(grid)
    bi = np.arange(len(bt), dtype=float)
    starts = np.flatnonzero(dn)
    b0 = int(starts[0]) if len(starts) else 0
    p0 = float(np.median(np.diff(bt[:8]))) if len(bt) > 8 else 60.0 / grid.tempo_bpm
    p1 = float(np.median(np.diff(bt[-8:]))) if len(bt) > 8 else p0

    def f(t):
        t = np.asarray(t, float)
        y = np.interp(t, bt, bi)
        y = np.where(t < bt[0], (t - bt[0]) / p0, y)
        y = np.where(t > bt[-1], bi[-1] + (t - bt[-1]) / p1, y)
        return y - b0
    return f, max(0.0, float(bt[b0]))


def loop_bars(grid: Grid) -> int:
    bt, dn = extended_beats(grid)
    bpb, n = grid.beats_per_bar, len(bt)
    return sum(1 for s in np.flatnonzero(dn) if s + bpb <= n)


def _notes_from_pitched(pn: list[PT.PNote], f, loop_beats: int, quantize: bool, instrument=None) -> list[Note]:
    out = []
    for n in pn:
        sb, eb = float(f(n.start)), float(f(n.end))
        if sb < -0.12 or sb >= loop_beats:
            continue
        sb, eb = max(sb, 0.0), max(eb, 0.0)
        q_s = PT.quantize_beat(sb) if quantize else sb
        q_e = PT.quantize_beat(eb) if quantize else eb
        dur = max(0.125, q_e - q_s)
        vel = int(np.clip(round(20 + 107 * min(1.0, n.amp) ** 0.7), 1, 127))
        out.append(Note(start_beat=round(q_s, 4), duration_beats=round(dur, 4), pitch=int(n.pitch), velocity=vel,
                        instrument=instrument, start_s_measured=round(float(n.start), 4), start_beat_raw=round(sb, 4)))
    return out


def build_score(doc: AudioDoc, grid: Grid, cache_dir: Path, name: str = "clip", quantize: bool = True,
                melody_source: str = "auto") -> tuple[Score, dict]:
    t_all = time.time()
    diag: dict = {"quantize": quantize}
    bpb = grid.beats_per_bar
    bars = loop_bars(grid)
    if bars < 1:
        raise ValueError("The grid has no complete bar to loop.")
    loop_beats = bars * bpb
    f, t0 = beat_mapper(grid)
    x_mix = doc.samples.mean(axis=1).astype(np.float32)
    sr = doc.sr
    stems = separate(doc.samples, sr, Path(cache_dir))
    rel = {k: round(rel_db(v, x_mix), 1) for k, v in stems.items()}
    diag["stem_rel_db"] = rel
    harm_db = 10 * np.log10(10 ** (rel["bass"] / 10) + 10 ** (rel["other"] / 10))
    drums_only = bool(harm_db < DRUMS_ONLY_DB)
    diag["drums_only"] = drums_only
    tracks: list[Track] = []
    prov: dict[str, str] = {}
    # ---- drums
    drum_src = x_mix if drums_only else stems["drums"]
    if drums_only or rel["drums"] > MIN_STEM_DB:
        hits = [h for h in D.detect_drums(drum_src, sr) if -0.12 <= f(h.t) < loop_beats]
        if hits:
            ins = TB.drum_instruments(drum_src, sr, hits)
            notes = []
            for h in hits:
                sb = max(0.0, float(f(h.t)))
                q = PT.quantize_beat(sb) if quantize else sb
                notes.append(Note(start_beat=round(q, 4), duration_beats=0.25, pitch=D.GM[h.instrument], velocity=h.velocity,
                                  instrument=h.instrument, start_s_measured=round(h.t, 4), start_beat_raw=round(sb, 4)))
            tracks.append(Track(id="drums", kind="drums", gain_db=DEFAULT_GAIN["drums"], instruments=ins, notes=notes))
            prov["drums"] = ("band-onset v1 on the full mix (drums-only clip, separation skipped)" if drums_only
                             else "band-onset v1 on htdemucs drums stem")
            diag["n_drum_hits"] = len(notes)
    # ---- bass
    if not drums_only and rel["bass"] > MIN_STEM_DB:
        pn = PT.bass_notes(stems["bass"], sr)
        notes = _notes_from_pitched(pn, f, loop_beats, quantize)
        if notes:
            tracks.append(Track(id="bass", kind="pitched", gain_db=DEFAULT_GAIN["bass"], synth=TB.bass_synth(stems["bass"], sr, pn),
                                notes=notes))
            prov["bass"] = f"basic-pitch {_bp_version()} on htdemucs bass, mono, E1-G3, min 60 ms, quantize<=30%"
            diag["n_bass_notes"] = len(notes)
    # ---- melodic / chordal
    if not drums_only:
        src_name = melody_source if melody_source != "auto" else "other"
        src = x_mix if src_name == "mix" else stems["other"]
        if src_name == "mix" or rel["other"] > MIN_STEM_DB:
            pn = PT.melody_notes(src, sr)
            notes = _notes_from_pitched(pn, f, loop_beats, quantize)
            if notes:
                tracks.append(Track(id="keys", kind="pitched", gain_db=DEFAULT_GAIN["keys"], synth=TB.lead_synth(src, sr, pn),
                                    notes=notes))
                prov["keys"] = f"basic-pitch {_bp_version()} on {'full mix' if src_name == 'mix' else 'htdemucs other stem'}, polyphonic, min 50 ms"
                diag["n_keys_notes"] = len(notes)
                diag["melody_source"] = src_name
    if not tracks:
        raise ValueError("Nothing transcribable was found in this clip.")
    tempo = float(np.clip(grid.tempo_bpm, 40, 240))
    ts = grid.time_signature
    score = Score(source=Source(file=grid.track.file, clip_start_s=round(t0, 4), bars=bars,
                                analysis={"grid_tempo_bpm": round(grid.tempo_bpm, 3), "tempo_type": grid.tempo_type,
                                          "separation": "htdemucs", "drums_only": drums_only, "code_version": __version__}),
                  tempo_bpm=round(tempo, 3), time_signature=(bpb, 4) if ts.string not in ("6/8", "9/8") else (bpb, 4),
                  loop_beats=loop_beats, tracks=tracks, provenance=prov)
    diag["runtime_s"] = round(time.time() - t_all, 1)
    diag["loop_bars"] = bars
    return score, diag


def _bp_version() -> str:
    try:
        from importlib.metadata import version
        return version("basic-pitch")
    except Exception:
        return "?"
