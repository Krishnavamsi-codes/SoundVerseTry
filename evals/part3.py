"""Part 3 evaluation (PLAN 8.6): transcription note F vs the reference MIDI, rendered-onset timing vs the original,
seamless-loop check, offline-render network audit. P4 has no reference (per the brief): onset F vs original only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import pretty_midi
import soundfile as sf

from beatagent.agent.library import analyze_cached
from beatagent.recreate.build_score import build_score
from beatagent.recreate.page import build_page
from beatagent.render.offline import render_page
from beatagent.recreate.separate import separate

ROOT = Path("testpack")
CACHE = Path("data/cache")
OUT = Path("evals/results/part3")
CLIPS = ["P1", "P2", "P3", "P4"]
CLASS_HZ = {36: 100.0, 38: 200.0, 42: 400.0, 46: 800.0}


def midi_notes(pid):
    pm = pretty_midi.PrettyMIDI(str(ROOT / "refs" / f"{pid}.mid"))
    out = {}
    for i in pm.instruments:
        key = "drums" if i.is_drum else ("bass" if i.program == 33 else "keys")
        out.setdefault(key, []).extend((n.start, n.end, n.pitch) for n in i.notes)
    return out


def note_f(ref, est, drums=False, agnostic=False, tol=0.05):
    if not ref or not est:
        return {"P": 0.0, "R": 0.0, "F": 0.0, "n_ref": len(ref), "n_est": len(est)}
    def conv(notes):
        iv = np.array([[s, max(e, s + 0.02)] for s, e, _ in notes])
        if drums:
            hz = np.array([100.0 if agnostic else CLASS_HZ.get(p, 100.0) for *_, p in notes])
        else:
            hz = librosa.midi_to_hz(np.array([p for *_, p in notes]))
        return iv, hz
    ri, rh = conv(sorted(ref)); ei, eh = conv(sorted(est))
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rh, ei, eh, onset_tolerance=tol, offset_ratio=None)
    return {"P": round(p, 3), "R": round(r, 3), "F": round(f, 3), "n_ref": len(ref), "n_est": len(ei)}


def onsets(x, sr, hop=64):
    return librosa.onset.onset_detect(y=x.astype(np.float32), sr=sr, hop_length=hop, backtrack=True, units="time")


def onset_f(ref_on, est_on, win=0.05):
    if len(ref_on) == 0 or len(est_on) == 0:
        return {"F": 0.0, "P": 0.0, "R": 0.0, "median_abs_dt_ms": None}
    f, p, r = mir_eval.onset.f_measure(np.sort(ref_on), np.sort(est_on), window=win)
    m = mir_eval.util.match_events(np.sort(ref_on), np.sort(est_on), win)
    d = [abs(np.sort(ref_on)[a] - np.sort(est_on)[b]) for a, b in m]
    return {"F": round(f, 3), "P": round(p, 3), "R": round(r, 3), "median_abs_dt_ms": round(float(np.median(d)) * 1000, 2) if d else None}


def run(pid):
    t_start = time.time()
    doc, grid = analyze_cached(ROOT / "audio" / f"{pid}.wav", CACHE, pid)
    score, diag = build_score(doc, grid, CACHE, pid)
    sj = json.loads(score.model_dump_json())
    d = OUT / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "score.json").write_text(json.dumps(sj, indent=1))
    (d / "page.html").write_text(build_page(sj, f"Recreated {pid}"), encoding="utf-8")
    r1 = render_page(d / "page.html", d / f"{pid}_render.wav", loops=1)
    r2 = render_page(d / "page.html", d / f"{pid}_render_2loops.wav", loops=2)
    row = {"clip": pid, "grid": {"tempo_bpm": round(grid.tempo_bpm, 3), "bars_found": diag["loop_bars"], "bpb": grid.beats_per_bar},
           "diag": diag, "tracks": {t["id"]: len(t["notes"]) for t in sj["tracks"]},
           "network_requests": r1["network_requests"] + r2["network_requests"], "render_requests_total": r1["all_requests"] + r2["all_requests"]}
    T, t0, spb = sj["tempo_bpm"], sj["source"]["clip_start_s"], 60.0 / sj["tempo_bpm"]
    L = max(128, round(sj["loop_beats"] * spb * 44100 / 128)) * 128 / 44100  # engine snaps the loop to whole 128-frame render blocks
    # ---- note F (skip P4: no reference)
    if pid != "P4":
        ref = midi_notes(pid)
        res = {}
        for tr in sj["tracks"]:
            key = tr["id"]
            if key not in ref:
                res[key] = {"note": "no reference track of this kind"}
                continue
            def secs(n, measured):
                return max(0.0, n["start_s_measured"] if measured else t0 + n["start_beat"] * spb)
            for label, measured in (("quantized", False), ("measured", True)):
                est = [(secs(n, measured), secs(n, measured) + 0.1, n["pitch"]) for n in tr["notes"]]
                if key == "drums":
                    res.setdefault(key, {})[label] = {"per_class": note_f(ref[key], est, True), "any_drum": note_f(ref[key], est, True, True)}
                else:
                    res.setdefault(key, {})[label] = note_f(ref[key], est)
        row["note_f"] = res
    # ---- rendered onset timing vs original (first loop)
    orig = doc.samples.mean(axis=1)
    sr = doc.sr
    seg = orig[int(t0 * sr): int((t0 + L) * sr)]
    ren, rsr = sf.read(str(d / f"{pid}_render.wav"), dtype="float32")
    ren = ren.mean(axis=1)
    row["render_onset_vs_original"] = {"full_mix": onset_f(onsets(seg, sr), onsets(ren, rsr))}
    stems = separate(doc.samples, sr, CACHE)
    if any(t["id"] == "drums" for t in sj["tracks"]) and not diag["drums_only"]:
        rd = d / f"{pid}_render_drums.wav"
        render_page(d / "page.html", rd, loops=1, only="drums")
        dr = sf.read(str(rd), dtype="float32")[0].mean(axis=1)
        row["render_onset_vs_original"]["drums_vs_demucs_drums"] = onset_f(onsets(stems["drums"][int(t0 * sr): int((t0 + L) * sr)], sr), onsets(dr, rsr))
    # ---- seamless loop: loop-2 onsets are loop-1 onsets shifted by L (within 1 ms), and boundary onset iff onset at 0
    r2x = sf.read(str(d / f"{pid}_render_2loops.wav"), dtype="float32")[0].mean(axis=1)
    on = onsets(r2x, rsr, hop=32)
    a, b = on[on < L - 0.05], on[(on >= L - 0.05)]
    shifted = b - L
    # compare onsets in loop 2 with those in loop 1 around the same positions
    first = a[(a >= 0) & (a < L - 0.05)]
    m = mir_eval.util.match_events(first, shifted[shifted < L - 0.05], 0.002) if len(first) and len(shifted) else []
    dd = [abs(first[i] - shifted[j]) for i, j in m]
    near0 = bool(np.any(on < 0.03)); nearL = bool(np.any(np.abs(on - L) < 0.03))
    row["loop_check"] = {"loop_s": round(L, 4), "onset_at_0": near0, "onset_at_boundary": nearL, "boundary_consistent": near0 == nearL,
                         "matched_within_2ms": f"{len(m)}/{len(first)}", "max_shift_ms": round(max(dd) * 1000, 3) if dd else None,
                         "render_frames": r2["frames"], "expected_frames": int(round(2 * L * rsr))}
    n1 = len(r2x) // 2
    from scipy.signal import butter, sosfiltfilt
    lp = sosfiltfilt(butter(4, 1000, 'low', fs=rsr, output='sos'), r2x)  # <1 kHz: immune to the sub-sample shift when L*sr is not an integer
    a1, a2 = lp[:n1], lp[n1:2 * n1]
    row["loop_check"]["audio_repeat_err_db"] = round(float(20 * np.log10((np.sqrt(np.mean((a2 - a1) ** 2)) + 1e-12) / (np.sqrt(np.mean(a1 ** 2)) + 1e-12))), 1)
    # steady state: loop 2 vs loop 3 (both start with the previous loop's tails; loop 1 starts from silence)
    r3 = render_page(d / "page.html", d / f"{pid}_render_3loops.wav", loops=3)
    r3x = sf.read(str(d / f"{pid}_render_3loops.wav"), dtype="float32")[0].mean(axis=1)
    m3 = len(r3x) // 3
    lp3 = sosfiltfilt(butter(4, 1000, 'low', fs=rsr, output='sos'), r3x)
    rel = lambda u, v: round(float(20 * np.log10((np.sqrt(np.mean((v - u) ** 2)) + 1e-12) / (np.sqrt(np.mean(u ** 2)) + 1e-12))), 1)
    row["loop_check"]["audio_repeat_err_db_loop2_vs_loop3"] = rel(lp3[m3:2 * m3], lp3[2 * m3:3 * m3])
    row["loop_check"]["audio_repeat_err_db_loop1_vs_loop2_3x_render"] = rel(lp3[:m3], lp3[m3:2 * m3])
    row["runtime_s"] = round(time.time() - t_start, 1)
    return row


def main(clips):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "part3.json"
    allr = json.loads(f.read_text()) if f.exists() else {}
    for c in clips:
        print("== ", c, flush=True)
        allr[c] = run(c)
        print(json.dumps(allr[c], indent=1)[:1800], flush=True)
        f.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or CLIPS)
