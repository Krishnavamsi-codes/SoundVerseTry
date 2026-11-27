"""Tune Basic Pitch thresholds ONCE on dev renders (different MIDI seeds from P1-P4); writes pitched_params.json."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import librosa
import mir_eval
import numpy as np

from beatagent.recreate import pitched as PT
from beatagent.recreate.separate import separate
from testpack import build_synthetic as B

CACHE = Path("data/cache")
DEV = {"bass": ("P2", 3000, 33), "keys": ("P3", 3000, 0)}


def dev(kind):
    pid, off, prog = DEV[kind]
    pm, bpm, bars = B.make_midi(pid, off)
    x = B.render_midi(pm, 44100, bars * 4 * 60.0 / bpm + B.TAIL_S, pid)
    x2 = x if x.ndim == 2 else x[:, None]
    ref = [(n.start, n.pitch) for i in pm.instruments if not i.is_drum and i.program == prog for n in i.notes]
    st = separate(x2, 44100, CACHE)
    return (st["bass"] if kind == "bass" else st["other"]), ref


def f(ref, est):
    if not ref or not est:
        return 0.0
    ri = np.array([[t, t + 0.1] for t, _ in sorted(ref)]); ei = np.array([[n.start, n.start + 0.1] for n in est])
    rh = librosa.midi_to_hz([p for _, p in sorted(ref)]); eh = librosa.midi_to_hz([n.pitch for n in est])
    return mir_eval.transcription.precision_recall_f1_overlap(ri, rh, ei, eh, onset_tolerance=0.05, offset_ratio=None)[2]


def main():
    out = {}
    for kind in DEV:
        x, ref = dev(kind)
        best = None
        for ot, ft, ma in itertools.product([0.5, 0.65, 0.8], [0.3, 0.5], [0.0, 0.4, 0.55]):
            p = {"onset_thr": ot, "frame_thr": ft, "min_amp": ma}
            est = PT.bass_notes(x, 44100, p) if kind == "bass" else PT.melody_notes(x, 44100, p)
            s = f(ref, est)
            if best is None or s > best[0]:
                best = (s, p)
            print(kind, p, round(s, 3), flush=True)
        out[kind] = {**best[1], "_dev_f": round(best[0], 4)}
        print("BEST", kind, out[kind], flush=True)
    PT.PARAMS_PATH.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
