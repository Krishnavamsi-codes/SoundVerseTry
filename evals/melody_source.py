"""Melody source comparison (full mix vs Demucs 'other' stem) on HELD-OUT renders: seeds that neither the drum nor the
pitched calibration used (7000, 8000). Only the keys/melodic part is scored, same note F as Part 3 (onset only, +-50 ms).

Run: python -m evals.melody_source        -> evals/results/melody_source.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pretty_midi

from beatagent.recreate import pitched as PT
from beatagent.recreate.separate import separate
from evals.part3 import CACHE, note_f
from testpack import build_synthetic as B

OUT = Path("evals/results/melody_source.json")
HELD_OUT = [("P3", 7000), ("P3", 8000), ("P4", 7000), ("P4", 8000)]


def main():
    rows = []
    for pid, off in HELD_OUT:
        pm, bpm, bars = B.make_midi(pid, off)
        secs = bars * 4 * 60.0 / bpm + B.TAIL_S
        x = B.render_midi(pm, 44100, secs, pid).astype(np.float32)
        x2 = x if x.ndim == 2 else x[:, None]
        mono = x2.mean(axis=1).astype(np.float32)
        ref = [(n.start, n.end, n.pitch) for i in pm.instruments if not i.is_drum and i.program != 33 for n in i.notes]
        stems = separate(x2, 44100, CACHE)
        row = {"clip": f"{pid}+{off}", "n_ref": len(ref)}
        for name, src in (("mix", mono), ("other_stem", stems["other"])):
            est = [(n.start, n.end, n.pitch) for n in PT.melody_notes(src, 44100)]
            row[name] = note_f(ref, est)
        rows.append(row)
        print(row, flush=True)
    wins = {k: float(np.mean([r[k]["F"] for r in rows])) for k in ("mix", "other_stem")}
    OUT.write_text(json.dumps({"held_out": rows, "mean_F": wins}, indent=1))
    print("mean F", wins)


if __name__ == "__main__":
    main()
