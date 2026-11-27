"""Beat-grid eval on a DIFFERENT synthetic test pack (another generator, its own references).

Usage: python -m evals.cross_testpack --dir "D:/path/to/other/testpack" [--prefix X]
Expects <dir>/<ID>.wav (or .mp3) + <ID>.beats.tsv ("time<TAB>position-in-bar", position 1 = downbeat), and optionally
<dir>/heldout/<ID>.* the same way. None of these clips were used for calibration or tuning here: calibration is the
shipped one (estimated on this repo's A1-A7), so these are foreign data for the whole pipeline.
Writes evals/results/cross_testpack.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mir_eval
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.analysis.beats import librosa_baseline  # noqa: E402
from beatagent.analysis.pipeline import analyze_doc  # noqa: E402
from evals import metrics as MT  # noqa: E402


def f_at(ref, est, tol):
    ref, est = mir_eval.beat.trim_beats(np.asarray(ref)), mir_eval.beat.trim_beats(np.asarray(est))
    if not len(ref) or not len(est):
        return 0.0
    return float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=tol))


def find_clips(root: Path):
    for sub, tag in ((root, "dev"), (root / "heldout", "heldout")):
        if not sub.exists():
            continue
        for ref in sorted(sub.glob("*.beats.tsv")):
            cid = ref.name.split(".")[0]
            for ext in (".wav", ".mp3", ".flac"):
                if (sub / f"{cid}{ext}").exists():
                    yield cid, tag, sub / f"{cid}{ext}", ref
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", default="X")
    a = ap.parse_args()
    rows = []
    for cid, tag, audio, ref in find_clips(Path(a.dir)):
        t0 = time.time()
        doc = audio_io.load(audio)
        ref_b, ref_db = MT.load_ref(ref)
        g, _ = analyze_doc(doc, refine=True, name=f"{a.prefix}_{cid}")  # no exclude_cal: foreign clip, shipped calibration
        est = np.array(g.beat_times())
        ds = MT.drift_stats(ref_b, est)
        lb, _, _ = librosa_baseline(doc)
        row = {"clip": cid, "set": tag, "ref_tempo": MT.median_tempo(ref_b), "est_tempo": g.tempo_bpm,
               "grid": g.tempo_type, "meter": g.time_signature.string, "n_ref": len(ref_b), "n_est": len(est),
               "F70": f_at(ref_b, est, 0.07), "F20": f_at(ref_b, est, 0.02), "F10": f_at(ref_b, est, 0.01),
               "downbeat_F": MT.downbeat_f(ref_db, g.downbeats) if ref_db is not None and len(ref_db) else None,
               "median_err_ms": ds["median_ms"], "p95_err_ms": ds["p95_ms"], "max_err_ms": ds["max_ms"],
               "librosa_F70": f_at(ref_b, lb, 0.07), "runtime_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    out = ROOT / "evals" / "results"
    (out / "cross_testpack.json").write_text(json.dumps(rows, indent=1))
    L = ["# Beat grid on a different synthetic test pack (foreign generator and references)\n",
         f"Source dir: `{a.dir}` (not committed). Calibration/tuning never saw these clips. F at ±70/±20/±10 ms "
         "(mir_eval, trimmed); downbeat F at ±70 ms; errors are per-beat grid - reference.\n",
         "| clip | set | ref→est BPM | grid | meter | beats ref/est | F70 | F20 | F10 | downbeat F | median / p95 / max err (ms) | librosa F70 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dbf = "n/a" if r["downbeat_F"] is None else f"{r['downbeat_F']:.3f}"
        L.append(f"| {r['clip']} | {r['set']} | {r['ref_tempo']:.1f}→{r['est_tempo']:.1f} | {r['grid']} | {r['meter']} | "
                 f"{r['n_ref']}/{r['n_est']} | {r['F70']:.3f} | {r['F20']:.3f} | {r['F10']:.3f} | {dbf} | "
                 f"{r['median_err_ms']:.1f} / {r['p95_err_ms']:.1f} / {r['max_err_ms']:.1f} | {r['librosa_F70']:.3f} |")
    (out / "cross_testpack.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote evals/results/cross_testpack.md")


if __name__ == "__main__":
    main()
