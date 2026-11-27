"""Beat-grid eval on a HARDER version of our own A1-A7 clips (REALISM=1: hit-time jitter, velocity variation, room reverb,
noise floor). References stay the exact grid, so this isolates "audio is no longer machine-perfect" from everything else.

Build the clips (kept out of the repo, they are regenerable):
    mkdir -p data/hard_pack && cp testpack/build_synthetic.py data/hard_pack/
    cd data/hard_pack && REALISM=1 python build_synthetic.py --only A1,A2,A3,A4,A5,A6,A7
Run:  python -m evals.harder_audio [--dir data/hard_pack]
Writes evals/results/harder_audio.json and .md. Same pipeline and calibration as Part 1 (leave-one-clip-out), no tuning on
these clips. The clean-pack numbers in the table come from evals/results/part1/part1.json."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mir_eval
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.analysis.pipeline import analyze_doc  # noqa: E402
from evals import metrics as MT  # noqa: E402

CLIPS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]


def f_at(ref, est, tol):
    ref, est = mir_eval.beat.trim_beats(np.asarray(ref)), mir_eval.beat.trim_beats(np.asarray(est))
    if not len(ref) or not len(est):
        return 0.0
    return float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=tol))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "hard_pack"))
    ap.add_argument("--tag", default="", help="suffix for output files and the level name, e.g. light")
    a = ap.parse_args()
    d = Path(a.dir)
    suffix = f"_{a.tag}" if a.tag else ""
    level = f"REALISM={a.tag or 1}"
    man = yaml.safe_load((ROOT / "testpack" / "manifest.yaml").read_text(encoding="utf-8"))
    clean = {r["clip"]: r for r in json.loads((ROOT / "evals/results/part1/part1.json").read_text(encoding="utf-8"))}
    rows = []
    for cid in CLIPS:
        t0 = time.time()
        f = next(d.glob(f"audio/{cid}.*"))
        doc = audio_io.load(f)
        ref_b, ref_db = MT.load_ref(d / "refs" / f"{cid}.beats")
        g, _ = analyze_doc(doc, refine=True, name=f"hard_{cid}", exclude_cal=cid)
        est = np.array(g.beat_times())
        ds = MT.drift_stats(ref_b, est)
        c = clean[cid]["refined"]
        row = {"clip": cid, "ref_tempo": MT.median_tempo(ref_b), "est_tempo": g.tempo_bpm, "grid": g.tempo_type,
               "meter": g.time_signature.string, "n_ref": len(ref_b), "n_est": len(est),
               "F70": f_at(ref_b, est, 0.07), "F20": f_at(ref_b, est, 0.02), "F10": f_at(ref_b, est, 0.01),
               "downbeat_F": MT.downbeat_f(ref_db if man[cid].get("has_downbeats") else None, g.downbeats),
               "median_err_ms": ds["median_ms"], "p95_err_ms": ds["p95_ms"], "max_err_ms": ds["max_ms"],
               "clean_F70": c["F_trimmed"], "clean_downbeat_F": c["downbeat_F"], "clean_median_err_ms": c["median_err_ms"],
               "runtime_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    out = ROOT / "evals" / "results"
    (out / f"harder_audio{suffix}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    fx = lambda v: "n/a" if v is None else f"{v:.3f}"
    L = [f"# Beat grid on harder audio (our A1-A7 rebuilt with {level})\n",
         "Same clips as Part 1 with hit-time jitter (per clip, up to 16 ms at REALISM=1, half of that at REALISM=light), velocity variation, room reverb and a noise floor. "
         "References are the exact grid. Shipped calibration, leave-one-clip-out, nothing tuned on these clips. "
         "F at ±70/±20/±10 ms (mir_eval, trimmed); downbeat F at ±70 ms. 'clean' = the same clip without the realism layer (Part 1).\n",
         "| clip | ref→est BPM | grid | meter | beats ref/est | F70 (clean) | F20 | F10 | downbeat F (clean) | median / p95 / max err ms (clean median) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['clip']} | {r['ref_tempo']:.1f}→{r['est_tempo']:.1f} | {r['grid']} | {r['meter']} | {r['n_ref']}/{r['n_est']} | "
                 f"{r['F70']:.3f} ({r['clean_F70']:.3f}) | {r['F20']:.3f} | {r['F10']:.3f} | "
                 f"{fx(r['downbeat_F'])} ({fx(r['clean_downbeat_F'])}) | "
                 f"{r['median_err_ms']:.1f} / {r['p95_err_ms']:.1f} / {r['max_err_ms']:.1f} ({r['clean_median_err_ms']:.1f}) |")
    L.append(f"\nMean F70 {np.mean([r['F70'] for r in rows]):.3f} (clean {np.mean([r['clean_F70'] for r in rows]):.3f}); "
             f"{sum(r['F70'] >= 0.9 for r in rows)}/{len(rows)} clips at F70 ≥ 0.90.\n")
    (out / f"harder_audio{suffix}.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", out / f"harder_audio{suffix}.md")


if __name__ == "__main__":
    main()
