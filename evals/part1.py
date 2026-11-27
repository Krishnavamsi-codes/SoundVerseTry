"""Part 1 eval: beat grid on every A clip (PLAN 5.9). Run: python -m evals.part1 [--clips A1,A2]"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.analysis.beats import RawBeats, librosa_baseline, track_beats  # noqa: E402
from beatagent.analysis.pipeline import analyze_doc  # noqa: E402
from beatagent.click import render_click_audition  # noqa: E402
from evals import metrics as MT  # noqa: E402

RES = ROOT / "evals" / "results" / "part1"
RAW = ROOT / "evals" / "results" / "raw"
CLIPS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
F_TARGET = 0.9
DRIFT_TARGET_MS = 10.0
RUNTIME_TARGET_S = 60.0


def _raw(cid, doc, force=False) -> RawBeats:
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{cid}.npz"
    if f.exists() and not force:
        z = np.load(f)
        return RawBeats(z["beats"], z["downbeats"], z["bp"], z["dp"], float(z["runtime"]), str(z["tracker"]))
    r = track_beats(doc)
    np.savez(f, beats=r.beats, downbeats=r.downbeats, bp=r.beat_prob, dp=r.downbeat_prob, runtime=r.runtime_s,
             tracker=r.tracker)
    return r


def run_clip(cid, man, artifacts=True):
    spec = man[cid]
    doc = audio_io.load(ROOT / "testpack" / spec["file"])
    ref_b, ref_db = MT.load_ref(ROOT / "testpack" / spec["beats"])
    raw = _raw(cid, doc)
    row = {"clip": cid, "origin": spec["origin"], "file": spec["file"], "ref_tempo": MT.median_tempo(ref_b),
           "tracker_runtime_s": raw.runtime_s}
    for tag, refine in (("refined", True), ("unrefined", False)):
        g, d = analyze_doc(doc, raw=raw, refine=refine, name=cid, exclude_cal=cid)
        est = np.array(g.beat_times())
        sc = MT.beat_scores(ref_b, est)
        dbf = MT.downbeat_f(ref_db if spec.get("has_downbeats") else None, g.downbeats)
        ds = MT.drift_stats(ref_b, est)
        row[tag] = {**sc, "downbeat_F": dbf, "tempo_est": g.tempo_bpm, "tempo_type": g.tempo_type,
                    "time_signature": g.time_signature.string, "bpb": g.beats_per_bar, "confidence": g.confidence,
                    "components": g.confidence_components, "n_beats_est": g.n_beats, "n_beats_ref": len(ref_b),
                    "runtime_s": g.analysis["runtime_s"], "median_err_ms": ds["median_ms"], "p95_err_ms": ds["p95_ms"],
                    "max_err_ms": ds["max_ms"], "pct_within_10ms": ds["pct_within_10ms"],
                    "tempo_changes": [(c.bar, round(c.from_bpm, 2), round(c.to_bpm, 2)) for c in g.tempo_changes],
                    "warnings": g.warnings, "refinement": g.analysis["refinement"]}
        if tag == "refined":
            grid, drift = g, ds
    base_b, base_t, base_rt = librosa_baseline(doc)
    row["librosa_baseline"] = {**MT.beat_scores(ref_b, base_b), "tempo": base_t, "runtime_s": base_rt}
    row["cpu"] = platform.processor()
    if artifacts:
        out = RES / cid
        out.mkdir(parents=True, exist_ok=True)
        (out / "grid.json").write_text(grid.model_dump_json(indent=1))
        mix, split = render_click_audition(doc, grid)
        audio_io.save(mix, out / f"{cid}_click.flac")
        audio_io.save(split, out / f"{cid}_click_stereo.flac")
        if cid == "A1":
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(ref_b, drift["err_s"] * 1000, ".", ms=2)
            ax.axhline(10, c="r", lw=.5); ax.axhline(-10, c="r", lw=.5)
            ax.set_xlabel("reference beat time (s)"); ax.set_ylabel("grid - ref (ms)"); ax.set_title("A1 drift")
            fig.tight_layout(); fig.savefig(out / "A1_drift.png", dpi=110); plt.close(fig)
    return row


def targets(row):
    r = row["refined"]
    t = {"F>=0.9": r["F_untrimmed"] >= F_TARGET}
    if row["clip"] == "A1":
        t["drift<=10ms"] = r["max_err_ms"] <= DRIFT_TARGET_MS
        t["runtime<60s"] = r["runtime_s"] + row["tracker_runtime_s"] * 0 < RUNTIME_TARGET_S
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=",".join(CLIPS))
    a = ap.parse_args()
    man = yaml.safe_load((ROOT / "testpack" / "manifest.yaml").read_text())
    rows = []
    for cid in a.clips.split(","):
        print("part1", cid, flush=True)
        row = run_clip(cid, man)
        row["targets"] = targets(row)
        rows.append(row)
        r, u = row["refined"], row["unrefined"]
        print(f"  {r['tempo_type']} {r['tempo_est']:.2f} bpm  F untrim/trim {r['F_untrimmed']:.3f}/{r['F_trimmed']:.3f}  "
              f"CMLt {r['CMLt']:.3f} AMLt {r['AMLt']:.3f} dbF {r['downbeat_F']}  med/max err {r['median_err_ms']:.1f}/"
              f"{r['max_err_ms']:.1f} ms (unrefined {u['median_err_ms']:.1f}/{u['max_err_ms']:.1f})  conf {r['confidence']:.2f} "
              f"t={r['runtime_s']:.0f}s")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "part1.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
