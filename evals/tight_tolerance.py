"""Own pack A1-A7 scored at the brief's ±70 ms and at stricter ±20 / ±10 ms. Writes evals/results/tight_tolerance.md."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.analysis.pipeline import analyze_doc  # noqa: E402
from evals import metrics as MT  # noqa: E402
from evals.cross_testpack import f_at  # noqa: E402

rows = []
for cid in ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]:
    audio = next((ROOT / "testpack/audio").glob(f"{cid}.*"))
    ref_b, _ = MT.load_ref(ROOT / f"testpack/refs/{cid}.beats")
    g, _ = analyze_doc(audio_io.load(audio), refine=True, name=cid)
    est = np.array(g.beat_times())
    rows.append((cid, f_at(ref_b, est, .07), f_at(ref_b, est, .02), f_at(ref_b, est, .01)))
    print(rows[-1], flush=True)
L = ["| clip | F ±70 ms (brief) | F ±20 ms | F ±10 ms |", "|---|---|---|---|"]
L += [f"| {c} | {a:.3f} | {b:.3f} | {d:.3f} |" for c, a, b, d in rows]
(ROOT / "evals/results/tight_tolerance.md").write_text("\n".join(L) + "\n")
