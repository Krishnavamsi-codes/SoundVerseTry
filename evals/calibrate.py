"""Envelope-bias calibration (PLAN 5.3 step 7).

For each calibration clip, place the EXACT reference beats on the onset envelope and record the
shift d* (ms) that maximises envelope energy. d* is the envelope's peak lag relative to the true
beat time. At analysis time the applied shift is  d*(grid) - beta,  beta = median d* over the
calibration clips, EXCLUDING the clip being scored (evals) -- so no clip is calibrated on itself.
A3 (jittered live clip) is excluded from calibration.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.analysis import onsets as O  # noqa: E402
from beatagent.analysis.pipeline import CAL_PATH, delta_star  # noqa: E402

CAL_CLIPS = ["A1", "A2", "A4", "A5", "A6", "A7"]


def main():
    man = yaml.safe_load((ROOT / "testpack" / "manifest.yaml").read_text())
    per = {}
    for cid in CAL_CLIPS:
        doc = audio_io.load(ROOT / "testpack" / man[cid]["file"])
        ref = np.loadtxt(ROOT / "testpack" / man[cid]["beats"], ndmin=2)[:, 0]
        # only beats where the music is playing: skip A4's pad (no transients) via the envelope itself
        per[cid] = {}
        for band in ("low", "full"):
            env = O.envelope(doc, band)
            per[cid][band] = round(delta_star(env, ref[len(ref) // 8:]), 2)
        print(cid, per[cid])
    out = {"per_clip": per, "note": "ms; see evals/calibrate.py"}
    CAL_PATH.write_text(json.dumps(out, indent=2))
    for band in ("low", "full"):
        print(band, "median", np.median([v[band] for v in per.values()]))


if __name__ == "__main__":
    main()
