"""Quality checks run after every turn (PLAN 6.5)."""
from __future__ import annotations

import numpy as np

from beatagent.audio_io import AudioDoc


def click_scores(audio: AudioDoc, splices: list[int]) -> list[float]:
    """k = max|d2x| within +/-1 ms of a splice / p99 of |d2x| in the surrounding +/-50 ms (flag if k > 3)."""
    sr = audio.sr
    x = audio.samples.mean(axis=1) if audio.channels > 1 else audio.samples[:, 0]
    d2 = np.abs(np.diff(x.astype(np.float64), n=2))
    w1, w50 = max(1, int(0.001 * sr)), int(0.05 * sr)
    out = []
    for c in splices:
        a, b = max(0, c - w1), min(len(d2), c + w1)
        ctx = d2[max(0, c - w50):min(len(d2), c + w50)]
        if b <= a or len(ctx) == 0:
            out.append(0.0)
            continue
        ref = np.percentile(ctx, 99)
        out.append(float(d2[a:b].max() / (ref + 1e-12)))
    return out


def format_ok(orig: AudioDoc, new: AudioDoc) -> bool:
    from beatagent.audio_io import MP3_SUBTYPE
    exp_sub = "PCM_16" if orig.subtype == MP3_SUBTYPE else orig.subtype
    return new.sr == orig.sr and (new.subtype == exp_sub or orig.subtype == MP3_SUBTYPE) and new.channels == orig.channels
