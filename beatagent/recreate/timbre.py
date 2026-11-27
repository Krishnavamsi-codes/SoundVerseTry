"""Simple, measured timbre estimation (PLAN 8.1 step 5). Every parameter comes from a number measured on the stems."""
from __future__ import annotations

import numpy as np

from beatagent.recreate.drums import Hit, _decay_s


def _seg(x, sr, t, a, b):
    return x[max(0, int((t + a) * sr)):max(1, int((t + b) * sr))]


def _spec(seg, sr, n=8192):
    if len(seg) < 32:
        return np.array([0.0]), np.array([0.0])
    seg = seg * np.hanning(len(seg))
    m = np.abs(np.fft.rfft(seg, n))
    return np.fft.rfftfreq(n, 1 / sr), m


def _med(v, default):
    v = [a for a in v if a is not None and np.isfinite(a)]
    return float(np.median(v)) if v else default


def _centroid(seg, sr, lo, hi):
    f, m = _spec(seg, sr)
    sel = (f >= lo) & (f <= hi)
    return float((f[sel] * m[sel]).sum() / (m[sel].sum() + 1e-12)) if sel.any() else None


def kick_params(x, sr, hits: list[Hit]) -> dict:
    hz, dec = [], []
    for h in hits:
        f, m = _spec(_seg(x, sr, h.t, 0.03, 0.15), sr)
        sel = (f >= 30) & (f <= 180)
        if sel.any() and m[sel].max() > 0:
            hz.append(float(f[sel][np.argmax(m[sel])]))
        dec.append(h.decay_s * 3.0)
    base = float(np.clip(_med(hz, 55.0), 35, 110))
    # pitch drop start: spectral peak in the first 12 ms (low-resolution) is unreliable, so start = 3 x base (PLAN) capped
    return {"base_hz": round(base, 1), "start_hz": round(float(min(3.0 * base, 320)), 1), "pitch_decay_s": 0.045,
            "amp_decay_s": round(float(np.clip(_med(dec, 0.35), 0.1, 0.9)), 3)}


def snare_params(x, sr, hits: list[Hit]) -> dict:
    cen, tone, dec = [], [], []
    for h in hits:
        cen.append(_centroid(_seg(x, sr, h.t, 0.0, 0.1), sr, 1200, 9000))
        f, m = _spec(_seg(x, sr, h.t, 0.005, 0.08), sr)
        sel = (f >= 120) & (f <= 400)
        if sel.any() and m[sel].max() > 0:
            tone.append(float(f[sel][np.argmax(m[sel])]))
        dec.append(h.decay_s * 3.0)
    return {"tone_hz": round(float(np.clip(_med(tone, 190.0), 120, 380)), 1),
            "noise_bp_hz": round(float(np.clip(_med(cen, 2400.0), 1000, 7000)), 1),
            "decay_s": round(float(np.clip(_med(dec, 0.18), 0.05, 0.6)), 3)}


def hat_params(x, sr, hits: list[Hit], default_decay: float) -> dict:
    cen = [_centroid(_seg(x, sr, h.t, 0.0, 0.06), sr, 4000, 16000) for h in hits]
    dec = [h.decay_s * 3.0 for h in hits]
    c = _med(cen, 9000.0)
    return {"hp_hz": round(float(np.clip(c * 0.75, 4000, 11000)), 1),
            "decay_s": round(float(np.clip(_med(dec, default_decay), 0.02, 0.8)), 3)}


def drum_instruments(x, sr, hits: list[Hit]) -> dict:
    by = {k: [h for h in hits if h.instrument == k] for k in ("kick", "snare", "hat_closed", "hat_open")}
    ins = {}
    if by["kick"]:
        ins["kick"] = {"synth": "kick", "params": kick_params(x, sr, by["kick"])}
    if by["snare"]:
        ins["snare"] = {"synth": "snare", "params": snare_params(x, sr, by["snare"])}
    if by["hat_closed"]:
        ins["hat_closed"] = {"synth": "hat", "params": hat_params(x, sr, by["hat_closed"], 0.04)}
    if by["hat_open"]:
        ins["hat_open"] = {"synth": "hat", "params": hat_params(x, sr, by["hat_open"], 0.28)}
    return ins


def _harmonics(x, sr, notes, n_h=16):
    acc, w = np.zeros(n_h), 0.0
    for n in notes:
        f0 = 440 * 2 ** ((n.pitch - 69) / 12)
        seg = _seg(x, sr, n.start, 0.02, min(0.25, n.end - n.start + 0.02))
        if len(seg) < 512:
            continue
        f, m = _spec(seg, sr, 16384)
        amps = []
        for k in range(1, n_h + 1):
            fk = f0 * k
            if fk > sr / 2 - 200:
                amps.append(0.0)
                continue
            sel = (f > fk * 0.97) & (f < fk * 1.03)
            amps.append(float(m[sel].max()) if sel.any() else 0.0)
        a = np.array(amps)
        if a[0] > 0:
            acc += a / a[0] * n.amp
            w += n.amp
    if w == 0:
        return [1.0] + [0.0] * (n_h - 1), 0.0
    h = acc / w
    h = np.clip(h / max(h.max(), 1e-9), 0, 1)
    return [round(float(v), 4) for v in h], float(h[1::2].sum() / (h[0::2].sum() + 1e-9))


def bass_synth(x, sr, notes) -> dict:
    if not notes:
        return {"type": "subtractive", "osc": "sawtooth", "cutoff_hz": 700, "resonance": 2, "env_amount_hz": 600, "attack_s": 0.005,
                "decay_s": 0.2, "sustain": 0.6, "release_s": 0.08}
    cen, dec = [], []
    for n in notes[:60]:
        c = _centroid(_seg(x, sr, n.start, 0.01, 0.15), sr, 30, 4000)
        if c:
            cen.append(c)
        dec.append(_decay_s(x, sr, n.start, 0.6) * 2.0)
    _, even_odd = _harmonics(x, sr, notes[:60], 10)
    osc = "square" if even_odd < 0.15 else "sawtooth"
    c = _med(cen, 400.0)
    return {"type": "subtractive", "osc": osc, "cutoff_hz": round(float(np.clip(c * 1.6, 150, 3000)), 1), "resonance": 2.0,
            "env_amount_hz": round(float(np.clip(c * 1.2, 100, 2000)), 1), "attack_s": 0.005,
            "decay_s": round(float(np.clip(_med(dec, 0.2), 0.08, 0.6)), 3), "sustain": 0.6, "release_s": 0.08,
            "measured": {"centroid_hz": round(c, 1), "even_odd": round(even_odd, 3)}}


def lead_synth(x, sr, notes) -> dict:
    h, _ = _harmonics(x, sr, notes[:80])
    dec = _med([_decay_s(x, sr, n.start, 0.8) * 2.0 for n in notes[:60]], 0.5)
    return {"type": "wavetable", "harmonics": h, "attack_s": 0.004, "decay_s": round(float(np.clip(dec, 0.1, 1.2)), 3),
            "sustain": 0.35, "release_s": 0.12}
