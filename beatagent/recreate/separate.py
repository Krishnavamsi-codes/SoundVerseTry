"""Source separation with Demucs htdemucs (cached by file content)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

STEMS = ("drums", "bass", "other", "vocals")


def _key(samples: np.ndarray, sr: int) -> str:
    h = hashlib.sha256(np.ascontiguousarray(samples[:: max(1, len(samples) // 4096)]).tobytes())
    h.update(str(samples.shape).encode() + str(sr).encode())
    return h.hexdigest()[:16]


def separate(samples: np.ndarray, sr: int, cache_dir: Path) -> dict[str, np.ndarray]:
    """samples [n, ch] float32 -> {stem: mono float32 at `sr`}. Runs htdemucs on CPU; cached on disk."""
    cache = Path(cache_dir) / "stems" / _key(samples, sr)
    if all((cache / f"{s}.wav").exists() for s in STEMS):
        return {s: sf.read(str(cache / f"{s}.wav"), dtype="float32")[0] for s in STEMS}
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    import soxr
    model = get_model("htdemucs")
    model.eval()
    x = samples if samples.shape[1] >= 2 else np.repeat(samples, 2, axis=1)
    x = x[:, :2]
    if sr != model.samplerate:
        x = soxr.resample(x, sr, model.samplerate, quality="HQ")
    wav = torch.from_numpy(np.ascontiguousarray(x.T)).float()
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(model, wav[None], device="cpu", split=True, overlap=0.25, progress=False)[0]
    out = out * (ref.std() + 1e-8) + ref.mean()
    cache.mkdir(parents=True, exist_ok=True)
    stems = {}
    for name, s in zip(model.sources, out.numpy()):
        mono = s.mean(0)
        if sr != model.samplerate:
            mono = soxr.resample(mono, model.samplerate, sr, quality="HQ")
        mono = mono[: len(samples)]
        if len(mono) < len(samples):
            mono = np.pad(mono, (0, len(samples) - len(mono)))
        stems[name] = mono.astype(np.float32)
        sf.write(str(cache / f"{name}.wav"), stems[name], sr, subtype="FLOAT")
    return stems


def rel_db(stem: np.ndarray, ref: np.ndarray) -> float:
    return float(10 * np.log10((np.mean(stem ** 2) + 1e-12) / (np.mean(ref ** 2) + 1e-12)))
