"""Audio load/save that preserves sample rate and subtype (PLAN 5.1, A22, A23).

All times elsewhere in the project are seconds on the *original file's*
timeline. Resampling for analysis never shifts time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

MP3_SUBTYPE = "MP3"  # pseudo-subtype recorded for MP3 input (A22)

# soundfile subtype names libsndfile reports for MP3 files
_MP3_SF_SUBTYPES = {"MPEG_LAYER_III", "MPEG_LAYER_II", "MPEG_LAYER_I"}

# Subtypes each container can actually store; fall back to PCM_16 / PCM_24.
_FORMAT_SUBTYPES = {
    "WAV": {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"},
    "FLAC": {"PCM_16", "PCM_24"},
}
_EXT_FORMAT = {".wav": "WAV", ".flac": "FLAC", ".mp3": "MP3"}

_DITHER_SEED = 0x5EED


@dataclass
class AudioDoc:
    samples: np.ndarray  # float32, shape [n, ch]
    sr: int
    subtype: str  # PCM_16 / PCM_24 / PCM_32 / FLOAT / DOUBLE / MP3
    format: str  # WAV / FLAC / MP3
    channels: int
    path: str | None = field(default=None)

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sr

    def replace(self, samples: np.ndarray) -> "AudioDoc":
        """Same format metadata, new samples (used by the edit engine)."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples[:, None]
        return AudioDoc(samples, self.sr, self.subtype, self.format,
                        samples.shape[1], self.path)


def load(path: str | Path) -> AudioDoc:
    path = Path(path)
    info = sf.info(str(path))
    fmt = info.format.upper()
    subtype = MP3_SUBTYPE if info.subtype in _MP3_SF_SUBTYPES else info.subtype
    samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return AudioDoc(samples, int(sr), subtype, fmt, samples.shape[1], str(path))


def output_subtype(doc: AudioDoc, fmt: str) -> str:
    """Subtype used when writing: input's, except MP3 -> PCM_16 (A22)."""
    sub = "PCM_16" if doc.subtype == MP3_SUBTYPE else doc.subtype
    if sub not in _FORMAT_SUBTYPES[fmt]:
        sub = "PCM_24" if fmt == "FLAC" else "PCM_16"
    return sub


def tpdf_dither(samples: np.ndarray, bits: int = 16, seed: int = _DITHER_SEED) -> np.ndarray:
    """Add TPDF dither of +/-1 LSB (A23). Deterministic via a fixed seed."""
    rng = np.random.default_rng(seed)
    lsb = 1.0 / (2 ** (bits - 1))
    noise = (rng.random(samples.shape) - rng.random(samples.shape)) * lsb
    return (samples + noise).astype(np.float32)


def save(doc: AudioDoc, path: str | Path, subtype: str | None = None,
         modified: bool = False) -> str:
    """Write `doc` at its own sample rate and subtype.

    `modified=True` applies TPDF dither when requantising to PCM_16 (A23).
    Returns the subtype actually written.
    """
    path = Path(path)
    fmt = _EXT_FORMAT.get(path.suffix.lower())
    if fmt is None or fmt == "MP3":
        raise ValueError(f"Cannot write {path.suffix!r}: use .wav or .flac "
                         "(MP3 is never used for timing-critical output).")
    sub = subtype or output_subtype(doc, fmt)
    if sub not in _FORMAT_SUBTYPES[fmt]:
        raise ValueError(f"{fmt} cannot store subtype {sub}")
    data = doc.samples
    if modified and sub == "PCM_16":
        data = tpdf_dither(data, 16)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(data, -1.0, 1.0), doc.sr, subtype=sub, format=fmt)
    return sub


def analysis_mono(doc: AudioDoc, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Mono mix resampled for trackers. Returns (samples, sr).

    Sample index i at the returned rate corresponds to time i / sr on the
    original timeline (soxr is linear-phase-free of constant offset in this mode
    for our purposes; verified by tests/test_audio_io.py with a known impulse).
    """
    mono = doc.samples.mean(axis=1)
    if sr == doc.sr:
        return mono.astype(np.float32), sr
    out = soxr.resample(mono, doc.sr, sr, quality="VHQ")
    return out.astype(np.float32), sr


_BITS = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def quantize(samples: np.ndarray, subtype: str, dither: bool = False, seed: int = _DITHER_SEED) -> np.ndarray:
    """Round float samples to exactly what the subtype can store (so a saved/loaded state is bit-identical
    to the in-memory one). TPDF dither only when requantising to 16 bit after a gain-changing op (A23)."""
    x = np.clip(np.asarray(samples, np.float32), -1.0, 1.0)
    bits = _BITS.get("PCM_16" if subtype == "MP3" else subtype)
    if bits is None:  # FLOAT / DOUBLE keep float32 precision
        return x
    if dither and bits == 16:
        x = tpdf_dither(x, 16, seed)
    scale = float(2 ** (bits - 1))
    return (np.round(np.clip(x, -1.0, 1.0 - 1.0 / scale) * scale) / scale).astype(np.float32)
