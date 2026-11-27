import numpy as np
import pytest
import soundfile as sf

from beatagent import audio_io


def _tone(sr, secs=1.0, ch=2):
    t = np.arange(int(sr * secs)) / sr
    x = 0.4 * np.sin(2 * np.pi * 440 * t)
    return np.stack([x] * ch, axis=1).astype(np.float32)


@pytest.mark.parametrize("name,sr,subtype,fmt", [
    ("a.wav", 44100, "PCM_16", "WAV"),
    ("b.wav", 44100, "PCM_24", "WAV"),
    ("c.wav", 48000, "FLOAT", "WAV"),
    ("d.flac", 48000, "PCM_24", "FLAC"),
])
def test_roundtrip_keeps_sr_and_subtype(tmp_path, name, sr, subtype, fmt):
    p = tmp_path / name
    sf.write(str(p), _tone(sr), sr, subtype=subtype, format=fmt)
    doc = audio_io.load(p)
    assert (doc.sr, doc.subtype, doc.format, doc.channels) == (sr, subtype, fmt, 2)
    out = tmp_path / ("out_" + name)
    audio_io.save(doc, out)
    back = audio_io.load(out)
    assert (back.sr, back.subtype) == (sr, subtype)
    assert back.n_samples == doc.n_samples


def test_mp3_in_gives_pcm16_out(tmp_path):
    p = tmp_path / "m.mp3"
    sf.write(str(p), _tone(44100), 44100, format="MP3")
    doc = audio_io.load(p)
    assert doc.subtype == "MP3" and doc.format == "MP3"
    out = tmp_path / "m_out.wav"
    assert audio_io.save(doc, out) == "PCM_16"
    back = audio_io.load(out)
    assert back.sr == 44100 and back.subtype == "PCM_16"


def test_cannot_write_mp3(tmp_path):
    doc = audio_io.AudioDoc(_tone(44100), 44100, "PCM_16", "WAV", 2)
    with pytest.raises(ValueError):
        audio_io.save(doc, tmp_path / "x.mp3")


def test_dither_only_when_modified_and_16bit(tmp_path):
    x = np.full((4410, 1), 0.1234567, dtype=np.float32)
    doc = audio_io.AudioDoc(x, 44100, "PCM_16", "WAV", 1)
    audio_io.save(doc, tmp_path / "plain.wav")
    audio_io.save(doc, tmp_path / "dith.wav", modified=True)
    plain = sf.read(str(tmp_path / "plain.wav"), dtype="int16")[0]
    dith = sf.read(str(tmp_path / "dith.wav"), dtype="int16")[0]
    assert len(np.unique(plain)) == 1
    assert len(np.unique(dith)) > 1
    # deterministic
    audio_io.save(doc, tmp_path / "dith2.wav", modified=True)
    assert np.array_equal(dith, sf.read(str(tmp_path / "dith2.wav"), dtype="int16")[0])

    doc24 = audio_io.AudioDoc(x, 44100, "PCM_24", "WAV", 1)
    audio_io.save(doc24, tmp_path / "d24.wav", modified=True)
    assert len(np.unique(sf.read(str(tmp_path / "d24.wav"), dtype="int32")[0])) == 1


def test_flac_falls_back_when_subtype_unsupported(tmp_path):
    doc = audio_io.AudioDoc(_tone(44100), 44100, "FLOAT", "WAV", 2)
    assert audio_io.save(doc, tmp_path / "f.flac") == "PCM_24"


def test_analysis_resample_does_not_shift_time():
    sr = 44100
    x = np.zeros((sr * 2, 2), dtype=np.float32)
    n0 = int(1.0 * sr)  # impulse at exactly 1.000 s
    x[n0, :] = 1.0
    doc = audio_io.AudioDoc(x, sr, "PCM_24", "WAV", 2)
    mono, asr = audio_io.analysis_mono(doc, 22050)
    t_peak = np.argmax(np.abs(mono)) / asr
    assert abs(t_peak - 1.0) < 0.5e-3
    assert abs(len(mono) / asr - 2.0) < 1e-3
