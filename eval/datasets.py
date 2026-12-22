from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from audio_io import TARGET_SR, save_mono_wav

VOICEBANK_CLEAN_URL = (
    "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/clean_testset_wav.zip?sequence=1&isAllowed=y"
)
VOICEBANK_NOISY_URL = (
    "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/noisy_testset_wav.zip?sequence=5&isAllowed=y"
)


def _synthesize_speech_like(
    rng: np.random.Generator,
    duration_sec: float = 4.0,
    sr: int = TARGET_SR,
    base_f0: float = 135.0,
) -> np.ndarray:
    num_samples = int(round(duration_sec * sr))
    t = np.arange(num_samples, dtype=np.float64) / float(sr)

    f0 = base_f0 + 22.0 * np.sin(2.0 * np.pi * 1.15 * t) + 12.0 * np.sin(2.0 * np.pi * 2.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)

    excitation = np.zeros(num_samples, dtype=np.float64)
    max_harmonic = 24
    for h in range(1, max_harmonic + 1):
        tilt = 1.0 / (h ** 0.85)
        excitation += tilt * np.sin(h * phase)

    envelope = np.zeros(num_samples, dtype=np.float64)
    cursor = int(0.18 * sr)
    while cursor < num_samples - int(0.25 * sr):
        syllable_len = int(rng.uniform(0.14, 0.34) * sr)
        end = min(num_samples - int(0.15 * sr), cursor + syllable_len)
        seg_len = end - cursor
        if seg_len > 64:
            u = np.linspace(0.0, 1.0, seg_len)
            shape = np.sin(np.pi * u) ** 0.7
            envelope[cursor:end] = rng.uniform(0.55, 1.0) * shape
        gap_len = int(rng.uniform(0.04, 0.24) * sr)
        cursor = end + gap_len

    voiced = np.zeros(num_samples, dtype=np.float64)
    formants = [(520.0, 140.0, 1.0), (1450.0, 220.0, 0.65), (2600.0, 320.0, 0.35)]
    for center_hz, bw_hz, gain in formants:
        sos = butter(2, [center_hz - bw_hz / 2.0, center_hz + bw_hz / 2.0], btype="bandpass", fs=sr, output="sos")
        voiced += gain * sosfilt(sos, excitation)

    sibilant = rng.standard_normal(num_samples)
    sos_sib = butter(2, [3500.0, 7500.0], btype="bandpass", fs=sr, output="sos")
    sibilant = sosfilt(sos_sib, sibilant)
    sib_env = np.clip(np.gradient(envelope) * 0.008 * sr, 0.0, 1.0)

    speech = (voiced * 0.85 + sibilant * 0.12 * sib_env) * envelope
    peak = float(np.max(np.abs(speech)))
    if peak > 0:
        speech = speech * (0.55 / peak)
    return speech.astype(np.float32)


def _mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    clean_f = clean.astype(np.float64)
    noise_f = noise.astype(np.float64)
    clean_rms = float(np.sqrt(np.mean(clean_f ** 2) + 1e-12))
    noise_rms = float(np.sqrt(np.mean(noise_f ** 2) + 1e-12))
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_f * (target_noise_rms / noise_rms)
    mixed = clean_f + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def _pinkish_noise(rng: np.random.Generator, num_samples: int, sr: int) -> np.ndarray:
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / sr)
    shaping = 1.0 / np.maximum(freqs / 250.0, 1.0) ** 0.5
    shaping[0] = 0.0
    pink = np.fft.irfft(spectrum * shaping, n=num_samples)
    sos = butter(2, [80.0, 5500.0], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, pink).astype(np.float32)


def make_smoke_set(out_dir: Path, seed: int = 2026) -> Path:
    out_dir = Path(out_dir)
    clean_dir = out_dir / "clean"
    noisy_dir = out_dir / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    sr = TARGET_SR
    duration_sec = 4.0
    num_samples = int(duration_sec * sr)
    t = np.arange(num_samples, dtype=np.float64) / float(sr)

    speech_fan = _synthesize_speech_like(rng, duration_sec, sr, base_f0=128.0)
    fan_noise = _pinkish_noise(rng, num_samples, sr)
    noisy_fan = _mix_at_snr(speech_fan, fan_noise, snr_db=3.0)
    save_mono_wav(clean_dir / "01_speech_fan.wav", speech_fan, sr)
    save_mono_wav(noisy_dir / "01_speech_fan.wav", noisy_fan, sr)

    speech_clicks = _synthesize_speech_like(rng, duration_sec, sr, base_f0=195.0)
    click_noise = _pinkish_noise(rng, num_samples, sr) * 0.15
    for click_sec in np.linspace(0.35, 3.65, 9):
        idx = int(click_sec * sr)
        length = min(int(0.012 * sr), num_samples - idx)
        if length > 0:
            decay = np.exp(-np.arange(length) / (0.0018 * sr))
            click_noise[idx : idx + length] += (rng.standard_normal(length) * decay * 1.4).astype(np.float32)
    noisy_clicks = _mix_at_snr(speech_clicks, click_noise, snr_db=6.0)
    save_mono_wav(clean_dir / "02_speech_clicks.wav", speech_clicks, sr)
    save_mono_wav(noisy_dir / "02_speech_clicks.wav", noisy_clicks, sr)

    speech_hum = _synthesize_speech_like(rng, duration_sec, sr, base_f0=152.0)
    hum = (
        0.55 * np.sin(2.0 * np.pi * 60.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.18 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.25 * rng.standard_normal(num_samples)
    ).astype(np.float32)
    noisy_hum = _mix_at_snr(speech_hum, hum, snr_db=3.0)
    save_mono_wav(clean_dir / "03_speech_hum.wav", speech_hum, sr)
    save_mono_wav(noisy_dir / "03_speech_hum.wav", noisy_hum, sr)

    speech_clean = _synthesize_speech_like(rng, duration_sec, sr, base_f0=175.0)
    save_mono_wav(clean_dir / "04_clean_only.wav", speech_clean, sr)
    save_mono_wav(noisy_dir / "04_clean_only.wav", speech_clean, sr)

    return out_dir


class _HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = self._resolve_url(url)
        self.pos = 0
        self.size = self._probe_size(self.url)

    @staticmethod
    def _resolve_url(url: str) -> str:
        req = urllib.request.Request(
            url,
            headers={"Range": "bytes=0-0", "User-Agent": "suite-ns-eval/0.1"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.geturl()

    @staticmethod
    def _probe_size(url: str) -> int:
        req = urllib.request.Request(
            url,
            headers={"Range": "bytes=0-0", "User-Agent": "suite-ns-eval/0.1"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status != 206:
                raise RuntimeError(f"Server does not support HTTP Range requests (status {resp.status}).")
            content_range = resp.headers.get("Content-Range", "")
            if "/" not in content_range:
                raise RuntimeError(f"Missing Content-Range header: {content_range!r}")
            return int(content_range.rsplit("/", 1)[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def readinto(self, buffer: bytearray | memoryview) -> int:
        data = self.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        return n

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if size is None or size < 0 else min(self.size - 1, self.pos + size - 1)
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={self.pos}-{end}",
                "User-Agent": "suite-ns-eval/0.1",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def _extract_pairs_via_range(
    clean_dir: Path,
    noisy_dir: Path,
    count: int,
) -> list[str]:
    clean_remote = io.BufferedReader(_HttpRangeFile(VOICEBANK_CLEAN_URL), buffer_size=65536)
    noisy_remote = io.BufferedReader(_HttpRangeFile(VOICEBANK_NOISY_URL), buffer_size=65536)
    with zipfile.ZipFile(clean_remote) as clean_zf, zipfile.ZipFile(noisy_remote) as noisy_zf:
        clean_map = {
            Path(name).name: name
            for name in clean_zf.namelist()
            if name.lower().endswith(".wav")
        }
        noisy_map = {
            Path(name).name: name
            for name in noisy_zf.namelist()
            if name.lower().endswith(".wav")
        }
        common = sorted(set(clean_map) & set(noisy_map))
        if not common:
            raise RuntimeError("No matching WAV filenames found in VoiceBank+DEMAND archives.")
        pick_count = min(count, len(common))
        indices = np.linspace(0, len(common) - 1, pick_count, dtype=int)
        selected = [common[int(idx)] for idx in indices]

        for filename in selected:
            (clean_dir / filename).write_bytes(clean_zf.read(clean_map[filename]))
            (noisy_dir / filename).write_bytes(noisy_zf.read(noisy_map[filename]))
        return selected


def download_real_testset(out_dir: Path, count: int = 24) -> list[str]:
    out_dir = Path(out_dir)
    clean_dir = out_dir / "clean"
    noisy_dir = out_dir / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)
    return _extract_pairs_via_range(clean_dir, noisy_dir, count=count)
