import json
import math
import random
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import Dataset

from .config import SAMPLE_RATE

AUDIO_EXTS = {".wav", ".flac", ".ogg"}

ESC50_MACHINERY_IDS = frozenset({35, 36, 40, 41, 44, 47})
ESC50_TRANSIENT_IDS = frozenset({0, 22, 24, 30, 32, 42})
DEMAND_CROWD_ENVS = frozenset({"OMEETING"})
DEMAND_MACHINERY_ENVS = frozenset({"DKITCHEN", "DWASHING", "PSTATION", "NFIELD", "TMETRO", "STRAFFIC"})

_ESC50_RE = re.compile(r"-(\d+)\.(?:wav|flac|ogg)$", re.IGNORECASE)
_MACHINERY_KW = ("engine", "motor", "mower", "lawn", "hvac", "fan", "rotor", "heli", "aircon", "vacuum", "drill", "saw", "truck", "generator")
_CROWD_KW = ("crowd", "restaurant", "babble", "cafe", "chatter", "meeting", "party", "canteen", "speech")
_TRANSIENT_KW = ("bark", "dog", "knock", "click", "keyboard", "typing", "impact", "slam", "clap", "cough", "door", "hammer")


def categorize_noise_file(path: Path, source: str = "") -> str:
    src = source.lower()
    parts_upper = {pt.upper() for pt in path.parts}
    name_lower = path.name.lower()

    if "esc50" in src or "esc50" in {pt.lower() for pt in path.parts}:
        m = _ESC50_RE.search(path.name)
        if m:
            cid = int(m.group(1))
            if cid in ESC50_MACHINERY_IDS:
                return "machinery"
            if cid in ESC50_TRANSIENT_IDS:
                return "transient"
            return "general"

    if "demand" in src or "demand_48k" in {pt.lower() for pt in path.parts}:
        if parts_upper & DEMAND_CROWD_ENVS:
            return "crowd"
        if parts_upper & DEMAND_MACHINERY_ENVS:
            return "machinery"

    if "musan_babble" in src:
        return "crowd"

    if any(kw in name_lower for kw in _MACHINERY_KW):
        return "machinery"
    if any(kw in name_lower for kw in _CROWD_KW):
        return "crowd"
    if any(kw in name_lower for kw in _TRANSIENT_KW):
        return "transient"
    return "general"


def _read_manifest_entries(source: Path) -> list[tuple[Path, str]]:
    if not source.exists():
        return []
    if source.is_file() and source.suffix == ".jsonl":
        entries = []
        with source.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                p = Path(rec["path"])
                if p.exists():
                    entries.append((p, str(rec.get("source", ""))))
        return entries
    if source.is_dir():
        return [(p, "") for p in sorted(source.rglob("*")) if p.suffix.lower() in AUDIO_EXTS]
    return []


def _read_manifest_or_dir(source: Path) -> list[Path]:
    return [p for p, _ in _read_manifest_entries(source)]


def load_random_segment(path: Path, seg_len: int, sample_rate: int = SAMPLE_RATE, rng: np.random.Generator | None = None) -> np.ndarray:
    info = sf.info(str(path))
    sr = info.samplerate
    needed = int(math.ceil(seg_len * sr / sample_rate))
    total = info.frames
    if total <= 0:
        return np.zeros(seg_len, dtype=np.float32)

    if total > needed:
        start = int(rng.integers(0, total - needed + 1)) if rng is not None else random.randint(0, total - needed)
        wav, _ = sf.read(str(path), start=start, frames=needed, dtype="float32", always_2d=True)
    else:
        wav, _ = sf.read(str(path), dtype="float32", always_2d=True)

    ch = int(rng.integers(0, wav.shape[1])) if (rng is not None and wav.shape[1] > 1) else (random.randint(0, wav.shape[1] - 1) if wav.shape[1] > 1 else 0)
    mono = wav[:, ch]
    if sr != sample_rate:
        gcd = math.gcd(sr, sample_rate)
        mono = resample_poly(mono, sample_rate // gcd, sr // gcd).astype(np.float32)

    if mono.shape[0] < seg_len:
        reps = int(math.ceil(seg_len / max(1, mono.shape[0])))
        mono = np.tile(mono, reps)
        max_s = max(0, mono.shape[0] - seg_len)
        start = (int(rng.integers(0, max_s + 1)) if rng is not None else random.randint(0, max_s)) if max_s > 0 else 0
        mono = mono[start : start + seg_len]
    elif mono.shape[0] > seg_len:
        mono = mono[:seg_len]
    return np.asarray(mono, dtype=np.float32)


def load_rir(path: Path, sample_rate: int = SAMPLE_RATE, max_len: int = SAMPLE_RATE) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wav[:, 0]
    if sr != sample_rate:
        gcd = math.gcd(sr, sample_rate)
        mono = resample_poly(mono, sample_rate // gcd, sr // gcd).astype(np.float32)
    peak = float(np.max(np.abs(mono)))
    if peak > 1e-8:
        mono = mono / peak
    return mono[:max_len].astype(np.float32)


def _apply_lowpass_fft(sig: np.ndarray, cutoff_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    n = sig.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    ratio = freqs / max(cutoff_hz, 50.0)
    mag = (1.0 / np.sqrt(1.0 + np.power(ratio, 8))).astype(np.float32)
    return np.fft.irfft(np.fft.rfft(sig) * mag, n=n).astype(np.float32)


def _apply_envelope_ramp(noise: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = noise.shape[0]
    if n < 64:
        return noise
    start_db = float(rng.uniform(-9.0, 6.0))
    end_db = float(rng.uniform(-9.0, 6.0))
    ramp = np.linspace(10.0 ** (start_db / 20.0), 10.0 ** (end_db / 20.0), n, dtype=np.float32)
    return noise * ramp


def synthesize_keyboard_clicks(n_samples: int, sample_rate: int = SAMPLE_RATE, rng: np.random.Generator | None = None) -> np.ndarray:
    gen = rng if rng is not None else np.random.default_rng()
    out = np.zeros(n_samples, dtype=np.float32)
    n_clicks = int(gen.integers(3, 18))
    for _ in range(n_clicks):
        pos = int(gen.integers(0, max(1, n_samples - 480)))
        dur = int(gen.integers(int(0.002 * sample_rate), int(0.014 * sample_rate)))
        end = min(n_samples, pos + dur)
        t = np.arange(end - pos, dtype=np.float32) / sample_rate
        env = np.exp(-t / float(gen.uniform(0.0008, 0.0035)))
        freq = float(gen.uniform(1600.0, 6500.0))
        burst = gen.standard_normal(end - pos).astype(np.float32) * 0.6 + np.sin(2.0 * np.pi * freq * t) * 0.4
        out[pos:end] += burst * env * float(gen.uniform(0.2, 0.9))
    return out


def synthesize_bark_bursts(n_samples: int, sample_rate: int = SAMPLE_RATE, rng: np.random.Generator | None = None) -> np.ndarray:
    gen = rng if rng is not None else np.random.default_rng()
    out = np.zeros(n_samples, dtype=np.float32)
    n_barks = int(gen.integers(1, 5))
    for _ in range(n_barks):
        dur = int(gen.integers(int(0.10 * sample_rate), int(0.28 * sample_rate)))
        if dur >= n_samples:
            dur = max(1, n_samples // 2)
        pos = int(gen.integers(0, max(1, n_samples - dur)))
        t = np.arange(dur, dtype=np.float32) / sample_rate
        f0 = float(gen.uniform(280.0, 680.0))
        f_sweep = f0 * (1.0 - 0.35 * (t / max(t[-1], 1e-4)))
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / sample_rate
        tone = np.zeros(dur, dtype=np.float32)
        for h in range(1, 6):
            tone += (1.0 / h) * np.sin(h * phase)
        rough = 0.65 * tone + 0.35 * gen.standard_normal(dur).astype(np.float32)
        attack = np.minimum(1.0, t / 0.015)
        decay = np.exp(-np.maximum(0.0, t - 0.02) / float(gen.uniform(0.05, 0.12)))
        out[pos : pos + dur] += rough * attack * decay * float(gen.uniform(0.5, 1.0))
    return out


def synthesize_fan_hum(n_samples: int, sample_rate: int = SAMPLE_RATE, rng: np.random.Generator | None = None) -> np.ndarray:
    gen = rng if rng is not None else np.random.default_rng()
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    f0 = float(gen.uniform(48.0, 180.0))
    hum = np.zeros(n_samples, dtype=np.float32)
    for h in range(1, 5):
        phase = float(gen.uniform(0.0, 2.0 * np.pi))
        amp = 1.0 / (h ** 1.3)
        hum += amp * np.sin(2.0 * np.pi * f0 * h * t + phase)
    white = gen.standard_normal(n_samples).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    tilt = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    airflow = np.fft.irfft(spec * tilt, n=n_samples).astype(np.float32)
    airflow = airflow / (np.std(airflow) + 1e-8)
    hum = hum / (np.std(hum) + 1e-8)
    return 0.55 * airflow + 0.45 * hum


def synthesize_hvac_roar(
    n_samples: int,
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    gen = rng if rng is not None else np.random.default_rng()
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)

    white_r = gen.standard_normal(n_samples).astype(np.float32)
    fc_lo = float(gen.uniform(55.0, 120.0))
    fc_hi = float(gen.uniform(220.0, 420.0))
    rumble_mask = 1.0 / (1.0 + (fc_lo / np.maximum(freqs, 1.0)) ** 4)
    rumble_mask *= 1.0 / (1.0 + (freqs / fc_hi) ** 4)
    rumble = np.fft.irfft(np.fft.rfft(white_r) * rumble_mask.astype(np.float32), n=n_samples).astype(np.float32)
    rumble = rumble / (float(np.std(rumble)) + 1e-8)

    f0_base = float(gen.uniform(40.0, 140.0))
    rpm_drift = 1.0 + float(gen.uniform(-0.18, 0.18)) * (t / max(t[-1], 1e-4))
    lfo_f = float(gen.uniform(0.25, 2.2))
    lfo_depth = float(gen.uniform(0.02, 0.10))
    inst_f0 = f0_base * rpm_drift * (1.0 + lfo_depth * np.sin(2.0 * np.pi * lfo_f * t + float(gen.uniform(0.0, 6.28))))
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / sample_rate

    harm = np.zeros(n_samples, dtype=np.float32)
    n_harm = int(gen.integers(5, 11))
    for h in range(1, n_harm + 1):
        p0 = float(gen.uniform(0.0, 2.0 * np.pi))
        amp = 1.0 / (h ** float(gen.uniform(0.95, 1.35)))
        harm += amp * np.sin(h * phase + p0)
    am_f = float(gen.uniform(0.4, 3.5))
    am = 1.0 + float(gen.uniform(0.08, 0.28)) * np.sin(2.0 * np.pi * am_f * t + float(gen.uniform(0.0, 6.28)))
    harm = (harm * am) / (float(np.std(harm * am)) + 1e-8)

    white_h = gen.standard_normal(n_samples).astype(np.float32)
    hp_h = float(gen.uniform(420.0, 800.0))
    lp_h = float(gen.uniform(3200.0, 6500.0))
    hiss_mask = (1.0 / (1.0 + (hp_h / np.maximum(freqs, 1.0)) ** 4)) * (
        1.0 / (1.0 + (freqs / lp_h) ** 4)
    )
    hiss = np.fft.irfft(np.fft.rfft(white_h) * hiss_mask.astype(np.float32), n=n_samples).astype(np.float32)
    hiss = hiss / (float(np.std(hiss)) + 1e-8)

    w_r = float(gen.uniform(0.30, 0.55))
    w_m = float(gen.uniform(0.25, 0.40))
    w_h = max(0.15, 1.0 - w_r - w_m)
    out = w_r * rumble + w_m * harm + w_h * hiss
    return (out / (float(np.std(out)) + 1e-8)).astype(np.float32)


def _apply_random_mic_eq_pair(
    mix: np.ndarray,
    target: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n = mix.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    tilt_db = float(rng.uniform(-5.0, 5.0))
    log_f = np.log2(np.maximum(freqs, 30.0) / 1000.0)
    gain_db = tilt_db * (log_f / 4.0)
    if rng.random() < 0.30:
        hp = float(rng.uniform(50.0, 180.0))
        gain_db -= 18.0 / (1.0 + (freqs / hp) ** 4)
    if rng.random() < 0.25:
        lp = float(rng.uniform(7000.0, 20000.0))
        gain_db -= 18.0 / (1.0 + (lp / np.maximum(freqs, 1.0)) ** 4)
    gain = np.power(10.0, gain_db / 20.0).astype(np.float32)
    mix_eq = np.fft.irfft(np.fft.rfft(mix) * gain, n=n).astype(np.float32)
    target_eq = np.fft.irfft(np.fft.rfft(target) * gain, n=n).astype(np.float32)
    return mix_eq, target_eq


def _apply_random_bandlimit_pair(
    mix: np.ndarray,
    target: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n = mix.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    cutoff = float(rng.uniform(7500.0, 16000.0))
    ratio = freqs / cutoff
    mag = (1.0 / np.sqrt(1.0 + np.power(ratio, 16))).astype(np.float32)
    mix_bl = np.fft.irfft(np.fft.rfft(mix) * mag, n=n).astype(np.float32)
    target_bl = np.fft.irfft(np.fft.rfft(target) * mag, n=n).astype(np.float32)
    return mix_bl, target_bl


def _rms(x: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sqrt(np.mean(x * x) + eps))


def _active_rms(
    x: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    thresh_ratio: float = 0.05,
    eps: float = 1e-8,
) -> float:
    if x.size == 0:
        return float(math.sqrt(eps))
    win = max(1, int(0.01 * sample_rate))
    n_blocks = x.size // win
    if n_blocks <= 0:
        return _rms(x, eps)
    blocks = x[: n_blocks * win].reshape(n_blocks, win)
    env = np.sqrt(np.mean(blocks * blocks, axis=1) + eps)
    peak = float(np.max(env))
    if peak <= eps:
        return _rms(x, eps)
    mask = env > (thresh_ratio * peak)
    if not np.any(mask):
        return _rms(x, eps)
    active = blocks[mask]
    return float(np.sqrt(np.mean(active * active) + eps))


def _dbfs_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _speaker_key(path: Path) -> str:
    stem = path.stem
    return stem.split("_")[0].lower() if "_" in stem else stem.lower()


def _convolve_distant(
    sig: np.ndarray,
    rir: np.ndarray | None,
    sample_rate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = sig.shape[0]
    if rir is not None and rir.size > 0:
        peak_idx = int(np.argmax(np.abs(rir)))
        rev = fftconvolve(sig, rir, mode="full")[peak_idx : peak_idx + n].astype(np.float32)
    else:
        rev = sig.copy()
    cutoff = float(rng.uniform(3500.0, 7000.0))
    rev = _apply_lowpass_fft(rev, cutoff, sample_rate)
    return rev


class OnlineMixer:
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        curriculum_phase: int = 2,
        rir_prob: float = 0.20,
        eq_prob: float = 0.40,
        bandlimit_prob: float = 0.10,
        clip_prob: float = 0.08,
        gain_range_dbfs: tuple[float, float] = (-42.0, -1.0),
    ) -> None:
        self.sample_rate = sample_rate
        self.curriculum_phase = curriculum_phase
        self.rir_prob = rir_prob
        self.eq_prob = eq_prob
        self.bandlimit_prob = bandlimit_prob
        self.clip_prob = clip_prob
        self.gain_range_dbfs = gain_range_dbfs

    def _sample_snr_db(self, rng: np.random.Generator) -> float:
        if self.curriculum_phase == 1:
            return float(rng.uniform(-5.0, 25.0))
        if rng.random() < 0.60:
            return float(rng.uniform(-12.0, 3.0))
        return float(rng.uniform(3.0, 20.0))

    def mix(
        self,
        clean: np.ndarray,
        noise: np.ndarray,
        rir: np.ndarray | None = None,
        bucket: str = "general",
        rng: np.random.Generator | None = None,
        snr_override_db: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        gen = rng if rng is not None else np.random.default_rng()
        n = clean.shape[0]
        clean = np.asarray(clean, dtype=np.float32).copy()
        noise = np.asarray(noise, dtype=np.float32).copy()

        if bucket == "noise_only":
            noise = _apply_envelope_ramp(noise, gen)
            target = np.zeros(n, dtype=np.float32)
            mix = noise
            is_noise_only = True
        else:
            is_noise_only = False
            if gen.random() < 0.50:
                preroll_sec = float(gen.uniform(0.4, 1.0))
                preroll_len = min(int(round(preroll_sec * self.sample_rate)), max(0, n // 2))
                if preroll_len > 0:
                    clean = np.concatenate(
                        [np.zeros(preroll_len, dtype=np.float32), clean[: n - preroll_len]]
                    )

            if rir is not None and rir.size > 0 and bucket != "crowd":
                peak_idx = int(np.argmax(np.abs(rir)))
                rev = fftconvolve(clean, rir, mode="full")[peak_idx : peak_idx + n].astype(np.float32)
                early_len = min(rir.size, peak_idx + int(0.05 * self.sample_rate))
                early_rir = rir[:early_len]
                early = fftconvolve(clean, early_rir, mode="full")[peak_idx : peak_idx + n].astype(np.float32)
                rev_rms = _rms(rev)
                if rev_rms > 1e-6:
                    norm_scale = _rms(clean) / rev_rms
                    rev = rev * norm_scale
                    early = early * norm_scale
                clean_dir = early
                clean_rev = rev
            else:
                clean_dir = clean
                clean_rev = clean

            if bucket == "clean_only":
                target = clean_dir
                mix = clean_rev
            else:
                if gen.random() < 0.65:
                    noise = _apply_envelope_ramp(noise, gen)
                snr_db = snr_override_db if snr_override_db is not None else self._sample_snr_db(gen)
                c_rms = _active_rms(clean_rev, self.sample_rate)
                n_rms = _rms(noise)
                target_n_rms = c_rms / (10.0 ** (snr_db / 20.0))
                scaled_noise = noise * (target_n_rms / max(n_rms, 1e-8))
                target = clean_dir
                mix = clean_rev + scaled_noise

        if gen.random() < self.eq_prob:
            mix, target = _apply_random_mic_eq_pair(mix, target, self.sample_rate, gen)

        if gen.random() < self.bandlimit_prob:
            mix, target = _apply_random_bandlimit_pair(mix, target, self.sample_rate, gen)

        gain_db = float(gen.uniform(*self.gain_range_dbfs))
        target_peak = _dbfs_to_lin(gain_db)
        ref_peak = max(float(np.max(np.abs(mix))), float(np.max(np.abs(target))), 1e-6)
        scale = target_peak / ref_peak
        mix = mix * scale
        target = target * scale

        if gen.random() < self.clip_prob:
            drive = float(gen.uniform(1.2, 3.0))
            norm = math.tanh(drive)
            mix = np.tanh(mix * drive) / norm

        mix = np.clip(mix, -1.0, 1.0).astype(np.float32)
        target = np.clip(target, -1.0, 1.0).astype(np.float32)
        return mix, target, is_noise_only


def _sample_curriculum_bucket(curriculum_phase: int, rng: np.random.Generator) -> str:
    r = float(rng.random())
    if curriculum_phase == 1:
        if r < 0.08:
            return "noise_only"
        if r < 0.16:
            return "clean_only"
        if r < 0.37:
            return "machinery"
        if r < 0.58:
            return "crowd"
        if r < 0.79:
            return "transient"
        return "general"

    if r < 0.25:
        return "machinery"
    if r < 0.45:
        return "crowd"
    if r < 0.60:
        return "transient"
    if r < 0.82:
        return "general"
    if r < 0.92:
        return "noise_only"
    return "clean_only"


class DynamicMixDataset(Dataset):
    def __init__(
        self,
        clean_source: Path,
        noise_source: Path,
        rir_source: Path | None = None,
        segment_sec: float = 3.5,
        epoch_size: int = 6000,
        sample_rate: int = SAMPLE_RATE,
        curriculum_phase: int = 2,
        mixer: OnlineMixer | None = None,
    ) -> None:
        clean_entries = _read_manifest_entries(clean_source)
        self.clean_files = [p for p, _ in clean_entries]
        self.clean_by_source: dict[str, list[Path]] = {}
        for p, src in clean_entries:
            key = src if src else "other"
            self.clean_by_source.setdefault(key, []).append(p)
        self._studio_clean = list(self.clean_by_source.get("vctk_48k", ()))
        self._wild_clean = [
            *self.clean_by_source.get("dns4_read_speech", ()),
            *self.clean_by_source.get("libritts_r_100", ()),
        ]
        self.clean_speakers = [_speaker_key(p) for p in self.clean_files]

        noise_entries = _read_manifest_entries(noise_source)
        self.noise_files = [p for p, _ in noise_entries]
        self.noise_categories: dict[str, list[Path]] = {
            "machinery": [],
            "crowd": [],
            "transient": [],
            "general": [],
        }
        for p, src in noise_entries:
            cat = categorize_noise_file(p, src)
            self.noise_categories[cat].append(p)

        self.rir_files = _read_manifest_or_dir(rir_source) if rir_source is not None else []
        if not self.clean_files:
            raise ValueError(f"No clean audio files found at {clean_source}")
        if not self.noise_files:
            raise ValueError(f"No noise audio files found at {noise_source}")
        self.seg_len = int(round(segment_sec * sample_rate))
        self.epoch_size = epoch_size
        self.sample_rate = sample_rate
        self.curriculum_phase = curriculum_phase
        self.mixer = mixer if mixer is not None else OnlineMixer(
            sample_rate=sample_rate,
            curriculum_phase=curriculum_phase,
        )

    def _sample_clean(self, rng: np.random.Generator) -> Path:
        if self._studio_clean and self._wild_clean:
            pool = self._studio_clean if rng.random() < 0.5 else self._wild_clean
            return pool[int(rng.integers(0, len(pool)))]
        return self.clean_files[int(rng.integers(0, len(self.clean_files)))]

    def _sample_noise_from_cat(self, cat: str, rng: np.random.Generator) -> Path:
        pool = self.noise_categories.get(cat)
        if pool:
            return pool[int(rng.integers(0, len(pool)))]
        return self.noise_files[int(rng.integers(0, len(self.noise_files)))]

    def _sample_babble_speaker(self, exclude_speaker: str, rng: np.random.Generator) -> Path:
        n = len(self.clean_files)
        for _ in range(16):
            idx = int(rng.integers(0, n))
            if self.clean_speakers[idx] != exclude_speaker:
                return self.clean_files[idx]
        return self.clean_files[int(rng.integers(0, n))]

    def _build_noise_for_bucket(
        self,
        bucket: str,
        target_speaker: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if bucket == "machinery":
            noise = load_random_segment(self._sample_noise_from_cat("machinery", rng), self.seg_len, self.sample_rate, rng=rng)
            hvac = synthesize_hvac_roar(self.seg_len, self.sample_rate, rng)
            n_rms = _rms(noise)
            h_rms = _rms(hvac)
            roll = float(rng.random())
            if roll < 0.35:
                noise = hvac * (max(n_rms, 0.03) / max(h_rms, 1e-8))
            elif roll < 0.75:
                scale = float(rng.uniform(0.7, 1.8)) * max(n_rms, 0.03) / max(h_rms, 1e-8)
                noise = noise + hvac * scale
            return noise

        if bucket == "crowd":
            base = load_random_segment(self._sample_noise_from_cat("crowd", rng), self.seg_len, self.sample_rate, rng=rng)
            base_rms = max(_rms(base), 0.02)
            if len(self.clean_files) > 1:
                n_talkers = int(rng.integers(2, 5))
                babble = np.zeros(self.seg_len, dtype=np.float32)
                for _ in range(n_talkers):
                    b_path = self._sample_babble_speaker(target_speaker, rng)
                    seg = load_random_segment(b_path, self.seg_len, self.sample_rate, rng=rng)
                    rir_b = None
                    if self.rir_files:
                        rir_b = load_rir(self.rir_files[int(rng.integers(0, len(self.rir_files)))], self.sample_rate)
                    seg_dist = _convolve_distant(seg, rir_b, self.sample_rate, rng)
                    seg_rms = _rms(seg_dist)
                    if seg_rms > 1e-6:
                        rel_db = float(rng.uniform(-12.0, -3.0))
                        babble = babble + seg_dist * ((10.0 ** (rel_db / 20.0)) / seg_rms)
                bab_rms = _rms(babble)
                if bab_rms > 1e-6:
                    rel_db = float(rng.uniform(-3.0, 9.0))
                    base = base + babble * ((10.0 ** (rel_db / 20.0)) * base_rms / bab_rms)
            return base

        if bucket == "transient":
            noise = load_random_segment(self._sample_noise_from_cat("transient", rng), self.seg_len, self.sample_rate, rng=rng)
            n_rms = max(_rms(noise), 0.02)
            if rng.random() < 0.65:
                tr = synthesize_bark_bursts(self.seg_len, self.sample_rate, rng) if rng.random() < 0.5 else synthesize_keyboard_clicks(self.seg_len, self.sample_rate, rng)
                tr_rms = _rms(tr)
                if tr_rms > 1e-6:
                    noise = noise + tr * (float(rng.uniform(0.4, 1.4)) * n_rms / tr_rms)
            if rng.random() < 0.35:
                bg = load_random_segment(self._sample_noise_from_cat("general", rng), self.seg_len, self.sample_rate, rng=rng)
                bg_rms = _rms(bg)
                if bg_rms > 1e-6:
                    noise = noise + bg * (float(rng.uniform(0.25, 0.9)) * n_rms / bg_rms)
            return noise

        if bucket == "noise_only":
            sub_cat = ("machinery", "crowd", "transient", "general")[int(rng.integers(0, 4))]
            return self._build_noise_for_bucket(sub_cat, target_speaker, rng)

        noise = load_random_segment(self._sample_noise_from_cat("general", rng), self.seg_len, self.sample_rate, rng=rng)
        if rng.random() < 0.35:
            extra = load_random_segment(self._sample_noise_from_cat("general", rng), self.seg_len, self.sample_rate, rng=rng)
            base_rms = max(_rms(noise), 0.02)
            extra_rms = _rms(extra)
            if extra_rms > 1e-6:
                rel_db = float(rng.uniform(-10.0, 10.0))
                noise = noise + extra * ((10.0 ** (rel_db / 20.0)) * base_rms / extra_rms)
        return noise

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng()
        bucket = _sample_curriculum_bucket(self.curriculum_phase, rng)
        clean_path = self._sample_clean(rng)
        target_speaker = _speaker_key(clean_path)
        clean = load_random_segment(clean_path, self.seg_len, self.sample_rate, rng=rng)
        noise = self._build_noise_for_bucket(bucket, target_speaker, rng)

        rir = None
        if self.rir_files and bucket != "crowd" and rng.random() < self.mixer.rir_prob:
            rir_path = self.rir_files[int(rng.integers(0, len(self.rir_files)))]
            rir = load_rir(rir_path, self.sample_rate)

        mix, target, is_noise_only = self.mixer.mix(clean, noise, rir=rir, bucket=bucket, rng=rng)
        return (
            torch.from_numpy(mix),
            torch.from_numpy(target),
            torch.tensor(is_noise_only, dtype=torch.bool),
        )


class FixedHardValDataset(Dataset):
    def __init__(
        self,
        clean_source: Path,
        noise_source: Path,
        rir_source: Path | None = None,
        segment_sec: float = 3.5,
        num_samples: int = 128,
        sample_rate: int = SAMPLE_RATE,
        seed: int = 2026,
    ) -> None:
        self.base = DynamicMixDataset(
            clean_source=clean_source,
            noise_source=noise_source,
            rir_source=rir_source,
            segment_sec=segment_sec,
            epoch_size=num_samples,
            sample_rate=sample_rate,
            curriculum_phase=2,
            mixer=OnlineMixer(sample_rate=sample_rate, curriculum_phase=2, clip_prob=0.05, eq_prob=0.30, bandlimit_prob=0.05),
        )
        self.num_samples = num_samples
        self.seed = seed
        self._items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        buckets = ("machinery", "crowd", "transient", "general")
        for i in range(num_samples):
            rng = np.random.default_rng(seed + i * 7919)
            bucket = buckets[i % len(buckets)]
            snr_db = float(rng.uniform(-10.0, 5.0))
            clean_path = self.base._sample_clean(rng)
            target_speaker = _speaker_key(clean_path)
            clean = load_random_segment(clean_path, self.base.seg_len, sample_rate, rng=rng)
            noise = self.base._build_noise_for_bucket(bucket, target_speaker, rng)
            rir = None
            if self.base.rir_files and bucket != "crowd" and rng.random() < 0.2:
                rir_path = self.base.rir_files[int(rng.integers(0, len(self.base.rir_files)))]
                rir = load_rir(rir_path, sample_rate)
            mix, target, is_noise_only = self.base.mixer.mix(
                clean,
                noise,
                rir=rir,
                bucket=bucket,
                rng=rng,
                snr_override_db=snr_db,
            )
            self._items.append(
                (
                    torch.from_numpy(mix),
                    torch.from_numpy(target),
                    torch.tensor(is_noise_only, dtype=torch.bool),
                )
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._items[idx]


def _synth_speech_like(n_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    f0 = float(rng.uniform(95.0, 260.0))
    vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * float(rng.uniform(3.5, 6.0)) * t)
    phase = 2.0 * np.pi * np.cumsum(f0 * vib) / sample_rate
    sig = np.zeros(n_samples, dtype=np.float32)
    for h in range(1, 14):
        sig += (1.0 / (h ** 0.9)) * np.sin(h * phase)
    mod_freq = float(rng.uniform(2.5, 5.5))
    env = np.clip(0.5 + 0.6 * np.sin(2.0 * np.pi * mod_freq * t + float(rng.uniform(0, 6.28))), 0.0, 1.0)
    sig = sig * (env ** 1.5)
    sig = sig / (_rms(sig) + 1e-8) * 0.15
    return sig.astype(np.float32)


class SyntheticSmokeDataset(Dataset):
    def __init__(
        self,
        num_samples: int = 16,
        segment_sec: float = 0.5,
        sample_rate: int = SAMPLE_RATE,
        seed: int = 42,
        curriculum_phase: int = 2,
    ) -> None:
        self.num_samples = num_samples
        self.seg_len = int(round(segment_sec * sample_rate))
        self.sample_rate = sample_rate
        self.seed = seed
        self.curriculum_phase = curriculum_phase
        self.mixer = OnlineMixer(sample_rate=sample_rate, curriculum_phase=curriculum_phase, rir_prob=0.0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx)
        bucket = _sample_curriculum_bucket(self.curriculum_phase, rng)
        clean = _synth_speech_like(self.seg_len, self.sample_rate, rng)
        if bucket == "machinery":
            noise = synthesize_hvac_roar(self.seg_len, self.sample_rate, rng) * 0.1
        elif bucket == "transient":
            noise = synthesize_bark_bursts(self.seg_len, self.sample_rate, rng) * 0.15
        else:
            noise = rng.standard_normal(self.seg_len).astype(np.float32) * 0.1
        mix, target, is_noise_only = self.mixer.mix(clean, noise, bucket=bucket, rng=rng)
        return (
            torch.from_numpy(mix),
            torch.from_numpy(target),
            torch.tensor(is_noise_only, dtype=torch.bool),
        )
