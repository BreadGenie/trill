import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.signal import fftconvolve
from torch.utils.data import Dataset

from erb_gtcrn.dataset import (
    _active_rms,
    _apply_lowpass_fft,
    _convolve_distant,
    _read_manifest_entries,
    _rms,
    _speaker_key,
    _synth_speech_like,
    categorize_noise_file,
    load_random_segment,
    load_rir,
    synthesize_bark_bursts,
    synthesize_fan_hum,
    synthesize_hvac_roar,
    synthesize_keyboard_clicks,
)

from .df3_dsp import SAMPLE_RATE

EXCLUDED_VCTK_SPEAKERS = frozenset({"p232", "p257"})
EXCLUDED_DEMAND_ENVS = frozenset({"PCAFETER", "OOFFICE", "DLIVING", "TBUS", "SPSQUARE"})

BUCKET_NAMES: Tuple[str, ...] = (
    "vctk_demand",
    "general_dns4",
    "crowd",
    "machinery",
    "transient",
    "clean_high_snr",
    "noise_only",
)
M1_BUCKET_NAMES: Tuple[str, ...] = BUCKET_NAMES + (
    "reverb_heavy",
    "muffled_mic",
)
ALL_BUCKET_NAMES: Tuple[str, ...] = M1_BUCKET_NAMES
BUCKET_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(ALL_BUCKET_NAMES)}
NO_ANCHOR_BUCKETS = frozenset({"reverb_heavy", "muffled_mic"})

CURRICULUM_PROBS: Tuple[Tuple[str, float], ...] = (
    ("vctk_demand", 0.25),
    ("general_dns4", 0.23),
    ("crowd", 0.22),
    ("machinery", 0.12),
    ("transient", 0.08),
    ("clean_high_snr", 0.07),
    ("noise_only", 0.03),
)

M1_CURRICULUM_PROBS: Tuple[Tuple[str, float], ...] = (
    ("vctk_demand", 0.16),
    ("general_dns4", 0.10),
    ("crowd", 0.12),
    ("machinery", 0.06),
    ("transient", 0.04),
    ("reverb_heavy", 0.24),
    ("muffled_mic", 0.22),
    ("clean_high_snr", 0.04),
    ("noise_only", 0.02),
)

DEV_BUCKET_COUNTS: Tuple[Tuple[str, int], ...] = (
    ("vctk_demand", 24),
    ("general_dns4", 18),
    ("crowd", 24),
    ("machinery", 12),
    ("transient", 10),
    ("clean_high_snr", 8),
)

M1_DEV_BUCKET_COUNTS: Tuple[Tuple[str, int], ...] = (
    ("vctk_demand", 24),
    ("general_dns4", 16),
    ("crowd", 20),
    ("machinery", 10),
    ("transient", 8),
    ("reverb_heavy", 18),
    ("muffled_mic", 14),
    ("clean_high_snr", 8),
)


def is_excluded_path(path: Path) -> bool:
    name_lower = path.name.lower()
    parts_upper = {p.upper() for p in path.parts}
    for spk in EXCLUDED_VCTK_SPEAKERS:
        if spk in name_lower or spk.upper() in parts_upper:
            return True
    if parts_upper & EXCLUDED_DEMAND_ENVS:
        return True
    return False


def _filter_entries(entries: List[Tuple[Path, str]]) -> List[Tuple[Path, str]]:
    return [(p, src) for p, src in entries if not is_excluded_path(p)]


def _sample_bucket(
    rng: np.random.Generator,
    probs: Tuple[Tuple[str, float], ...] = CURRICULUM_PROBS,
) -> str:
    r = float(rng.random())
    acc = 0.0
    for name, prob in probs:
        acc += prob
        if r < acc:
            return name
    return probs[-1][0]


def _sample_snr_db(bucket: str, rng: np.random.Generator) -> float:
    if bucket == "clean_high_snr":
        return float(rng.uniform(20.0, 35.0))
    if bucket == "vctk_demand":
        anchor = float(rng.choice((0.0, 5.0, 10.0, 15.0)))
        return anchor + float(rng.uniform(-2.0, 2.0))
    if rng.random() < 0.72:
        return float(rng.uniform(-5.0, 15.0))
    return float(rng.uniform(-10.0, 30.0))


def _synthesize_rpm_machinery(n_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    base_hz = float(rng.uniform(28.0, 115.0))
    drift_amp = float(rng.uniform(0.03, 0.18)) * base_hz
    drift_rate = float(rng.uniform(0.15, 0.9))
    drift_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    inst_hz = base_hz + drift_amp * np.sin(2.0 * math.pi * drift_rate * t + drift_phase)
    phase = 2.0 * math.pi * np.cumsum(inst_hz) / float(sample_rate)
    sig = np.zeros(n_samples, dtype=np.float32)
    n_harm = int(rng.integers(3, 8))
    for h in range(1, n_harm + 1):
        amp = float(rng.uniform(0.25, 1.0)) / float(h ** rng.uniform(0.65, 1.25))
        sig += amp * np.sin(phase * h + float(rng.uniform(0.0, 2.0 * math.pi)))
    noise = rng.standard_normal(n_samples).astype(np.float32)
    cutoff = float(rng.uniform(400.0, 3200.0))
    noise = _apply_lowpass_fft(noise, cutoff, sample_rate)
    mix = sig * float(rng.uniform(0.4, 1.0)) + noise * float(rng.uniform(0.15, 0.6))
    rms = _rms(mix)
    return mix / max(rms, 1e-8)


def _apply_random_pauses(sig: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    out = sig.copy()
    n = len(out)
    n_pauses = int(rng.integers(1, 4))
    for _ in range(n_pauses):
        plen = int(rng.uniform(0.18, 0.75) * sample_rate)
        if plen >= n // 2:
            continue
        start = int(rng.integers(0, n - plen))
        fade = min(int(0.03 * sample_rate), plen // 4)
        env = np.zeros(plen, dtype=np.float32)
        if fade > 0:
            env[:fade] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[start : start + plen] *= env
    return out


def _apply_early_reflection(sig: np.ndarray, rir: np.ndarray | None, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    if rir is None or len(rir) == 0:
        return sig
    max_early = min(len(rir), int(0.04 * sample_rate))
    early = rir[:max_early].copy()
    tail_len = min(len(rir), int(0.12 * sample_rate))
    if tail_len > max_early:
        fade = np.linspace(1.0, 0.0, tail_len - max_early, dtype=np.float32)
        early = np.concatenate([early, rir[max_early:tail_len] * fade * 0.25])
    peak = int(np.argmax(np.abs(early)))
    if peak > 0:
        early = early[peak:]
    if len(early) == 0:
        return sig
    conv = fftconvolve(sig, early, mode="full")[: len(sig)].astype(np.float32)
    orig_rms = _rms(sig)
    conv_rms = _rms(conv)
    if conv_rms > 1e-8 and orig_rms > 1e-8:
        conv *= orig_rms / conv_rms
    wet = float(rng.uniform(0.2, 0.6))
    return (1.0 - wet) * sig + wet * conv


def _synthesize_room_rir(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    rt60 = float(rng.uniform(0.35, 1.15))
    length = min(sample_rate, int(round(min(rt60 * 1.15, 1.0) * sample_rate)))
    t = np.arange(length, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(rt60, 0.1)).astype(np.float32)
    tail = rng.standard_normal(length).astype(np.float32) * decay
    # High frequencies decay faster in real rooms (air + wall absorption).
    tail = _apply_lowpass_fft(tail, float(rng.uniform(4500.0, 11000.0)), sample_rate)
    drr_db = float(rng.uniform(-4.0, 6.0))
    tail_rms = max(_rms(tail), 1e-8)
    rir = tail * ((10.0 ** (-drr_db / 20.0)) / (tail_rms * math.sqrt(length)))
    rir[0] = 1.0
    # Add 3-6 discrete early reflections within 8..42 ms.
    n_early = int(rng.integers(3, 7))
    for _ in range(n_early):
        idx = int(rng.uniform(0.008, 0.042) * sample_rate)
        if 0 < idx < length:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            rir[idx] += sign * float(rng.uniform(0.15, 0.45)) * math.exp(-3.0 * idx / (rt60 * sample_rate))
    return rir.astype(np.float32)


def _apply_reverb_pair(
    clean: np.ndarray,
    rir: np.ndarray | None,
    sample_rate: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if rir is None or len(rir) < 64:
        rir_use = _synthesize_room_rir(sample_rate, rng)
    else:
        peak = int(np.argmax(np.abs(rir)))
        rir_use = rir[peak:].astype(np.float32, copy=True)
        if len(rir_use) < int(0.08 * sample_rate):
            rir_use = _synthesize_room_rir(sample_rate, rng)

    peak_val = float(np.max(np.abs(rir_use)))
    if peak_val > 1e-8:
        rir_use = rir_use / peak_val

    early_flat = min(len(rir_use), int(0.035 * sample_rate))
    early_end = min(len(rir_use), int(0.050 * sample_rate))
    rir_early = rir_use[:early_end].copy()
    if early_end > early_flat:
        fade_n = early_end - early_flat
        t = np.linspace(0.0, math.pi, fade_n, dtype=np.float32)
        rir_early[early_flat:early_end] *= 0.5 * (1.0 + np.cos(t))

    wet = fftconvolve(clean, rir_use, mode="full")[: len(clean)].astype(np.float32)
    target = fftconvolve(clean, rir_early, mode="full")[: len(clean)].astype(np.float32)
    t_rms = max(_active_rms(target), _rms(target), 1e-6)
    w_rms = max(_active_rms(wet), _rms(wet), 1e-6)
    wet = wet * (t_rms / w_rms)
    return wet, target


def _apply_muffled_mic(
    clean: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = clean.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate)).astype(np.float32)
    spec = np.fft.rfft(clean)

    # Smooth high-shelf attenuation (-6 to -15 dB) above 1.6..4.5 kHz.
    f_shelf = float(rng.uniform(1600.0, 4500.0))
    atten_db = float(rng.uniform(-15.0, -6.0))
    slope = float(rng.uniform(1.4, 3.2))
    ratio = np.power(freqs / max(f_shelf, 200.0), slope)
    shelf_frac = ratio / (1.0 + ratio)
    gain_db = atten_db * shelf_frac

    # Optional boxy/muddy low-mid bump (+2.5..+6 dB around 180..420 Hz).
    if rng.random() < 0.45:
        f_mud = float(rng.uniform(180.0, 420.0))
        bw_oct = float(rng.uniform(0.45, 0.9))
        mud_db = float(rng.uniform(2.5, 6.0))
        log_dist = np.log2(np.maximum(freqs, 20.0) / f_mud) / bw_oct
        gain_db = gain_db + mud_db * np.exp(-0.5 * log_dist * log_dist)

    # Optional mild high-pass loss from tiny laptop mic (<120 Hz).
    if rng.random() < 0.35:
        f_hp = float(rng.uniform(90.0, 180.0))
        hp_ratio = np.power(f_hp / np.maximum(freqs, 10.0), 2.0)
        gain_db = gain_db - 6.0 * (hp_ratio / (1.0 + hp_ratio))

    eq_mag = np.power(10.0, gain_db / 20.0).astype(np.float32)
    out = np.fft.irfft(spec * eq_mag, n=n).astype(np.float32)

    # Optional gentle preamp soft-clipping (25% of clips).
    if rng.random() < 0.25:
        rms = max(_active_rms(out), _rms(out), 1e-6)
        drive = float(rng.uniform(1.5, 3.2))
        norm = out / (rms * 3.0)
        out = (np.tanh(drive * norm) / math.tanh(drive)) * (rms * 3.0)

    c_rms = max(_active_rms(clean), _rms(clean), 1e-6)
    o_rms = max(_active_rms(out), _rms(out), 1e-6)
    return (out * (c_rms / o_rms)).astype(np.float32)


def _finalize_mixture(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    bucket: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if bucket == "noise_only":
        level_db = float(rng.uniform(-34.0, -14.0))
        gain = (10.0 ** (level_db / 20.0)) / max(_rms(noise), 1e-8)
        noisy = noise * gain
        peak = float(np.max(np.abs(noisy)))
        if peak > 0.95:
            noisy *= 0.95 / peak
        target = np.zeros_like(noisy)
        return noisy.astype(np.float32), target.astype(np.float32)

    c_rms = _active_rms(clean)
    n_rms = _rms(noise)
    if c_rms < 1e-6:
        c_rms = max(_rms(clean), 1e-6)
    target_db = float(rng.uniform(-30.0, -16.0))
    c_gain = (10.0 ** (target_db / 20.0)) / c_rms
    clean_s = clean * c_gain

    if bucket == "clean_high_snr" and rng.random() < 0.35:
        noisy = clean_s.copy()
    else:
        n_target_rms = (10.0 ** (target_db / 20.0)) / (10.0 ** (snr_db / 20.0))
        n_gain = n_target_rms / max(n_rms, 1e-8)
        noisy = clean_s + noise * n_gain

    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean_s))))
    if peak > 0.95:
        scale = 0.95 / peak
        noisy *= scale
        clean_s *= scale
    return noisy.astype(np.float32), clean_s.astype(np.float32)


class CurriculumDataset(Dataset):
    def __init__(
        self,
        clean_source: Path,
        noise_source: Path,
        rir_source: Path | None = None,
        segment_sec: float = 3.0,
        epoch_size: int = 4000,
        sample_rate: int = SAMPLE_RATE,
        seed: int | None = None,
        curriculum: str = "v5",
    ) -> None:
        clean_entries = _filter_entries(_read_manifest_entries(clean_source))
        noise_entries = _filter_entries(_read_manifest_entries(noise_source))
        self.rir_files = [p for p, _ in _filter_entries(_read_manifest_entries(rir_source))] if rir_source is not None else []
        if not clean_entries:
            raise ValueError(f"No clean files found in {clean_source}")
        if not noise_entries:
            raise ValueError(f"No noise files found in {noise_source}")
        if curriculum not in ("v5", "m1"):
            raise ValueError(f"Unknown curriculum: {curriculum}")
        self.curriculum = curriculum
        self.curriculum_probs = M1_CURRICULUM_PROBS if curriculum == "m1" else CURRICULUM_PROBS

        self.clean_all = [p for p, _ in clean_entries]
        self.clean_speakers = [_speaker_key(p) for p in self.clean_all]
        self.clean_vctk = [p for p, src in clean_entries if "vctk" in src.lower() or "vctk" in str(p).lower()]
        self.clean_dns = [p for p, src in clean_entries if "dns" in src.lower() or "libritts" in src.lower()]

        self.noise_all = [p for p, _ in noise_entries]
        self.noise_demand = [p for p, src in noise_entries if "demand" in src.lower() or "demand" in str(p).lower()]
        self.noise_omeeting = [p for p, _ in noise_entries if "OMEETING" in str(p).upper()]
        self.noise_dns = [p for p, src in noise_entries if "dns" in src.lower() or "freesound" in src.lower() or "audioset" in src.lower()]
        self.noise_by_cat: Dict[str, List[Path]] = {
            "machinery": [],
            "crowd": [],
            "transient": [],
            "general": [],
        }
        for p, src in noise_entries:
            self.noise_by_cat[categorize_noise_file(p, src)].append(p)

        self.seg_len = int(round(segment_sec * sample_rate))
        self.epoch_size = epoch_size
        self.sample_rate = sample_rate
        self.seed = seed

    def _pick(self, primary: List[Path], fallback: List[Path], rng: np.random.Generator) -> Path:
        pool = primary if primary else fallback
        return pool[int(rng.integers(0, len(pool)))]

    def _sample_competing_speaker(self, exclude_spk: str, rng: np.random.Generator) -> Path:
        n = len(self.clean_all)
        for _ in range(16):
            i = int(rng.integers(0, n))
            if self.clean_speakers[i] != exclude_spk:
                return self.clean_all[i]
        return self.clean_all[int(rng.integers(0, n))]

    def _build_pair_for_bucket(
        self,
        bucket: str,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if bucket == "vctk_demand":
            clean_p = self._pick(self.clean_vctk, self.clean_all, rng)
            noise_p = self._pick(self.noise_demand, self.noise_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            noise = load_random_segment(noise_p, self.seg_len, self.sample_rate, rng=rng)
            snr_db = _sample_snr_db(bucket, rng)
            return _finalize_mixture(clean, noise, snr_db, bucket, rng)

        if bucket == "general_dns4":
            clean_p = self._pick(self.clean_dns, self.clean_all, rng)
            noise_p = self._pick(self.noise_dns, self.noise_by_cat["general"] or self.noise_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            noise = load_random_segment(noise_p, self.seg_len, self.sample_rate, rng=rng)
            if rng.random() < 0.35:
                extra_p = self._pick(self.noise_dns, self.noise_all, rng)
                extra = load_random_segment(extra_p, self.seg_len, self.sample_rate, rng=rng)
                rel_db = float(rng.uniform(-10.0, 8.0))
                noise = noise + extra * ((10.0 ** (rel_db / 20.0)) * max(_rms(noise), 0.02) / max(_rms(extra), 1e-8))
            if self.rir_files and rng.random() < 0.25:
                rir = load_rir(self.rir_files[int(rng.integers(0, len(self.rir_files)))], self.sample_rate)
                clean = _apply_early_reflection(clean, rir, self.sample_rate, rng)
            snr_db = _sample_snr_db(bucket, rng)
            return _finalize_mixture(clean, noise, snr_db, bucket, rng)

        if bucket == "crowd":
            clean_p = self._pick(self.clean_vctk if rng.random() < 0.45 else self.clean_dns, self.clean_all, rng)
            fg_spk = _speaker_key(clean_p)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            if rng.random() < 0.5:
                clean = _apply_random_pauses(clean, self.sample_rate, rng)

            use_omeeting = bool(self.noise_omeeting) and rng.random() < 0.5
            crowd_pool = self.noise_omeeting if use_omeeting else self.noise_by_cat["crowd"]
            noise = load_random_segment(
                self._pick(crowd_pool, self.noise_all, rng),
                self.seg_len,
                self.sample_rate,
                rng=rng,
            )
            base_rms = max(_rms(noise), 0.02)
            n_comp = int(rng.integers(2, 5))
            babble = np.zeros(self.seg_len, dtype=np.float32)
            for _ in range(n_comp):
                cp = self._sample_competing_speaker(fg_spk, rng)
                seg = load_random_segment(cp, self.seg_len, self.sample_rate, rng=rng)
                if rng.random() < 0.75:
                    seg = _apply_random_pauses(seg, self.sample_rate, rng)
                rir_b = None
                if self.rir_files:
                    rir_b = load_rir(self.rir_files[int(rng.integers(0, len(self.rir_files)))], self.sample_rate)
                seg = _convolve_distant(seg, rir_b, self.sample_rate, rng)
                cutoff = float(rng.uniform(3500.0, 6000.0))
                seg = _apply_lowpass_fft(seg, cutoff, self.sample_rate)
                s_rms = max(_rms(seg), 1e-6)
                rel_db = float(rng.uniform(-14.0, -6.0))
                babble += seg * ((10.0 ** (rel_db / 20.0)) / s_rms)
            b_rms = _rms(babble)
            if b_rms > 1e-6:
                noise = noise + babble * ((10.0 ** (float(rng.uniform(-4.0, 6.0)) / 20.0)) * base_rms / b_rms)
            snr_db = _sample_snr_db(bucket, rng)
            return _finalize_mixture(clean, noise, snr_db, bucket, rng)

        if bucket == "machinery":
            clean_p = self._pick(self.clean_all, self.clean_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            noise = load_random_segment(
                self._pick(self.noise_by_cat["machinery"], self.noise_all, rng),
                self.seg_len,
                self.sample_rate,
                rng=rng,
            )
            n_rms = max(_rms(noise), 0.03)
            roll = float(rng.random())
            if roll < 0.35:
                noise = _synthesize_rpm_machinery(self.seg_len, self.sample_rate, rng) * n_rms
            elif roll < 0.70:
                synth = _synthesize_rpm_machinery(self.seg_len, self.sample_rate, rng)
                noise = noise + synth * (float(rng.uniform(0.5, 1.5)) * n_rms)
            elif roll < 0.90:
                hvac = synthesize_hvac_roar(self.seg_len, self.sample_rate, rng)
                noise = noise + hvac * (float(rng.uniform(0.5, 1.4)) * n_rms / max(_rms(hvac), 1e-8))
            else:
                fan = synthesize_fan_hum(self.seg_len, self.sample_rate, rng)
                noise = noise + fan * (float(rng.uniform(0.5, 1.2)) * n_rms / max(_rms(fan), 1e-8))
            snr_db = _sample_snr_db(bucket, rng)
            return _finalize_mixture(clean, noise, snr_db, bucket, rng)

        if bucket == "transient":
            clean_p = self._pick(self.clean_all, self.clean_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            if rng.random() < 0.55:
                clean = _apply_random_pauses(clean, self.sample_rate, rng)
            noise = load_random_segment(
                self._pick(self.noise_by_cat["transient"], self.noise_all, rng),
                self.seg_len,
                self.sample_rate,
                rng=rng,
            )
            n_rms = max(_rms(noise), 0.02)
            if rng.random() < 0.65:
                tr = (
                    synthesize_bark_bursts(self.seg_len, self.sample_rate, rng)
                    if rng.random() < 0.5
                    else synthesize_keyboard_clicks(self.seg_len, self.sample_rate, rng)
                )
                noise = noise + tr * (float(rng.uniform(0.4, 1.4)) * n_rms / max(_rms(tr), 1e-8))
            if rng.random() < 0.35:
                bg = load_random_segment(
                    self._pick(self.noise_by_cat["general"], self.noise_all, rng),
                    self.seg_len,
                    self.sample_rate,
                    rng=rng,
                )
                noise = noise + bg * (float(rng.uniform(0.2, 0.8)) * n_rms / max(_rms(bg), 1e-8))
            snr_db = _sample_snr_db(bucket, rng)
            return _finalize_mixture(clean, noise, snr_db, bucket, rng)

        if bucket == "reverb_heavy":
            clean_p = self._pick(self.clean_all, self.clean_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            rir = None
            if self.rir_files and rng.random() < 0.75:
                rir = load_rir(self.rir_files[int(rng.integers(0, len(self.rir_files)))], self.sample_rate)
            wet, target = _apply_reverb_pair(clean, rir, self.sample_rate, rng)
            target_db = float(rng.uniform(-30.0, -16.0))
            t_rms = max(_active_rms(target), _rms(target), 1e-6)
            gain = (10.0 ** (target_db / 20.0)) / t_rms
            target_s = target * gain
            noisy = wet * gain
            if rng.random() < 0.60:
                noise_p = self._pick(self.noise_all, self.noise_all, rng)
                noise = load_random_segment(noise_p, self.seg_len, self.sample_rate, rng=rng)
                snr_db = float(rng.uniform(0.0, 20.0))
                n_target_rms = (10.0 ** (target_db / 20.0)) / (10.0 ** (snr_db / 20.0))
                noisy = noisy + noise * (n_target_rms / max(_rms(noise), 1e-8))
            peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(target_s))))
            if peak > 0.95:
                scale = 0.95 / peak
                noisy *= scale
                target_s *= scale
            return noisy.astype(np.float32), target_s.astype(np.float32)

        if bucket == "muffled_mic":
            clean_p = self._pick(self.clean_all, self.clean_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            muffled = _apply_muffled_mic(clean, self.sample_rate, rng)
            target_s = clean
            if self.rir_files and rng.random() < 0.30:
                rir = load_rir(self.rir_files[int(rng.integers(0, len(self.rir_files)))], self.sample_rate)
                muffled, target_s = _apply_reverb_pair(muffled, rir, self.sample_rate, rng)
                # Keep target un-muffled (early reflections of clean speech).
                _, target_s = _apply_reverb_pair(clean, rir, self.sample_rate, rng)
            target_db = float(rng.uniform(-30.0, -16.0))
            t_rms = max(_active_rms(target_s), _rms(target_s), 1e-6)
            m_rms = max(_active_rms(muffled), _rms(muffled), 1e-6)
            target_s = target_s * ((10.0 ** (target_db / 20.0)) / t_rms)
            noisy = muffled * ((10.0 ** (target_db / 20.0)) / m_rms)
            if rng.random() < 0.50:
                noise_p = self._pick(self.noise_all, self.noise_all, rng)
                noise = load_random_segment(noise_p, self.seg_len, self.sample_rate, rng=rng)
                snr_db = float(rng.uniform(2.0, 22.0))
                n_target_rms = (10.0 ** (target_db / 20.0)) / (10.0 ** (snr_db / 20.0))
                noisy = noisy + noise * (n_target_rms / max(_rms(noise), 1e-8))
            peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(target_s))))
            if peak > 0.95:
                scale = 0.95 / peak
                noisy *= scale
                target_s *= scale
            return noisy.astype(np.float32), target_s.astype(np.float32)

        if bucket == "clean_high_snr":
            clean_p = self._pick(self.clean_all, self.clean_all, rng)
            noise_p = self._pick(self.noise_all, self.noise_all, rng)
            clean = load_random_segment(clean_p, self.seg_len, self.sample_rate, rng=rng)
            noise = load_random_segment(noise_p, self.seg_len, self.sample_rate, rng=rng)
            snr_db = _sample_snr_db(bucket, rng)
            return _finalize_mixture(clean, noise, snr_db, bucket, rng)

        sub_bucket = ("machinery", "crowd", "transient", "general_dns4")[int(rng.integers(0, 4))]
        if sub_bucket == "machinery":
            noise = load_random_segment(self._pick(self.noise_by_cat["machinery"], self.noise_all, rng), self.seg_len, self.sample_rate, rng=rng)
        elif sub_bucket == "crowd":
            noise = load_random_segment(self._pick(self.noise_by_cat["crowd"], self.noise_all, rng), self.seg_len, self.sample_rate, rng=rng)
        elif sub_bucket == "transient":
            noise = load_random_segment(self._pick(self.noise_by_cat["transient"], self.noise_all, rng), self.seg_len, self.sample_rate, rng=rng)
        else:
            noise = load_random_segment(self._pick(self.noise_all, self.noise_all, rng), self.seg_len, self.sample_rate, rng=rng)
        dummy_clean = np.zeros(self.seg_len, dtype=np.float32)
        return _finalize_mixture(dummy_clean, noise, 0.0, "noise_only", rng)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        rng = np.random.default_rng(None if self.seed is None else (self.seed + idx * 9973))
        bucket = _sample_bucket(rng, self.curriculum_probs)
        noisy, clean = self._build_pair_for_bucket(bucket, rng)
        return torch.from_numpy(noisy), torch.from_numpy(clean), BUCKET_TO_ID[bucket]


class FixedDevDataset(Dataset):
    def __init__(
        self,
        clean_source: Path,
        noise_source: Path,
        rir_source: Path | None = None,
        segment_sec: float = 3.0,
        sample_rate: int = SAMPLE_RATE,
        seed: int = 202605,
        bucket_counts: Tuple[Tuple[str, int], ...] | None = None,
        curriculum: str = "v5",
    ) -> None:
        if bucket_counts is None:
            bucket_counts = M1_DEV_BUCKET_COUNTS if curriculum == "m1" else DEV_BUCKET_COUNTS
        base = CurriculumDataset(
            clean_source=clean_source,
            noise_source=noise_source,
            rir_source=rir_source,
            segment_sec=segment_sec,
            epoch_size=1,
            sample_rate=sample_rate,
            seed=seed,
            curriculum=curriculum,
        )
        rng = np.random.default_rng(seed)
        self.items: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for bucket_name, count in bucket_counts:
            bid = BUCKET_TO_ID[bucket_name]
            for _ in range(count):
                noisy, clean = base._build_pair_for_bucket(bucket_name, rng)
                self.items.append((noisy, clean, bid))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        noisy, clean, bid = self.items[idx]
        return torch.from_numpy(noisy), torch.from_numpy(clean), bid


class SyntheticSmokeDataset(Dataset):
    def __init__(
        self,
        size: int = 16,
        segment_sec: float = 1.0,
        sample_rate: int = SAMPLE_RATE,
        seed: int = 123,
        curriculum: str = "v5",
    ) -> None:
        self.size = size
        self.seg_len = int(round(segment_sec * sample_rate))
        self.sample_rate = sample_rate
        self.seed = seed
        self.curriculum = curriculum

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 131)
        if self.curriculum == "m1":
            roll = idx % 10
            if roll == 8:
                clean = _synth_speech_like(self.seg_len, self.sample_rate, rng)
                wet, tgt = _apply_reverb_pair(clean, None, self.sample_rate, rng)
                return torch.from_numpy((wet * 0.15).astype(np.float32)), torch.from_numpy((tgt * 0.15).astype(np.float32)), BUCKET_TO_ID["reverb_heavy"]
            if roll == 9:
                clean = _synth_speech_like(self.seg_len, self.sample_rate, rng)
                muf = _apply_muffled_mic(clean, self.sample_rate, rng)
                return torch.from_numpy((muf * 0.15).astype(np.float32)), torch.from_numpy((clean * 0.15).astype(np.float32)), BUCKET_TO_ID["muffled_mic"]
        roll = idx % 8
        if roll == 7:
            noise = _synthesize_rpm_machinery(self.seg_len, self.sample_rate, rng) * 0.08
            return torch.from_numpy(noise.astype(np.float32)), torch.zeros(self.seg_len, dtype=torch.float32), BUCKET_TO_ID["noise_only"]
        clean = _synth_speech_like(self.seg_len, self.sample_rate, rng)
        if roll == 6:
            noisy = clean * 0.12
            clean_s = noisy.copy()
            return torch.from_numpy(noisy.astype(np.float32)), torch.from_numpy(clean_s.astype(np.float32)), BUCKET_TO_ID["clean_high_snr"]
        if roll % 4 == 0:
            noise = _synthesize_rpm_machinery(self.seg_len, self.sample_rate, rng)
            bucket = "machinery"
        elif roll % 4 == 1:
            noise = _synth_speech_like(self.seg_len, self.sample_rate, rng)
            bucket = "crowd"
        elif roll % 4 == 2:
            noise = rng.standard_normal(self.seg_len).astype(np.float32) * 0.15
            bucket = "vctk_demand"
        else:
            noise = synthesize_bark_bursts(self.seg_len, self.sample_rate, rng)
            bucket = "transient"
        snr_db = float(rng.uniform(-2.0, 10.0))
        noisy, clean_s = _finalize_mixture(clean, noise, snr_db, bucket, rng)
        return torch.from_numpy(noisy), torch.from_numpy(clean_s), BUCKET_TO_ID[bucket]


def write_dev_manifest_summary(dev_ds: FixedDevDataset, out_path: Path) -> None:
    counts: Dict[str, int] = {}
    for _, _, bid in dev_ds.items:
        name = ALL_BUCKET_NAMES[bid]
        counts[name] = counts.get(name, 0) + 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"total": len(dev_ds), "buckets": counts}, indent=2), encoding="utf-8")
