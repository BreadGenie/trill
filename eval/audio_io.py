from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 48000
WB_SR = 16000


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return np.asarray(audio, dtype=np.float32)
    divisor = gcd(src_sr, dst_sr)
    up = dst_sr // divisor
    down = src_sr // divisor
    return np.asarray(resample_poly(audio.astype(np.float64), up, down), dtype=np.float32)


def load_mono_wav(path: Path, expected_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if sr != expected_sr:
        audio = resample_audio(audio, sr, expected_sr)
    return audio


def save_mono_wav(path: Path, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(str(path), clipped, sr, subtype="PCM_16")


def match_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    if len(audio) == target_len:
        return np.asarray(audio, dtype=np.float32)
    if len(audio) > target_len:
        return np.asarray(audio[:target_len], dtype=np.float32)
    return np.pad(np.asarray(audio, dtype=np.float32), (0, target_len - len(audio)))
