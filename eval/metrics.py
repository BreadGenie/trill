from __future__ import annotations

import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from pesq import pesq
from pystoi import stoi
from scipy.signal import fftconvolve

from audio_io import WB_SR, resample_audio

DNSMOS_URL = (
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
DNSMOS_FILENAME = "sig_bak_ovr.onnx"
DNSMOS_INPUT_LENGTH_SEC = 9.01
MAX_ALIGN_LAG_MS = 60.0

POLY_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
POLY_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
POLY_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


def ensure_dnsmos_model(cache_dir: Path | None = None) -> Path:
    target_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / DNSMOS_FILENAME
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    tmp_path = target_dir / f"{DNSMOS_FILENAME}.tmp"
    req = urllib.request.Request(DNSMOS_URL, headers={"User-Agent": "suite-ns-eval/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) < 100_000:
        raise RuntimeError(f"Downloaded DNSMOS model looks truncated ({len(data)} bytes).")
    tmp_path.write_bytes(data)
    tmp_path.replace(model_path)
    return model_path


class DnsmosScorer:
    def __init__(self, cache_dir: Path | None = None) -> None:
        self.model_path = ensure_dnsmos_model(cache_dir)
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def score(self, audio: np.ndarray, sample_rate: int) -> dict[str, float]:
        audio_16k = resample_audio(audio, sample_rate, WB_SR).astype(np.float32)
        if len(audio_16k) == 0:
            return {"sig": float("nan"), "bak": float("nan"), "ovrl": float("nan")}

        len_samples = int(DNSMOS_INPUT_LENGTH_SEC * WB_SR)
        while len(audio_16k) < len_samples:
            audio_16k = np.concatenate([audio_16k, audio_16k])

        num_hops = max(1, int(np.floor(len(audio_16k) / WB_SR) - DNSMOS_INPUT_LENGTH_SEC) + 1)
        sig_scores: list[float] = []
        bak_scores: list[float] = []
        ovr_scores: list[float] = []

        for idx in range(num_hops):
            start = idx * WB_SR
            seg = audio_16k[start : start + len_samples]
            if len(seg) < len_samples:
                continue
            outputs = self.session.run(None, {self.input_name: seg[np.newaxis, :]})[0][0]
            sig_raw, bak_raw, ovr_raw = float(outputs[0]), float(outputs[1]), float(outputs[2])
            sig_scores.append(float(POLY_SIG(sig_raw)))
            bak_scores.append(float(POLY_BAK(bak_raw)))
            ovr_scores.append(float(POLY_OVR(ovr_raw)))

        return {
            "sig": float(np.mean(sig_scores)),
            "bak": float(np.mean(bak_scores)),
            "ovrl": float(np.mean(ovr_scores)),
        }


def find_best_lag(ref: np.ndarray, est: np.ndarray, sample_rate: int, max_lag_ms: float = MAX_ALIGN_LAG_MS) -> int:
    n = min(len(ref), len(est))
    if n == 0:
        return 0
    r = np.asarray(ref[:n], dtype=np.float64)
    e = np.asarray(est[:n], dtype=np.float64)
    r = r - np.mean(r)
    e = e - np.mean(e)
    if np.linalg.norm(r) < 1e-8 or np.linalg.norm(e) < 1e-8:
        return 0
    max_lag = min(int(round(sample_rate * max_lag_ms / 1000.0)), n // 4)
    if max_lag <= 0:
        return 0
    corr = fftconvolve(e, r[::-1], mode="full")
    center = n - 1
    window = corr[center - max_lag : center + max_lag + 1]
    return int(np.argmax(window) - max_lag)


def apply_lag_alignment(ref: np.ndarray, est: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(ref), len(est))
    if lag > 0:
        return ref[: n - lag], est[lag:n]
    if lag < 0:
        shift = -lag
        return ref[shift:n], est[: n - shift]
    return ref[:n], est[:n]


def compute_si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    if n == 0:
        return float("nan")
    s = np.asarray(ref[:n], dtype=np.float64)
    x = np.asarray(est[:n], dtype=np.float64)
    s = s - np.mean(s)
    x = x - np.mean(x)
    s_energy = float(np.dot(s, s))
    if s_energy < 1e-12:
        return float("nan")
    alpha = float(np.dot(x, s)) / s_energy
    s_target = alpha * s
    e_noise = x - s_target
    target_power = float(np.dot(s_target, s_target))
    noise_power = float(np.dot(e_noise, e_noise))
    return float(10.0 * np.log10((target_power + 1e-12) / (noise_power + 1e-12)))


def compute_wb_pesq(ref_16k: np.ndarray, est_16k: np.ndarray) -> float | None:
    try:
        return float(pesq(WB_SR, ref_16k.astype(np.float32), est_16k.astype(np.float32), "wb"))
    except Exception:
        return None


def compute_stoi(ref_16k: np.ndarray, est_16k: np.ndarray) -> float | None:
    try:
        val = float(stoi(ref_16k.astype(np.float64), est_16k.astype(np.float64), WB_SR, extended=False))
        return val if np.isfinite(val) else None
    except Exception:
        return None


@dataclass
class ClipMetrics:
    clip: str
    duration_sec: float
    elapsed_sec: float
    rtf: float
    lag_ms: float
    dnsmos_sig: float
    dnsmos_bak: float
    dnsmos_ovrl: float
    wb_pesq: float | None
    stoi: float | None
    si_sdr_48k: float
    si_sdr_16k: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_clip(
    clip_name: str,
    clean_audio: np.ndarray,
    est_audio: np.ndarray,
    sample_rate: int,
    elapsed_sec: float,
    dnsmos_scorer: DnsmosScorer,
) -> ClipMetrics:
    duration_sec = len(clean_audio) / float(sample_rate)
    rtf = elapsed_sec / duration_sec if duration_sec > 0 else 0.0

    dnsmos = dnsmos_scorer.score(est_audio, sample_rate)

    lag_48k = find_best_lag(clean_audio, est_audio, sample_rate)
    lag_ms = 1000.0 * lag_48k / float(sample_rate)
    ref_48k_al, est_48k_al = apply_lag_alignment(clean_audio, est_audio, lag_48k)
    si_sdr_48k = compute_si_sdr(ref_48k_al, est_48k_al)

    ref_16k = resample_audio(clean_audio, sample_rate, WB_SR)
    est_16k = resample_audio(est_audio, sample_rate, WB_SR)
    lag_16k = int(round(lag_48k * WB_SR / float(sample_rate)))
    ref_16k_al, est_16k_al = apply_lag_alignment(ref_16k, est_16k, lag_16k)

    si_sdr_16k = compute_si_sdr(ref_16k_al, est_16k_al)
    wb_pesq_val = compute_wb_pesq(ref_16k_al, est_16k_al)
    stoi_val = compute_stoi(ref_16k_al, est_16k_al)

    return ClipMetrics(
        clip=clip_name,
        duration_sec=duration_sec,
        elapsed_sec=elapsed_sec,
        rtf=rtf,
        lag_ms=lag_ms,
        dnsmos_sig=dnsmos["sig"],
        dnsmos_bak=dnsmos["bak"],
        dnsmos_ovrl=dnsmos["ovrl"],
        wb_pesq=wb_pesq_val,
        stoi=stoi_val,
        si_sdr_48k=si_sdr_48k,
        si_sdr_16k=si_sdr_16k,
    )


def _mean_defined(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return float(np.mean(clean))


def aggregate_metrics(clips: list[ClipMetrics]) -> dict[str, Any]:
    total_duration = sum(c.duration_sec for c in clips)
    total_elapsed = sum(c.elapsed_sec for c in clips)
    total_rtf = total_elapsed / total_duration if total_duration > 0 else 0.0
    return {
        "num_clips": len(clips),
        "total_duration_sec": total_duration,
        "total_elapsed_sec": total_elapsed,
        "rtf": total_rtf,
        "mean_clip_rtf": _mean_defined([c.rtf for c in clips]),
        "lag_ms": _mean_defined([c.lag_ms for c in clips]),
        "dnsmos_sig": _mean_defined([c.dnsmos_sig for c in clips]),
        "dnsmos_bak": _mean_defined([c.dnsmos_bak for c in clips]),
        "dnsmos_ovrl": _mean_defined([c.dnsmos_ovrl for c in clips]),
        "wb_pesq": _mean_defined([c.wb_pesq for c in clips]),
        "stoi": _mean_defined([c.stoi for c in clips]),
        "si_sdr_48k": _mean_defined([c.si_sdr_48k for c in clips]),
        "si_sdr_16k": _mean_defined([c.si_sdr_16k for c in clips]),
    }
