import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    HOP_LEN,
    N_BINS,
    N_ERB_BANDS,
    N_FFT,
    N_HIGH_BINS,
    N_LOW_BINS,
    SAMPLE_RATE,
    WIN_LEN,
)


def make_sqrt_hann_window(win_len: int = WIN_LEN, dtype: np.dtype = np.float32) -> np.ndarray:
    n = np.arange(win_len, dtype=np.float64)
    return np.sin(np.pi * (n + 0.5) / win_len).astype(dtype)


def hz_to_erb(hz: np.ndarray | float) -> np.ndarray | float:
    return 21.4 * np.log10(0.00437 * np.asarray(hz, dtype=np.float64) + 1.0)


def erb_to_hz(erb: np.ndarray | float) -> np.ndarray | float:
    return (np.power(10.0, np.asarray(erb, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def build_erb_matrices(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_low_bins: int = N_LOW_BINS,
    n_erb_bands: int = N_ERB_BANDS,
) -> tuple[np.ndarray, np.ndarray]:
    n_bins = n_fft // 2 + 1
    n_high = n_bins - n_low_bins
    f_low = n_low_bins * sample_rate / n_fft
    f_high = sample_rate / 2.0

    erb_points = np.linspace(hz_to_erb(f_low), hz_to_erb(f_high), n_erb_bands + 2)
    hz_points = erb_to_hz(erb_points)
    bin_points = hz_points * n_fft / sample_rate - n_low_bins
    bin_coords = np.arange(n_high, dtype=np.float64)

    weights = np.zeros((n_erb_bands, n_high), dtype=np.float64)
    for k in range(n_erb_bands):
        left = bin_points[k]
        center = bin_points[k + 1]
        right = bin_points[k + 2]

        left_span = max(center - left, 1e-6)
        right_span = max(right - center, 1e-6)

        if k == 0:
            rising = np.where(bin_coords <= center, 1.0, 0.0)
        else:
            rising = np.clip((bin_coords - left) / left_span, 0.0, 1.0)

        if k == n_erb_bands - 1:
            falling = np.where(bin_coords >= center, 1.0, 0.0)
        else:
            falling = np.clip((right - bin_coords) / right_span, 0.0, 1.0)

        tri = np.where(bin_coords <= center, rising, falling)
        if tri.sum() < 1e-9:
            nearest = int(np.clip(np.round(center), 0, n_high - 1))
            tri[nearest] = 1.0
        weights[k] = tri

    col_sums = weights.sum(axis=0)
    empty_cols = np.where(col_sums < 1e-9)[0]
    for c in empty_cols:
        nearest_band = int(np.argmin(np.abs(bin_points[1:-1] - c)))
        weights[nearest_band, c] = 1.0

    e_mat = weights / weights.sum(axis=1, keepdims=True)
    e_inv = weights.T / weights.sum(axis=0, keepdims=True).T
    return e_mat.astype(np.float32), e_inv.astype(np.float32)


class ERBFilterbank(nn.Module):
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        n_low_bins: int = N_LOW_BINS,
        n_erb_bands: int = N_ERB_BANDS,
    ) -> None:
        super().__init__()
        e_mat, e_inv = build_erb_matrices(sample_rate, n_fft, n_low_bins, n_erb_bands)
        self.register_buffer("E", torch.from_numpy(e_mat), persistent=True)
        self.register_buffer("E_inv", torch.from_numpy(e_inv), persistent=True)

    def analysis(self, power_high: torch.Tensor) -> torch.Tensor:
        return torch.matmul(power_high, self.E.t())

    def synthesis(self, gain_erb: torch.Tensor) -> torch.Tensor:
        return torch.matmul(gain_erb, self.E_inv.t())


def stft(
    wav: torch.Tensor,
    win_len: int = WIN_LEN,
    hop_len: int = HOP_LEN,
    n_fft: int = N_FFT,
) -> torch.Tensor:
    squeeze = wav.dim() == 1
    if squeeze:
        wav = wav.unsqueeze(0)
    batch, n_samples = wav.shape
    overlap = win_len - hop_len
    n_frames = max(1, math.ceil(n_samples / hop_len)) + 1
    pad_right = (n_frames - 1) * hop_len - n_samples
    padded = F.pad(wav, (overlap, pad_right + hop_len))
    frames = padded.unfold(dimension=-1, size=win_len, step=hop_len)
    window = torch.from_numpy(make_sqrt_hann_window(win_len)).to(
        device=wav.device, dtype=wav.dtype
    )
    windowed = frames * window
    if n_fft > win_len:
        windowed = F.pad(windowed, (0, n_fft - win_len))
    spec = torch.fft.rfft(windowed, n=n_fft, dim=-1)
    if squeeze:
        spec = spec.squeeze(0)
    return spec


def istft(
    spec: torch.Tensor,
    win_len: int = WIN_LEN,
    hop_len: int = HOP_LEN,
    n_fft: int = N_FFT,
    length: int | None = None,
) -> torch.Tensor:
    squeeze = spec.dim() == 2
    if squeeze:
        spec = spec.unsqueeze(0)
    batch, n_frames, _ = spec.shape
    time_frames = torch.fft.irfft(spec, n=n_fft, dim=-1)[..., :win_len]
    window = torch.from_numpy(make_sqrt_hann_window(win_len)).to(
        device=time_frames.device, dtype=time_frames.dtype
    )
    windowed = time_frames * window
    out_len = (n_frames - 1) * hop_len + win_len
    out = F.fold(
        windowed.transpose(1, 2),
        output_size=(1, out_len),
        kernel_size=(1, win_len),
        stride=(1, hop_len),
    ).squeeze(1).squeeze(1)
    overlap = win_len - hop_len
    out = out[:, overlap:]
    if length is not None:
        out = out[:, :length]
    if squeeze:
        out = out.squeeze(0)
    return out


class StreamingSTFT:
    def __init__(
        self,
        win_len: int = WIN_LEN,
        hop_len: int = HOP_LEN,
        n_fft: int = N_FFT,
    ) -> None:
        self.win_len = win_len
        self.hop_len = hop_len
        self.n_fft = n_fft
        self.overlap = win_len - hop_len
        self.window = make_sqrt_hann_window(win_len, dtype=np.float32)
        self.in_buf = np.zeros(self.overlap, dtype=np.float32)
        self.padded = np.zeros(n_fft, dtype=np.float32)

    def reset(self) -> None:
        self.in_buf.fill(0.0)
        self.padded.fill(0.0)

    def process_frame(self, pcm_hop: np.ndarray) -> np.ndarray:
        frame_in = np.asarray(pcm_hop, dtype=np.float32)
        if frame_in.shape != (self.hop_len,):
            raise ValueError(f"Expected frame of shape ({self.hop_len},), got {frame_in.shape}")
        self.padded[: self.overlap] = self.in_buf
        self.padded[self.overlap : self.win_len] = frame_in
        self.padded[: self.win_len] *= self.window
        self.padded[self.win_len :] = 0.0
        self.in_buf[:] = frame_in
        return np.fft.rfft(self.padded, n=self.n_fft).astype(np.complex64)


class StreamingISTFT:
    def __init__(
        self,
        win_len: int = WIN_LEN,
        hop_len: int = HOP_LEN,
        n_fft: int = N_FFT,
    ) -> None:
        self.win_len = win_len
        self.hop_len = hop_len
        self.n_fft = n_fft
        self.overlap = win_len - hop_len
        self.window = make_sqrt_hann_window(win_len, dtype=np.float32)
        self.out_buf = np.zeros(self.overlap, dtype=np.float32)

    def reset(self) -> None:
        self.out_buf.fill(0.0)

    def process_frame(self, spec: np.ndarray) -> np.ndarray:
        spec_in = np.asarray(spec, dtype=np.complex64)
        expected = self.n_fft // 2 + 1
        if spec_in.shape != (expected,):
            raise ValueError(f"Expected spectrum of shape ({expected},), got {spec_in.shape}")
        time_frame = np.fft.irfft(spec_in, n=self.n_fft)[: self.win_len].astype(np.float32)
        time_frame *= self.window
        out = self.out_buf + time_frame[: self.hop_len]
        self.out_buf[:] = time_frame[self.hop_len :]
        return out.astype(np.float32)
