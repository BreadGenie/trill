import math
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

SAMPLE_RATE = 48000
FFT_SIZE = 960
HOP_SIZE = 480
FREQ_BINS = FFT_SIZE // 2 + 1
NB_ERB = 32
NB_DF = 96
MIN_NB_ERB_FREQS = 2
DF_ORDER = 5
DF_LOOKAHEAD = 2
CONV_LOOKAHEAD = 2
NORM_TAU = 1.0
LSNR_MIN = -15.0
LSNR_MAX = 35.0
MEAN_NORM_INIT = (-60.0, -90.0)
UNIT_NORM_INIT = (0.001, 0.0001)
WNORM = 1.0 / (float(FFT_SIZE * FFT_SIZE) / float(2 * HOP_SIZE))


def _maybe_jit_script(fn: Callable) -> Callable:
    script = getattr(torch.jit, "script", None)
    if script is None:
        return fn
    try:
        return script(fn)
    except Exception:
        return fn


def calc_norm_alpha(sr: int = SAMPLE_RATE, hop_size: int = HOP_SIZE, tau: float = NORM_TAU) -> float:
    dt = float(hop_size) / float(sr)
    alpha = math.exp(-dt / float(tau))
    a = 1.0
    precision = 3
    while a >= 1.0:
        scale = float(10 ** precision)
        a = round(alpha * scale) / scale
        precision += 1
    return float(a)


def _freq2erb(freq_hz: float) -> float:
    return float(np.float32(9.265) * np.log1p(np.float32(freq_hz) / np.float32(24.7 * 9.265)))


def _erb2freq(n_erb: float) -> float:
    return float(np.float32(24.7 * 9.265) * (np.exp(np.float32(n_erb) / np.float32(9.265)) - np.float32(1.0)))


def erb_widths(
    sr: int = SAMPLE_RATE,
    fft_size: int = FFT_SIZE,
    nb_bands: int = NB_ERB,
    min_nb_freqs: int = MIN_NB_ERB_FREQS,
) -> np.ndarray:
    nyq_freq = sr // 2
    freq_width = np.float32(sr) / np.float32(fft_size)
    erb_low = np.float32(_freq2erb(0.0))
    erb_high = np.float32(_freq2erb(float(nyq_freq)))
    step = (erb_high - erb_low) / np.float32(nb_bands)
    erb = np.zeros(nb_bands, dtype=np.int64)
    prev_freq = 0
    freq_over = 0
    for i in range(1, nb_bands + 1):
        f = np.float32(_erb2freq(float(erb_low + np.float32(i) * step)))
        fb = int(np.rint(float(f / freq_width)))
        nb_freqs = fb - prev_freq - freq_over
        if nb_freqs < min_nb_freqs:
            freq_over = min_nb_freqs - nb_freqs
            nb_freqs = min_nb_freqs
        else:
            freq_over = 0
        erb[i - 1] = nb_freqs
        prev_freq = fb
    erb[nb_bands - 1] += 1
    too_large = int(erb.sum()) - (fft_size // 2 + 1)
    if too_large > 0:
        erb[nb_bands - 1] -= too_large
    if int(erb.sum()) != fft_size // 2 + 1:
        raise ValueError(f"ERB band widths sum to {int(erb.sum())}, expected {fft_size // 2 + 1}")
    return erb


def build_erb_fb(
    widths: np.ndarray,
    normalized: bool = True,
    inverse: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    n_freqs = int(np.sum(widths))
    nb_bands = len(widths)
    fb = torch.zeros((n_freqs, nb_bands), dtype=dtype, device=device)
    cursor = 0
    for i, w in enumerate(widths.tolist()):
        fb[cursor : cursor + int(w), i] = 1.0
        cursor += int(w)
    if inverse:
        fb = fb.t().contiguous()
        if not normalized:
            fb = fb / fb.sum(dim=1, keepdim=True)
    elif normalized:
        fb = fb / fb.sum(dim=0, keepdim=True)
    return fb


def vorbis_window(
    fft_size: int = FFT_SIZE,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    half = float(fft_size // 2)
    idx = np.arange(fft_size, dtype=np.float64)
    inner = np.sin(0.5 * np.pi * (idx + 0.5) / half)
    win = np.sin(0.5 * np.pi * inner * inner).astype(np.float32)
    return torch.from_numpy(win).to(device=device, dtype=dtype)


@_maybe_jit_script
def _erb_norm_loop(erb_db: Tensor, init_state: Tensor, alpha: float) -> Tensor:
    t_len = erb_db.shape[1]
    state = init_state.expand(erb_db.shape[0], erb_db.shape[2]).clone()
    out = torch.empty_like(erb_db)
    one_minus_alpha = 1.0 - alpha
    for t in range(t_len):
        x = erb_db[:, t, :]
        state = x * one_minus_alpha + state * alpha
        out[:, t, :] = (x - state) * (1.0 / 40.0)
    return out


@_maybe_jit_script
def _unit_norm_loop(spec_ri: Tensor, init_state: Tensor, alpha: float) -> Tensor:
    t_len = spec_ri.shape[1]
    state = init_state.expand(spec_ri.shape[0], spec_ri.shape[2]).clone()
    out = torch.empty_like(spec_ri)
    one_minus_alpha = 1.0 - alpha
    for t in range(t_len):
        x = spec_ri[:, t, :, :]
        mag = torch.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1] + 1e-24)
        state = mag * one_minus_alpha + state * alpha
        denom = torch.sqrt(state).clamp_min(1e-12)
        out[:, t, :, :] = x / denom.unsqueeze(-1)
    return out


def erb_norm(
    erb_db: Tensor,
    alpha: float = 0.99,
    init_range: Tuple[float, float] = MEAN_NORM_INIT,
) -> Tensor:
    x = erb_db.float()
    nb_erb = x.shape[-1]
    init_state = torch.linspace(init_range[0], init_range[1], nb_erb, device=x.device, dtype=torch.float32).unsqueeze(0)
    return _erb_norm_loop(x, init_state, float(alpha))


def unit_norm(
    spec_ri: Tensor,
    alpha: float = 0.99,
    init_range: Tuple[float, float] = UNIT_NORM_INIT,
) -> Tensor:
    x = spec_ri.float()
    nb_df = x.shape[-2]
    init_state = torch.linspace(init_range[0], init_range[1], nb_df, device=x.device, dtype=torch.float32).unsqueeze(0)
    return _unit_norm_loop(x, init_state, float(alpha))


def df3_stft(
    wav: Tensor,
    window: Tensor | None = None,
    fft_size: int = FFT_SIZE,
    hop_size: int = HOP_SIZE,
    pad_front: int = 0,
    pad_back: int = 0,
) -> Tensor:
    squeeze = wav.ndim == 1
    x = wav.unsqueeze(0) if squeeze else wav
    x = x.float()
    if window is None:
        win = vorbis_window(fft_size, dtype=torch.float32, device=x.device)
    else:
        win = window.to(device=x.device, dtype=torch.float32)
    left = pad_front
    right = pad_back
    if left > 0 or right > 0:
        x = F.pad(x, (left, right))
    rem = (x.shape[-1] - fft_size) % hop_size
    if x.shape[-1] < fft_size:
        x = F.pad(x, (0, fft_size - x.shape[-1]))
    elif rem != 0:
        x = F.pad(x, (0, hop_size - rem))
    spec_c = torch.stft(
        x,
        n_fft=fft_size,
        hop_length=hop_size,
        win_length=fft_size,
        window=win,
        center=False,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    wnorm = 1.0 / (float(fft_size * fft_size) / float(2 * hop_size))
    spec_c = spec_c.transpose(1, 2).contiguous() * wnorm
    return spec_c.squeeze(0) if squeeze else spec_c


def df3_stft_streaming_compat(
    wav: Tensor,
    window: Tensor | None = None,
    fft_size: int = FFT_SIZE,
    hop_size: int = HOP_SIZE,
    extra_frames: int = 0,
) -> Tuple[Tensor, int]:
    squeeze = wav.ndim == 1
    x = wav.unsqueeze(0) if squeeze else wav
    orig_len = int(x.shape[-1])
    pad_front = fft_size - hop_size
    n_hops = int(math.ceil(orig_len / float(hop_size))) + extra_frames
    target_len = n_hops * hop_size
    pad_back = max(0, target_len - orig_len)
    spec = df3_stft(x, window=window, fft_size=fft_size, hop_size=hop_size, pad_front=pad_front, pad_back=pad_back)
    return (spec.squeeze(0) if squeeze else spec), orig_len


def df3_istft(
    spec_c: Tensor,
    window: Tensor | None = None,
    fft_size: int = FFT_SIZE,
    hop_size: int = HOP_SIZE,
    length: int | None = None,
    trim_front: int = 0,
) -> Tensor:
    squeeze = spec_c.ndim == 2
    s = spec_c.unsqueeze(0) if squeeze else spec_c
    s = s.to(dtype=torch.complex64)
    if window is None:
        win = vorbis_window(fft_size, dtype=torch.float32, device=s.device)
    else:
        win = window.to(device=s.device, dtype=torch.float32)
    b, t_len, _ = s.shape
    frames = torch.fft.irfft(s, n=fft_size, dim=-1) * float(fft_size)
    frames = frames * win.view(1, 1, fft_size)
    out_len = (t_len - 1) * hop_size + fft_size
    folded = F.fold(
        frames.transpose(1, 2).contiguous(),
        output_size=(1, out_len),
        kernel_size=(1, fft_size),
        stride=(1, hop_size),
    )
    wav = folded.view(b, out_len)
    if trim_front > 0:
        wav = wav[:, trim_front:]
    if length is not None:
        if wav.shape[-1] >= length:
            wav = wav[:, :length]
        else:
            wav = F.pad(wav, (0, length - wav.shape[-1]))
    return wav.squeeze(0) if squeeze else wav


def compute_df3_features(
    spec_c: Tensor,
    erb_fb: Tensor,
    nb_df: int = NB_DF,
    alpha: float = 0.99,
) -> Tuple[Tensor, Tensor]:
    spec_f = spec_c.to(dtype=torch.complex64)
    power = spec_f.real * spec_f.real + spec_f.imag * spec_f.imag
    erb_energy = torch.matmul(power, erb_fb.to(device=power.device, dtype=torch.float32))
    erb_db = torch.log10(erb_energy + 1e-10) * 10.0
    feat_erb = erb_norm(erb_db, alpha=alpha, init_range=MEAN_NORM_INIT)
    spec_df_ri = torch.view_as_real(spec_f[..., :nb_df].contiguous())
    feat_spec = unit_norm(spec_df_ri, alpha=alpha, init_range=UNIT_NORM_INIT)
    return feat_erb.unsqueeze(1), feat_spec.unsqueeze(1)
