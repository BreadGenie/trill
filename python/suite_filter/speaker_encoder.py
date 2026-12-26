from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .df3_dsp import FFT_SIZE, HOP_SIZE, SAMPLE_RATE, vorbis_window

SPK_EMB_DIM = 128
SPK_N_MELS = 64
SPK_FMIN = 50.0
SPK_FMAX = 8000.0

MAGIC_SPKE = b"SPKE"
SPKE_VERSION = 1
HEADER_SIZE = 64
ALIGN_BYTES = 16
DTYPE_FP32 = 0
DTYPE_FP16 = 1


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_fb(
    sr: int = SAMPLE_RATE,
    fft_size: int = FFT_SIZE,
    n_mels: int = SPK_N_MELS,
    fmin: float = SPK_FMIN,
    fmax: float = SPK_FMAX,
) -> Tensor:
    """Deterministic Slaney-normalized triangular mel filterbank [freq_bins, n_mels]."""
    freq_bins = fft_size // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, freq_bins, dtype=np.float64)
    m_min = _hz_to_mel(np.array([fmin]))[0]
    m_max = _hz_to_mel(np.array([fmax]))[0]
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz(m_pts)

    fb = np.zeros((freq_bins, n_mels), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-12)
        down = (f_r - freqs) / max(f_r - f_c, 1e-12)
        w = np.maximum(0.0, np.minimum(up, down))
        norm = max(w.sum(), 1e-12)
        fb[:, m] = w / norm
    return torch.from_numpy(fb.astype(np.float32))


def compute_log_mel_cmn(
    wav: Tensor,
    window: Tensor,
    mel_fb: Tensor,
    fft_size: int = FFT_SIZE,
    hop_size: int = HOP_SIZE,
) -> Tensor:
    """Compute speech-weighted CMN 64-band log-mel features [B, 64, T] from 48 kHz PCM."""
    squeeze = wav.ndim == 1
    x = wav.unsqueeze(0) if squeeze else wav
    x = x.float()
    if x.shape[-1] < fft_size:
        x = F.pad(x, (0, fft_size - x.shape[-1]))
    # Uncentered causal-style framing matching Rust STFT frames cleanly
    frames = x.unfold(dimension=-1, size=fft_size, step=hop_size)  # (B, T, FFT)
    win = window.to(device=x.device, dtype=torch.float32)
    spec = torch.fft.rfft(frames * win, n=fft_size)
    power = spec.real * spec.real + spec.imag * spec.imag  # (B, T, F)
    fb = mel_fb.to(device=x.device, dtype=torch.float32)
    mel_e = torch.matmul(power, fb)  # (B, T, M)
    log_mel = torch.log(mel_e + 1e-8)

    # Energy-weighted CMN across active speech frames to remove mic EQ/gain bias
    frame_e = log_mel.mean(dim=-1, keepdim=True)  # (B, T, 1)
    peak_e = frame_e.amax(dim=1, keepdim=True)
    w = torch.sigmoid((frame_e - (peak_e - 6.0)) * 2.0)  # active within ~26 dB of peak
    w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-4)
    mean = (log_mel * w).sum(dim=1, keepdim=True) / w_sum
    feats = (log_mel - mean).clamp(-10.0, 10.0).transpose(1, 2).contiguous()  # (B, M, T)
    return feats.squeeze(0) if squeeze else feats


class SEDSResBlock1d(nn.Module):
    """Dilated depthwise-separable 1D residual block with Squeeze-Excitation."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, se_dim: int = 32):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.SiLU()
        self.se1 = nn.Linear(channels, se_dim)
        self.se2 = nn.Linear(se_dim, channels)

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.bn(self.pw(self.dw(x))))
        s = h.mean(dim=-1)
        s = torch.sigmoid(self.se2(self.act(self.se1(s)))).unsqueeze(-1)
        return x + h * s


class TrillSpeakerEncoder(nn.Module):
    """Lightweight (~310k params, ~340 KB gz) 48 kHz speaker embedding encoder (128-d L2-norm)."""

    def __init__(
        self,
        n_mels: int = SPK_N_MELS,
        channels: int = 128,
        mfa_dim: int = 256,
        asp_dim: int = 64,
        emb_dim: int = SPK_EMB_DIM,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.channels = channels
        self.mfa_dim = mfa_dim
        self.asp_dim = asp_dim
        self.emb_dim = emb_dim

        self.register_buffer("window", vorbis_window(FFT_SIZE), persistent=False)
        self.register_buffer("mel_fb", build_mel_fb(SAMPLE_RATE, FFT_SIZE, n_mels), persistent=False)

        self.stem_conv = nn.Conv1d(n_mels, channels, kernel_size=5, padding=2, bias=False)
        self.stem_bn = nn.BatchNorm1d(channels)
        self.act = nn.SiLU()

        self.block1 = SEDSResBlock1d(channels, kernel_size=3, dilation=1, se_dim=32)
        self.block2 = SEDSResBlock1d(channels, kernel_size=3, dilation=2, se_dim=32)
        self.block3 = SEDSResBlock1d(channels, kernel_size=3, dilation=3, se_dim=32)

        self.mfa_conv = nn.Conv1d(channels * 3, mfa_dim, kernel_size=1, bias=False)
        self.mfa_bn = nn.BatchNorm1d(mfa_dim)

        self.asp_conv1 = nn.Conv1d(mfa_dim, asp_dim, kernel_size=1)
        self.asp_conv2 = nn.Conv1d(asp_dim, mfa_dim, kernel_size=1)

        self.fc = nn.Linear(mfa_dim * 2, emb_dim)

    def forward_features(self, feats: Tensor) -> Tensor:
        """feats: [B, 64, T] -> L2-normalized speaker embedding [B, 128]."""
        h0 = self.act(self.stem_bn(self.stem_conv(feats)))
        b1 = self.block1(h0)
        b2 = self.block2(b1)
        b3 = self.block3(b2)
        mfa = self.act(self.mfa_bn(self.mfa_conv(torch.cat([b1, b2, b3], dim=1))))

        # Attentive statistics pooling
        att_logits = self.asp_conv2(torch.tanh(self.asp_conv1(mfa)))
        att = F.softmax(att_logits, dim=-1)
        mean = (mfa * att).sum(dim=-1)
        var = ((mfa - mean.unsqueeze(-1)) ** 2 * att).sum(dim=-1).clamp_min(1e-6)
        std = torch.sqrt(var)
        pooled = torch.cat([mean, std], dim=-1)
        emb = self.fc(pooled)
        return F.normalize(emb, p=2, dim=-1, eps=1e-8)

    def forward(self, wav: Tensor) -> Tensor:
        squeeze = wav.ndim == 1
        x = wav.unsqueeze(0) if squeeze else wav
        feats = compute_log_mel_cmn(x, self.window, self.mel_fb)
        emb = self.forward_features(feats)
        return emb.squeeze(0) if squeeze else emb


class AAMSoftmaxLoss(nn.Module):
    """Additive Angular Margin (ArcFace) speaker verification loss."""

    def __init__(self, emb_dim: int, num_speakers: int, scale: float = 30.0, margin: float = 0.20):
        super().__init__()
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(torch.empty(num_speakers, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: Tensor, labels: Tensor) -> Tensor:
        w = F.normalize(self.weight, p=2, dim=-1, eps=1e-8)
        cosine = F.linear(emb, w).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt((1.0 - cosine * cosine).clamp_min(1e-9))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=w.shape[0]).to(dtype=cosine.dtype)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return F.cross_entropy(logits, labels)


def _fold_conv1d_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[Tensor, Tensor]:
    eps = float(bn.eps)
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(var + eps)
    w = conv.weight.detach().float() * scale.view(-1, 1, 1)
    if conv.bias is not None:
        b = (conv.bias.detach().float() - mean) * scale + beta
    else:
        b = beta - mean * scale
    return w.contiguous(), b.contiguous()


SPKE_TENSOR_SPECS: List[Tuple[str, Tuple[int, ...], int]] = [
    ("stem.w", (128, 64, 5), DTYPE_FP16),
    ("stem.b", (128,), DTYPE_FP32),
    ("b1.dw", (128, 1, 3), DTYPE_FP16),
    ("b1.pw", (128, 128, 1), DTYPE_FP16),
    ("b1.b", (128,), DTYPE_FP32),
    ("b1.se1.w", (32, 128), DTYPE_FP16),
    ("b1.se1.b", (32,), DTYPE_FP32),
    ("b1.se2.w", (128, 32), DTYPE_FP16),
    ("b1.se2.b", (128,), DTYPE_FP32),
    ("b2.dw", (128, 1, 3), DTYPE_FP16),
    ("b2.pw", (128, 128, 1), DTYPE_FP16),
    ("b2.b", (128,), DTYPE_FP32),
    ("b2.se1.w", (32, 128), DTYPE_FP16),
    ("b2.se1.b", (32,), DTYPE_FP32),
    ("b2.se2.w", (128, 32), DTYPE_FP16),
    ("b2.se2.b", (128,), DTYPE_FP32),
    ("b3.dw", (128, 1, 3), DTYPE_FP16),
    ("b3.pw", (128, 128, 1), DTYPE_FP16),
    ("b3.b", (128,), DTYPE_FP32),
    ("b3.se1.w", (32, 128), DTYPE_FP16),
    ("b3.se1.b", (32,), DTYPE_FP32),
    ("b3.se2.w", (128, 32), DTYPE_FP16),
    ("b3.se2.b", (128,), DTYPE_FP32),
    ("mfa.w", (256, 384, 1), DTYPE_FP16),
    ("mfa.b", (256,), DTYPE_FP32),
    ("asp1.w", (64, 256, 1), DTYPE_FP16),
    ("asp1.b", (64,), DTYPE_FP32),
    ("asp2.w", (256, 64, 1), DTYPE_FP16),
    ("asp2.b", (256,), DTYPE_FP32),
    ("fc.w", (128, 512), DTYPE_FP16),
    ("fc.b", (128,), DTYPE_FP32),
]


def extract_fused_spkenc_params(model: TrillSpeakerEncoder) -> Dict[str, Tensor]:
    p: Dict[str, Tensor] = {}
    p["stem.w"], p["stem.b"] = _fold_conv1d_bn(model.stem_conv, model.stem_bn)
    for idx, blk in enumerate((model.block1, model.block2, model.block3), start=1):
        p[f"b{idx}.dw"] = blk.dw.weight.detach().float().contiguous()
        p[f"b{idx}.pw"], p[f"b{idx}.b"] = _fold_conv1d_bn(blk.pw, blk.bn)
        p[f"b{idx}.se1.w"] = blk.se1.weight.detach().float().contiguous()
        p[f"b{idx}.se1.b"] = blk.se1.bias.detach().float().contiguous()
        p[f"b{idx}.se2.w"] = blk.se2.weight.detach().float().contiguous()
        p[f"b{idx}.se2.b"] = blk.se2.bias.detach().float().contiguous()
    p["mfa.w"], p["mfa.b"] = _fold_conv1d_bn(model.mfa_conv, model.mfa_bn)
    p["asp1.w"] = model.asp_conv1.weight.detach().float().contiguous()
    p["asp1.b"] = model.asp_conv1.bias.detach().float().contiguous()
    p["asp2.w"] = model.asp_conv2.weight.detach().float().contiguous()
    p["asp2.b"] = model.asp_conv2.bias.detach().float().contiguous()
    p["fc.w"] = model.fc.weight.detach().float().contiguous()
    p["fc.b"] = model.fc.bias.detach().float().contiguous()
    return p


def export_speaker_encoder(
    model: TrillSpeakerEncoder,
    out_bin: Path,
    out_json: Path | None = None,
) -> Dict[str, object]:
    model.eval()
    fused = extract_fused_spkenc_params(model)
    buf = bytearray(HEADER_SIZE)
    manifest: List[Dict[str, object]] = []

    def _align() -> None:
        rem = len(buf) % ALIGN_BYTES
        if rem:
            buf.extend(b"\x00" * (ALIGN_BYTES - rem))

    for name, expected_shape, dtype_id in SPKE_TENSOR_SPECS:
        t = fused[name].detach().cpu().float().contiguous()
        if tuple(t.shape) != expected_shape:
            raise ValueError(f"SpkEnc tensor {name} shape mismatch: {tuple(t.shape)} != {expected_shape}")
        arr = t.numpy()
        _align()
        offset = len(buf)
        if dtype_id == DTYPE_FP32:
            raw = arr.astype("<f4").tobytes()
        elif dtype_id == DTYPE_FP16:
            raw = arr.astype("<f2").tobytes()
        else:
            raise ValueError(f"Unsupported dtype {dtype_id}")
        buf.extend(raw)
        manifest.append(
            {
                "name": name,
                "shape": list(expected_shape),
                "dtype": "fp32" if dtype_id == DTYPE_FP32 else "fp16",
                "offset": offset,
                "nbytes": len(raw),
            }
        )

    _align()
    header = struct.pack(
        "<4sIIIIIIIIIIff12x",
        MAGIC_SPKE,
        SPKE_VERSION,
        0,  # flags
        SAMPLE_RATE,
        FFT_SIZE,
        HOP_SIZE,
        SPK_N_MELS,
        model.channels,
        model.mfa_dim,
        model.emb_dim,
        len(SPKE_TENSOR_SPECS),
        SPK_FMIN,
        SPK_FMAX,
    )
    assert len(header) == HEADER_SIZE
    buf[:HEADER_SIZE] = header

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(bytes(buf))
    gz_bytes = len(gzip.compress(bytes(buf), compresslevel=9))
    summary = {
        "format": "SPKE",
        "version": SPKE_VERSION,
        "raw_bytes": len(buf),
        "gzip_bytes": gz_bytes,
        "tensor_count": len(SPKE_TENSOR_SPECS),
        "tensors": manifest,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))
    return summary


def load_speaker_encoder_fused(bin_path: Path) -> Dict[str, Tensor]:
    data = bin_path.read_bytes()
    magic, version, flags, sr, fft_size, hop, n_mels, ch, mfa, emb_dim, n_tensors, fmin, fmax = struct.unpack_from(
        "<4sIIIIIIIIIIff", data, 0
    )
    if magic != MAGIC_SPKE or version != SPKE_VERSION:
        raise ValueError(f"Invalid SPKE header: magic={magic!r}, version={version}")
    if n_tensors != len(SPKE_TENSOR_SPECS):
        raise ValueError(f"Expected {len(SPKE_TENSOR_SPECS)} tensors, got {n_tensors}")

    pos = HEADER_SIZE
    params: Dict[str, Tensor] = {}
    for name, shape, dtype_id in SPKE_TENSOR_SPECS:
        rem = pos % ALIGN_BYTES
        if rem:
            pos += ALIGN_BYTES - rem
        numel = int(np.prod(shape))
        if dtype_id == DTYPE_FP32:
            nbytes = numel * 4
            arr = np.frombuffer(data, dtype="<f4", count=numel, offset=pos).copy().reshape(shape)
        else:
            nbytes = numel * 2
            arr = np.frombuffer(data, dtype="<f2", count=numel, offset=pos).astype(np.float32).reshape(shape)
        pos += nbytes
        params[name] = torch.from_numpy(arr)
    return params


@torch.no_grad()
def run_speaker_encoder_fused(params: Dict[str, Tensor], wav: Tensor) -> Tensor:
    """Reference fused inference matching the exact SPKE binary weights (Rust parity reference)."""
    win = vorbis_window(FFT_SIZE)
    fb = build_mel_fb(SAMPLE_RATE, FFT_SIZE, SPK_N_MELS)
    squeeze = wav.ndim == 1
    x = wav.unsqueeze(0) if squeeze else wav
    feats = compute_log_mel_cmn(x.float(), win, fb)  # (B, 64, T)

    h = F.silu(F.conv1d(feats, params["stem.w"], params["stem.b"], padding=2))
    outs = []
    for idx, dil in ((1, 1), (2, 2), (3, 3)):
        r = F.conv1d(h, params[f"b{idx}.dw"], padding=dil, dilation=dil, groups=128)
        r = F.silu(F.conv1d(r, params[f"b{idx}.pw"], params[f"b{idx}.b"]))
        s = r.mean(dim=-1)
        s = torch.sigmoid(F.linear(F.silu(F.linear(s, params[f"b{idx}.se1.w"], params[f"b{idx}.se1.b"])), params[f"b{idx}.se2.w"], params[f"b{idx}.se2.b"])).unsqueeze(-1)
        h = h + r * s
        outs.append(h)

    mfa = F.silu(F.conv1d(torch.cat(outs, dim=1), params["mfa.w"], params["mfa.b"]))
    att = F.softmax(
        F.conv1d(torch.tanh(F.conv1d(mfa, params["asp1.w"], params["asp1.b"])), params["asp2.w"], params["asp2.b"]),
        dim=-1,
    )
    mean = (mfa * att).sum(dim=-1)
    std = torch.sqrt(((mfa - mean.unsqueeze(-1)) ** 2 * att).sum(dim=-1).clamp_min(1e-6))
    emb = F.linear(torch.cat([mean, std], dim=-1), params["fc.w"], params["fc.b"])
    emb = F.normalize(emb, p=2, dim=-1, eps=1e-8)
    return emb.squeeze(0) if squeeze else emb
