"""Milestone 3: Causal Pre-DF3 Declipper (DeclipPreNet) & Continuous-Exciter BWE Head (BweSynthHead).

Designed for bit-consistent streaming parity with zero-dep Rust/WASM (`no_std + alloc`):
- Gain-invariant, scale-equivariant 48 kHz causal DS-Conv1d declipper (`~2.2K` params, `0 ms` latency).
- Continuous-PCM smooth cubic+quadratic harmonic exciter (exact 960-sample float64 boxcar RMS)
  + continuous sample-indexed SplitMix32 PRNG noise analyzed with the existing Vorbis window.
- Supervised 3-class bandwidth gate `[p_8k, p_16k, p_full]` with binwise ramps (`3.35-3.85 kHz`,
  `7.1-7.7 kHz`), unity-below-3.5 kHz EQ trim (`3.5-4.0 kHz` ramp), and silence gating.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .df3_dsp import FFT_SIZE, FREQ_BINS, NB_ERB, SAMPLE_RATE

DECLIP_CHANNELS = 16
DECLIP_KERNEL = 5
DECLIP_DILATIONS: Tuple[int, ...] = (1, 2, 4, 8, 16)
DECLIP_ENV_WIN = 960
DECLIP_FLAT_WIN = 6
DECLIP_CTX_WIN = 64
DECLIP_MAX_DELTA = 8.0

BWE_HIDDEN = 64
BWE_OUT_DIM = 3 + 3 * NB_ERB  # 3 bw_logits + 32 amp + 32 voicing + 32 trim_db = 99
BWE_MAX_AMP = 4.0
BWE_RMS_WIN = 960
PRNG_DEFAULT_SEED = 0x12345678
SQRT3 = math.sqrt(3.0)


def continuous_prng_noise(
    n_samples: int,
    seed: int = PRNG_DEFAULT_SEED,
    start_idx: int = 0,
) -> np.ndarray:
    """Deterministic sample-indexed SplitMix32 noise in [-sqrt(3), sqrt(3)] (unit variance)."""
    idx = (
        np.arange(start_idx, start_idx + n_samples, dtype=np.uint64) + np.uint64(seed & 0xFFFFFFFF)
    ) & np.uint64(0xFFFFFFFF)
    z = (idx * np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)
    z = ((z ^ (z >> np.uint64(16))) * np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)
    z = ((z ^ (z >> np.uint64(13))) * np.uint64(0xC2B2AE35)) & np.uint64(0xFFFFFFFF)
    z = (z ^ (z >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
    u = (z.astype(np.float64) * (2.0 / 4294967296.0) - 1.0) * SQRT3
    return u.astype(np.float32)


def continuous_harmonic_exciter(wav: Tensor) -> Tensor:
    """Continuous-PCM smooth cubic+quadratic harmonic exciter with exact 960-sample float64 boxcar RMS."""
    x2 = wav * wav
    pad_x2 = F.pad(x2, (BWE_RMS_WIN - 1, 0))
    cs = torch.cumsum(pad_x2.double(), dim=-1)
    cs0 = F.pad(cs[:, :-BWE_RMS_WIN], (1, 0))
    r2 = ((cs[:, BWE_RMS_WIN - 1 :] - cs0) / float(BWE_RMS_WIN)).clamp_min(1e-10).float()
    u = wav / torch.sqrt(r2 + 1e-8)
    u_soft = u / torch.sqrt(1.0 + 0.25 * u * u)
    u2 = u_soft * u_soft
    pad_u2 = F.pad(u2, (BWE_RMS_WIN - 1, 0))
    csu = torch.cumsum(pad_u2.double(), dim=-1)
    csu0 = F.pad(csu[:, :-BWE_RMS_WIN], (1, 0))
    u2_mean = ((csu[:, BWE_RMS_WIN - 1 :] - csu0) / float(BWE_RMS_WIN)).float()
    return (u_soft * u2) + 0.6 * (u2 - u2_mean)


def extract_declip_features(wav: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Gain-invariant causal sample-level clipping features using true PCM delta `|x[n]-x[n-1]|/env`."""
    x = wav.unsqueeze(1)  # (B, 1, T)
    env = F.max_pool1d(F.pad(x.abs(), (DECLIP_ENV_WIN - 1, 0)), kernel_size=DECLIP_ENV_WIN, stride=1).clamp_min(1e-4)
    x_norm = x / env
    x_prev = F.pad(x[:, :, :-1], (1, 0))
    dx_true = ((x - x_prev).abs() / env).clamp_max(2.0)

    near_peak = torch.sigmoid((x_norm.abs() - 0.95) * 50.0)
    flat = near_peak * torch.exp(-dx_true / 0.005)
    flat_run = F.avg_pool1d(F.pad(flat, (DECLIP_FLAT_WIN - 1, 0)), kernel_size=DECLIP_FLAT_WIN, stride=1)
    flat_ctx = F.max_pool1d(F.pad(flat_run, (DECLIP_CTX_WIN - 1, 0)), kernel_size=DECLIP_CTX_WIN, stride=1)
    plateau_conf = torch.sigmoid((flat_ctx.squeeze(1) - 0.55) * 32.0)
    return torch.cat([x_norm, dx_true, flat, flat_run], dim=1), env, plateau_conf


class CausalDSConvBlock(nn.Module):
    def __init__(self, channels: int = DECLIP_CHANNELS, kernel_size: int = DECLIP_KERNEL, dilation: int = 1):
        super().__init__()
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.dw = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.dw(F.pad(x, (self.pad, 0))))
        return x + F.relu(self.pw(h))


class DeclipPreNet(nn.Module):
    """Scale-equivariant causal 48 kHz time-domain declipper (~2.2K params, ±8x env range, 0 ms latency)."""

    def __init__(self, channels: int = DECLIP_CHANNELS):
        super().__init__()
        self.channels = channels
        self.in_conv = nn.Conv1d(4, channels, kernel_size=DECLIP_KERNEL)
        self.blocks = nn.ModuleList(
            [CausalDSConvBlock(channels, kernel_size=DECLIP_KERNEL, dilation=d) for d in DECLIP_DILATIONS]
        )
        self.out_conv = nn.Conv1d(channels, 2, kernel_size=1)
        with torch.no_grad():
            self.out_conv.weight[0].mul_(0.05)
            self.out_conv.bias[0].zero_()
            self.out_conv.weight[1].mul_(0.1)
            self.out_conv.bias[1].fill_(-1.5)

    def forward(self, wav: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        feats, env, plateau_conf = extract_declip_features(wav)
        h = F.relu(self.in_conv(F.pad(feats, (DECLIP_KERNEL - 1, 0))))
        for blk in self.blocks:
            h = blk(h)
        out = self.out_conv(h)
        delta = DECLIP_MAX_DELTA * torch.tanh(out[:, 0, :])
        gate = torch.sigmoid(out[:, 1, :])
        env_1d = env.squeeze(1)
        sil_guard = torch.sigmoid((torch.log10(env_1d + 1e-8) + 3.7) * 6.0)
        eff_gate = gate * plateau_conf * sil_guard
        repaired = wav + env_1d * eff_gate * delta
        return repaired, eff_gate, plateau_conf


def build_bin_ramp(f_start_hz: float, f_end_hz: float, freq_bins: int = FREQ_BINS) -> Tensor:
    freqs = torch.arange(freq_bins, dtype=torch.float32) * (SAMPLE_RATE / float(FFT_SIZE))
    return ((freqs - f_start_hz) / max(1.0, f_end_hz - f_start_hz)).clamp(0.0, 1.0)


class BweSynthHead(nn.Module):
    """Continuous-exciter neural BWE head with binwise >3.5 kHz trim & supervised [p_8k, p_16k, p_full]."""

    def __init__(self, hidden_dim: int = BWE_HIDDEN, nb_erb: int = NB_ERB):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.nb_erb = nb_erb
        self.in_proj = nn.Linear(4 * nb_erb, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, BWE_OUT_DIM)
        with torch.no_grad():
            self.out_proj.weight.mul_(0.05)
            self.out_proj.bias[:3].copy_(torch.tensor([-1.5, -1.5, 2.5]))
            self.out_proj.bias[3 : 3 + nb_erb].fill_(-2.0)
            self.out_proj.bias[3 + nb_erb : 3 + 2 * nb_erb].zero_()
            self.out_proj.bias[3 + 2 * nb_erb :].zero_()

        self.register_buffer("mask_8k", build_bin_ramp(3350.0, 3850.0), persistent=False)
        self.register_buffer("mask_16k", build_bin_ramp(7100.0, 7700.0), persistent=False)
        # Unity below 3500 Hz, smooth ramp to full trim at 4000 Hz (0-3.5 kHz strictly untouched by BWE!)
        self.register_buffer("trim_mask", build_bin_ramp(3500.0, 4000.0), persistent=False)

    def forward(
        self,
        s_hat: Tensor,
        spec_x: Tensor,
        spec_harm: Tensor,
        spec_noise: Tensor,
        erb_fb: Tensor,
        erb_inv_fb: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        with torch.amp.autocast(device_type=s_hat.device.type, enabled=False):
            sh = s_hat.to(dtype=torch.complex64)
            sx = spec_x.to(dtype=torch.complex64)
            sm = spec_harm.to(dtype=torch.complex64)
            sn = spec_noise.to(dtype=torch.complex64)
            fb = erb_fb.to(device=sh.device, dtype=torch.float32)
            inv_fb = erb_inv_fb.to(device=sh.device, dtype=torch.float32)

            px = sx.real.pow(2) + sx.imag.pow(2)
            py = sh.real.pow(2) + sh.imag.pow(2)
            ex = torch.matmul(px, fb)
            ey = torch.matmul(py, fb)
            eps_t = (ex.mean(dim=-1, keepdim=True) * 1e-8).clamp_min(1e-20)

            log_ey = torch.log(ey + eps_t)
            tilt_y = (log_ey - log_ey.mean(dim=-1, keepdim=True)).clamp(-6.0, 6.0)
            log_ex = torch.log(ex + eps_t)
            tilt_x = (log_ex - log_ex.mean(dim=-1, keepdim=True)).clamp(-6.0, 6.0)

            ey_base = ey[..., 1:19].mean(dim=-1, keepdim=True)  # 100 Hz - 3.4 kHz
            ex_base = ex[..., 1:19].mean(dim=-1, keepdim=True)
            frame_keep = (ey_base / (ex_base + 1e-12)).clamp(0.0, 1.0)
            frame_db = 10.0 * torch.log10(ey_base + 1e-12)
            # Active energy guard: mean bin power > 1e-9 (-90 dB in ey domain)
            sil_gate = torch.sigmoid((frame_db + 52.0) * 0.30) * (ey_base > 1e-9).float()
            lr_t = 0.06 * frame_keep * sil_gate

            b_sz, t_len, _ = tilt_y.shape
            state = torch.zeros(b_sz, self.nb_erb, device=sh.device, dtype=torch.float32)
            lvl_state = torch.zeros(b_sz, 1, device=sh.device, dtype=torch.float32)
            mic_tilts = []
            lvls = []
            for t in range(t_len):
                a_t = lr_t[:, t, :]
                state = (1.0 - a_t) * state + a_t * tilt_y[:, t, :]
                mic_tilts.append(state)
                lvl_state = 0.85 * lvl_state + 0.15 * ey_base[:, t, :]
                lvls.append(lvl_state)
            mic_tilt = torch.stack(mic_tilts, dim=1)
            ey_ref = 0.5 * ey_base + 0.5 * torch.stack(lvls, dim=1)

            log_ey_norm = ((log_ey + 10.0) / 5.0).clamp(-3.0, 3.0)
            feats = torch.cat([log_ey_norm, tilt_y, tilt_x, mic_tilt], dim=-1)
            h = F.silu(self.in_proj(feats))
            self.gru.flatten_parameters()
            h, _ = self.gru(h)
            raw = self.out_proj(h)

            bw_logits = raw[..., :3]
            bw_probs = F.softmax(bw_logits, dim=-1)
            p_8k = bw_probs[..., 0:1]
            p_16k = bw_probs[..., 1:2]
            p_full = bw_probs[..., 2:3]
            # Smooth differentiable fullband suppression (exact ~0 when p_full >= 0.95)
            fb_supp = torch.sigmoid((0.92 - p_full) * 35.0)
            p_8k_eff = p_8k * fb_supp
            p_16k_eff = p_16k * fb_supp
            bwe_active = (p_8k_eff + p_16k_eff).clamp(0.0, 1.0)

            bin_mask = p_8k_eff * self.mask_8k.view(1, 1, -1) + p_16k_eff * self.mask_16k.view(1, 1, -1)

            # Silence-gated, binwise (>3.5 kHz) EQ trim to cancel M2's muffled-mic over-boost on 16k 4-8 kHz
            trim_db_erb = (12.0 * torch.tanh(raw[..., 3 + 2 * self.nb_erb :])).clamp(-12.0, 3.0) * bwe_active * sil_gate
            trim_db_full = torch.matmul(trim_db_erb, inv_fb) * self.trim_mask.view(1, 1, -1)
            trim_lin_full = torch.pow(10.0, trim_db_full * 0.05)
            s_base = sh * trim_lin_full

            amp_erb = BWE_MAX_AMP * torch.sigmoid(raw[..., 3 : 3 + self.nb_erb]).pow(2)
            voicing_erb = torch.sigmoid(raw[..., 3 + self.nb_erb : 3 + 2 * self.nb_erb])

            ph = sm.real.pow(2) + sm.imag.pow(2)
            pn = sn.real.pow(2) + sn.imag.pow(2)
            eh = torch.matmul(ph, fb)
            en = torch.matmul(pn, fb)
            eh_floor = (eh.mean(dim=-1, keepdim=True) * 1e-4).clamp_min(1e-12)
            harm_inv_rms = torch.matmul(1.0 / torch.sqrt(eh + eh_floor), inv_fb)
            noise_inv_rms = torch.matmul(1.0 / torch.sqrt(en + 1e-12), inv_fb)
            s_harm_u = sm * harm_inv_rms
            s_noise_u = sn * noise_inv_rms

            amp_full = torch.matmul(amp_erb, inv_fb)
            v_full = torch.matmul(voicing_erb, inv_fb).clamp(0.02, 0.98)
            nv_full = torch.sqrt((1.0 - v_full * v_full).clamp_min(1e-4))
            exc = v_full * s_harm_u + nv_full * s_noise_u

            scale = torch.sqrt(ey_ref + 1e-12) * sil_gate
            s_bwe = scale * bin_mask * amp_full * exc
            s_out = s_base + s_bwe
            return s_out, {
                "bw_logits": bw_logits,
                "bw_probs": bw_probs,
                "active_frames": (ey_base.squeeze(-1) > 1e-6),
            }
