from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .df3_dsp import HOP_SIZE, NB_ERB

AEC_RES_IN_DIM = 6 * NB_ERB + 1  # 193
AEC_RES_HID_DIM = 64
AEC_COH_ALPHA = 0.65
AEC_MIN_GAIN = 0.001  # -60 dB floor

_ENGINE_DELAY_FRAMES = 3
_LEVEL_TARGET = 0.1  # 10^(-20/20)
_LEVEL_FLOOR = 0.001  # 10^(-60/20)
_LEVEL_RELEASE = 0.9965521163547198  # 10^(-3 / 20 / 100)


class PythonInputLeveler:
    """Bit-accurate Python mirror of `RustInputLeveler` and JS `InputLeveler`."""

    def __init__(self) -> None:
        self.gains = np.ones(_ENGINE_DELAY_FRAMES + 2, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.level = _LEVEL_FLOOR
        self.started = False
        self.gains.fill(1.0)

    def boost(
        self,
        lin_err: np.ndarray,
        echo_est: np.ndarray,
        far_aligned: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        err = np.asarray(lin_err, dtype=np.float32).copy()
        echo = np.asarray(echo_est, dtype=np.float32).copy()
        far = np.asarray(far_aligned, dtype=np.float32).copy()
        energy = float(np.sum(err.astype(np.float64) ** 2))
        rms = math.sqrt(energy / float(HOP_SIZE))
        if rms > _LEVEL_FLOOR:
            self.level = max(rms, self.level * _LEVEL_RELEASE)
        gain = max(1.0, _LEVEL_TARGET / self.level)
        self.gains[:-1] = self.gains[1:]
        self.gains[-1] = gain
        if not self.started:
            self.gains.fill(gain)
            self.started = True
        g_from = float(self.gains[-2])
        step = (gain - g_from) / float(HOP_SIZE)
        ramp = (g_from + step * np.arange(1, HOP_SIZE + 1, dtype=np.float64)).astype(np.float32)
        return err * ramp, echo * ramp, far * ramp

    def restore(self, out: np.ndarray) -> np.ndarray:
        g_from = float(self.gains[0])
        step = (float(self.gains[1]) - g_from) / float(HOP_SIZE)
        ramp = (g_from + step * np.arange(1, HOP_SIZE + 1, dtype=np.float64)).astype(np.float32)
        return (np.asarray(out, dtype=np.float32) / ramp).astype(np.float32, copy=False)


class RustLinearAecBridge:
    """Thin ctypes wrapper around native `libtrill_wasm.so` for exact Rust LinearAec parity."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        if lib_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            candidates = [
                repo_root / "rust" / "target" / "release" / "libtrill_wasm.so",
                repo_root / "rust" / "target" / "release" / "libtrill_wasm.dylib",
            ]
            resolved = next((p for p in candidates if p.is_file()), None)
            if resolved is None:
                raise FileNotFoundError(
                    "Native libtrill_wasm shared library not found; build with "
                    "`cargo build --release --manifest-path rust/Cargo.toml`"
                )
            lib_path = resolved
        self.lib_path = Path(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        f32_p = ctypes.POINTER(ctypes.c_float)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        self._fn = self._lib.trill_linear_aec_run_batch
        self._fn.argtypes = [
            f32_p,  # mic_ptr
            f32_p,  # far_ptr
            ctypes.c_size_t,  # n_hops
            f32_p,  # out_lin_err
            f32_p,  # out_echo_est
            f32_p,  # out_far_aligned
            u8_p,  # out_far_active
            f32_p,  # out_erle_db
            f32_p,  # out_leveler_gains (nullable)
            ctypes.c_uint32,  # apply_leveler
        ]
        self._fn.restype = None

    def run_sequence(
        self,
        mic: np.ndarray,
        far: np.ndarray,
        apply_leveler: bool = True,
    ) -> Dict[str, np.ndarray]:
        mic_f = np.asarray(mic, dtype=np.float32)
        far_f = np.asarray(far, dtype=np.float32)
        if mic_f.ndim != 1 or far_f.ndim != 1:
            raise ValueError(
                f"Expected 1-D mono PCM arrays, got mic.shape={mic_f.shape}, far.shape={far_f.shape}"
            )
        if len(mic_f) != len(far_f):
            raise ValueError(
                f"Expected equal-length mic and far arrays, got len(mic)={len(mic_f)} vs len(far)={len(far_f)}"
            )
        n_hops = len(mic_f) // HOP_SIZE
        if n_hops == 0:
            raise ValueError(f"Sequence shorter than one hop ({HOP_SIZE} samples)")
        total = n_hops * HOP_SIZE
        mic_f = np.ascontiguousarray(mic_f[:total], dtype=np.float32)
        far_f = np.ascontiguousarray(far_f[:total], dtype=np.float32)

        lin_err = np.empty(total, dtype=np.float32)
        echo_est = np.empty(total, dtype=np.float32)
        far_aligned = np.empty(total, dtype=np.float32)
        far_active = np.empty(n_hops, dtype=np.uint8)
        erle_db = np.empty(n_hops, dtype=np.float32)
        leveler_gains = np.empty(total, dtype=np.float32)

        f32_p = ctypes.POINTER(ctypes.c_float)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        self._fn(
            mic_f.ctypes.data_as(f32_p),
            far_f.ctypes.data_as(f32_p),
            ctypes.c_size_t(n_hops),
            lin_err.ctypes.data_as(f32_p),
            echo_est.ctypes.data_as(f32_p),
            far_aligned.ctypes.data_as(f32_p),
            far_active.ctypes.data_as(u8_p),
            erle_db.ctypes.data_as(f32_p),
            leveler_gains.ctypes.data_as(f32_p),
            ctypes.c_uint32(1 if apply_leveler else 0),
        )
        return {
            "lin_err": lin_err,
            "echo_est": echo_est,
            "far_aligned": far_aligned,
            "far_active": far_active,
            "erle_db": erle_db,
            "leveler_gains": leveler_gains,
        }


class AecResHead(nn.Module):
    """Causal 32-band post-BWE neural residual echo suppressor (`FLAG_AEC = 0x10`).

    Matches Rust `AecPipelineState::apply_res_frame` 1-to-1:
    - 193-dim ERB feature vector (output level, echo/out ratio, far/out ratio, out/err ratio,
      temporally smoothed EMA cross-spectral coherence C_ey & C_ef, scalar linear ERLE).
    - Linear(193->64) -> SiLU -> GRU(64->64) -> Linear(64->32) -> [0.001, 1.0] ERB mask.
    - Exact identity bypass (`g = 1.0`) when `far_active == 0`.
    """

    def __init__(self, nb_erb: int = NB_ERB, hidden: int = AEC_RES_HID_DIM) -> None:
        super().__init__()
        self.nb_erb = int(nb_erb)
        self.hidden = int(hidden)
        self.in_dim = 6 * self.nb_erb + 1
        self.in_proj = nn.Linear(self.in_dim, self.hidden)
        self.gru = nn.GRU(self.hidden, self.hidden, batch_first=True)
        self.out_proj = nn.Linear(self.hidden, self.nb_erb)
        # Initialize near identity (~0.924) with strong gradients on startup.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 2.5)

    def forward(
        self,
        spec_out: Tensor,
        spec_err: Tensor,
        spec_echo: Tensor,
        spec_far: Tensor,
        far_active: Tensor,
        erle_db: Tensor,
        erb_fb: Tensor,
        erb_inv_fb: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Args:
            spec_out: [B, T, F] complex post-BWE spectrum
            spec_err: [B, T, F] complex post-declip linear error spectrum
            spec_echo: [B, T, F] complex leveled echo-estimate spectrum
            spec_far: [B, T, F] complex leveled delay-aligned far-end spectrum
            far_active: [B, T] float/bool (1 where render tail is active, 0 for bypass)
            erle_db: [B, T] float linear ERLE estimate in dB
            erb_fb: [F, 32] normalized ERB filterbank (column sums = 1 -> mean per band)
            erb_inv_fb: [32, F] inverse binary ERB map (band -> bins)
        """
        b_sz, t_len, _ = spec_out.shape
        device = spec_out.device
        fb = erb_fb.to(device=device, dtype=torch.float32)
        inv_fb = erb_inv_fb.to(device=device, dtype=torch.float32)
        # Sum-pooling matrix per ERB band = inv_fb.T ([F, 32], entries 0/1)
        erb_sum_fb = inv_fb.transpose(0, 1).contiguous()

        active_f = (far_active > 0.5).to(device=device, dtype=torch.float32)

        p_out = spec_out.real.square() + spec_out.imag.square()
        p_err = spec_err.real.square() + spec_err.imag.square()
        p_echo = spec_echo.real.square() + spec_echo.imag.square()
        p_far = spec_far.real.square() + spec_far.imag.square()

        e_out = torch.matmul(p_out, fb)  # [B, T, 32] mean power
        e_err = torch.matmul(p_err, fb)
        e_echo = torch.matmul(p_echo, fb)
        e_far = torch.matmul(p_far, fb)

        # Unnormalized band sums for cross-spectral coherence matching Rust exactly
        sum_e = torch.matmul(p_err, erb_sum_fb)
        sum_y = torch.matmul(p_echo, erb_sum_fb)
        sum_f = torch.matmul(p_far, erb_sum_fb)

        cy_re_inst = torch.matmul(spec_err.real * spec_echo.real + spec_err.imag * spec_echo.imag, erb_sum_fb)
        cy_im_inst = torch.matmul(spec_err.imag * spec_echo.real - spec_err.real * spec_echo.imag, erb_sum_fb)
        cf_re_inst = torch.matmul(spec_err.real * spec_far.real + spec_err.imag * spec_far.imag, erb_sum_fb)
        cf_im_inst = torch.matmul(spec_err.imag * spec_far.real - spec_err.real * spec_far.imag, erb_sum_fb)

        # Causal EMA cross-spectral coherence (alpha = 0.65, zero-input decay on inactive hops)
        a = AEC_COH_ALPHA
        oma = 1.0 - a
        cy_re = torch.zeros(b_sz, self.nb_erb, device=device, dtype=torch.float32)
        cy_im = torch.zeros_like(cy_re)
        cf_re = torch.zeros_like(cy_re)
        cf_im = torch.zeros_like(cy_re)
        pe_ema = torch.zeros_like(cy_re)
        py_ema = torch.zeros_like(cy_re)
        pf_ema = torch.zeros_like(cy_re)

        c_ey_list = []
        c_ef_list = []
        for t in range(t_len):
            act_t = active_f[:, t : t + 1]
            cy_re = a * cy_re + oma * act_t * cy_re_inst[:, t]
            cy_im = a * cy_im + oma * act_t * cy_im_inst[:, t]
            cf_re = a * cf_re + oma * act_t * cf_re_inst[:, t]
            cf_im = a * cf_im + oma * act_t * cf_im_inst[:, t]
            pe_ema = a * pe_ema + oma * act_t * sum_e[:, t]
            py_ema = a * py_ema + oma * act_t * sum_y[:, t]
            pf_ema = a * pf_ema + oma * act_t * sum_f[:, t]
            c_ey_t = ((cy_re.square() + cy_im.square()) / (pe_ema * py_ema + 1e-18)).clamp(0.0, 1.0)
            c_ef_t = ((cf_re.square() + cf_im.square()) / (pe_ema * pf_ema + 1e-18)).clamp(0.0, 1.0)
            c_ey_list.append(c_ey_t)
            c_ef_list.append(c_ef_t)
        c_ey = torch.stack(c_ey_list, dim=1)
        c_ef = torch.stack(c_ef_list, dim=1)

        f_out = ((torch.log(e_out + 1e-12) + 10.0) * 0.2).clamp(-3.0, 3.0)
        f_ry = (torch.log((e_echo + 1e-12) / (e_out + 1e-12)) * 0.25).clamp(-3.0, 3.0)
        f_rf = (torch.log((e_far + 1e-12) / (e_out + 1e-12)) * 0.25).clamp(-3.0, 3.0)
        f_re = (torch.log((e_out + 1e-12) / (e_err + 1e-12)) * 0.25).clamp(-3.0, 3.0)
        f_erle = (erle_db.to(device=device, dtype=torch.float32) * 0.04).clamp(0.0, 1.5).unsqueeze(-1)

        feats = torch.cat([f_out, f_ry, f_rf, f_re, c_ey, c_ef, f_erle], dim=-1)  # [B, T, 193]
        h_in = F.silu(self.in_proj(feats))

        if bool((active_f > 0.5).all().item()):
            h_seq, _ = self.gru(h_in)
        else:
            # Match Rust exact per-frame active/inactive GRU state decay (`* 0.85` when inactive)
            w_ih = self.gru.weight_ih_l0
            w_hh = self.gru.weight_hh_l0
            b_ih = self.gru.bias_ih_l0
            b_hh = self.gru.bias_hh_l0
            gi_all = F.linear(h_in, w_ih, b_ih)
            h_cur = torch.zeros(b_sz, self.hidden, device=device, dtype=torch.float32)
            h_list = []
            hd = self.hidden
            for t in range(t_len):
                act_t = active_f[:, t : t + 1]
                gi = gi_all[:, t]
                gh = F.linear(h_cur, w_hh, b_hh)
                r = torch.sigmoid(gi[:, :hd] + gh[:, :hd])
                z = torch.sigmoid(gi[:, hd : 2 * hd] + gh[:, hd : 2 * hd])
                n = torch.tanh(gi[:, 2 * hd :] + r * gh[:, 2 * hd :])
                h_step = (1.0 - z) * n + z * h_cur
                h_cur = torch.where(act_t > 0.5, h_step, h_cur * 0.85)
                h_list.append(h_cur)
            h_seq = torch.stack(h_list, dim=1)

        raw = self.out_proj(h_seq)
        g_pred = AEC_MIN_GAIN + (1.0 - AEC_MIN_GAIN) * torch.sigmoid(raw)
        g_erb = torch.where(active_f.unsqueeze(-1) > 0.5, g_pred, torch.ones_like(g_pred))
        g_full = torch.matmul(g_erb, inv_fb)
        s_masked = spec_out * g_full
        return s_masked, {
            "aec_gain_erb": g_erb,
            "aec_c_ey": c_ey,
            "aec_c_ef": c_ef,
        }
