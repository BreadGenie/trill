import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .df3_core import DF3Core, load_df3_from_zip
from .df3_dsp import (
    FREQ_BINS,
    NB_DF,
    NB_ERB,
    df3_istft,
    df3_stft_streaming_compat,
)
from .qat import QATController, eval_simulated_int8


def build_cosine_taper(nb_df: int = NB_DF, flat_end: int = 80) -> Tensor:
    taper = torch.ones(nb_df, dtype=torch.float32)
    fade_len = nb_df - 1 - flat_end
    if fade_len > 0:
        idx = torch.arange(fade_len + 1, dtype=torch.float32)
        taper[flat_end:] = 0.5 * (1.0 + torch.cos(math.pi * idx / float(fade_len)))
    return taper


class LearnedCorrectionNet(nn.Module):
    def __init__(
        self,
        emb_dim: int = 512,
        nb_erb: int = NB_ERB,
        nb_df: int = NB_DF,
        freq_bins: int = FREQ_BINS,
        hidden_dim: int = 64,
        max_atten: float = 0.75,
        max_recover: float = 0.20,
        max_cplx_scale: float = 0.15,
        init_bias_gate: float = -7.0,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.nb_erb = nb_erb
        self.nb_df = nb_df
        self.freq_bins = freq_bins
        self.max_atten = max_atten
        self.max_recover = max_recover
        self.max_cplx_scale = max_cplx_scale

        in_dim = emb_dim + 3 * nb_erb
        out_dim = 2 * nb_erb + 2 * nb_df
        self.corr_in = nn.Linear(in_dim, hidden_dim)
        self.corr_act = nn.SiLU()
        self.corr_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.corr_out = nn.Linear(hidden_dim, out_dim)
        self.register_buffer("w_taper", build_cosine_taper(nb_df, flat_end=80), persistent=False)

        self._init_identity(init_bias_gate)

    def _init_identity(self, init_bias_gate: float) -> None:
        with torch.no_grad():
            self.corr_out.weight.zero_()
            self.corr_out.bias[: 2 * self.nb_erb].fill_(init_bias_gate)
            self.corr_out.bias[2 * self.nb_erb :].zero_()

    def compute_band_features(
        self,
        spec_x: Tensor,
        spec_y: Tensor,
        spec_r: Tensor,
        erb_fb: Tensor,
        eps: float = 1e-12,
    ) -> Tensor:
        fb = erb_fb.to(device=spec_x.device, dtype=torch.float32)
        px = spec_x.real * spec_x.real + spec_x.imag * spec_x.imag
        py = spec_y.real * spec_y.real + spec_y.imag * spec_y.imag
        pr = spec_r.real * spec_r.real + spec_r.imag * spec_r.imag

        ex = torch.matmul(px, fb)
        ey = torch.matmul(py, fb)
        er = torch.matmul(pr, fb)

        eps_t = (ex.mean(dim=-1, keepdim=True) * 1e-8).clamp_min(1e-20)
        f_y = torch.log((ey + eps_t) / (ex + eps_t)).clamp(-6.0, 2.0)
        f_r = torch.log((er + eps_t) / (ex + eps_t)).clamp(-6.0, 2.0)
        log_ex = torch.log(ex + eps_t)
        f_tilt = (log_ex - log_ex.mean(dim=-1, keepdim=True)).clamp(-6.0, 6.0)
        return torch.cat([f_y, f_r, f_tilt], dim=-1)

    def forward(
        self,
        spec_x: Tensor,
        spec_y: Tensor,
        emb: Tensor,
        erb_fb: Tensor,
        erb_inv_fb: Tensor,
    ) -> Tensor:
        with torch.amp.autocast(device_type=spec_x.device.type, enabled=False):
            sx = spec_x.to(dtype=torch.complex64)
            sy = spec_y.to(dtype=torch.complex64)
            sr = sx - sy
            band_feats = self.compute_band_features(sx, sy, sr, erb_fb)
            inp = torch.cat([emb.float(), band_feats], dim=-1)

            h = self.corr_act(self.corr_in(inp))
            self.corr_gru.flatten_parameters()
            h, _ = self.corr_gru(h)
            raw = self.corr_out(h)

            b, t_len, _ = raw.shape
            logits_a = raw[..., : self.nb_erb]
            logits_b = raw[..., self.nb_erb : 2 * self.nb_erb]
            logits_c = raw[..., 2 * self.nb_erb :]

            a_erb = self.max_atten * torch.sigmoid(logits_a)
            b_erb = self.max_recover * torch.sigmoid(logits_b) * (1.0 - a_erb)
            inv_fb = erb_inv_fb.to(device=sx.device, dtype=torch.float32)
            a_full = torch.matmul(a_erb, inv_fb)
            b_full = torch.matmul(b_erb, inv_fb)

            delta = self.max_cplx_scale * torch.tanh(logits_c.view(b, t_len, self.nb_df, 2))
            taper = self.w_taper.to(device=sx.device, dtype=torch.float32).view(1, 1, self.nb_df)
            sy_lo = sy[..., : self.nb_df]
            c_re = (delta[..., 0] * sy_lo.real - delta[..., 1] * sy_lo.imag) * taper
            c_im = (delta[..., 0] * sy_lo.imag + delta[..., 1] * sy_lo.real) * taper
            c_lo = torch.complex(c_re, c_im)
            c_full = F.pad(c_lo, (0, self.freq_bins - self.nb_df))

            s_hat = (1.0 - a_full) * sy + b_full * sr + c_full
            return s_hat


class SuiteFilterV5(nn.Module):
    def __init__(self, df3: DF3Core | None = None, freeze_backbone: bool = True):
        super().__init__()
        self.df3 = df3 if df3 is not None else DF3Core()
        self.correction = LearnedCorrectionNet(
            emb_dim=512,
            nb_erb=self.df3.nb_erb,
            nb_df=self.df3.nb_df,
            freq_bins=self.df3.freq_bins,
        )
        self.backbone_frozen = False
        self.decoders_only = False
        self._qat_controller = QATController(self)
        if freeze_backbone:
            self.freeze_backbone()

    @classmethod
    def from_df3_zip(
        cls,
        zip_path: str | Path,
        freeze_backbone: bool = True,
        device: torch.device | str | None = None,
    ) -> "SuiteFilterV5":
        df3 = load_df3_from_zip(zip_path, strict=True, device=device)
        model = cls(df3=df3, freeze_backbone=freeze_backbone)
        if device is not None:
            model = model.to(device)
        return model

    def train(self, mode: bool = True) -> "SuiteFilterV5":
        super().train(mode)
        if self.backbone_frozen:
            self.df3.eval()
        elif self.decoders_only:
            self.df3.enc.eval()
        return self

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        self.decoders_only = False
        self.df3.requires_grad_(False)
        self.df3.eval()
        self.correction.requires_grad_(True)

    def unfreeze_decoders(self) -> None:
        self.backbone_frozen = False
        self.decoders_only = True
        self.df3.requires_grad_(False)
        self.df3.enc.eval()
        self.df3.erb_dec.requires_grad_(True)
        self.df3.df_dec.requires_grad_(True)
        self.df3.erb_dec.train(self.training)
        self.df3.df_dec.train(self.training)
        self.correction.requires_grad_(True)

    def unfreeze_all(self) -> None:
        self.backbone_frozen = False
        self.decoders_only = False
        self.df3.requires_grad_(True)
        self.df3.train(self.training)
        self.correction.requires_grad_(True)

    def set_qat(self, enabled: bool) -> None:
        self._qat_controller.set_enabled(enabled)

    @property
    def qat_enabled(self) -> bool:
        return self._qat_controller.enabled

    def eval_simulated_int8(self):
        return eval_simulated_int8(self)

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        df3_total = sum(p.numel() for p in self.df3.parameters())
        corr_total = sum(p.numel() for p in self.correction.parameters())
        return {
            "total": int(total),
            "trainable": int(trainable),
            "df3": int(df3_total),
            "correction": int(corr_total),
        }

    def forward(
        self,
        wav: Tensor,
        return_aux: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        squeeze = wav.ndim == 1
        x = wav.unsqueeze(0) if squeeze else wav
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            spec_x, orig_len = df3_stft_streaming_compat(
                x_f,
                window=self.df3.window,
                fft_size=self.df3.fft_size,
                hop_size=self.df3.hop_size,
                extra_frames=1,
            )
            if self.backbone_frozen:
                with torch.no_grad():
                    spec_y, emb, erb_mask, lsnr = self.df3.forward_spec(spec_x, streaming_gru_init=True)
            else:
                spec_y, emb, erb_mask, lsnr = self.df3.forward_spec(spec_x, streaming_gru_init=True)

            s_hat = self.correction(spec_x, spec_y, emb, self.df3.erb_fb, self.df3.erb_inv_fb)
            trim = self.df3.fft_size - self.df3.hop_size
            est_wav = df3_istft(
                s_hat,
                window=self.df3.window,
                fft_size=self.df3.fft_size,
                hop_size=self.df3.hop_size,
                length=orig_len,
                trim_front=trim,
            )
            if not return_aux:
                return est_wav.squeeze(0) if squeeze else est_wav

            df3_wav = df3_istft(
                spec_y,
                window=self.df3.window,
                fft_size=self.df3.fft_size,
                hop_size=self.df3.hop_size,
                length=orig_len,
                trim_front=trim,
            )
            aux = {
                "df3_wav": df3_wav.squeeze(0) if squeeze else df3_wav,
                "spec_x": spec_x.squeeze(0) if squeeze else spec_x,
                "spec_y": spec_y.squeeze(0) if squeeze else spec_y,
                "spec_hat": s_hat.squeeze(0) if squeeze else s_hat,
                "erb_mask": erb_mask.squeeze(0) if squeeze else erb_mask,
                "lsnr": lsnr.squeeze(0) if squeeze else lsnr,
            }
            return (est_wav.squeeze(0) if squeeze else est_wav), aux
