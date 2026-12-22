import math

import numpy as np
import torch

from .dsp import StreamingISTFT, StreamingSTFT
from .model import ERBGTCRN48k, smooth_spp_freq


class StreamingERBGTCRN48k:
    def __init__(
        self,
        model: ERBGTCRN48k,
        device: str | torch.device = "cpu",
        df_scale: float = 1.0,
        use_postfilter: bool | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.cfg = self.model.cfg
        self.dtype = next(self.model.parameters()).dtype
        self.df_scale = df_scale
        self.use_postfilter = self.cfg.use_postfilter if use_postfilter is None else use_postfilter
        self.stft = StreamingSTFT(self.cfg.win_len, self.cfg.hop_len, self.cfg.n_fft)
        self.istft = StreamingISTFT(self.cfg.win_len, self.cfg.hop_len, self.cfg.n_fft)

        self.band_ema = torch.zeros((1, self.cfg.n_feat_bins), device=self.device, dtype=torch.float32)
        self.fast_ema = torch.zeros((1, self.cfg.n_feat_bins), device=self.device, dtype=torch.float32)
        self.noise_floor = torch.zeros((1, self.cfg.n_feat_bins), device=self.device, dtype=torch.float32)
        self.has_init: bool = False

        self.h1 = torch.zeros((1, 1, self.cfg.hidden), device=self.device, dtype=self.dtype)
        self.h2 = torch.zeros((1, 1, self.cfg.hidden), device=self.device, dtype=self.dtype)

        self.p_prev = torch.zeros((1, self.cfg.n_feat_bins), device=self.device, dtype=torch.float32)
        self.has_spp_init: bool = False

        self.y_hist_re = torch.zeros((self.cfg.df_taps, self.cfg.n_low_bins), device=self.device, dtype=torch.float32)
        self.y_hist_im = torch.zeros((self.cfg.df_taps, self.cfg.n_low_bins), device=self.device, dtype=torch.float32)

    def reset(self) -> None:
        self.stft.reset()
        self.istft.reset()
        self.band_ema.zero_()
        self.fast_ema.zero_()
        self.noise_floor.zero_()
        self.has_init = False
        self.h1.zero_()
        self.h2.zero_()
        self.p_prev.zero_()
        self.has_spp_init = False
        self.y_hist_re.zero_()
        self.y_hist_im.zero_()

    @torch.no_grad()
    def process_spec_frame(self, spec_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_lo = self.cfg.n_low_bins
        df_taps = self.cfg.df_taps
        min_gain = self.cfg.erb_min_gain

        spec_t = torch.from_numpy(np.asarray(spec_frame, dtype=np.complex64)).to(self.device)
        spec_t = spec_t.view(1, 1, self.cfg.n_bins)

        feat, (self.band_ema, self.fast_ema, self.noise_floor, self.has_init) = self.model.extract_features(
            spec_t,
            tracker_state=(self.band_ema, self.fast_ema, self.noise_floor, self.has_init),
        )
        gain_logits, spp_logits, df_raw, self.h1, self.h2 = self.model.forward_backbone(
            feat.to(self.dtype),
            self.h1,
            self.h2,
        )

        g_raw = min_gain + (1.0 - min_gain) * torch.sigmoid(gain_logits.float().squeeze(0).squeeze(0))
        p_raw = torch.sigmoid(spp_logits.float().squeeze(0).squeeze(0))
        p_freq = smooth_spp_freq(p_raw.unsqueeze(0))

        if not self.has_spp_init:
            self.p_prev = p_freq.clone()
            self.has_spp_init = True
        else:
            ap = self.cfg.spp_attack_prev
            rp = self.cfg.spp_release_prev
            up = ap * self.p_prev + (1.0 - ap) * p_freq
            dn = rp * self.p_prev + (1.0 - rp) * p_freq
            self.p_prev = torch.where(p_freq > self.p_prev, up, dn)

        p_smooth = self.p_prev.squeeze(0)
        if self.use_postfilter:
            exp_factor = 1.0 + self.cfg.pf_beta * (1.0 - p_smooth)
            g_eff = torch.exp(exp_factor * torch.log(g_raw))
        else:
            g_eff = g_raw

        g_hi = self.model.erb.synthesis(g_eff[n_lo:])
        g_full = torch.cat([g_eff[:n_lo], g_hi], dim=0)

        x_re = spec_t.real.float().view(self.cfg.n_bins)
        x_im = spec_t.imag.float().view(self.cfg.n_bins)
        y_re = g_full * x_re
        y_im = g_full * x_im

        if df_taps > 1:
            self.y_hist_re[1:].copy_(self.y_hist_re[:-1].clone())
            self.y_hist_im[1:].copy_(self.y_hist_im[:-1].clone())
        self.y_hist_re[0].copy_(y_re[:n_lo])
        self.y_hist_im[0].copy_(y_im[:n_lo])

        c = df_raw.float().view(n_lo, df_taps, 2)
        c_norm = torch.sqrt((c * c).sum(dim=(-2, -1), keepdim=True) + 1e-12)
        c_scale = torch.clamp(self.cfg.df_max_norm / c_norm, max=1.0)
        c = c * c_scale

        c_re = c[..., 0]
        c_im = c[..., 1]
        df_re = torch.zeros(n_lo, device=self.device, dtype=torch.float32)
        df_im = torch.zeros(n_lo, device=self.device, dtype=torch.float32)
        for k in range(df_taps):
            yk_re = self.y_hist_re[k]
            yk_im = self.y_hist_im[k]
            ck_re = c_re[:, k]
            ck_im = c_im[:, k]
            df_re = df_re + (ck_re * yk_re - ck_im * yk_im)
            df_im = df_im + (ck_re * yk_im + ck_im * yk_re)

        taper = self.model.df_taper.to(device=self.device, dtype=torch.float32)
        alpha = self.df_scale * p_smooth[:n_lo] * taper

        out_re = y_re.clone()
        out_im = y_im.clone()
        out_re[:n_lo] = y_re[:n_lo] + alpha * df_re
        out_im[:n_lo] = y_im[:n_lo] + alpha * df_im

        enh_spec = torch.complex(out_re, out_im).cpu().numpy().astype(np.complex64)
        g_erb = g_eff[n_lo:].cpu().numpy().astype(np.float32)
        return enh_spec, g_erb

    def process_frame(self, pcm_frame: np.ndarray) -> np.ndarray:
        spec = self.stft.process_frame(pcm_frame)
        enh_spec, _ = self.process_spec_frame(spec)
        return self.istft.process_frame(enh_spec)

    def process_audio(self, wav: np.ndarray) -> np.ndarray:
        self.reset()
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        n_samples = audio.shape[0]
        hop = self.cfg.hop_len
        n_frames = max(1, math.ceil(n_samples / hop)) + 1
        padded = np.zeros(n_frames * hop, dtype=np.float32)
        padded[:n_samples] = audio

        out = np.zeros(n_frames * hop, dtype=np.float32)
        for t in range(n_frames):
            chunk = padded[t * hop : (t + 1) * hop]
            out[t * hop : (t + 1) * hop] = self.process_frame(chunk)

        overlap = self.cfg.win_len - hop
        return out[overlap : overlap + n_samples].copy()
