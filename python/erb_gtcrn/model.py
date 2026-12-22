import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DF_TAPER_DENOM, DF_TAPER_START, ModelConfig
from .dsp import ERBFilterbank, istft, stft


def _maybe_jit_script(fn):
    script = getattr(torch.jit, "script", None)
    if script is None:
        return fn
    return script(fn)


@_maybe_jit_script
def _causal_feature_tracker_script(
    p: torch.Tensor,
    spec_re_lo: torch.Tensor,
    spec_im_lo: torch.Tensor,
    band_ema: torch.Tensor,
    fast_ema: torch.Tensor,
    noise_floor: torch.Tensor,
    has_init: bool,
    n_lo: int,
    eps: float,
    a_slow: float,
    a_fast: float,
    n_down: float,
    n_up: float,
    attack: float,
    cplx_clamp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    batch, time_steps, n_bands = p.shape
    a_slow_c = 1.0 - a_slow
    a_fast_c = 1.0 - a_fast
    n_down_c = 1.0 - n_down
    n_up_c = 1.0 - n_up
    out = torch.empty((batch, time_steps, 3 * n_bands + 2 * n_lo), device=p.device, dtype=torch.float32)

    be = band_ema.clone()
    fe = fast_ema.clone()
    nf = noise_floor.clone()
    init = has_init

    for t in range(time_steps):
        pt = p[:, t, :]
        if not init:
            be = pt.clone()
            fe = pt.clone()
            nf = pt.clone()
            init = True
        else:
            be = a_slow * be + a_slow_c * pt
            fe = a_fast * fe + a_fast_c * pt
            nf_d = n_down * nf + n_down_c * pt
            nf_u = n_up * nf + n_up_c * pt
            nf = torch.where(pt < nf, nf_d, nf_u)

        eff = torch.maximum(be, attack * pt)
        f0 = torch.clamp(torch.sqrt(pt / (eff + eps) + eps), 0.0, 4.0).sqrt()
        f1 = torch.clamp(0.25 * torch.log((pt + eps) / (nf + eps)), -1.0, 4.0)
        f2 = torch.clamp(0.25 * torch.log((fe + eps) / (be + eps)), -2.0, 2.0)

        rms_f = torch.sqrt(be[:, :n_lo] + eps)
        re_n = spec_re_lo[:, t, :] / rms_f
        im_n = spec_im_lo[:, t, :] / rms_f
        mag = torch.sqrt(re_n * re_n + im_n * im_n + 1e-12)
        scale = torch.clamp(cplx_clamp / mag, max=1.0)
        re_f = re_n * scale
        im_f = im_n * scale

        out[:, t, :n_bands] = f0
        out[:, t, n_bands : 2 * n_bands] = f1
        out[:, t, 2 * n_bands : 3 * n_bands] = f2
        out[:, t, 3 * n_bands : 3 * n_bands + n_lo] = re_f
        out[:, t, 3 * n_bands + n_lo :] = im_f

    return out, be, fe, nf, init


@_maybe_jit_script
def _causal_spp_smooth_script(
    p_freq: torch.Tensor,
    p_prev: torch.Tensor,
    has_init: bool,
    attack_prev: float,
    release_prev: float,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    batch, time_steps, n_bands = p_freq.shape
    attack_cur = 1.0 - attack_prev
    release_cur = 1.0 - release_prev
    out = torch.empty_like(p_freq)
    prev = p_prev.clone()
    init = has_init

    for t in range(time_steps):
        pf = p_freq[:, t, :]
        if not init:
            prev = pf
            init = True
        else:
            up = attack_prev * prev + attack_cur * pf
            dn = release_prev * prev + release_cur * pf
            prev = torch.where(pf > prev, up, dn)
        out[:, t, :] = prev

    return out, prev, init


def build_df_taper(n_low_bins: int = 96) -> torch.Tensor:
    taper = torch.ones(n_low_bins, dtype=torch.float32)
    for f in range(DF_TAPER_START, n_low_bins):
        taper[f] = 0.5 * (1.0 + math.cos(math.pi * (f - (DF_TAPER_START - 1)) / DF_TAPER_DENOM))
    return taper


def smooth_spp_freq(p_raw: torch.Tensor) -> torch.Tensor:
    padded = F.pad(p_raw, (1, 1), mode="replicate")
    return 0.25 * padded[..., :-2] + 0.5 * padded[..., 1:-1] + 0.25 * padded[..., 2:]


class ERBGTCRN48k(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else ModelConfig()
        h = self.cfg.hidden

        self.erb = ERBFilterbank(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            n_low_bins=self.cfg.n_low_bins,
            n_erb_bands=self.cfg.n_erb_bands,
        )
        self.register_buffer("df_taper", build_df_taper(self.cfg.n_low_bins), persistent=False)

        self.in_proj = nn.Linear(self.cfg.feat_dim, h)
        self.ln0 = nn.LayerNorm(h)
        self.gru1 = nn.GRU(input_size=h, hidden_size=h, batch_first=True)
        self.ln1 = nn.LayerNorm(h)
        self.gru2 = nn.GRU(input_size=h, hidden_size=h, batch_first=True)
        self.ln2 = nn.LayerNorm(h)

        self.gain_head = nn.Linear(h, self.cfg.n_feat_bins)
        self.spp_head = nn.Linear(h, self.cfg.n_feat_bins)
        self.df_head = nn.Linear(h, self.cfg.df_out_dim)

        nn.init.zeros_(self.gain_head.bias)
        nn.init.zeros_(self.spp_head.bias)
        nn.init.normal_(self.df_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.df_head.bias)

    def extract_features(
        self,
        spec: torch.Tensor,
        tracker_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]]:
        n_lo = self.cfg.n_low_bins
        re = spec.real.float()
        im = spec.imag.float()
        p_all = re * re + im * im
        p_lo = p_all[..., :n_lo]
        p_hi = self.erb.analysis(p_all[..., n_lo:])
        p = torch.cat([p_lo, p_hi], dim=-1)
        batch, _, n_bands = p.shape

        with torch.no_grad():
            if tracker_state is not None and tracker_state[3]:
                band_ema = tracker_state[0].to(device=spec.device, dtype=torch.float32)
                fast_ema = tracker_state[1].to(device=spec.device, dtype=torch.float32)
                noise_floor = tracker_state[2].to(device=spec.device, dtype=torch.float32)
                has_init = True
            else:
                band_ema = torch.zeros((batch, n_bands), device=spec.device, dtype=torch.float32)
                fast_ema = torch.zeros((batch, n_bands), device=spec.device, dtype=torch.float32)
                noise_floor = torch.zeros((batch, n_bands), device=spec.device, dtype=torch.float32)
                has_init = False

            feat, be, fe, nf, init = _causal_feature_tracker_script(
                p.contiguous(),
                re[..., :n_lo].contiguous(),
                im[..., :n_lo].contiguous(),
                band_ema,
                fast_ema,
                noise_floor,
                has_init,
                n_lo,
                self.cfg.eps,
                self.cfg.band_ema_alpha,
                self.cfg.band_fast_alpha,
                self.cfg.noise_alpha_down,
                self.cfg.noise_alpha_up,
                self.cfg.band_attack_floor,
                self.cfg.cplx_clamp,
            )

        return feat, (be, fe, nf, init)

    def forward_backbone(
        self,
        feat: torch.Tensor,
        h1_in: torch.Tensor | None = None,
        h2_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.silu(self.ln0(self.in_proj(feat)))
        self.gru1.flatten_parameters()
        g1, h1_out = self.gru1(x, h1_in)
        h1 = self.ln1(x + g1)
        self.gru2.flatten_parameters()
        g2, h2_out = self.gru2(h1, h2_in)
        h2 = self.ln2(h1 + g2)
        gain_logits = self.gain_head(h2)
        spp_logits = self.spp_head(h2)
        df_raw = self.df_head(h2)
        return gain_logits, spp_logits, df_raw, h1_out, h2_out

    def _compute_stage1_and_stage2(
        self,
        spec: torch.Tensor,
        gain_logits: torch.Tensor,
        spp_logits: torch.Tensor,
        df_raw: torch.Tensor,
        df_scale: float = 1.0,
        use_postfilter: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_lo = self.cfg.n_low_bins
        df_taps = self.cfg.df_taps
        min_gain = self.cfg.erb_min_gain

        gain_f = gain_logits.float()
        spp_f = spp_logits.float()
        df_f = df_raw.float()

        g_raw = min_gain + (1.0 - min_gain) * torch.sigmoid(gain_f)
        p_raw = torch.sigmoid(spp_f)
        p_freq = smooth_spp_freq(p_raw)
        p_zero = torch.zeros((p_freq.shape[0], p_freq.shape[2]), device=p_freq.device, dtype=torch.float32)
        p_smooth, _, _ = _causal_spp_smooth_script(
            p_freq.contiguous(),
            p_zero,
            False,
            self.cfg.spp_attack_prev,
            self.cfg.spp_release_prev,
        )

        if use_postfilter:
            exp_factor = 1.0 + self.cfg.pf_beta * (1.0 - p_smooth)
            g_eff = torch.exp(exp_factor * torch.log(g_raw))
        else:
            g_eff = g_raw

        g_hi = self.erb.synthesis(g_eff[..., n_lo:])
        g_full = torch.cat([g_eff[..., :n_lo], g_hi], dim=-1)

        x_re = spec.real.float()
        x_im = spec.imag.float()
        y_re = g_full * x_re
        y_im = g_full * x_im
        stage1_spec = torch.complex(y_re, y_im)

        batch, time_steps, _ = y_re.shape
        c = df_f.view(batch, time_steps, n_lo, df_taps, 2)
        c_norm = torch.sqrt((c * c).sum(dim=(-2, -1), keepdim=True) + 1e-12)
        c_scale = torch.clamp(self.cfg.df_max_norm / c_norm, max=1.0)
        c = c * c_scale

        c_re = c[..., 0]
        c_im = c[..., 1]

        y_lo_re = y_re[..., :n_lo]
        y_lo_im = y_im[..., :n_lo]
        y_pad_re = F.pad(y_lo_re, (0, 0, df_taps - 1, 0))
        y_pad_im = F.pad(y_lo_im, (0, 0, df_taps - 1, 0))

        df_re = torch.zeros_like(y_lo_re)
        df_im = torch.zeros_like(y_lo_im)
        for k in range(df_taps):
            start = df_taps - 1 - k
            yk_re = y_pad_re[:, start : start + time_steps, :]
            yk_im = y_pad_im[:, start : start + time_steps, :]
            ck_re = c_re[..., k]
            ck_im = c_im[..., k]
            df_re = df_re + (ck_re * yk_re - ck_im * yk_im)
            df_im = df_im + (ck_re * yk_im + ck_im * yk_re)

        taper = self.df_taper.to(device=y_re.device, dtype=torch.float32).view(1, 1, n_lo)
        alpha = df_scale * p_smooth[..., :n_lo] * taper

        out_re = y_re.clone()
        out_im = y_im.clone()
        out_re[..., :n_lo] = y_lo_re + alpha * df_re
        out_im[..., :n_lo] = y_lo_im + alpha * df_im
        est_spec = torch.complex(out_re, out_im)
        return est_spec, stage1_spec, p_raw, p_smooth, g_raw, g_eff

    def forward_spec(
        self,
        spec: torch.Tensor,
        return_aux: bool = False,
        df_scale: float = 1.0,
        use_postfilter: bool = True,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        squeeze = spec.dim() == 2
        if squeeze:
            spec = spec.unsqueeze(0)
        feat, _ = self.extract_features(spec)
        param_dtype = self.in_proj.weight.dtype
        gain_logits, spp_logits, df_raw, _, _ = self.forward_backbone(feat.to(param_dtype))
        est_spec, stage1_spec, p_raw, p_smooth, g_raw, g_eff = self._compute_stage1_and_stage2(
            spec,
            gain_logits,
            spp_logits,
            df_raw,
            df_scale=df_scale,
            use_postfilter=use_postfilter,
        )
        if squeeze:
            est_spec = est_spec.squeeze(0)
            stage1_spec = stage1_spec.squeeze(0)
            p_raw = p_raw.squeeze(0)
            p_smooth = p_smooth.squeeze(0)
            g_raw = g_raw.squeeze(0)
            g_eff = g_eff.squeeze(0)
        if return_aux:
            return {
                "est_spec": est_spec,
                "stage1_spec": stage1_spec,
                "p_raw": p_raw,
                "p_smooth": p_smooth,
                "g_raw": g_raw,
                "g_eff": g_eff,
            }
        return est_spec

    def forward(
        self,
        wav: torch.Tensor,
        return_aux: bool = False,
        df_scale: float = 1.0,
        use_postfilter: bool = True,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        squeeze = wav.dim() == 1
        if squeeze:
            wav = wav.unsqueeze(0)
        n_samples = wav.shape[-1]
        spec = stft(wav.float(), self.cfg.win_len, self.cfg.hop_len, self.cfg.n_fft)
        spec_out = self.forward_spec(
            spec,
            return_aux=return_aux,
            df_scale=df_scale,
            use_postfilter=use_postfilter,
        )
        if return_aux:
            est_wav = istft(spec_out["est_spec"], self.cfg.win_len, self.cfg.hop_len, self.cfg.n_fft, length=n_samples)
            stage1_wav = istft(spec_out["stage1_spec"], self.cfg.win_len, self.cfg.hop_len, self.cfg.n_fft, length=n_samples)
            p_raw = spec_out["p_raw"]
            p_smooth = spec_out["p_smooth"]
            g_raw = spec_out["g_raw"]
            g_eff = spec_out["g_eff"]
            if squeeze:
                est_wav = est_wav.squeeze(0)
                stage1_wav = stage1_wav.squeeze(0)
                p_raw = p_raw.squeeze(0)
                p_smooth = p_smooth.squeeze(0)
                g_raw = g_raw.squeeze(0)
                g_eff = g_eff.squeeze(0)
            return {
                "est_wav": est_wav,
                "stage1_wav": stage1_wav,
                "p_raw": p_raw,
                "p_smooth": p_smooth,
                "g_raw": g_raw,
                "g_eff": g_eff,
            }
        est_wav = istft(spec_out, self.cfg.win_len, self.cfg.hop_len, self.cfg.n_fft, length=n_samples)
        if squeeze:
            est_wav = est_wav.squeeze(0)
        return est_wav

    def forward_with_gains(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_spec(spec, return_aux=True, df_scale=1.0, use_postfilter=self.cfg.use_postfilter)
        return out["est_spec"], out["g_eff"]

    def batch_forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.forward(wav, return_aux=False, df_scale=1.0, use_postfilter=self.cfg.use_postfilter)

    def batch_forward_with_gains(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward(wav, return_aux=True, df_scale=1.0, use_postfilter=self.cfg.use_postfilter)
        return out["est_wav"], out["g_eff"]

    def fuse_bn(self) -> "ERBGTCRN48k":
        return self

    def count_params(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def estimate_macs_per_sec(self) -> float:
        def gru_macs(gru: nn.GRU) -> int:
            return 3 * (gru.input_size * gru.hidden_size + gru.hidden_size * gru.hidden_size)

        macs = 0
        macs += self.in_proj.in_features * self.in_proj.out_features
        macs += gru_macs(self.gru1)
        macs += gru_macs(self.gru2)
        macs += self.gain_head.in_features * self.gain_head.out_features
        macs += self.spp_head.in_features * self.spp_head.out_features
        macs += self.df_head.in_features * self.df_head.out_features
        return float(macs) * self.cfg.frames_per_sec
