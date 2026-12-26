import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .aec_res import AecResHead
from .bwe_declip import (
    BweSynthHead,
    DeclipPreNet,
    PRNG_DEFAULT_SEED,
    continuous_harmonic_exciter,
    continuous_prng_noise,
)
from .df3_core import DF3Core, load_df3_from_zip
from .df3_dsp import (
    FREQ_BINS,
    NB_DF,
    NB_ERB,
    df3_istft,
    df3_stft_streaming_compat,
)
from .qat import QATController, eval_simulated_int8


FILM_TAPS: Tuple[Tuple[str, int], ...] = (
    ("enc_pre", 512),
    ("enc_post", 512),
    ("erb_dec", 512),
    ("df_dec", 256),
    ("corr", 64),
)
FILM_TOTAL_DIM = sum(d for _, d in FILM_TAPS)  # 1856
FILM_SCALE = 1.5


class SpeakerFilmNet(nn.Module):
    """Maps a 128-d L2-normalized speaker embedding to 5 bounded (gamma, beta) FiLM vectors.

    Precomputed once per enrollment in real-time inference (zero per-frame matmuls).
    """

    def __init__(self, spk_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.spk_dim = spk_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(spk_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, 2 * FILM_TOTAL_DIM)
        with torch.no_grad():
            # Small non-zero init preserves near-identity at step 0 while keeping fc1 gradients live.
            nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
            self.fc2.bias.zero_()

    def forward(
        self,
        spk_emb: Tensor,
        spk_mask: Tensor | None = None,
    ) -> Dict[str, Tuple[Tensor, Tensor]]:
        h = self.act(self.fc1(spk_emb.float()))
        raw = self.fc2(h)
        raw_g = raw[..., :FILM_TOTAL_DIM]
        raw_b = raw[..., FILM_TOTAL_DIM:]
        dg = FILM_SCALE * torch.tanh(raw_g)
        b = FILM_SCALE * torch.tanh(raw_b)
        if spk_mask is not None:
            m = spk_mask.to(device=dg.device, dtype=dg.dtype).view(-1, 1)
            dg = dg * m
            b = b * m
        g = 1.0 + dg
        out: Dict[str, Tuple[Tensor, Tensor]] = {}
        pos = 0
        for name, dim in FILM_TAPS:
            out[name] = (g[..., pos : pos + dim], b[..., pos : pos + dim])
            pos += dim
        return out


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
        max_boost: float = 0.0,
        max_eq_db: float = 0.0,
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
        self.max_boost = max_boost
        self.max_eq_db = float(max_eq_db)
        self.max_cplx_scale = max_cplx_scale
        self.signed_eq = self.max_eq_db > 0.0
        self.erb_gate_count = 3 if (self.signed_eq or max_boost > 0.0) else 2
        self.mic_tilt_alpha = 0.04
        self.eq_smooth_alpha = 0.85

        in_dim = emb_dim + (4 if self.signed_eq else 3) * nb_erb
        out_dim = self.erb_gate_count * nb_erb + 2 * nb_df
        self.corr_in = nn.Linear(in_dim, hidden_dim)
        self.corr_act = nn.SiLU()
        self.corr_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.corr_out = nn.Linear(hidden_dim, out_dim)
        self.register_buffer("w_taper", build_cosine_taper(nb_df, flat_end=80), persistent=False)

        self._init_identity(init_bias_gate)

    def _init_identity(self, init_bias_gate: float) -> None:
        with torch.no_grad():
            self.corr_out.weight.zero_()
            if self.signed_eq:
                # Use -3.5 for atten/recover (30x stronger grad than -7.0) and exact 0.0 for signed tanh EQ.
                self.corr_out.bias[: 2 * self.nb_erb].fill_(-3.5)
                self.corr_out.bias[2 * self.nb_erb : 3 * self.nb_erb].zero_()
                self.corr_out.bias[3 * self.nb_erb :].zero_()
            else:
                gate_end = self.erb_gate_count * self.nb_erb
                self.corr_out.bias[:gate_end].fill_(init_bias_gate)
                self.corr_out.bias[gate_end:].zero_()

    def compute_band_features(
        self,
        spec_x: Tensor,
        spec_y: Tensor,
        spec_r: Tensor,
        erb_fb: Tensor,
        eps: float = 1e-12,
    ) -> Tuple[Tensor, Tensor]:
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
        speech_keep = (ey / (ex + eps_t)).clamp(0.0, 1.0)
        if not self.signed_eq:
            return torch.cat([f_y, f_r, f_tilt], dim=-1), speech_keep

        # Slow causal speech-weighted running spectral tilt of denoised speech (estimates persistent mic coloration).
        log_ey = torch.log(ey + eps_t)
        tilt_y = (log_ey - log_ey.mean(dim=-1, keepdim=True)).clamp(-6.0, 6.0)
        ey_mean = ey.mean(dim=-1, keepdim=True)
        ex_mean = ex.mean(dim=-1, keepdim=True)
        frame_keep = (ey_mean / (ex_mean + 1e-12)).clamp(0.0, 1.0)
        frame_db = 10.0 * torch.log10(ey_mean + 1e-12)
        energy_gate = torch.sigmoid((frame_db + 55.0) * 0.2)
        lr_t = self.mic_tilt_alpha * frame_keep * energy_gate  # (B, T, 1)

        b_sz, t_len, _ = tilt_y.shape
        state = torch.zeros(b_sz, self.nb_erb, device=tilt_y.device, dtype=torch.float32)
        mic_tilts = []
        for t in range(t_len):
            a_t = lr_t[:, t, :]
            state = (1.0 - a_t) * state + a_t * tilt_y[:, t, :]
            mic_tilts.append(state)
        f_mic_tilt = torch.stack(mic_tilts, dim=1)
        return torch.cat([f_y, f_r, f_tilt, f_mic_tilt], dim=-1), speech_keep

    def _smooth_eq_db(self, eq_db: Tensor) -> Tensor:
        alpha = self.eq_smooth_alpha
        one_minus = 1.0 - alpha
        b_sz, t_len, _ = eq_db.shape
        state = torch.zeros(b_sz, self.nb_erb, device=eq_db.device, dtype=eq_db.dtype)
        outs = []
        for t in range(t_len):
            state = alpha * state + one_minus * eq_db[:, t, :]
            outs.append(state)
        return torch.stack(outs, dim=1)

    def forward(
        self,
        spec_x: Tensor,
        spec_y: Tensor,
        emb: Tensor,
        erb_fb: Tensor,
        erb_inv_fb: Tensor,
        return_gates: bool = False,
        film_corr: Tuple[Tensor, Tensor] | None = None,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        with torch.amp.autocast(device_type=spec_x.device.type, enabled=False):
            sx = spec_x.to(dtype=torch.complex64)
            sy = spec_y.to(dtype=torch.complex64)
            sr = sx - sy
            band_feats, speech_keep = self.compute_band_features(sx, sy, sr, erb_fb)
            inp = torch.cat([emb.float(), band_feats], dim=-1)

            h = self.corr_act(self.corr_in(inp))
            if film_corr is not None:
                fg, fb = film_corr
                h = h * fg.unsqueeze(1) + fb.unsqueeze(1)
            self.corr_gru.flatten_parameters()
            h, _ = self.corr_gru(h)
            raw = self.corr_out(h)

            b, t_len, _ = raw.shape
            logits_a = raw[..., : self.nb_erb]
            logits_b = raw[..., self.nb_erb : 2 * self.nb_erb]
            if self.signed_eq or self.max_boost > 0.0:
                logits_g = raw[..., 2 * self.nb_erb : 3 * self.nb_erb]
                logits_c = raw[..., 3 * self.nb_erb :]
            else:
                logits_g = None
                logits_c = raw[..., 2 * self.nb_erb :]

            a_erb = self.max_atten * torch.sigmoid(logits_a)
            b_erb = self.max_recover * torch.sigmoid(logits_b) * (1.0 - a_erb)
            inv_fb = erb_inv_fb.to(device=sx.device, dtype=torch.float32)
            a_full = torch.matmul(a_erb, inv_fb)
            b_full = torch.matmul(b_erb, inv_fb)

            base = (1.0 - a_full) * sy + b_full * sr
            eq_db_applied: Tensor | None = None
            if logits_g is not None:
                if self.signed_eq:
                    raw_eq_db = self.max_eq_db * torch.tanh(logits_g)
                    eq_db_smooth = self._smooth_eq_db(raw_eq_db)
                    gate_pos = speech_keep * (1.0 - a_erb)
                    # Note: torch.where(x >= 0, ...) preserves non-zero gradient (gate_pos) at x == 0,
                    # whereas relu(x) - relu(-x) has zero subgradient at x == 0 and deadlocks zero-init.
                    eq_db_applied = torch.where(eq_db_smooth >= 0.0, eq_db_smooth * gate_pos, eq_db_smooth)
                    g_erb = torch.pow(10.0, eq_db_applied * 0.05)
                else:
                    g_erb = 1.0 + self.max_boost * torch.sigmoid(logits_g) * (1.0 - a_erb)
                    eq_db_applied = 20.0 * torch.log10(g_erb.clamp_min(1e-6))
                g_full = torch.matmul(g_erb, inv_fb)
                base = base * g_full

            delta = self.max_cplx_scale * torch.tanh(logits_c.view(b, t_len, self.nb_df, 2))
            taper = self.w_taper.to(device=sx.device, dtype=torch.float32).view(1, 1, self.nb_df)
            sy_lo = sy[..., : self.nb_df]
            c_re = (delta[..., 0] * sy_lo.real - delta[..., 1] * sy_lo.imag) * taper
            c_im = (delta[..., 0] * sy_lo.imag + delta[..., 1] * sy_lo.real) * taper
            c_lo = torch.complex(c_re, c_im)
            c_full = F.pad(c_lo, (0, self.freq_bins - self.nb_df))

            s_hat = base + c_full
            if not return_gates:
                return s_hat
            gates = {"a_erb": a_erb, "b_erb": b_erb}
            if eq_db_applied is not None:
                gates["eq_db"] = eq_db_applied
            return s_hat, gates


class SuiteFilterV5(nn.Module):
    def __init__(
        self,
        df3: DF3Core | None = None,
        freeze_backbone: bool = True,
        enable_erb_boost: bool = False,
        max_atten: float | None = None,
        max_boost: float = 1.5,
        max_eq_db: float | None = None,
        enable_speaker_film: bool = False,
        spk_dim: int = 128,
        enable_bwe_declip: bool = False,
        enable_aec: bool = False,
    ):
        super().__init__()
        self.df3 = df3 if df3 is not None else DF3Core()
        self.erb_boost_enabled = bool(enable_erb_boost)
        resolved_atten = (0.85 if self.erb_boost_enabled else 0.75) if max_atten is None else float(max_atten)
        resolved_eq_db = (12.0 if self.erb_boost_enabled else 0.0) if max_eq_db is None else float(max_eq_db)
        resolved_boost = 0.0 if resolved_eq_db > 0.0 else (float(max_boost) if self.erb_boost_enabled else 0.0)
        self.signed_eq_enabled = resolved_eq_db > 0.0
        self.speaker_film_enabled = bool(enable_speaker_film)
        self.spk_film: SpeakerFilmNet | None = SpeakerFilmNet(spk_dim=spk_dim) if self.speaker_film_enabled else None
        self.bwe_declip_enabled = bool(enable_bwe_declip)
        self.declip_net: DeclipPreNet | None = DeclipPreNet() if self.bwe_declip_enabled else None
        self.bwe_head: BweSynthHead | None = BweSynthHead() if self.bwe_declip_enabled else None
        self.aec_enabled = bool(enable_aec)
        self.aec_head: AecResHead | None = AecResHead(nb_erb=self.df3.nb_erb) if self.aec_enabled else None
        self.correction = LearnedCorrectionNet(
            emb_dim=512,
            nb_erb=self.df3.nb_erb,
            nb_df=self.df3.nb_df,
            freq_bins=self.df3.freq_bins,
            max_atten=resolved_atten,
            max_boost=resolved_boost,
            max_eq_db=resolved_eq_db,
        )
        self.backbone_frozen = False
        self.decoders_only = False
        self.m3_heads_only = False
        self.m4_aec_only = False
        self._qat_controller = QATController(self)
        if freeze_backbone:
            self.freeze_backbone()

    @classmethod
    def from_df3_zip(
        cls,
        zip_path: str | Path,
        freeze_backbone: bool = True,
        device: torch.device | str | None = None,
        enable_erb_boost: bool = False,
        max_atten: float | None = None,
        max_boost: float = 1.5,
        max_eq_db: float | None = None,
        enable_speaker_film: bool = False,
        spk_dim: int = 128,
        enable_bwe_declip: bool = False,
        enable_aec: bool = False,
    ) -> "SuiteFilterV5":
        df3 = load_df3_from_zip(zip_path, strict=True, device=device)
        model = cls(
            df3=df3,
            freeze_backbone=freeze_backbone,
            enable_erb_boost=enable_erb_boost,
            max_atten=max_atten,
            max_boost=max_boost,
            max_eq_db=max_eq_db,
            enable_speaker_film=enable_speaker_film,
            spk_dim=spk_dim,
            enable_bwe_declip=enable_bwe_declip,
            enable_aec=enable_aec,
        )
        if device is not None:
            model = model.to(device)
        return model

    def train(self, mode: bool = True) -> "SuiteFilterV5":
        super().train(mode)
        if self.m4_aec_only:
            self.df3.eval()
            self.correction.eval()
            if self.spk_film is not None:
                self.spk_film.eval()
            if self.declip_net is not None:
                self.declip_net.eval()
            if self.bwe_head is not None:
                self.bwe_head.eval()
            if self.aec_head is not None:
                self.aec_head.train(mode)
        elif self.m3_heads_only:
            self.df3.eval()
            self.correction.eval()
            if self.spk_film is not None:
                self.spk_film.eval()
            if mode and self.bwe_declip_enabled:
                # cuDNN requires GRU modules in train() mode to backprop gradients into DeclipPreNet.
                self.df3.enc.emb_gru.gru.train()
                self.df3.erb_dec.emb_gru.gru.train()
                self.df3.df_dec.df_gru.gru.train()
                self.correction.corr_gru.train()
        elif self.backbone_frozen:
            self.df3.eval()
            if mode and self.speaker_film_enabled:
                # cuDNN requires RNN modules to be in training mode to backprop through them into enc_pre FiLM.
                self.df3.enc.emb_gru.gru.train()
                self.df3.erb_dec.emb_gru.gru.train()
                self.df3.df_dec.df_gru.gru.train()
        elif self.decoders_only:
            self.df3.enc.eval()
            if mode and self.speaker_film_enabled:
                self.df3.enc.emb_gru.gru.train()
        return self

    def freeze_m3_for_m4(self) -> None:
        """Freeze 100% of M3.1 (DF3 + SpkFilm + Corr + Declip + BWE); train only AecResHead."""
        self.backbone_frozen = True
        self.decoders_only = False
        self.m3_heads_only = False
        self.m4_aec_only = True
        self.requires_grad_(False)
        self.df3.eval()
        self.correction.eval()
        if self.spk_film is not None:
            self.spk_film.eval()
        if self.declip_net is not None:
            self.declip_net.eval()
        if self.bwe_head is not None:
            self.bwe_head.eval()
        if self.aec_head is not None:
            self.aec_head.requires_grad_(True)

    def freeze_m2_for_m3(self) -> None:
        """Freeze DF3, SpkFilm, and M1/M2 correction; train only DeclipPreNet + BweSynthHead."""
        self.backbone_frozen = True
        self.decoders_only = False
        self.m3_heads_only = True
        self.requires_grad_(False)
        self.df3.eval()
        self.correction.eval()
        if self.spk_film is not None:
            self.spk_film.eval()
        if self.declip_net is not None:
            self.declip_net.requires_grad_(True)
        if self.bwe_head is not None:
            self.bwe_head.requires_grad_(True)

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        self.decoders_only = False
        self.m3_heads_only = False
        self.df3.requires_grad_(False)
        self.df3.eval()
        self.correction.requires_grad_(True)
        if self.spk_film is not None:
            self.spk_film.requires_grad_(True)
        if self.declip_net is not None:
            self.declip_net.requires_grad_(True)
        if self.bwe_head is not None:
            self.bwe_head.requires_grad_(True)

    def unfreeze_decoders(self) -> None:
        self.backbone_frozen = False
        self.decoders_only = True
        self.m3_heads_only = False
        self.df3.requires_grad_(False)
        self.df3.enc.eval()
        self.df3.erb_dec.requires_grad_(True)
        self.df3.df_dec.requires_grad_(True)
        self.df3.erb_dec.train(self.training)
        self.df3.df_dec.train(self.training)
        self.correction.requires_grad_(True)
        if self.spk_film is not None:
            self.spk_film.requires_grad_(True)
        if self.declip_net is not None:
            self.declip_net.requires_grad_(True)
        if self.bwe_head is not None:
            self.bwe_head.requires_grad_(True)

    def unfreeze_all(self) -> None:
        self.backbone_frozen = False
        self.decoders_only = False
        self.m3_heads_only = False
        self.df3.requires_grad_(True)
        self.df3.train(self.training)
        self.correction.requires_grad_(True)
        if self.spk_film is not None:
            self.spk_film.requires_grad_(True)
        if self.declip_net is not None:
            self.declip_net.requires_grad_(True)
        if self.bwe_head is not None:
            self.bwe_head.requires_grad_(True)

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
        film_total = sum(p.numel() for p in self.spk_film.parameters()) if self.spk_film is not None else 0
        return {
            "total": int(total),
            "trainable": int(trainable),
            "df3": int(df3_total),
            "correction": int(corr_total),
            "spk_film": int(film_total),
        }

    def forward(
        self,
        wav: Tensor,
        return_aux: bool = False,
        spk_emb: Tensor | None = None,
        spk_mask: Tensor | None = None,
        bwe_noise_seed: int = PRNG_DEFAULT_SEED,
        echo_wav: Tensor | None = None,
        far_aligned_wav: Tensor | None = None,
        far_active: Tensor | None = None,
        erle_db: Tensor | None = None,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        squeeze = wav.ndim == 1
        x = wav.unsqueeze(0) if squeeze else wav
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            declip_wav = x_f
            declip_gate: Tensor | None = None
            if self.declip_net is not None:
                declip_wav, declip_gate, _ = self.declip_net(x_f)

            spec_x, orig_len = df3_stft_streaming_compat(
                declip_wav,
                window=self.df3.window,
                fft_size=self.df3.fft_size,
                hop_size=self.df3.hop_size,
                extra_frames=1,
            )
            film: Dict[str, Tuple[Tensor, Tensor]] | None = None
            if self.spk_film is not None and spk_emb is not None:
                emb_in = spk_emb.unsqueeze(0) if spk_emb.ndim == 1 else spk_emb
                film = self.spk_film(emb_in, spk_mask=spk_mask)

            if self.backbone_frozen and film is None and not declip_wav.requires_grad:
                with torch.no_grad():
                    spec_y, emb, erb_mask, lsnr = self.df3.forward_spec(spec_x, streaming_gru_init=True)
            else:
                spec_y, emb, erb_mask, lsnr = self.df3.forward_spec(spec_x, streaming_gru_init=True, film=film)

            film_corr = film["corr"] if film is not None else None
            s_hat = self.correction(
                spec_x,
                spec_y,
                emb,
                self.df3.erb_fb,
                self.df3.erb_inv_fb,
                film_corr=film_corr,
            )

            bwe_aux: Dict[str, Tensor] | None = None
            s_final = s_hat
            if self.bwe_head is not None:
                h_cont = continuous_harmonic_exciter(declip_wav.detach())
                spec_harm, _ = df3_stft_streaming_compat(
                    h_cont,
                    window=self.df3.window,
                    fft_size=self.df3.fft_size,
                    hop_size=self.df3.hop_size,
                    extra_frames=1,
                )
                noise_np = continuous_prng_noise(declip_wav.shape[-1], seed=bwe_noise_seed)
                noise_t = torch.from_numpy(noise_np).to(device=declip_wav.device).unsqueeze(0).expand(declip_wav.shape[0], -1)
                spec_noise, _ = df3_stft_streaming_compat(
                    noise_t,
                    window=self.df3.window,
                    fft_size=self.df3.fft_size,
                    hop_size=self.df3.hop_size,
                    extra_frames=1,
                )
                s_final, bwe_aux = self.bwe_head(
                    s_hat,
                    spec_x,
                    spec_harm,
                    spec_noise,
                    self.df3.erb_fb,
                    self.df3.erb_inv_fb,
                )

            aec_aux: Dict[str, Tensor] | None = None
            if self.aec_head is not None and echo_wav is not None and far_aligned_wav is not None:
                ew = echo_wav.unsqueeze(0) if echo_wav.ndim == 1 else echo_wav
                fw = far_aligned_wav.unsqueeze(0) if far_aligned_wav.ndim == 1 else far_aligned_wav
                spec_echo, _ = df3_stft_streaming_compat(
                    ew.float(),
                    window=self.df3.window,
                    fft_size=self.df3.fft_size,
                    hop_size=self.df3.hop_size,
                    extra_frames=1,
                )
                spec_far, _ = df3_stft_streaming_compat(
                    fw.float(),
                    window=self.df3.window,
                    fft_size=self.df3.fft_size,
                    hop_size=self.df3.hop_size,
                    extra_frames=1,
                )
                t_frames = s_final.shape[1]
                if far_active is None:
                    fa_t = torch.ones(s_final.shape[0], t_frames, device=s_final.device, dtype=torch.float32)
                else:
                    fa_in = far_active.unsqueeze(0) if far_active.ndim == 1 else far_active
                    fa_in = fa_in.to(device=s_final.device, dtype=torch.float32)
                    if fa_in.shape[1] < t_frames:
                        fa_t = F.pad(fa_in, (0, t_frames - fa_in.shape[1]), value=0.0)
                    else:
                        fa_t = fa_in[:, :t_frames]
                if erle_db is None:
                    er_t = torch.zeros(s_final.shape[0], t_frames, device=s_final.device, dtype=torch.float32)
                else:
                    er_in = erle_db.unsqueeze(0) if erle_db.ndim == 1 else erle_db
                    er_in = er_in.to(device=s_final.device, dtype=torch.float32)
                    if er_in.shape[1] < t_frames:
                        er_t = F.pad(er_in, (0, t_frames - er_in.shape[1]), value=0.0)
                    else:
                        er_t = er_in[:, :t_frames]
                s_final, aec_aux = self.aec_head(
                    s_final,
                    spec_x,
                    spec_echo,
                    spec_far,
                    fa_t,
                    er_t,
                    self.df3.erb_fb,
                    self.df3.erb_inv_fb,
                )

            trim = self.df3.fft_size - self.df3.hop_size
            est_wav = df3_istft(
                s_final,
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
            aux: Dict[str, Tensor] = {
                "df3_wav": df3_wav.squeeze(0) if squeeze else df3_wav,
                "spec_x": spec_x.squeeze(0) if squeeze else spec_x,
                "spec_y": spec_y.squeeze(0) if squeeze else spec_y,
                "spec_hat": s_hat.squeeze(0) if squeeze else s_hat,
                "spec_final": s_final.squeeze(0) if squeeze else s_final,
                "erb_mask": erb_mask.squeeze(0) if squeeze else erb_mask,
                "lsnr": lsnr.squeeze(0) if squeeze else lsnr,
            }
            if declip_gate is not None:
                aux["declip_wav"] = declip_wav.squeeze(0) if squeeze else declip_wav
                aux["declip_gate"] = declip_gate.squeeze(0) if squeeze else declip_gate
            if aec_aux is not None:
                for k, v in aec_aux.items():
                    aux[k] = v.squeeze(0) if squeeze else v
            if bwe_aux is not None:
                aux["bw_logits"] = bwe_aux["bw_logits"].squeeze(0) if squeeze else bwe_aux["bw_logits"]
                aux["bw_probs"] = bwe_aux["bw_probs"].squeeze(0) if squeeze else bwe_aux["bw_probs"]
                aux["bwe_active_frames"] = (
                    bwe_aux["active_frames"].squeeze(0) if squeeze else bwe_aux["active_frames"]
                )
            return (est_wav.squeeze(0) if squeeze else est_wav), aux
