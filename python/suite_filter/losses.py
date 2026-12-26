from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .df3_dsp import FFT_SIZE, NB_ERB, SAMPLE_RATE, build_erb_fb, erb_widths


def _safe_stft(wav: Tensor, n_fft: int, hop_length: int, window: Tensor) -> Tensor:
    x = wav.float()
    if x.shape[-1] < n_fft:
        x = F.pad(x, (0, n_fft - x.shape[-1]))
    return torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window.to(device=x.device, dtype=torch.float32),
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )


def _compute_asymmetric_mag_weight(
    m_est: Tensor,
    m_tgt: Tensor,
    tgt_spec: Tensor,
    noise_spec: Tensor,
    freq_hz: Tensor,
    speech_active: Tensor,
    eps: float = 1e-10,
) -> Tuple[Tensor, Tensor]:
    s_pow = tgt_spec.real.square() + tgt_spec.imag.square()
    n_pow = noise_spec.real.square() + noise_spec.imag.square()
    p = s_pow / (s_pow + n_pow + eps)

    over_est = m_est > m_tgt
    is_noise_dom = p < 0.1
    is_speech_dom = p > 0.5
    in_presence = ((freq_hz >= 1500.0) & (freq_hz <= 9000.0)).view(1, -1, 1)

    w_noise_dom = torch.where(over_est, 3.0, 1.0)
    w_speech_under = torch.where(in_presence, 2.2, 1.8)
    w_speech_dom = torch.where(over_est, 1.0, w_speech_under)
    w_ambig = torch.full_like(p, 1.2)

    w = torch.where(is_noise_dom, w_noise_dom, torch.where(is_speech_dom, w_speech_dom, w_ambig))
    active_mask = speech_active.view(-1, 1, 1)
    w = torch.where(active_mask, w, torch.full_like(w, 3.5))
    return w, p


def _sisdr_per_clip(est: Tensor, tgt: Tensor, cap_db: float = 30.0) -> Tensor:
    s = tgt - tgt.mean(dim=-1, keepdim=True)
    x = est - est.mean(dim=-1, keepdim=True)
    s_energy = s.square().sum(dim=-1) + 1e-10
    alpha = (x * s).sum(dim=-1) / s_energy
    s_target = alpha.unsqueeze(-1) * s
    e_noise = x - s_target
    t_pow = s_target.square().sum(dim=-1) + 1e-10
    n_pow = e_noise.square().sum(dim=-1) + 1e-10
    sisdr_db = 10.0 * torch.log10(t_pow / n_pow)
    return sisdr_db.clamp(-cap_db, cap_db)


class SuiteFilterLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        complex_fft_sizes: Tuple[int, ...] = (512, 960, 1024, 2048),
        mag_fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048),
        gamma: float = 0.3,
        w_complex: float = 0.25,
        w_mag: float = 0.24,
        w_sisdr: float = 0.17,
        w_l1: float = 0.09,
        w_erb_corr: float = 0.06,
        w_anchor: float = 0.10,
        w_resid: float = 0.06,
        w_eq_env: float = 0.0,
        w_tail: float = 0.0,
        trust_weight: float = 0.0,
        sisdr_cap_db: float = 30.0,
        high_snr_anchor_db: float = 12.0,
        scale_complex: float = 34.0,
        scale_mag: float = 87.0,
        scale_sisdr: float = 1.0 / 20.0,
        scale_l1: float = 13.0,
        scale_erb_corr: float = 12.0,
        scale_anchor: float = 1.0,
        scale_anchor_mag: float = 87.0,
        scale_anchor_sisdr: float = 1.0 / 20.0,
        scale_resid: float = 32.0,
        scale_eq_env: float = 1.0 / 6.0,
        scale_tail: float = 1.0 / 10.0,
        scale_trust: float = 34.0,
        noise_only_energy_weight: float = 0.25,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.complex_fft_sizes = complex_fft_sizes
        self.mag_fft_sizes = mag_fft_sizes
        self.gamma = gamma
        self.w_complex = w_complex
        self.w_mag = w_mag
        self.w_sisdr = w_sisdr
        self.w_l1 = w_l1
        self.w_erb_corr = w_erb_corr
        self.w_anchor = w_anchor
        self.w_resid = w_resid
        self.w_eq_env = w_eq_env
        self.w_tail = w_tail
        self.trust_weight = trust_weight
        self.sisdr_cap_db = sisdr_cap_db
        self.high_snr_anchor_db = high_snr_anchor_db
        self.scale_complex = scale_complex
        self.scale_mag = scale_mag
        self.scale_sisdr = scale_sisdr
        self.scale_l1 = scale_l1
        self.scale_erb_corr = scale_erb_corr
        self.scale_anchor = scale_anchor
        self.scale_anchor_mag = scale_anchor_mag
        self.scale_anchor_sisdr = scale_anchor_sisdr
        self.scale_resid = scale_resid
        self.scale_eq_env = scale_eq_env
        self.scale_tail = scale_tail
        self.scale_trust = scale_trust
        self.noise_only_energy_weight = noise_only_energy_weight

        all_sizes = sorted(set(complex_fft_sizes) | set(mag_fft_sizes) | {FFT_SIZE})
        for n_fft in all_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
            freqs = torch.linspace(0.0, sample_rate * 0.5, n_fft // 2 + 1, dtype=torch.float32)
            self.register_buffer(f"freqs_{n_fft}", freqs, persistent=False)

        widths = erb_widths(sample_rate, FFT_SIZE, NB_ERB, 2)
        self.register_buffer("erb_fb", build_erb_fb(widths, normalized=True, inverse=False), persistent=False)
        # Center frequency (Hz) of each ERB band for speech-presence / HF EQ weighting.
        centers = []
        cur_bin = 0
        hz_per_bin = float(sample_rate) / float(FFT_SIZE)
        for w in widths:
            centers.append((cur_bin + 0.5 * float(w)) * hz_per_bin)
            cur_bin += int(w)
        erb_hz = torch.tensor(centers, dtype=torch.float32)
        # Emphasize 2..10 kHz brightness/presence and 150..500 Hz mud control.
        eq_band_w = torch.ones(NB_ERB, dtype=torch.float32)
        eq_band_w = torch.where((erb_hz >= 2000.0) & (erb_hz <= 10000.0), torch.full_like(eq_band_w, 2.2), eq_band_w)
        eq_band_w = torch.where((erb_hz >= 150.0) & (erb_hz <= 500.0), torch.full_like(eq_band_w, 1.4), eq_band_w)
        eq_band_w = torch.where(erb_hz > 14000.0, torch.full_like(eq_band_w, 0.4), eq_band_w)
        self.register_buffer("eq_band_w", eq_band_w, persistent=False)
        self.register_buffer("erb_hz", erb_hz, persistent=False)

    def _get_win(self, n_fft: int, device: torch.device) -> Tensor:
        return getattr(self, f"win_{n_fft}").to(device=device, dtype=torch.float32)

    def _get_freqs(self, n_fft: int, device: torch.device) -> Tensor:
        return getattr(self, f"freqs_{n_fft}").to(device=device, dtype=torch.float32)

    def _compress_complex(self, spec: Tensor, eps: float = 1e-8) -> Tensor:
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + eps)
        scale = mag.pow(self.gamma - 1.0)
        return torch.stack([spec.real * scale, spec.imag * scale], dim=-1)

    def _compress_mag(self, spec: Tensor, eps: float = 1e-8) -> Tensor:
        return (spec.real.square() + spec.imag.square() + eps).pow(0.5 * self.gamma)

    def _complex_stft_loss(self, est: Tensor, tgt: Tensor) -> Tensor:
        total = torch.zeros((), device=est.device, dtype=torch.float32)
        for n_fft in self.complex_fft_sizes:
            win = self._get_win(n_fft, est.device)
            hop = n_fft // 4
            s_est = _safe_stft(est, n_fft, hop, win)
            s_tgt = _safe_stft(tgt, n_fft, hop, win)
            c_est = self._compress_complex(s_est)
            c_tgt = self._compress_complex(s_tgt)
            total = total + (c_est - c_tgt).square().mean()
        return total / float(len(self.complex_fft_sizes))

    def _per_clip_mag_and_resid(self, est: Tensor, tgt: Tensor, noisy: Tensor) -> Tuple[Tensor, Tensor]:
        b = est.shape[0]
        per_clip_mag = torch.zeros(b, device=est.device, dtype=torch.float32)
        per_clip_resid = torch.zeros(b, device=est.device, dtype=torch.float32)
        noise = noisy - tgt
        tgt_rms = tgt.square().mean(dim=-1).sqrt()
        speech_active = tgt_rms > 1e-4

        for n_fft in self.mag_fft_sizes:
            win = self._get_win(n_fft, est.device)
            hop = n_fft // 4
            freqs = self._get_freqs(n_fft, est.device)
            s_est = _safe_stft(est, n_fft, hop, win)
            s_tgt = _safe_stft(tgt, n_fft, hop, win)
            s_nse = _safe_stft(noise, n_fft, hop, win)
            m_est = self._compress_mag(s_est)
            m_tgt = self._compress_mag(s_tgt)
            w, p = _compute_asymmetric_mag_weight(m_est, m_tgt, s_tgt, s_nse, freqs, speech_active)
            diff = (m_est - m_tgt).square() * w
            per_clip_mag = per_clip_mag + diff.mean(dim=(1, 2))

            noise_only_mask = torch.where(
                speech_active.view(-1, 1, 1),
                (p < 0.08).to(dtype=m_est.dtype),
                torch.ones_like(m_est),
            )
            e_num = (m_est.square() * noise_only_mask).sum(dim=(1, 2))
            e_den = noise_only_mask.sum(dim=(1, 2)).clamp_min(1.0)
            resid_e = e_num / e_den

            if m_est.shape[-1] > 1:
                pair_mask = noise_only_mask[..., 1:] * noise_only_mask[..., :-1]
                flux_sq = (m_est[..., 1:] - m_est[..., :-1]).square()
                f_num = (flux_sq * pair_mask).sum(dim=(1, 2))
                f_den = pair_mask.sum(dim=(1, 2)).clamp_min(1.0)
                resid_f = f_num / f_den
            else:
                resid_f = torch.zeros_like(resid_e)

            per_clip_resid = per_clip_resid + resid_e + 0.5 * resid_f

        n_res = float(len(self.mag_fft_sizes))
        return per_clip_mag / n_res, (per_clip_resid / n_res).mean()

    def _sisdr_loss(self, est: Tensor, tgt: Tensor, noisy: Tensor) -> Tuple[Tensor, Tensor]:
        tgt_rms = tgt.square().mean(dim=-1).sqrt()
        speech_active = tgt_rms > 1e-4
        sisdr_db = _sisdr_per_clip(est, tgt, cap_db=self.sisdr_cap_db)
        speech_loss = -sisdr_db

        noisy_rms = noisy.square().mean(dim=-1).sqrt() + 1e-6
        est_rms = est.square().mean(dim=-1).sqrt()
        noise_only_loss = self.noise_only_energy_weight * (est_rms / noisy_rms) * 15.0

        per_clip = torch.where(speech_active, speech_loss, noise_only_loss)
        return per_clip.mean(), sisdr_db

    def _norm_l1_loss(self, est: Tensor, tgt: Tensor, noisy: Tensor) -> Tensor:
        tgt_rms = tgt.square().mean(dim=-1, keepdim=True).sqrt()
        noisy_rms = noisy.square().mean(dim=-1, keepdim=True).sqrt()
        denom = torch.where(tgt_rms > 1e-4, tgt_rms, noisy_rms) + 1e-6
        return ((est - tgt).abs() / denom).mean()

    def _erb_corr_loss(self, est: Tensor, tgt: Tensor) -> Tensor:
        tgt_rms = tgt.square().mean(dim=-1).sqrt()
        active = tgt_rms > 1e-4
        if not active.any():
            return torch.zeros((), device=est.device, dtype=torch.float32)

        win = self._get_win(FFT_SIZE, est.device)
        fb = self.erb_fb.to(device=est.device, dtype=torch.float32)
        s_est = _safe_stft(est[active], FFT_SIZE, 240, win).transpose(1, 2)
        s_tgt = _safe_stft(tgt[active], FFT_SIZE, 240, win).transpose(1, 2)
        e_est = torch.matmul(s_est.real.square() + s_est.imag.square(), fb)
        e_tgt = torch.matmul(s_tgt.real.square() + s_tgt.imag.square(), fb)
        env_est = torch.log(e_est + 1e-10)
        env_tgt = torch.log(e_tgt + 1e-10)

        env_est_c = env_est - env_est.mean(dim=1, keepdim=True)
        env_tgt_c = env_tgt - env_tgt.mean(dim=1, keepdim=True)
        num = (env_est_c * env_tgt_c).sum(dim=1)
        den = (env_est_c.square().sum(dim=1) * env_tgt_c.square().sum(dim=1) + 1e-8).sqrt()
        corr = (num / den).clamp(-1.0, 1.0)
        valid_band = env_tgt_c.square().mean(dim=1) > 1e-6
        if not valid_band.any():
            return torch.zeros((), device=est.device, dtype=torch.float32)
        return (1.0 - corr[valid_band]).mean()

    def _anchor_loss(
        self,
        mag_est_per_clip: Tensor,
        sisdr_est_per_clip: Tensor,
        est: Tensor,
        tgt: Tensor,
        noisy: Tensor,
        df3_wav: Tensor | None,
        no_anchor_mask: Tensor | None = None,
    ) -> Tensor:
        if df3_wav is None:
            return torch.zeros((), device=est.device, dtype=torch.float32)
        noise = noisy - tgt
        s_pow = tgt.square().mean(dim=-1)
        n_pow = noise.square().mean(dim=-1)
        snr_db = 10.0 * torch.log10((s_pow + 1e-12) / (n_pow + 1e-12))
        high_snr = (s_pow.sqrt() > 1e-4) & (snr_db >= self.high_snr_anchor_db)
        if no_anchor_mask is not None:
            high_snr = high_snr & (~no_anchor_mask.to(device=est.device, dtype=torch.bool))
        if not high_snr.any():
            return torch.zeros((), device=est.device, dtype=torch.float32)
        with torch.no_grad():
            mag_df3, _ = self._per_clip_mag_and_resid(df3_wav[high_snr], tgt[high_snr], noisy[high_snr])
            sisdr_df3 = _sisdr_per_clip(df3_wav[high_snr], tgt[high_snr], cap_db=self.sisdr_cap_db)
        mag_hinge = F.relu(mag_est_per_clip[high_snr] - mag_df3) * self.scale_anchor_mag
        sisdr_hinge = F.relu(sisdr_df3 - sisdr_est_per_clip[high_snr]) * self.scale_anchor_sisdr
        return (mag_hinge + 0.5 * sisdr_hinge).mean()

    def _trust_loss(
        self,
        est: Tensor,
        df3_wav: Tensor | None,
        no_anchor_mask: Tensor | None = None,
    ) -> Tensor:
        if df3_wav is None or self.trust_weight <= 0.0:
            return torch.zeros((), device=est.device, dtype=torch.float32)
        if no_anchor_mask is not None:
            keep = ~no_anchor_mask.to(device=est.device, dtype=torch.bool)
            if not keep.any():
                return torch.zeros((), device=est.device, dtype=torch.float32)
            return self._complex_stft_loss(est[keep], df3_wav[keep].detach())
        return self._complex_stft_loss(est, df3_wav.detach())

    def _eq_envelope_and_tail_loss(
        self,
        est: Tensor,
        tgt: Tensor,
        reverb_mask: Tensor | None = None,
    ) -> Tuple[Tensor, Tensor]:
        zero = torch.zeros((), device=est.device, dtype=torch.float32)
        if self.w_eq_env <= 0.0 and self.w_tail <= 0.0:
            return zero, zero

        tgt_rms = tgt.square().mean(dim=-1).sqrt()
        active_clip = tgt_rms > 1e-4
        if not active_clip.any():
            return zero, zero

        win = self._get_win(FFT_SIZE, est.device)
        fb = self.erb_fb.to(device=est.device, dtype=torch.float32)
        s_est = _safe_stft(est, FFT_SIZE, 480, win).transpose(1, 2)  # (B, T, F)
        s_tgt = _safe_stft(tgt, FFT_SIZE, 480, win).transpose(1, 2)
        e_est = torch.matmul(s_est.real.square() + s_est.imag.square(), fb)  # (B, T, 32)
        e_tgt = torch.matmul(s_tgt.real.square() + s_tgt.imag.square(), fb)

        # Frame-level target energy to separate active speech frames from quiet/post-speech reverb-tail frames.
        frame_tgt_e = e_tgt.mean(dim=-1)  # (B, T)
        clip_peak_e = frame_tgt_e.amax(dim=-1, keepdim=True).clamp_min(1e-10)
        speech_frame = (frame_tgt_e > clip_peak_e * 0.02) & active_clip.unsqueeze(-1)  # >-17 dB below peak
        quiet_frame = (frame_tgt_e < clip_peak_e * 0.005) & active_clip.unsqueeze(-1)  # <-23 dB below peak

        l_eq = zero
        if self.w_eq_env > 0.0 and speech_frame.any():
            # Level-normalized per-clip speech-active ERB spectral profile in dB (direct EQ/tilt loss).
            sf_w = speech_frame.to(dtype=torch.float32).unsqueeze(-1)  # (B, T, 1)
            sf_den = sf_w.sum(dim=1).clamp_min(1.0)  # (B, 1)
            prof_est = (e_est * sf_w).sum(dim=1) / sf_den  # (B, 32)
            prof_tgt = (e_tgt * sf_w).sum(dim=1) / sf_den
            # Normalize overall energy per clip so loss focuses on spectral shape/EQ balance, not DC loudness.
            prof_est = prof_est / prof_est.mean(dim=-1, keepdim=True).clamp_min(1e-10)
            prof_tgt = prof_tgt / prof_tgt.mean(dim=-1, keepdim=True).clamp_min(1e-10)
            db_est = 10.0 * torch.log10(prof_est + 1e-6)
            db_tgt = 10.0 * torch.log10(prof_tgt + 1e-6)
            err_db = db_est - db_tgt  # negative = under-restored
            hf_mask = (self.erb_hz.to(est.device) >= 2000.0) & (self.erb_hz.to(est.device) <= 10000.0)
            asym = torch.where((err_db < 0.0) & hf_mask.unsqueeze(0), torch.full_like(err_db, 1.8), torch.ones_like(err_db))
            bw = self.eq_band_w.to(est.device).unsqueeze(0) * asym
            # Also add frame-level speech ERB dB matching so transient sibilants/consonants get restored cleanly.
            f_db_est = 10.0 * torch.log10(e_est + 1e-8)
            f_db_tgt = 10.0 * torch.log10(e_tgt + 1e-8)
            f_err = (f_db_est - f_db_tgt).abs() * self.eq_band_w.to(est.device).view(1, 1, -1)
            frame_l1 = (f_err * sf_w).sum() / (sf_w.sum().clamp_min(1.0) * float(NB_ERB))
            clip_valid = (speech_frame.sum(dim=1) >= 4).to(dtype=torch.float32)
            prof_l1 = ((err_db.abs() * bw).mean(dim=-1) * clip_valid).sum() / clip_valid.sum().clamp_min(1.0)
            l_eq = prof_l1 + 0.35 * frame_l1

        l_tail = zero
        if self.w_tail > 0.0:
            q_mask = quiet_frame
            if reverb_mask is not None:
                q_mask = q_mask & reverb_mask.to(device=est.device, dtype=torch.bool).unsqueeze(-1)
            if q_mask.any():
                # Penalize excess energy in quiet/post-speech windows (reverb tails).
                db_est_f = 10.0 * torch.log10(e_est.mean(dim=-1) + 1e-9)
                db_tgt_f = 10.0 * torch.log10(e_tgt.mean(dim=-1) + 1e-9)
                excess_db = F.relu(db_est_f - db_tgt_f)
                q_w = q_mask.to(dtype=torch.float32)
                l_tail = (excess_db * q_w).sum() / q_w.sum().clamp_min(1.0)

        return l_eq, l_tail

    def forward(
        self,
        est: Tensor,
        tgt: Tensor,
        noisy: Tensor,
        df3_wav: Tensor | None = None,
        no_anchor_mask: Tensor | None = None,
        reverb_mask: Tensor | None = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=est.device.type, enabled=False):
            e = est.float()
            t = tgt.float()
            n = noisy.float()
            d = df3_wav.float() if df3_wav is not None else None

            l_complex = self._complex_stft_loss(e, t) * self.scale_complex
            mag_per_clip, resid_raw = self._per_clip_mag_and_resid(e, t, n)
            l_mag = mag_per_clip.mean() * self.scale_mag
            l_resid = resid_raw * self.scale_resid
            sisdr_raw, sisdr_per_clip = self._sisdr_loss(e, t, n)
            l_sisdr = sisdr_raw * self.scale_sisdr
            l_l1 = self._norm_l1_loss(e, t, n) * self.scale_l1
            l_erb = self._erb_corr_loss(e, t) * self.scale_erb_corr
            l_anchor = self._anchor_loss(
                mag_per_clip,
                sisdr_per_clip,
                e,
                t,
                n,
                d,
                no_anchor_mask=no_anchor_mask,
            ) * self.scale_anchor
            l_trust = self._trust_loss(e, d, no_anchor_mask=no_anchor_mask) * self.scale_trust
            eq_raw, tail_raw = self._eq_envelope_and_tail_loss(e, t, reverb_mask=reverb_mask)
            l_eq_env = eq_raw * self.scale_eq_env
            l_tail = tail_raw * self.scale_tail

            total = (
                self.w_complex * l_complex
                + self.w_mag * l_mag
                + self.w_sisdr * l_sisdr
                + self.w_l1 * l_l1
                + self.w_erb_corr * l_erb
                + self.w_anchor * l_anchor
                + self.w_resid * l_resid
                + self.w_eq_env * l_eq_env
                + self.w_tail * l_tail
                + self.trust_weight * l_trust
            )
            stats = {
                "loss": float(total.detach().item()),
                "complex": float(l_complex.detach().item()),
                "mag": float(l_mag.detach().item()),
                "sisdr": float(l_sisdr.detach().item()),
                "l1": float(l_l1.detach().item()),
                "erb_corr": float(l_erb.detach().item()),
                "anchor": float(l_anchor.detach().item()),
                "resid": float(l_resid.detach().item()),
                "eq_env": float(l_eq_env.detach().item()),
                "tail": float(l_tail.detach().item()),
                "trust": float(l_trust.detach().item()),
            }
            return total, stats
