import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HOP_LEN, N_ERB_BANDS, N_FFT, N_LOW_BINS, SAMPLE_RATE, WIN_LEN
from .dsp import build_erb_matrices, stft


def si_snr(est: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    est_zm = est - est.mean(dim=-1, keepdim=True)
    target_zm = target - target.mean(dim=-1, keepdim=True)
    dot = (est_zm * target_zm).sum(dim=-1, keepdim=True)
    target_pow = (target_zm * target_zm).sum(dim=-1, keepdim=True).clamp_min(eps)
    proj = (dot / target_pow) * target_zm
    noise = est_zm - proj
    num = (proj * proj).sum(dim=-1).clamp_min(eps)
    den = (noise * noise).sum(dim=-1).clamp_min(eps)
    return 10.0 * torch.log10(num / den)


def _hz_to_bark(hz: np.ndarray) -> np.ndarray:
    return 13.0 * np.arctan(0.00076 * hz) + 3.5 * np.arctan((hz / 7500.0) ** 2)


def _build_bark_matrix(n_fft: int, sample_rate: int, n_bands: int = 24) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    barks = _hz_to_bark(freqs)
    edges = np.linspace(_hz_to_bark(np.array([50.0]))[0], _hz_to_bark(np.array([16000.0]))[0], n_bands + 2)
    mat = np.zeros((n_bands, n_bins), dtype=np.float32)
    for k in range(n_bands):
        lo, mid, hi = edges[k], edges[k + 1], edges[k + 2]
        left = np.clip((barks - lo) / max(mid - lo, 1e-6), 0.0, 1.0)
        right = np.clip((hi - barks) / max(hi - mid, 1e-6), 0.0, 1.0)
        tri = np.minimum(left, right)
        s = tri.sum()
        if s > 1e-8:
            mat[k] = tri / s
    return mat


def _speech_dominance(
    s_pow: torch.Tensor,
    n_pow: torch.Tensor,
    eps: float = 1e-10,
) -> torch.Tensor:
    ratio = s_pow / (s_pow + n_pow + eps)
    return torch.where(s_pow < eps, torch.zeros_like(ratio), ratio)


def _asymmetric_weights(
    mc_est: torch.Tensor,
    mc_tgt: torch.Tensor,
    p_gt: torch.Tensor,
    hf_mask: torch.Tensor | None,
    noise_clip_mask: torch.Tensor,
    noise_bin_mask: torch.Tensor,
) -> torch.Tensor:
    w_under = 1.0 + 1.0 * p_gt
    if hf_mask is not None:
        w_under = w_under + torch.where(p_gt > 0.5, 0.3 * hf_mask, torch.zeros_like(p_gt))
    w_over = 2.0 - 1.0 * p_gt
    w_over = torch.where(noise_bin_mask, torch.full_like(w_over, 3.0), w_over)
    w = torch.where(mc_est < mc_tgt, w_under, w_over)
    w = torch.where(noise_clip_mask, torch.full_like(w, 3.0), w)
    return w


class MultiResCompressedSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        sample_rate: int = SAMPLE_RATE,
        power_exp: float = 0.5,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.power_exp = power_exp
        self.eps = eps
        for n_fft in fft_sizes:
            win = torch.hann_window(n_fft, periodic=True)
            self.register_buffer(f"win_{n_fft}", win, persistent=False)
            freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
            hf_mask = ((freqs >= 1200.0) & (freqs <= 9000.0)).float().view(1, -1, 1)
            self.register_buffer(f"hf_mask_{n_fft}", hf_mask, persistent=False)

    def forward(
        self,
        est: torch.Tensor,
        target: torch.Tensor,
        mix: torch.Tensor | None = None,
        is_noise_only: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if est.dim() == 1:
            est = est.unsqueeze(0)
            target = target.unsqueeze(0)
            if mix is not None:
                mix = mix.unsqueeze(0)
        batch = est.shape[0]
        if is_noise_only is None:
            noise_clip = (target * target).mean(dim=-1) < 1e-8
        else:
            noise_clip = is_noise_only.bool().view(batch) | ((target * target).mean(dim=-1) < 1e-8)
        nc_mask = noise_clip.view(batch, 1, 1)

        total_mag = est.new_zeros(())
        total_cplx = est.new_zeros(())
        total_resid = est.new_zeros(())

        for n_fft in self.fft_sizes:
            win = getattr(self, f"win_{n_fft}").to(device=est.device, dtype=torch.float32)
            hf_mask = getattr(self, f"hf_mask_{n_fft}").to(device=est.device, dtype=torch.float32)
            hop = n_fft // 2
            e_f = est.float()
            t_f = target.float()
            s_est = torch.stft(e_f, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            s_tgt = torch.stft(t_f, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)

            p_est = s_est.real * s_est.real + s_est.imag * s_est.imag
            p_tgt = s_tgt.real * s_tgt.real + s_tgt.imag * s_tgt.imag

            if mix is not None:
                m_f = mix.float()
                s_mix = torch.stft(m_f, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
                n_re = s_mix.real - s_tgt.real
                n_im = s_mix.imag - s_tgt.imag
                p_noi = n_re * n_re + n_im * n_im
            else:
                p_noi = torch.zeros_like(p_tgt)

            p_gt = _speech_dominance(p_tgt, p_noi)
            noise_bin = p_tgt < 1e-8

            m_est = torch.sqrt(p_est + self.eps)
            m_tgt = torch.sqrt(p_tgt + self.eps)
            mc_est = torch.pow(m_est, self.power_exp)
            mc_tgt = torch.pow(m_tgt, self.power_exp)

            w = _asymmetric_weights(mc_est, mc_tgt, p_gt, hf_mask, nc_mask, noise_bin)
            mag_loss = (w * (mc_est - mc_tgt) ** 2).mean()

            sc_est = torch.pow(m_est, self.power_exp - 1.0)
            sc_tgt = torch.pow(m_tgt, self.power_exp - 1.0)
            dr = s_est.real * sc_est - s_tgt.real * sc_tgt
            di = s_est.imag * sc_est - s_tgt.imag * sc_tgt
            cplx_loss = (w * (dr * dr + di * di)).mean()

            low_spp = (p_gt < 0.1).float()
            resid_energy = (low_spp * (mc_est * mc_est)).mean()
            if mc_est.shape[-1] > 1:
                flux = mc_est[..., 1:] - mc_est[..., :-1]
                low_spp_pair = torch.maximum(low_spp[..., 1:], low_spp[..., :-1])
                resid_flux = (low_spp_pair * (flux * flux)).mean()
            else:
                resid_flux = est.new_zeros(())

            total_mag = total_mag + mag_loss
            total_cplx = total_cplx + cplx_loss
            total_resid = total_resid + resid_energy + 0.5 * resid_flux

        scale = 1.0 / len(self.fft_sizes)
        return total_mag * scale, total_cplx * scale, total_resid * scale


class HighFreqERBLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        n_low_bins: int = N_LOW_BINS,
        n_erb_bands: int = N_ERB_BANDS,
        power_exp: float = 0.5,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.n_low_bins = n_low_bins
        self.power_exp = power_exp
        self.eps = eps
        e_mat, _ = build_erb_matrices(sample_rate, n_fft, n_low_bins, n_erb_bands)
        self.register_buffer("E", torch.from_numpy(e_mat), persistent=False)
        self.register_buffer("win", torch.hann_window(n_fft, periodic=True), persistent=False)
        band_weights = torch.linspace(1.0, 1.5, n_erb_bands)
        self.register_buffer("band_weights", band_weights, persistent=False)

    def forward(
        self,
        est: torch.Tensor,
        target: torch.Tensor,
        mix: torch.Tensor | None = None,
        is_noise_only: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if est.dim() == 1:
            est = est.unsqueeze(0)
            target = target.unsqueeze(0)
            if mix is not None:
                mix = mix.unsqueeze(0)
        batch = est.shape[0]
        if is_noise_only is None:
            noise_clip = (target * target).mean(dim=-1) < 1e-8
        else:
            noise_clip = is_noise_only.bool().view(batch) | ((target * target).mean(dim=-1) < 1e-8)
        nc_mask = noise_clip.view(batch, 1, 1)

        hop = self.n_fft // 2
        win = self.win.to(device=est.device, dtype=torch.float32)
        e_mat = self.E.to(device=est.device, dtype=torch.float32)
        s_est = torch.stft(est.float(), n_fft=self.n_fft, hop_length=hop, win_length=self.n_fft, window=win, return_complex=True)
        s_tgt = torch.stft(target.float(), n_fft=self.n_fft, hop_length=hop, win_length=self.n_fft, window=win, return_complex=True)

        p_est = s_est.real[:, self.n_low_bins :, :] ** 2 + s_est.imag[:, self.n_low_bins :, :] ** 2
        p_tgt = s_tgt.real[:, self.n_low_bins :, :] ** 2 + s_tgt.imag[:, self.n_low_bins :, :] ** 2

        if mix is not None:
            s_mix = torch.stft(mix.float(), n_fft=self.n_fft, hop_length=hop, win_length=self.n_fft, window=win, return_complex=True)
            n_re = s_mix.real[:, self.n_low_bins :, :] - s_tgt.real[:, self.n_low_bins :, :]
            n_im = s_mix.imag[:, self.n_low_bins :, :] - s_tgt.imag[:, self.n_low_bins :, :]
            p_noi = n_re * n_re + n_im * n_im
        else:
            p_noi = torch.zeros_like(p_tgt)

        e_est = torch.matmul(p_est.transpose(1, 2), e_mat.t())
        e_tgt = torch.matmul(p_tgt.transpose(1, 2), e_mat.t())
        e_noi = torch.matmul(p_noi.transpose(1, 2), e_mat.t())

        p_gt = _speech_dominance(e_tgt, e_noi)
        noise_bin = e_tgt < 1e-8

        mc_est = torch.pow(torch.sqrt(e_est + self.eps), self.power_exp)
        mc_tgt = torch.pow(torch.sqrt(e_tgt + self.eps), self.power_exp)
        w = _asymmetric_weights(mc_est, mc_tgt, p_gt, None, nc_mask, noise_bin)
        diff = w * (mc_est - mc_tgt) ** 2
        return (diff * self.band_weights.to(device=est.device, dtype=torch.float32)).mean()


class PerceptualBarkLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        fft_sizes: tuple[int, ...] = (512, 1024),
        n_bands: int = 24,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.eps = eps
        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft, periodic=True), persistent=False)
            bark = _build_bark_matrix(n_fft, sample_rate, n_bands=n_bands)
            self.register_buffer(f"bark_{n_fft}", torch.from_numpy(bark), persistent=False)
        band_w = torch.ones(n_bands)
        band_w[3:18] = 1.6
        self.register_buffer("band_weights", band_w, persistent=False)

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = est.new_zeros(())
        for n_fft in self.fft_sizes:
            win = getattr(self, f"win_{n_fft}").to(device=est.device, dtype=torch.float32)
            bark = getattr(self, f"bark_{n_fft}").to(device=est.device, dtype=torch.float32)
            hop = n_fft // 2
            s_est = torch.stft(est.float(), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            s_tgt = torch.stft(target.float(), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            p_est = (s_est.real ** 2 + s_est.imag ** 2).transpose(1, 2)
            p_tgt = (s_tgt.real ** 2 + s_tgt.imag ** 2).transpose(1, 2)
            b_est = torch.log(torch.matmul(p_est, bark.t()) + self.eps)
            b_tgt = torch.log(torch.matmul(p_tgt, bark.t()) + self.eps)
            l1 = (torch.abs(b_est - b_tgt) * self.band_weights.to(device=est.device, dtype=torch.float32)).mean()
            total = total + l1
        return total / len(self.fft_sizes)


def _build_decim_fir_3x(num_taps: int = 31, cutoff: float = 1.0 / 6.0) -> np.ndarray:
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    sinc = 2.0 * cutoff * np.sinc(2.0 * cutoff * n)
    window = np.hanning(num_taps)
    taps = sinc * window
    taps /= np.sum(taps)
    return taps.astype(np.float32)


def _load_torch_pesq() -> nn.Module | None:
    try:
        import typeguard

        typeguard.typechecked = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    except Exception:
        pass
    try:
        from torch_pesq import PesqLoss

        return PesqLoss(0.5, sample_rate=16000)
    except Exception:
        return None


def _bounded_snr_loss(est_a: torch.Tensor, tgt_a: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, float]:
    s_pow = (tgt_a * tgt_a).sum(dim=-1)
    err = est_a - tgt_a
    n_pow = (err * err).sum(dim=-1)
    snr_vals = 10.0 * torch.log10((s_pow + eps) / (n_pow + s_pow * (10.0 ** -3.5) + eps))
    snr_clamped = snr_vals.clamp(-25.0, 35.0)
    loss = (35.0 - snr_clamped).mean() / 60.0
    return loss, float(snr_vals.detach().mean().item())


class ERBGTCRNLoss(nn.Module):
    def __init__(
        self,
        stage: int = 1,
        sample_rate: int = SAMPLE_RATE,
        win_len: int = WIN_LEN,
        hop_len: int = HOP_LEN,
        n_fft: int = N_FFT,
        n_low_bins: int = N_LOW_BINS,
        n_erb_bands: int = N_ERB_BANDS,
        mag_weight: float = 0.30,
        cplx_weight: float = 0.25,
        snr_weight: float = 0.15,
        erb_weight: float = 0.10,
        stage1_weight: float = 0.10,
        spp_weight: float = 0.05,
        resid_weight: float = 0.05,
        loss_scale: float = 1.0,
        pesq_weight: float = 0.25,
        mag_norm: float = 40.0,
        cplx_norm: float = 25.0,
        snr_norm: float = 1.8,
        erb_norm: float = 140.0,
        spp_norm: float = 2.5,
        resid_norm: float = 100.0,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.sample_rate = sample_rate
        self.win_len = win_len
        self.hop_len = hop_len
        self.n_fft = n_fft
        self.n_low_bins = n_low_bins
        self.mag_weight = mag_weight
        self.cplx_weight = cplx_weight
        self.snr_weight = snr_weight
        self.erb_weight = erb_weight
        self.stage1_weight = stage1_weight
        self.spp_weight = spp_weight
        self.resid_weight = resid_weight
        self.loss_scale = loss_scale
        self.pesq_weight = pesq_weight
        self.mag_norm = mag_norm
        self.cplx_norm = cplx_norm
        self.snr_norm = snr_norm
        self.erb_norm = erb_norm
        self.spp_norm = spp_norm
        self.resid_norm = resid_norm

        e_mat, _ = build_erb_matrices(sample_rate, n_fft, n_low_bins, n_erb_bands)
        self.register_buffer("E", torch.from_numpy(e_mat), persistent=False)
        self.mr_stft = MultiResCompressedSTFTLoss(sample_rate=sample_rate)
        self.hf_erb = HighFreqERBLoss(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_low_bins=n_low_bins,
            n_erb_bands=n_erb_bands,
        )
        self.register_buffer(
            "decim_fir",
            torch.from_numpy(_build_decim_fir_3x(31, 1.0 / 6.0)).view(1, 1, -1),
            persistent=False,
        )
        self.pesq_fn = None
        self.uses_torch_pesq = False
        self.bark_fallback = PerceptualBarkLoss(sample_rate=sample_rate)
        if stage >= 3:
            self.pesq_fn = _load_torch_pesq()
            self.uses_torch_pesq = self.pesq_fn is not None

    def _resample_16k(self, wav: torch.Tensor) -> torch.Tensor:
        if self.sample_rate == 48000:
            fir = self.decim_fir.to(device=wav.device, dtype=torch.float32)
            return F.conv1d(wav.float().unsqueeze(1), fir, stride=3, padding=15).squeeze(1)
        target_len = max(1, wav.shape[-1] * 16000 // self.sample_rate)
        return F.interpolate(wav.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)

    def _compute_band_p_gt(self, target: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            s_tgt = stft(target.float(), self.win_len, self.hop_len, self.n_fft)
            s_mix = stft(mix.float(), self.win_len, self.hop_len, self.n_fft)
            s_noi = s_mix - s_tgt
            p_tgt = s_tgt.real * s_tgt.real + s_tgt.imag * s_tgt.imag
            p_noi = s_noi.real * s_noi.real + s_noi.imag * s_noi.imag
            e_mat = self.E.to(device=target.device, dtype=torch.float32)
            t_129 = torch.cat([p_tgt[..., : self.n_low_bins], torch.matmul(p_tgt[..., self.n_low_bins :], e_mat.t())], dim=-1)
            n_129 = torch.cat([p_noi[..., : self.n_low_bins], torch.matmul(p_noi[..., self.n_low_bins :], e_mat.t())], dim=-1)
            return _speech_dominance(t_129, n_129)

    def forward(
        self,
        est: torch.Tensor,
        target: torch.Tensor,
        mix: torch.Tensor | None = None,
        stage1_wav: torch.Tensor | None = None,
        p_raw: torch.Tensor | None = None,
        is_noise_only: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if est.dim() == 1:
            est = est.unsqueeze(0)
            target = target.unsqueeze(0)
            if mix is not None:
                mix = mix.unsqueeze(0)
            if stage1_wav is not None:
                stage1_wav = stage1_wav.unsqueeze(0)
            if p_raw is not None:
                p_raw = p_raw.unsqueeze(0)

        est_f = est.float()
        tgt_f = target.float()
        mix_f = mix.float() if mix is not None else None

        mag_loss, cplx_loss, resid_loss = self.mr_stft(
            est_f,
            tgt_f,
            mix=mix_f,
            is_noise_only=is_noise_only,
        )
        erb_loss = self.hf_erb(
            est_f,
            tgt_f,
            mix=mix_f,
            is_noise_only=is_noise_only,
        )

        tgt_energy = (tgt_f * tgt_f).mean(dim=-1)
        active = tgt_energy > 1e-7
        if is_noise_only is not None:
            active = active & (~is_noise_only.bool().view(tgt_f.shape[0]))

        if active.any():
            e_a = est_f[active]
            t_a = tgt_f[active]
            snr_loss, snr_db = _bounded_snr_loss(e_a, t_a)
            eps = 1e-8
            e_zm = e_a - e_a.mean(dim=-1, keepdim=True)
            t_zm = t_a - t_a.mean(dim=-1, keepdim=True)
            dot = (e_zm * t_zm).sum(dim=-1)
            t_p = (t_zm * t_zm).sum(dim=-1).clamp_min(eps)
            e_p = (e_zm * e_zm).sum(dim=-1).clamp_min(eps)
            corr = float((dot / torch.sqrt(t_p * e_p)).detach().mean().item())
            rms_ratio = float(torch.sqrt(e_p / t_p).detach().mean().item())
            sisnr_db = float(si_snr(e_a, t_a).detach().mean().item())
        else:
            snr_loss = est_f.new_zeros(())
            snr_db = 0.0
            sisnr_db = 0.0
            corr = 0.0
            rms_ratio = 0.0

        stage1_loss = est_f.new_zeros(())
        if stage1_wav is not None:
            s1_f = stage1_wav.float()
            s1_mag, _, _ = self.mr_stft(s1_f, tgt_f, mix=mix_f, is_noise_only=is_noise_only)
            if active.any():
                s1_snr, _ = _bounded_snr_loss(s1_f[active], tgt_f[active])
            else:
                s1_snr = est_f.new_zeros(())
            stage1_loss = 0.65 * (self.mag_norm * s1_mag) + 0.35 * (self.snr_norm * s1_snr)

        spp_loss = est_f.new_zeros(())
        if p_raw is not None:
            p_pred = p_raw.float().clamp(1e-6, 1.0 - 1e-6)
            if mix_f is not None:
                p_gt = self._compute_band_p_gt(tgt_f, mix_f)
            else:
                p_gt = torch.zeros_like(p_pred)
            t_frames = min(p_pred.shape[1], p_gt.shape[1])
            spp_loss = F.binary_cross_entropy(p_pred[:, :t_frames, :], p_gt[:, :t_frames, :])

        joint_loss = self.loss_scale * (
            self.mag_weight * (self.mag_norm * mag_loss)
            + self.cplx_weight * (self.cplx_norm * cplx_loss)
            + self.snr_weight * (self.snr_norm * snr_loss)
            + self.erb_weight * (self.erb_norm * erb_loss)
            + self.stage1_weight * stage1_loss
            + self.spp_weight * (self.spp_norm * spp_loss)
            + self.resid_weight * (self.resid_norm * resid_loss)
        )
        total = joint_loss

        metrics = {
            "loss_mag": float(mag_loss.detach().item()),
            "loss_cplx": float(cplx_loss.detach().item()),
            "loss_snr": float(snr_loss.detach().item()),
            "loss_erb": float(erb_loss.detach().item()),
            "loss_stage1": float(stage1_loss.detach().item()),
            "loss_spp": float(spp_loss.detach().item()),
            "loss_resid": float(resid_loss.detach().item()),
            "snr_db": snr_db,
            "sisnr_db": sisnr_db,
            "corr": corr,
            "rms_ratio": rms_ratio,
        }

        if self.stage >= 3 and self.pesq_weight > 0.0:
            with torch.amp.autocast(device_type=est_f.device.type, enabled=False):
                if self.uses_torch_pesq and self.pesq_fn is not None and active.any():
                    est_16 = self._resample_16k(est_f[active])
                    tgt_16 = self._resample_16k(tgt_f[active])
                    percep_loss = self.pesq_fn(tgt_16, est_16).mean()
                elif active.any():
                    percep_loss = self.bark_fallback(est_f[active], tgt_f[active])
                else:
                    percep_loss = est_f.new_zeros(())
            total = total + self.pesq_weight * percep_loss
            metrics["loss_percep"] = float(percep_loss.detach().item())

        metrics["loss_total"] = float(total.detach().item())
        return total, metrics
