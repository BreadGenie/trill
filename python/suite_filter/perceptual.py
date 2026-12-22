from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.parametrizations import spectral_norm

from erb_gtcrn.losses import PerceptualBarkLoss, _build_decim_fir_3x, _load_torch_pesq

from .df3_dsp import SAMPLE_RATE


class DifferentiablePesqLoss(nn.Module):
    def __init__(self, sample_rate: int = SAMPLE_RATE):
        super().__init__()
        self.sample_rate = sample_rate
        fir = _build_decim_fir_3x(num_taps=31, cutoff=1.0 / 6.0)
        self.register_buffer("decim_fir", torch.from_numpy(fir).view(1, 1, -1), persistent=False)
        self.pesq_fn = _load_torch_pesq()
        self.uses_torch_pesq = self.pesq_fn is not None
        self.bark_fallback = PerceptualBarkLoss(sample_rate=sample_rate)

    def _decimate_3x(self, wav: Tensor) -> Tensor:
        x = wav.float()
        if x.shape[-1] < 31:
            x = F.pad(x, (0, 31 - x.shape[-1]))
        fir = self.decim_fir.to(device=x.device, dtype=torch.float32)
        return F.conv1d(x.unsqueeze(1), fir, stride=3, padding=15).squeeze(1)

    def forward(self, est: Tensor, tgt: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=est.device.type, enabled=False):
            e = est.float()
            t = tgt.float()
            active = t.square().mean(dim=-1).sqrt() > 1e-4
            if not active.any():
                return torch.zeros((), device=e.device, dtype=torch.float32)
            ea = e[active]
            ta = t[active]
            if self.uses_torch_pesq and self.pesq_fn is not None:
                e16 = self._decimate_3x(ea)
                t16 = self._decimate_3x(ta)
                min_len = 8000
                if e16.shape[-1] < min_len:
                    pad = min_len - e16.shape[-1]
                    e16 = F.pad(e16, (0, pad))
                    t16 = F.pad(t16, (0, pad))
                loss_vals = self.pesq_fn(t16, e16)
                loss = loss_vals.mean()
                if torch.isfinite(loss):
                    return loss
            return self.bark_fallback(ea, ta)


class _ResolutionDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
        self.convs = nn.ModuleList(
            [
                spectral_norm(nn.Conv2d(1, 16, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2))),
                spectral_norm(nn.Conv2d(16, 32, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2))),
                spectral_norm(nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
                spectral_norm(nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1))),
            ]
        )
        self.head = spectral_norm(nn.Conv2d(64, 1, kernel_size=(3, 3), stride=1, padding=(1, 1)))

    def _log_mag(self, wav: Tensor) -> Tensor:
        x = wav.float()
        if x.shape[-1] < self.n_fft:
            x = F.pad(x, (0, self.n_fft - x.shape[-1]))
        win = self.window.to(device=x.device, dtype=torch.float32)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=win,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-8)
        return torch.log(mag + 1e-5).transpose(1, 2).unsqueeze(1)

    def forward(self, wav: Tensor) -> Tuple[Tensor, List[Tensor]]:
        x = self._log_mag(wav)
        feats: List[Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.2)
            feats.append(x)
        logits = self.head(x)
        return logits, feats


class MultiResolutionSTFTDiscriminator(nn.Module):
    def __init__(self, fft_sizes: Tuple[int, ...] = (512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.discriminators = nn.ModuleList(
            [_ResolutionDiscriminator(n_fft=n_fft, hop_length=n_fft // 4) for n_fft in fft_sizes]
        )

    def forward(self, wav: Tensor) -> Tuple[List[Tensor], List[List[Tensor]]]:
        logits_all: List[Tensor] = []
        feats_all: List[List[Tensor]] = []
        for disc in self.discriminators:
            logits, feats = disc(wav)
            logits_all.append(logits)
            feats_all.append(feats)
        return logits_all, feats_all

    def discriminator_loss(self, real: Tensor, fake: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=real.device.type, enabled=False):
            real_logits, _ = self.forward(real.float().detach())
            fake_logits, _ = self.forward(fake.float().detach())
            loss = torch.zeros((), device=real.device, dtype=torch.float32)
            for rl, fl in zip(real_logits, fake_logits):
                loss = loss + 0.5 * (F.relu(1.0 - rl).mean() + F.relu(1.0 + fl).mean())
            return loss / float(len(real_logits))

    def generator_losses(self, real: Tensor, fake: Tensor) -> Tuple[Tensor, Tensor]:
        with torch.amp.autocast(device_type=real.device.type, enabled=False):
            prev_flags = [p.requires_grad for p in self.parameters()]
            for p in self.parameters():
                p.requires_grad_(False)
            try:
                with torch.no_grad():
                    _, real_feats = self.forward(real.float().detach())
                fake_logits, fake_feats = self.forward(fake.float())
                adv_loss = torch.zeros((), device=fake.device, dtype=torch.float32)
                fm_loss = torch.zeros((), device=fake.device, dtype=torch.float32)
                n_fm = 0
                for fl, rfs, ffs in zip(fake_logits, real_feats, fake_feats):
                    adv_loss = adv_loss + (-fl).mean()
                    for rf, ff in zip(rfs, ffs):
                        fm_loss = fm_loss + F.l1_loss(ff, rf.detach())
                        n_fm += 1
                adv_loss = adv_loss / float(len(fake_logits))
                fm_loss = fm_loss / float(max(1, n_fm))
                return adv_loss, fm_loss
            finally:
                for p, flag in zip(self.parameters(), prev_flags):
                    p.requires_grad_(flag)


class GuardedPerceptualLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        fft_sizes: Tuple[int, ...] = (512, 1024, 2048),
        w_pesq: float = 0.60,
        w_fm: float = 0.35,
        w_adv: float = 0.05,
    ):
        super().__init__()
        self.w_pesq = w_pesq
        self.w_fm = w_fm
        self.w_adv = w_adv
        self.pesq = DifferentiablePesqLoss(sample_rate=sample_rate)
        self.mrd = MultiResolutionSTFTDiscriminator(fft_sizes=fft_sizes)

    def generator_loss(self, est: Tensor, tgt: Tensor) -> Tuple[Tensor, Dict[str, float]]:
        l_pesq = self.pesq(est, tgt)
        l_adv, l_fm = self.mrd.generator_losses(tgt, est)
        total = self.w_pesq * l_pesq + self.w_fm * l_fm + self.w_adv * l_adv
        stats = {
            "perc": float(total.detach().item()),
            "pesq_loss": float(l_pesq.detach().item()),
            "fm_loss": float(l_fm.detach().item()),
            "adv_loss": float(l_adv.detach().item()),
        }
        return total, stats

    def discriminator_loss(self, tgt: Tensor, est: Tensor) -> Tensor:
        return self.mrd.discriminator_loss(tgt, est)


def combine_projected_gradients(
    g_fid: Sequence[Tensor],
    g_perc: Sequence[Tensor],
    max_ratio: float = 0.15,
    eps: float = 1e-12,
) -> Tuple[List[Tensor], Dict[str, float]]:
    dot = torch.zeros((), device=g_fid[0].device, dtype=torch.float64)
    fid_sq = torch.zeros((), device=g_fid[0].device, dtype=torch.float64)
    perc_sq_raw = torch.zeros((), device=g_fid[0].device, dtype=torch.float64)
    for gf, gp in zip(g_fid, g_perc):
        gf_d = gf.detach().double()
        gp_d = gp.detach().double()
        dot = dot + (gf_d * gp_d).sum()
        fid_sq = fid_sq + (gf_d * gf_d).sum()
        perc_sq_raw = perc_sq_raw + (gp_d * gp_d).sum()

    fid_norm = float(fid_sq.sqrt().item())
    perc_norm_raw = float(perc_sq_raw.sqrt().item())
    if fid_norm <= eps:
        zeros = [torch.zeros_like(gf) for gf in g_fid]
        return zeros, {
            "fid_norm": fid_norm,
            "perc_norm_raw": perc_norm_raw,
            "perc_norm_proj": 0.0,
            "cos_raw": 0.0,
            "projected": 0.0,
            "capped": 0.0,
        }

    cos_raw = float((dot / (fid_sq.sqrt() * perc_sq_raw.sqrt() + eps)).item())
    projected = bool(dot.item() < 0.0)
    if projected:
        proj_coeff = (dot / (fid_sq + eps)).float()
        g_p = [gp - proj_coeff.to(dtype=gp.dtype, device=gp.device) * gf for gp, gf in zip(g_perc, g_fid)]
    else:
        g_p = [gp.detach().clone() for gp in g_perc]

    perc_sq = torch.zeros((), device=g_fid[0].device, dtype=torch.float64)
    for gp in g_p:
        gp_d = gp.detach().double()
        perc_sq = perc_sq + (gp_d * gp_d).sum()
    perc_norm = float(perc_sq.sqrt().item())
    max_norm = max_ratio * fid_norm
    capped = bool(perc_norm > max_norm and perc_norm > eps)
    if capped:
        cap_scale = max_norm / (perc_norm + eps)
        g_p = [gp * cap_scale for gp in g_p]
        perc_norm = max_norm

    combined = [gf.detach() + gp.detach() for gf, gp in zip(g_fid, g_p)]
    return combined, {
        "fid_norm": fid_norm,
        "perc_norm_raw": perc_norm_raw,
        "perc_norm_proj": perc_norm,
        "cos_raw": cos_raw,
        "projected": 1.0 if projected else 0.0,
        "capped": 1.0 if capped else 0.0,
    }


def apply_guarded_perceptual_step(
    loss_base: Tensor,
    loss_perc: Tensor,
    params: Sequence[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    max_ratio: float = 0.15,
    grad_clip: float = 5.0,
) -> Dict[str, float]:
    param_list = [p for p in params if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    raw_fid = torch.autograd.grad(loss_base, param_list, retain_graph=True, allow_unused=True)
    raw_perc = torch.autograd.grad(loss_perc, param_list, retain_graph=False, allow_unused=True)
    g_fid = [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(param_list, raw_fid)]
    g_perc = [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(param_list, raw_perc)]

    if not all(bool(torch.isfinite(g).all().item()) for g in g_fid):
        optimizer.zero_grad(set_to_none=True)
        return {"fid_norm": 0.0, "perc_norm_raw": 0.0, "perc_norm_proj": 0.0, "cos_raw": 0.0, "projected": 0.0, "capped": 0.0, "skipped": 1.0}
    if not all(bool(torch.isfinite(g).all().item()) for g in g_perc):
        g_perc = [torch.zeros_like(p) for p in param_list]

    combined, telemetry = combine_projected_gradients(g_fid, g_perc, max_ratio=max_ratio)
    if not all(bool(torch.isfinite(gc).all().item()) for gc in combined):
        optimizer.zero_grad(set_to_none=True)
        telemetry["skipped"] = 1.0
        return telemetry
    for p, gc in zip(param_list, combined):
        p.grad = gc
    if grad_clip > 0.0:
        grad_norm = torch.nn.utils.clip_grad_norm_(param_list, grad_clip)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            telemetry["skipped"] = 1.0
            return telemetry
    optimizer.step()
    telemetry["skipped"] = 0.0
    return telemetry
