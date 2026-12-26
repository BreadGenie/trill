import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .aec_res import (
    AEC_COH_ALPHA,
    AEC_MIN_GAIN,
    AEC_RES_HID_DIM,
    PythonInputLeveler,
    RustLinearAecBridge,
)
from .bwe_declip import (
    BWE_HIDDEN,
    BWE_MAX_AMP,
    BWE_OUT_DIM,
    BWE_RMS_WIN,
    DECLIP_CHANNELS,
    DECLIP_CTX_WIN,
    DECLIP_DILATIONS,
    DECLIP_ENV_WIN,
    DECLIP_FLAT_WIN,
    DECLIP_KERNEL,
    DECLIP_MAX_DELTA,
    PRNG_DEFAULT_SEED,
    build_bin_ramp,
    continuous_prng_noise,
)
from .df3_dsp import (
    CONV_LOOKAHEAD,
    DF_LOOKAHEAD,
    DF_ORDER,
    FFT_SIZE,
    FREQ_BINS,
    HOP_SIZE,
    MEAN_NORM_INIT,
    MIN_NB_ERB_FREQS,
    NB_DF,
    NB_ERB,
    NORM_TAU,
    SAMPLE_RATE,
    UNIT_NORM_INIT,
    WNORM,
    build_erb_fb,
    calc_norm_alpha,
    erb_widths,
    vorbis_window,
)
from .model import FILM_SCALE, FILM_TAPS, FILM_TOTAL_DIM, SuiteFilterV5


def _conv_bn_fold(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d) -> Tuple[Tensor, Tensor]:
    eps = float(bn.eps)
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(var + eps)
    w = conv.weight.detach().float() * scale.view(-1, 1, 1, 1)
    if conv.bias is not None:
        b = (conv.bias.detach().float() - mean) * scale + beta
    else:
        b = beta - mean * scale
    return w.contiguous(), b.contiguous()


def _grouped_linear_weight_to_row_major(w_gih: Tensor) -> Tensor:
    return w_gih.detach().float().permute(0, 2, 1).contiguous()


def extract_fused_params(model: SuiteFilterV5) -> Dict[str, Tensor]:
    enc = model.df3.enc
    erb_dec = model.df3.erb_dec
    df_dec = model.df3.df_dec
    corr = model.correction

    p: Dict[str, Tensor] = {}

    w, b = _conv_bn_fold(enc.erb_conv0[1], enc.erb_conv0[2])
    p["enc.erb_conv0.w"] = w
    p["enc.erb_conv0.b"] = b

    for name in ("erb_conv1", "erb_conv2", "erb_conv3"):
        block = getattr(enc, name)
        p[f"enc.{name}.dw"] = block[0].weight.detach().float().contiguous()
        pw, pb = _conv_bn_fold(block[1], block[2])
        p[f"enc.{name}.pw"] = pw
        p[f"enc.{name}.b"] = pb

    p["enc.df_conv0.dw"] = enc.df_conv0[1].weight.detach().float().contiguous()
    pw, pb = _conv_bn_fold(enc.df_conv0[2], enc.df_conv0[3])
    p["enc.df_conv0.pw"] = pw
    p["enc.df_conv0.b"] = pb

    p["enc.df_conv1.dw"] = enc.df_conv1[0].weight.detach().float().contiguous()
    pw, pb = _conv_bn_fold(enc.df_conv1[1], enc.df_conv1[2])
    p["enc.df_conv1.pw"] = pw
    p["enc.df_conv1.b"] = pb

    p["enc.df_fc_emb.w"] = _grouped_linear_weight_to_row_major(enc.df_fc_emb[0].weight)
    p["enc.emb_gru.linear_in.w"] = _grouped_linear_weight_to_row_major(enc.emb_gru.linear_in[0].weight)
    p["enc.emb_gru.gru.w_ih_l0"] = enc.emb_gru.gru.weight_ih_l0.detach().float().contiguous()
    p["enc.emb_gru.gru.w_hh_l0"] = enc.emb_gru.gru.weight_hh_l0.detach().float().contiguous()
    p["enc.emb_gru.gru.b_ih_l0"] = enc.emb_gru.gru.bias_ih_l0.detach().float().contiguous()
    p["enc.emb_gru.gru.b_hh_l0"] = enc.emb_gru.gru.bias_hh_l0.detach().float().contiguous()
    p["enc.emb_gru.linear_out.w"] = _grouped_linear_weight_to_row_major(enc.emb_gru.linear_out[0].weight)

    p["erb_dec.emb_gru.linear_in.w"] = _grouped_linear_weight_to_row_major(erb_dec.emb_gru.linear_in[0].weight)
    for lyr in (0, 1):
        p[f"erb_dec.emb_gru.gru.w_ih_l{lyr}"] = getattr(erb_dec.emb_gru.gru, f"weight_ih_l{lyr}").detach().float().contiguous()
        p[f"erb_dec.emb_gru.gru.w_hh_l{lyr}"] = getattr(erb_dec.emb_gru.gru, f"weight_hh_l{lyr}").detach().float().contiguous()
        p[f"erb_dec.emb_gru.gru.b_ih_l{lyr}"] = getattr(erb_dec.emb_gru.gru, f"bias_ih_l{lyr}").detach().float().contiguous()
        p[f"erb_dec.emb_gru.gru.b_hh_l{lyr}"] = getattr(erb_dec.emb_gru.gru, f"bias_hh_l{lyr}").detach().float().contiguous()
    p["erb_dec.emb_gru.linear_out.w"] = _grouped_linear_weight_to_row_major(erb_dec.emb_gru.linear_out[0].weight)

    for name in ("conv3p", "conv2p", "conv1p", "conv0p"):
        block = getattr(erb_dec, name)
        w, b = _conv_bn_fold(block[0], block[1])
        p[f"erb_dec.{name}.w"] = w
        p[f"erb_dec.{name}.b"] = b

    for name in ("convt3", "convt2", "convt1"):
        block = getattr(erb_dec, name)
        p[f"erb_dec.{name}.dw"] = block[0].weight.detach().float().contiguous()
        pw, pb = _conv_bn_fold(block[1], block[2])
        p[f"erb_dec.{name}.pw"] = pw
        p[f"erb_dec.{name}.b"] = pb

    w, b = _conv_bn_fold(erb_dec.conv0_out[0], erb_dec.conv0_out[1])
    p["erb_dec.conv0_out.w"] = w
    p["erb_dec.conv0_out.b"] = b

    p["df_dec.df_convp.dw"] = df_dec.df_convp[1].weight.detach().float().contiguous()
    pw, pb = _conv_bn_fold(df_dec.df_convp[2], df_dec.df_convp[3])
    p["df_dec.df_convp.pw"] = pw
    p["df_dec.df_convp.b"] = pb

    p["df_dec.df_gru.linear_in.w"] = _grouped_linear_weight_to_row_major(df_dec.df_gru.linear_in[0].weight)
    for lyr in (0, 1):
        p[f"df_dec.df_gru.gru.w_ih_l{lyr}"] = getattr(df_dec.df_gru.gru, f"weight_ih_l{lyr}").detach().float().contiguous()
        p[f"df_dec.df_gru.gru.w_hh_l{lyr}"] = getattr(df_dec.df_gru.gru, f"weight_hh_l{lyr}").detach().float().contiguous()
        p[f"df_dec.df_gru.gru.b_ih_l{lyr}"] = getattr(df_dec.df_gru.gru, f"bias_ih_l{lyr}").detach().float().contiguous()
        p[f"df_dec.df_gru.gru.b_hh_l{lyr}"] = getattr(df_dec.df_gru.gru, f"bias_hh_l{lyr}").detach().float().contiguous()
    p["df_dec.df_skip.w"] = _grouped_linear_weight_to_row_major(df_dec.df_skip.weight)
    p["df_dec.df_out.w"] = _grouped_linear_weight_to_row_major(df_dec.df_out[0].weight)

    p["corr.in.w"] = corr.corr_in.weight.detach().float().contiguous()
    p["corr.in.b"] = corr.corr_in.bias.detach().float().contiguous()
    p["corr.gru.w_ih_l0"] = corr.corr_gru.weight_ih_l0.detach().float().contiguous()
    p["corr.gru.w_hh_l0"] = corr.corr_gru.weight_hh_l0.detach().float().contiguous()
    p["corr.gru.b_ih_l0"] = corr.corr_gru.bias_ih_l0.detach().float().contiguous()
    p["corr.gru.b_hh_l0"] = corr.corr_gru.bias_hh_l0.detach().float().contiguous()
    p["corr.out.w"] = corr.corr_out.weight.detach().float().contiguous()
    p["corr.out.b"] = corr.corr_out.bias.detach().float().contiguous()
    if model.spk_film is not None:
        p["spk.film.w1"] = model.spk_film.fc1.weight.detach().float().contiguous()
        p["spk.film.b1"] = model.spk_film.fc1.bias.detach().float().contiguous()
        p["spk.film.w2"] = model.spk_film.fc2.weight.detach().float().contiguous()
        p["spk.film.b2"] = model.spk_film.fc2.bias.detach().float().contiguous()
    if model.declip_net is not None and model.bwe_head is not None:
        dn = model.declip_net
        p["declip.in.w"] = dn.in_conv.weight.detach().float().contiguous()
        p["declip.in.b"] = dn.in_conv.bias.detach().float().contiguous()
        for bi, blk in enumerate(dn.blocks):
            p[f"declip.b{bi}.dw.w"] = blk.dw.weight.detach().float().contiguous()
            p[f"declip.b{bi}.dw.b"] = blk.dw.bias.detach().float().contiguous()
            p[f"declip.b{bi}.pw.w"] = blk.pw.weight.detach().float().contiguous()
            p[f"declip.b{bi}.pw.b"] = blk.pw.bias.detach().float().contiguous()
        p["declip.out.w"] = dn.out_conv.weight.detach().float().contiguous()
        p["declip.out.b"] = dn.out_conv.bias.detach().float().contiguous()

        bh = model.bwe_head
        p["bwe.in.w"] = bh.in_proj.weight.detach().float().contiguous()
        p["bwe.in.b"] = bh.in_proj.bias.detach().float().contiguous()
        p["bwe.gru.w_ih_l0"] = bh.gru.weight_ih_l0.detach().float().contiguous()
        p["bwe.gru.w_hh_l0"] = bh.gru.weight_hh_l0.detach().float().contiguous()
        p["bwe.gru.b_ih_l0"] = bh.gru.bias_ih_l0.detach().float().contiguous()
        p["bwe.gru.b_hh_l0"] = bh.gru.bias_hh_l0.detach().float().contiguous()
        p["bwe.out.w"] = bh.out_proj.weight.detach().float().contiguous()
        p["bwe.out.b"] = bh.out_proj.bias.detach().float().contiguous()
    if model.aec_head is not None:
        ah = model.aec_head
        p["aec.in.w"] = ah.in_proj.weight.detach().float().contiguous()
        p["aec.in.b"] = ah.in_proj.bias.detach().float().contiguous()
        p["aec.gru.w_ih_l0"] = ah.gru.weight_ih_l0.detach().float().contiguous()
        p["aec.gru.w_hh_l0"] = ah.gru.weight_hh_l0.detach().float().contiguous()
        p["aec.gru.b_ih_l0"] = ah.gru.bias_ih_l0.detach().float().contiguous()
        p["aec.gru.b_hh_l0"] = ah.gru.bias_hh_l0.detach().float().contiguous()
        p["aec.out.w"] = ah.out_proj.weight.detach().float().contiguous()
        p["aec.out.b"] = ah.out_proj.bias.detach().float().contiguous()
    return p


def _grouped_linear_row_major(x: Tensor, w_ghi: Tensor) -> Tensor:
    groups, h_g, i_g = w_ghi.shape
    xg = x.view(groups, i_g)
    out = torch.einsum("gi,ghi->gh", xg, w_ghi)
    return out.reshape(groups * h_g)


def _gru_step(x: Tensor, h: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor, b_hh: Tensor) -> Tensor:
    gi = F.linear(x, w_ih, b_ih)
    gh = F.linear(h, w_hh, b_hh)
    hid = h.shape[0]
    r = torch.sigmoid(gi[:hid] + gh[:hid])
    z = torch.sigmoid(gi[hid : 2 * hid] + gh[hid : 2 * hid])
    n = torch.tanh(gi[2 * hid :] + r * gh[2 * hid :])
    return (1.0 - z) * n + z * h


def _conv2d_t_frame(buf_c_t_f: Tensor, w: Tensor, b: Tensor | None, fstride: int, fpad: int, groups: int) -> Tensor:
    out = F.conv2d(buf_c_t_f.unsqueeze(0), w, b, stride=(1, fstride), padding=(0, fpad), groups=groups)
    return out.squeeze(0).squeeze(1)


def _pw_bn_relu(x_cf: Tensor, pw: Tensor, b: Tensor) -> Tensor:
    out = F.conv2d(x_cf.unsqueeze(0).unsqueeze(2), pw, b)
    return F.relu(out.squeeze(0).squeeze(1))


class StreamingSuiteFilterV5:
    def __init__(
        self,
        params: Dict[str, Tensor],
        widths: np.ndarray | None = None,
        enable_erb_boost: bool | None = None,
    ):
        self.params = {k: v.detach().float().cpu().contiguous() for k, v in params.items()}
        self.widths = (
            erb_widths(SAMPLE_RATE, FFT_SIZE, NB_ERB, MIN_NB_ERB_FREQS).astype(np.int64)
            if widths is None
            else np.asarray(widths, dtype=np.int64)
        )
        self.erb_fb = build_erb_fb(self.widths, normalized=True, inverse=False)
        self.erb_inv_fb = build_erb_fb(self.widths, normalized=True, inverse=True)
        self.window = vorbis_window(FFT_SIZE)
        self.norm_alpha = calc_norm_alpha(SAMPLE_RATE, HOP_SIZE, NORM_TAU)
        self.erb_init = torch.linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], NB_ERB, dtype=torch.float32)
        self.unit_init = torch.linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], NB_DF, dtype=torch.float32)
        taper = torch.ones(NB_DF, dtype=torch.float32)
        fade_len = NB_DF - 1 - 80
        if fade_len > 0:
            idx = torch.arange(fade_len + 1, dtype=torch.float32)
            taper[80:] = 0.5 * (1.0 + torch.cos(math.pi * idx / float(fade_len)))
        self.w_taper = taper
        corr_out_dim = int(self.params["corr.out.b"].shape[0])
        inferred_boost = corr_out_dim == (3 * NB_ERB + 2 * NB_DF)
        self.erb_boost_enabled = inferred_boost if enable_erb_boost is None else bool(enable_erb_boost)
        corr_in_dim = int(self.params["corr.in.w"].shape[1])
        self.signed_eq_enabled = self.erb_boost_enabled and (corr_in_dim == 512 + 4 * NB_ERB)
        self.max_atten = 0.85 if self.erb_boost_enabled else 0.75
        self.max_recover = 0.20
        self.max_boost = 0.0 if self.signed_eq_enabled else (1.5 if self.erb_boost_enabled else 0.0)
        self.max_eq_db = 12.0 if self.signed_eq_enabled else 0.0
        self.mic_tilt_alpha = 0.04
        self.eq_smooth_alpha = 0.85
        self.max_cplx_scale = 0.15
        self.lookahead = CONV_LOOKAHEAD
        self.speaker_film_enabled = "spk.film.w1" in self.params
        self.bwe_declip_enabled = "declip.in.w" in self.params and "bwe.in.w" in self.params
        self.aec_enabled = "aec.in.w" in self.params and "aec.out.w" in self.params
        self.erb_sum_fb = self.erb_inv_fb.transpose(0, 1).contiguous()
        self.aec_leveler = PythonInputLeveler()
        self.bwe_mask_8k = build_bin_ramp(3350.0, 3850.0)
        self.bwe_mask_16k = build_bin_ramp(7100.0, 7700.0)
        self.bwe_trim_mask = build_bin_ramp(3500.0, 4000.0)
        self.film_cache: Dict[str, Tuple[Tensor, Tensor]] | None = None
        self.reset()

    def set_speaker_embedding(self, spk_emb: np.ndarray | Tensor | None) -> bool:
        if spk_emb is None:
            self.film_cache = None
            return True
        if not self.speaker_film_enabled:
            self.film_cache = None
            return False
        if isinstance(spk_emb, np.ndarray):
            emb = torch.from_numpy(spk_emb.astype(np.float32, copy=False))
        else:
            emb = spk_emb.detach().float().cpu()
        emb = emb.reshape(-1)
        if emb.numel() != 128 or not bool(torch.isfinite(emb).all().item()):
            self.film_cache = None
            return False
        norm_sq = float(emb.pow(2).sum().item())
        if not math.isfinite(norm_sq) or norm_sq < 0.01 or norm_sq > 100.0:
            self.film_cache = None
            return False
        emb = emb / math.sqrt(norm_sq)
        p = self.params
        h = F.silu(F.linear(emb, p["spk.film.w1"], p["spk.film.b1"]))
        raw = F.linear(h, p["spk.film.w2"], p["spk.film.b2"])
        g = 1.0 + FILM_SCALE * torch.tanh(raw[:FILM_TOTAL_DIM])
        b = FILM_SCALE * torch.tanh(raw[FILM_TOTAL_DIM:])
        cache: Dict[str, Tuple[Tensor, Tensor]] = {}
        pos = 0
        for name, dim in FILM_TAPS:
            cache[name] = (g[pos : pos + dim].clone(), b[pos : pos + dim].clone())
            pos += dim
        self.film_cache = cache
        return True

    def clear_speaker_embedding(self) -> None:
        self.film_cache = None

    @classmethod
    def from_model(cls, model: SuiteFilterV5) -> "StreamingSuiteFilterV5":
        model.eval()
        inst = cls(extract_fused_params(model), enable_erb_boost=model.erb_boost_enabled)
        inst.max_atten = float(model.correction.max_atten)
        inst.max_recover = float(model.correction.max_recover)
        inst.max_boost = float(model.correction.max_boost)
        inst.max_eq_db = float(model.correction.max_eq_db)
        inst.signed_eq_enabled = bool(model.correction.signed_eq)
        inst.max_cplx_scale = float(model.correction.max_cplx_scale)
        return inst

    def reset(self) -> None:
        self.prev_pcm = torch.zeros(HOP_SIZE, dtype=torch.float32)
        self.ola_buf = torch.zeros(HOP_SIZE, dtype=torch.float32)
        self.erb_state = self.erb_init.clone()
        self.unit_state = self.unit_init.clone()
        self.erb_conv0_buf = torch.zeros(1, 3, NB_ERB, dtype=torch.float32)
        self.df_conv0_buf = torch.zeros(2, 3, NB_DF, dtype=torch.float32)
        self.df_convp_buf = torch.zeros(64, DF_ORDER, NB_DF, dtype=torch.float32)
        self.enc_gru_h = torch.zeros(256, dtype=torch.float32)
        self.erb_gru_h0 = torch.zeros(256, dtype=torch.float32)
        self.erb_gru_h1 = torch.zeros(256, dtype=torch.float32)
        self.df_gru_h0 = torch.zeros(256, dtype=torch.float32)
        self.df_gru_h1 = torch.zeros(256, dtype=torch.float32)
        self.corr_gru_h = torch.zeros(64, dtype=torch.float32)
        self.mic_tilt_state = torch.zeros(NB_ERB, dtype=torch.float32)
        self.eq_db_state = torch.zeros(NB_ERB, dtype=torch.float32)
        self.spec_hist_re = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.spec_hist_im = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        # M3 DeclipPreNet + continuous BWE exciter streaming state
        self.declip_prev_x = 0.0
        self.declip_env_ring = np.zeros(DECLIP_ENV_WIN, dtype=np.float32)
        self.declip_env_pos = 0
        self.declip_flat_ring = np.zeros(DECLIP_FLAT_WIN, dtype=np.float32)
        self.declip_flat_pos = 0
        self.declip_ctx_ring = np.zeros(DECLIP_CTX_WIN, dtype=np.float32)
        self.declip_ctx_pos = 0
        self.declip_in_hist = torch.zeros(4, DECLIP_KERNEL - 1, dtype=torch.float32)
        self.declip_blk_hists = [
            torch.zeros(DECLIP_CHANNELS, (DECLIP_KERNEL - 1) * d, dtype=torch.float32)
            for d in DECLIP_DILATIONS
        ]
        self.bwe_x2_ring = np.zeros(BWE_RMS_WIN, dtype=np.float64)
        self.bwe_x2_sum = 0.0
        self.bwe_x2_pos = 0
        self.bwe_u2_ring = np.zeros(BWE_RMS_WIN, dtype=np.float64)
        self.bwe_u2_sum = 0.0
        self.bwe_u2_pos = 0
        self.bwe_prev_harm = torch.zeros(HOP_SIZE, dtype=torch.float32)
        self.bwe_prev_noise = torch.zeros(HOP_SIZE, dtype=torch.float32)
        self.harm_hist_re = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.harm_hist_im = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.noise_hist_re = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.noise_hist_im = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.bwe_gru_h = torch.zeros(BWE_HIDDEN, dtype=torch.float32)
        self.bwe_mic_tilt = torch.zeros(NB_ERB, dtype=torch.float32)
        self.bwe_lvl_state = 0.0
        self.bwe_prng_idx = 0
        # M4 AEC residual head streaming state
        self.aec_leveler.reset()
        self.aec_prev_echo = torch.zeros(HOP_SIZE, dtype=torch.float32)
        self.aec_prev_far = torch.zeros(HOP_SIZE, dtype=torch.float32)
        self.aec_echo_hist_re = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.aec_echo_hist_im = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.aec_far_hist_re = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.aec_far_hist_im = torch.zeros(DF_ORDER, FREQ_BINS, dtype=torch.float32)
        self.aec_far_active_hist = [False] * DF_ORDER
        self.aec_erle_hist = [0.0] * DF_ORDER
        self.aec_cross_ey_re = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_cross_ey_im = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_cross_ef_re = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_cross_ef_im = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_pow_e_ema = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_pow_y_ema = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_pow_f_ema = torch.zeros(NB_ERB, dtype=torch.float32)
        self.aec_gru_h = torch.zeros(AEC_RES_HID_DIM, dtype=torch.float32)
        self.frame_idx = 0

    def _declip_hop(self, x_in: Tensor) -> Tensor:
        x_np = x_in.numpy()
        n = HOP_SIZE
        feats = np.empty((4, n), dtype=np.float32)
        envs = np.empty(n, dtype=np.float32)
        pconfs = np.empty(n, dtype=np.float32)
        prev_x = self.declip_prev_x
        env_ring = self.declip_env_ring
        epos = self.declip_env_pos
        flat_ring = self.declip_flat_ring
        fpos = self.declip_flat_pos
        ctx_ring = self.declip_ctx_ring
        cpos = self.declip_ctx_pos
        for i in range(n):
            xi = float(x_np[i])
            env_ring[epos] = abs(xi)
            epos = (epos + 1) % DECLIP_ENV_WIN
            env = float(env_ring.max())
            if env < 1e-4:
                env = 1e-4
            xn = xi / env
            dx = abs(xi - prev_x) / env
            if dx > 2.0:
                dx = 2.0
            prev_x = xi
            npk = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, (abs(xn) - 0.95) * 50.0))))
            fl = npk * math.exp(-dx / 0.005)
            flat_ring[fpos] = fl
            fpos = (fpos + 1) % DECLIP_FLAT_WIN
            frun = float(flat_ring.mean())
            ctx_ring[cpos] = frun
            cpos = (cpos + 1) % DECLIP_CTX_WIN
            fctx = float(ctx_ring.max())
            pc = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, (fctx - 0.55) * 32.0))))
            feats[0, i] = xn
            feats[1, i] = dx
            feats[2, i] = fl
            feats[3, i] = frun
            envs[i] = env
            pconfs[i] = pc
        self.declip_prev_x = prev_x
        self.declip_env_pos = epos
        self.declip_flat_pos = fpos
        self.declip_ctx_pos = cpos

        p = self.params
        f_t = torch.from_numpy(feats)
        in_cat = torch.cat([self.declip_in_hist, f_t], dim=1)
        self.declip_in_hist.copy_(in_cat[:, -(DECLIP_KERNEL - 1) :])
        h = F.relu(F.conv1d(in_cat.unsqueeze(0), p["declip.in.w"], p["declip.in.b"]).squeeze(0))
        for bi, d in enumerate(DECLIP_DILATIONS):
            pad = (DECLIP_KERNEL - 1) * d
            cat_b = torch.cat([self.declip_blk_hists[bi], h], dim=1)
            self.declip_blk_hists[bi].copy_(cat_b[:, -pad:])
            hd = F.relu(
                F.conv1d(
                    cat_b.unsqueeze(0),
                    p[f"declip.b{bi}.dw.w"],
                    p[f"declip.b{bi}.dw.b"],
                    dilation=d,
                    groups=DECLIP_CHANNELS,
                ).squeeze(0)
            )
            hp = F.relu(F.conv1d(hd.unsqueeze(0), p[f"declip.b{bi}.pw.w"], p[f"declip.b{bi}.pw.b"]).squeeze(0))
            h = h + hp
        out = F.conv1d(h.unsqueeze(0), p["declip.out.w"], p["declip.out.b"]).squeeze(0)
        delta = DECLIP_MAX_DELTA * torch.tanh(out[0])
        gate = torch.sigmoid(out[1])
        env_t = torch.from_numpy(envs)
        pc_t = torch.from_numpy(pconfs)
        sil_guard = torch.sigmoid((torch.log10(env_t + 1e-8) + 3.7) * 6.0)
        return x_in + env_t * (gate * pc_t * sil_guard) * delta

    def _harm_exciter_hop(self, x_dec: Tensor) -> Tensor:
        x_np = x_dec.numpy()
        out = np.empty(HOP_SIZE, dtype=np.float32)
        x2_ring = self.bwe_x2_ring
        x2_sum = self.bwe_x2_sum
        x2_pos = self.bwe_x2_pos
        u2_ring = self.bwe_u2_ring
        u2_sum = self.bwe_u2_sum
        u2_pos = self.bwe_u2_pos
        inv_win = 1.0 / float(BWE_RMS_WIN)
        for i in range(HOP_SIZE):
            xi = float(x_np[i])
            x2 = xi * xi
            x2_sum += x2 - float(x2_ring[x2_pos])
            x2_ring[x2_pos] = x2
            x2_pos = (x2_pos + 1) % BWE_RMS_WIN
            r2 = max(x2_sum * inv_win, 1e-10)
            u = xi / math.sqrt(r2 + 1e-8)
            u_soft = u / math.sqrt(1.0 + 0.25 * u * u)
            u2 = u_soft * u_soft
            u2_sum += u2 - float(u2_ring[u2_pos])
            u2_ring[u2_pos] = u2
            u2_pos = (u2_pos + 1) % BWE_RMS_WIN
            u2_mean = u2_sum * inv_win
            out[i] = float(u_soft * u2 + 0.6 * (u2 - u2_mean))
        self.bwe_x2_sum = x2_sum
        self.bwe_x2_pos = x2_pos
        self.bwe_u2_sum = u2_sum
        self.bwe_u2_pos = u2_pos
        return torch.from_numpy(out)

    def process_frame(self, frame_480: np.ndarray | Tensor) -> np.ndarray:
        return self._process_frame_core(frame_480, aec_mode=False)

    def process_frame_aec_prelinear(
        self,
        leveled_err_480: np.ndarray | Tensor,
        leveled_echo_480: np.ndarray | Tensor,
        leveled_far_480: np.ndarray | Tensor,
        far_active: bool,
        erle_db: float,
    ) -> np.ndarray:
        """Process one hop after Rust `LinearAec` + `RustInputLeveler.boost` (before `.restore`)."""
        e_t = (
            torch.from_numpy(leveled_echo_480.astype(np.float32, copy=False))
            if isinstance(leveled_echo_480, np.ndarray)
            else leveled_echo_480.detach().float().cpu()
        )
        f_t = (
            torch.from_numpy(leveled_far_480.astype(np.float32, copy=False))
            if isinstance(leveled_far_480, np.ndarray)
            else leveled_far_480.detach().float().cpu()
        )
        e_buf = torch.cat([self.aec_prev_echo, e_t], dim=0)
        self.aec_prev_echo.copy_(e_t)
        se = torch.fft.rfft(e_buf * self.window, n=FFT_SIZE) * WNORM
        self.aec_echo_hist_re[:-1].copy_(self.aec_echo_hist_re[1:].clone())
        self.aec_echo_hist_im[:-1].copy_(self.aec_echo_hist_im[1:].clone())
        self.aec_echo_hist_re[-1].copy_(se.real)
        self.aec_echo_hist_im[-1].copy_(se.imag)

        f_buf = torch.cat([self.aec_prev_far, f_t], dim=0)
        self.aec_prev_far.copy_(f_t)
        sf_spec = torch.fft.rfft(f_buf * self.window, n=FFT_SIZE) * WNORM
        self.aec_far_hist_re[:-1].copy_(self.aec_far_hist_re[1:].clone())
        self.aec_far_hist_im[:-1].copy_(self.aec_far_hist_im[1:].clone())
        self.aec_far_hist_re[-1].copy_(sf_spec.real)
        self.aec_far_hist_im[-1].copy_(sf_spec.imag)

        self.aec_far_active_hist = self.aec_far_active_hist[1:] + [bool(far_active)]
        self.aec_erle_hist = self.aec_erle_hist[1:] + [float(erle_db)]
        return self._process_frame_core(leveled_err_480, aec_mode=True)

    def process_aec_sequence(
        self,
        mic: np.ndarray,
        far: np.ndarray,
        bridge: RustLinearAecBridge | None = None,
    ) -> np.ndarray:
        """Run full bit-matched streaming AEC (`Rust LinearAec` + `InputLeveler` + M4 neural engine)."""
        br = bridge if bridge is not None else RustLinearAecBridge()
        lin = br.run_sequence(mic, far, apply_leveler=False)
        n_hops = len(lin["far_active"])
        out = np.zeros(n_hops * HOP_SIZE, dtype=np.float32)
        self.reset()
        for h in range(n_hops):
            s = h * HOP_SIZE
            err_b, echo_b, far_b = self.aec_leveler.boost(
                lin["lin_err"][s : s + HOP_SIZE],
                lin["echo_est"][s : s + HOP_SIZE],
                lin["far_aligned"][s : s + HOP_SIZE],
            )
            y = self.process_frame_aec_prelinear(
                err_b,
                echo_b,
                far_b,
                bool(lin["far_active"][h]),
                float(lin["erle_db"][h]),
            )
            out[s : s + HOP_SIZE] = self.aec_leveler.restore(y)
        return out

    def _process_frame_core(self, frame_480: np.ndarray | Tensor, aec_mode: bool) -> np.ndarray:
        if isinstance(frame_480, np.ndarray):
            x_in = torch.from_numpy(frame_480.astype(np.float32, copy=False))
        else:
            x_in = frame_480.detach().float().cpu()
        if x_in.shape != (HOP_SIZE,):
            raise ValueError(f"Expected frame shape ({HOP_SIZE},), got {tuple(x_in.shape)}")

        if self.bwe_declip_enabled:
            x_in = self._declip_hop(x_in)
            h_hop = self._harm_exciter_hop(x_in)
            n_hop = torch.from_numpy(
                continuous_prng_noise(HOP_SIZE, seed=PRNG_DEFAULT_SEED, start_idx=self.bwe_prng_idx)
            )
            self.bwe_prng_idx += HOP_SIZE
            h_buf = torch.cat([self.bwe_prev_harm, h_hop], dim=0)
            self.bwe_prev_harm.copy_(h_hop)
            h_spec = torch.fft.rfft(h_buf * self.window, n=FFT_SIZE) * float(WNORM)
            self.harm_hist_re[:-1].copy_(self.harm_hist_re[1:].clone())
            self.harm_hist_im[:-1].copy_(self.harm_hist_im[1:].clone())
            self.harm_hist_re[-1].copy_(h_spec.real.float())
            self.harm_hist_im[-1].copy_(h_spec.imag.float())

            n_buf = torch.cat([self.bwe_prev_noise, n_hop], dim=0)
            self.bwe_prev_noise.copy_(n_hop)
            n_spec = torch.fft.rfft(n_buf * self.window, n=FFT_SIZE) * float(WNORM)
            self.noise_hist_re[:-1].copy_(self.noise_hist_re[1:].clone())
            self.noise_hist_im[:-1].copy_(self.noise_hist_im[1:].clone())
            self.noise_hist_re[-1].copy_(n_spec.real.float())
            self.noise_hist_im[-1].copy_(n_spec.imag.float())

        buf = torch.cat([self.prev_pcm, x_in], dim=0)
        self.prev_pcm.copy_(x_in)
        spec_c = torch.fft.rfft(buf * self.window, n=FFT_SIZE) * float(WNORM)
        spec_re = spec_c.real.float()
        spec_im = spec_c.imag.float()

        self.spec_hist_re[:-1].copy_(self.spec_hist_re[1:].clone())
        self.spec_hist_im[:-1].copy_(self.spec_hist_im[1:].clone())
        self.spec_hist_re[-1].copy_(spec_re)
        self.spec_hist_im[-1].copy_(spec_im)

        power = spec_re * spec_re + spec_im * spec_im
        erb_e = torch.matmul(power, self.erb_fb)
        erb_db = torch.log10(erb_e + 1e-10) * 10.0
        a = self.norm_alpha
        self.erb_state = erb_db * (1.0 - a) + self.erb_state * a
        feat_erb = (erb_db - self.erb_state) * (1.0 / 40.0)

        df_re = spec_re[:NB_DF]
        df_im = spec_im[:NB_DF]
        mag = torch.sqrt(df_re * df_re + df_im * df_im)
        self.unit_state = mag * (1.0 - a) + self.unit_state * a
        denom = torch.sqrt(self.unit_state).clamp_min(1e-12)
        feat_spec = torch.stack([df_re / denom, df_im / denom], dim=0)

        p = self.params

        self.erb_conv0_buf[:, :-1, :].copy_(self.erb_conv0_buf[:, 1:, :].clone())
        self.erb_conv0_buf[:, -1, :].copy_(feat_erb.unsqueeze(0))
        e0 = F.relu(_conv2d_t_frame(self.erb_conv0_buf, p["enc.erb_conv0.w"], p["enc.erb_conv0.b"], 1, 1, 1))

        e1_dw = _conv2d_t_frame(e0.unsqueeze(1), p["enc.erb_conv1.dw"], None, 2, 1, 64)
        e1 = _pw_bn_relu(e1_dw, p["enc.erb_conv1.pw"], p["enc.erb_conv1.b"])

        e2_dw = _conv2d_t_frame(e1.unsqueeze(1), p["enc.erb_conv2.dw"], None, 2, 1, 64)
        e2 = _pw_bn_relu(e2_dw, p["enc.erb_conv2.pw"], p["enc.erb_conv2.b"])

        e3_dw = _conv2d_t_frame(e2.unsqueeze(1), p["enc.erb_conv3.dw"], None, 1, 1, 64)
        e3 = _pw_bn_relu(e3_dw, p["enc.erb_conv3.pw"], p["enc.erb_conv3.b"])

        self.df_conv0_buf[:, :-1, :].copy_(self.df_conv0_buf[:, 1:, :].clone())
        self.df_conv0_buf[:, -1, :].copy_(feat_spec)
        c0_dw = _conv2d_t_frame(self.df_conv0_buf, p["enc.df_conv0.dw"], None, 1, 1, 2)
        c0 = _pw_bn_relu(c0_dw, p["enc.df_conv0.pw"], p["enc.df_conv0.b"])

        c1_dw = _conv2d_t_frame(c0.unsqueeze(1), p["enc.df_conv1.dw"], None, 2, 1, 64)
        c1 = _pw_bn_relu(c1_dw, p["enc.df_conv1.pw"], p["enc.df_conv1.b"])

        cemb = F.relu(_grouped_linear_row_major(c1.permute(1, 0).reshape(-1), p["enc.df_fc_emb.w"]))
        emb_in = e3.permute(1, 0).reshape(-1) + cemb
        if self.film_cache is not None:
            fg, fb = self.film_cache["enc_pre"]
            emb_in = emb_in * fg + fb
        eh = F.relu(_grouped_linear_row_major(emb_in, p["enc.emb_gru.linear_in.w"]))
        self.enc_gru_h = _gru_step(
            eh,
            self.enc_gru_h,
            p["enc.emb_gru.gru.w_ih_l0"],
            p["enc.emb_gru.gru.w_hh_l0"],
            p["enc.emb_gru.gru.b_ih_l0"],
            p["enc.emb_gru.gru.b_hh_l0"],
        )
        emb = F.relu(_grouped_linear_row_major(self.enc_gru_h, p["enc.emb_gru.linear_out.w"]))
        if self.film_cache is not None:
            fg, fb = self.film_cache["enc_post"]
            emb = emb * fg + fb

        dh = F.relu(_grouped_linear_row_major(emb, p["erb_dec.emb_gru.linear_in.w"]))
        self.erb_gru_h0 = _gru_step(
            dh,
            self.erb_gru_h0,
            p["erb_dec.emb_gru.gru.w_ih_l0"],
            p["erb_dec.emb_gru.gru.w_hh_l0"],
            p["erb_dec.emb_gru.gru.b_ih_l0"],
            p["erb_dec.emb_gru.gru.b_hh_l0"],
        )
        self.erb_gru_h1 = _gru_step(
            self.erb_gru_h0,
            self.erb_gru_h1,
            p["erb_dec.emb_gru.gru.w_ih_l1"],
            p["erb_dec.emb_gru.gru.w_hh_l1"],
            p["erb_dec.emb_gru.gru.b_ih_l1"],
            p["erb_dec.emb_gru.gru.b_hh_l1"],
        )
        d_emb = F.relu(_grouped_linear_row_major(self.erb_gru_h1, p["erb_dec.emb_gru.linear_out.w"]))
        if self.film_cache is not None:
            fg, fb = self.film_cache["erb_dec"]
            d_emb = d_emb * fg + fb
        d_emb_cf = d_emb.view(8, 64).permute(1, 0)

        p3 = F.relu(e3 * p["erb_dec.conv3p.w"].view(64, 1) + p["erb_dec.conv3p.b"].view(64, 1))
        t3_dw = _conv2d_t_frame((p3 + d_emb_cf).unsqueeze(1), p["erb_dec.convt3.dw"], None, 1, 1, 64)
        t3 = _pw_bn_relu(t3_dw, p["erb_dec.convt3.pw"], p["erb_dec.convt3.b"])

        p2 = F.relu(e2 * p["erb_dec.conv2p.w"].view(64, 1) + p["erb_dec.conv2p.b"].view(64, 1))
        t2_in = (p2 + t3).unsqueeze(0).unsqueeze(2)
        t2_dw = F.conv_transpose2d(
            t2_in,
            p["erb_dec.convt2.dw"],
            None,
            stride=(1, 2),
            padding=(0, 1),
            output_padding=(0, 1),
            groups=64,
        ).squeeze(0).squeeze(1)
        t2 = _pw_bn_relu(t2_dw, p["erb_dec.convt2.pw"], p["erb_dec.convt2.b"])

        p1 = F.relu(e1 * p["erb_dec.conv1p.w"].view(64, 1) + p["erb_dec.conv1p.b"].view(64, 1))
        t1_in = (p1 + t2).unsqueeze(0).unsqueeze(2)
        t1_dw = F.conv_transpose2d(
            t1_in,
            p["erb_dec.convt1.dw"],
            None,
            stride=(1, 2),
            padding=(0, 1),
            output_padding=(0, 1),
            groups=64,
        ).squeeze(0).squeeze(1)
        t1 = _pw_bn_relu(t1_dw, p["erb_dec.convt1.pw"], p["erb_dec.convt1.b"])

        p0 = F.relu(e0 * p["erb_dec.conv0p.w"].view(64, 1) + p["erb_dec.conv0p.b"].view(64, 1))
        mask_erb = torch.sigmoid(
            _conv2d_t_frame((p0 + t1).unsqueeze(1), p["erb_dec.conv0_out.w"], p["erb_dec.conv0_out.b"], 1, 1, 1)
        ).squeeze(0)

        self.df_convp_buf[:, :-1, :].copy_(self.df_convp_buf[:, 1:, :].clone())
        self.df_convp_buf[:, -1, :].copy_(c0)
        c0p_dw = _conv2d_t_frame(self.df_convp_buf, p["df_dec.df_convp.dw"], None, 1, 0, 2)
        c0p = _pw_bn_relu(c0p_dw, p["df_dec.df_convp.pw"], p["df_dec.df_convp.b"])

        fh = F.relu(_grouped_linear_row_major(emb, p["df_dec.df_gru.linear_in.w"]))
        self.df_gru_h0 = _gru_step(
            fh,
            self.df_gru_h0,
            p["df_dec.df_gru.gru.w_ih_l0"],
            p["df_dec.df_gru.gru.w_hh_l0"],
            p["df_dec.df_gru.gru.b_ih_l0"],
            p["df_dec.df_gru.gru.b_hh_l0"],
        )
        self.df_gru_h1 = _gru_step(
            self.df_gru_h0,
            self.df_gru_h1,
            p["df_dec.df_gru.gru.w_ih_l1"],
            p["df_dec.df_gru.gru.w_hh_l1"],
            p["df_dec.df_gru.gru.b_ih_l1"],
            p["df_dec.df_gru.gru.b_hh_l1"],
        )
        fskip = _grouped_linear_row_major(emb, p["df_dec.df_skip.w"])
        c_df = self.df_gru_h1 + fskip
        if self.film_cache is not None:
            fg, fb = self.film_cache["df_dec"]
            c_df = c_df * fg + fb
        fout = torch.tanh(_grouped_linear_row_major(c_df, p["df_dec.df_out.w"]))
        df_coefs = fout.view(NB_DF, DF_ORDER * 2) + c0p.permute(1, 0)

        t = self.frame_idx
        self.frame_idx += 1
        if t < self.lookahead:
            return np.zeros(HOP_SIZE, dtype=np.float32)

        full_mask = torch.matmul(mask_erb, self.erb_inv_fb)
        sx_re = self.spec_hist_re[DF_ORDER - 1 - DF_LOOKAHEAD]
        sx_im = self.spec_hist_im[DF_ORDER - 1 - DF_LOOKAHEAD]

        sy_re = sx_re * full_mask
        sy_im = sx_im * full_mask

        df_re_acc = torch.zeros(NB_DF, dtype=torch.float32)
        df_im_acc = torch.zeros(NB_DF, dtype=torch.float32)
        for n in range(DF_ORDER):
            sr_n = self.spec_hist_re[n, :NB_DF]
            si_n = self.spec_hist_im[n, :NB_DF]
            cr_n = df_coefs[:, 2 * n]
            ci_n = df_coefs[:, 2 * n + 1]
            df_re_acc = df_re_acc + (sr_n * cr_n - si_n * ci_n)
            df_im_acc = df_im_acc + (sr_n * ci_n + si_n * cr_n)
        sy_re[:NB_DF] = df_re_acc
        sy_im[:NB_DF] = df_im_acc

        sr_re = sx_re - sy_re
        sr_im = sx_im - sy_im
        px = sx_re * sx_re + sx_im * sx_im
        py = sy_re * sy_re + sy_im * sy_im
        pr = sr_re * sr_re + sr_im * sr_im
        ex = torch.matmul(px, self.erb_fb)
        ey = torch.matmul(py, self.erb_fb)
        er = torch.matmul(pr, self.erb_fb)
        eps_t = max(float(ex.mean().item()) * 1e-8, 1e-20)
        f_y = torch.log((ey + eps_t) / (ex + eps_t)).clamp(-6.0, 2.0)
        f_r = torch.log((er + eps_t) / (ex + eps_t)).clamp(-6.0, 2.0)
        log_ex = torch.log(ex + eps_t)
        f_tilt = (log_ex - log_ex.mean()).clamp(-6.0, 6.0)
        speech_keep = (ey / (ex + eps_t)).clamp(0.0, 1.0)

        if self.signed_eq_enabled:
            log_ey = torch.log(ey + eps_t)
            tilt_y = (log_ey - log_ey.mean()).clamp(-6.0, 6.0)
            ey_mean = float(ey.mean().item())
            ex_mean = float(ex.mean().item())
            frame_keep = max(0.0, min(1.0, ey_mean / (ex_mean + 1e-12)))
            frame_db = 10.0 * math.log10(ey_mean + 1e-12)
            energy_gate = 1.0 / (1.0 + math.exp(-(frame_db + 55.0) * 0.2))
            lr_t = self.mic_tilt_alpha * frame_keep * energy_gate
            self.mic_tilt_state = (1.0 - lr_t) * self.mic_tilt_state + lr_t * tilt_y
            corr_in = torch.cat([emb, f_y, f_r, f_tilt, self.mic_tilt_state], dim=0)
        else:
            corr_in = torch.cat([emb, f_y, f_r, f_tilt], dim=0)

        ch = F.silu(F.linear(corr_in, p["corr.in.w"], p["corr.in.b"]))
        if self.film_cache is not None:
            fg, fb = self.film_cache["corr"]
            ch = ch * fg + fb
        self.corr_gru_h = _gru_step(
            ch,
            self.corr_gru_h,
            p["corr.gru.w_ih_l0"],
            p["corr.gru.w_hh_l0"],
            p["corr.gru.b_ih_l0"],
            p["corr.gru.b_hh_l0"],
        )
        raw = F.linear(self.corr_gru_h, p["corr.out.w"], p["corr.out.b"])
        a_erb = self.max_atten * torch.sigmoid(raw[:NB_ERB])
        b_erb = self.max_recover * torch.sigmoid(raw[NB_ERB : 2 * NB_ERB]) * (1.0 - a_erb)
        a_full = torch.matmul(a_erb, self.erb_inv_fb)
        b_full = torch.matmul(b_erb, self.erb_inv_fb)

        s_hat_re = (1.0 - a_full) * sy_re + b_full * sr_re
        s_hat_im = (1.0 - a_full) * sy_im + b_full * sr_im

        if self.signed_eq_enabled and self.max_eq_db > 0.0:
            raw_eq_db = self.max_eq_db * torch.tanh(raw[2 * NB_ERB : 3 * NB_ERB])
            self.eq_db_state = self.eq_smooth_alpha * self.eq_db_state + (1.0 - self.eq_smooth_alpha) * raw_eq_db
            pos_db = F.relu(self.eq_db_state) * speech_keep * (1.0 - a_erb)
            neg_db = -F.relu(-self.eq_db_state)
            g_erb = torch.pow(10.0, (pos_db + neg_db) * 0.05)
            g_full = torch.matmul(g_erb, self.erb_inv_fb)
            s_hat_re = s_hat_re * g_full
            s_hat_im = s_hat_im * g_full
            cplx_off = 3 * NB_ERB
        elif self.erb_boost_enabled and self.max_boost > 0.0:
            g_erb = 1.0 + self.max_boost * torch.sigmoid(raw[2 * NB_ERB : 3 * NB_ERB]) * (1.0 - a_erb)
            g_full = torch.matmul(g_erb, self.erb_inv_fb)
            s_hat_re = s_hat_re * g_full
            s_hat_im = s_hat_im * g_full
            cplx_off = 3 * NB_ERB
        else:
            cplx_off = 2 * NB_ERB

        delta = self.max_cplx_scale * torch.tanh(raw[cplx_off:].view(NB_DF, 2))
        sy_lo_re = sy_re[:NB_DF]
        sy_lo_im = sy_im[:NB_DF]
        c_re = (delta[:, 0] * sy_lo_re - delta[:, 1] * sy_lo_im) * self.w_taper
        c_im = (delta[:, 0] * sy_lo_im + delta[:, 1] * sy_lo_re) * self.w_taper

        s_hat_re[:NB_DF] = s_hat_re[:NB_DF] + c_re
        s_hat_im[:NB_DF] = s_hat_im[:NB_DF] + c_im

        if self.bwe_declip_enabled:
            bwe_py = s_hat_re * s_hat_re + s_hat_im * s_hat_im
            bwe_ey = torch.matmul(bwe_py, self.erb_fb)
            bwe_log_ey = torch.log(bwe_ey + eps_t)
            bwe_tilt_y = (bwe_log_ey - bwe_log_ey.mean()).clamp(-6.0, 6.0)
            bwe_tilt_x = f_tilt
            bwe_ey_base = float(bwe_ey[1:19].mean().item())
            bwe_ex_base = float(ex[1:19].mean().item())
            bwe_keep = max(0.0, min(1.0, bwe_ey_base / (bwe_ex_base + 1e-12)))
            bwe_db = 10.0 * math.log10(bwe_ey_base + 1e-12)
            bwe_sil = (1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, (bwe_db + 52.0) * 0.30))))) if bwe_ey_base > 1e-9 else 0.0
            bwe_lr = 0.06 * bwe_keep * bwe_sil
            self.bwe_mic_tilt = (1.0 - bwe_lr) * self.bwe_mic_tilt + bwe_lr * bwe_tilt_y
            self.bwe_lvl_state = 0.85 * self.bwe_lvl_state + 0.15 * bwe_ey_base
            bwe_ey_ref = 0.5 * bwe_ey_base + 0.5 * self.bwe_lvl_state

            bwe_log_ey_norm = ((bwe_log_ey + 10.0) / 5.0).clamp(-3.0, 3.0)
            bwe_feats = torch.cat([bwe_log_ey_norm, bwe_tilt_y, bwe_tilt_x, self.bwe_mic_tilt], dim=0)
            bh = F.silu(F.linear(bwe_feats, p["bwe.in.w"], p["bwe.in.b"]))
            self.bwe_gru_h = _gru_step(
                bh,
                self.bwe_gru_h,
                p["bwe.gru.w_ih_l0"],
                p["bwe.gru.w_hh_l0"],
                p["bwe.gru.b_ih_l0"],
                p["bwe.gru.b_hh_l0"],
            )
            bwe_raw = F.linear(self.bwe_gru_h, p["bwe.out.w"], p["bwe.out.b"])
            bw_probs = F.softmax(bwe_raw[:3], dim=0)
            p_8k = float(bw_probs[0].item())
            p_16k = float(bw_probs[1].item())
            p_full = float(bw_probs[2].item())
            fb_supp = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, (0.92 - p_full) * 35.0))))
            p_8k_eff = p_8k * fb_supp
            p_16k_eff = p_16k * fb_supp
            bwe_active = min(1.0, max(0.0, p_8k_eff + p_16k_eff))

            trim_db_erb = (12.0 * torch.tanh(bwe_raw[3 + 2 * NB_ERB :])).clamp(-12.0, 3.0) * (bwe_active * bwe_sil)
            trim_db_full = torch.matmul(trim_db_erb, self.erb_inv_fb) * self.bwe_trim_mask
            trim_lin_full = torch.pow(10.0, trim_db_full * 0.05)
            s_hat_re = s_hat_re * trim_lin_full
            s_hat_im = s_hat_im * trim_lin_full

            amp_erb = BWE_MAX_AMP * torch.sigmoid(bwe_raw[3 : 3 + NB_ERB]).pow(2)
            v_erb = torch.sigmoid(bwe_raw[3 + NB_ERB : 3 + 2 * NB_ERB])

            sh_re = self.harm_hist_re[DF_ORDER - 1 - DF_LOOKAHEAD]
            sh_im = self.harm_hist_im[DF_ORDER - 1 - DF_LOOKAHEAD]
            sn_re = self.noise_hist_re[DF_ORDER - 1 - DF_LOOKAHEAD]
            sn_im = self.noise_hist_im[DF_ORDER - 1 - DF_LOOKAHEAD]
            eh = torch.matmul(sh_re * sh_re + sh_im * sh_im, self.erb_fb)
            en = torch.matmul(sn_re * sn_re + sn_im * sn_im, self.erb_fb)
            eh_floor = max(float(eh.mean().item()) * 1e-4, 1e-12)
            harm_inv = torch.matmul(1.0 / torch.sqrt(eh + eh_floor), self.erb_inv_fb)
            noise_inv = torch.matmul(1.0 / torch.sqrt(en + 1e-12), self.erb_inv_fb)

            amp_full = torch.matmul(amp_erb, self.erb_inv_fb)
            v_full = torch.matmul(v_erb, self.erb_inv_fb).clamp(0.02, 0.98)
            nv_full = torch.sqrt((1.0 - v_full * v_full).clamp_min(1e-4))
            bin_mask = p_8k_eff * self.bwe_mask_8k + p_16k_eff * self.bwe_mask_16k
            scale = math.sqrt(bwe_ey_ref + 1e-12) * bwe_sil
            gain_full = scale * bin_mask * amp_full
            s_hat_re = s_hat_re + gain_full * (v_full * sh_re * harm_inv + nv_full * sn_re * noise_inv)
            s_hat_im = s_hat_im + gain_full * (v_full * sh_im * harm_inv + nv_full * sn_im * noise_inv)

        if aec_mode and self.aec_enabled:
            aec_idx = DF_ORDER - 1 - DF_LOOKAHEAD
            if not self.aec_far_active_hist[aec_idx]:
                self.aec_cross_ey_re.mul_(AEC_COH_ALPHA)
                self.aec_cross_ey_im.mul_(AEC_COH_ALPHA)
                self.aec_cross_ef_re.mul_(AEC_COH_ALPHA)
                self.aec_cross_ef_im.mul_(AEC_COH_ALPHA)
                self.aec_pow_e_ema.mul_(AEC_COH_ALPHA)
                self.aec_pow_y_ema.mul_(AEC_COH_ALPHA)
                self.aec_pow_f_ema.mul_(AEC_COH_ALPHA)
                self.aec_gru_h.mul_(0.85)
            else:
                ey_re_spec = self.aec_echo_hist_re[aec_idx]
                ey_im_spec = self.aec_echo_hist_im[aec_idx]
                ef_re_spec = self.aec_far_hist_re[aec_idx]
                ef_im_spec = self.aec_far_hist_im[aec_idx]

                p_out_aec = s_hat_re * s_hat_re + s_hat_im * s_hat_im
                p_y_aec = ey_re_spec * ey_re_spec + ey_im_spec * ey_im_spec
                p_f_aec = ef_re_spec * ef_re_spec + ef_im_spec * ef_im_spec

                e_out_aec = torch.matmul(p_out_aec, self.erb_fb)
                e_y_aec = torch.matmul(p_y_aec, self.erb_fb)
                e_f_aec = torch.matmul(p_f_aec, self.erb_fb)

                sum_e = torch.matmul(px, self.erb_sum_fb)
                sum_y = torch.matmul(p_y_aec, self.erb_sum_fb)
                sum_f = torch.matmul(p_f_aec, self.erb_sum_fb)

                cy_re_i = torch.matmul(sx_re * ey_re_spec + sx_im * ey_im_spec, self.erb_sum_fb)
                cy_im_i = torch.matmul(sx_im * ey_re_spec - sx_re * ey_im_spec, self.erb_sum_fb)
                cf_re_i = torch.matmul(sx_re * ef_re_spec + sx_im * ef_im_spec, self.erb_sum_fb)
                cf_im_i = torch.matmul(sx_im * ef_re_spec - sx_re * ef_im_spec, self.erb_sum_fb)

                oma = 1.0 - AEC_COH_ALPHA
                self.aec_cross_ey_re = AEC_COH_ALPHA * self.aec_cross_ey_re + oma * cy_re_i
                self.aec_cross_ey_im = AEC_COH_ALPHA * self.aec_cross_ey_im + oma * cy_im_i
                self.aec_cross_ef_re = AEC_COH_ALPHA * self.aec_cross_ef_re + oma * cf_re_i
                self.aec_cross_ef_im = AEC_COH_ALPHA * self.aec_cross_ef_im + oma * cf_im_i
                self.aec_pow_e_ema = AEC_COH_ALPHA * self.aec_pow_e_ema + oma * sum_e
                self.aec_pow_y_ema = AEC_COH_ALPHA * self.aec_pow_y_ema + oma * sum_y
                self.aec_pow_f_ema = AEC_COH_ALPHA * self.aec_pow_f_ema + oma * sum_f

                c_ey = (
                    (self.aec_cross_ey_re.square() + self.aec_cross_ey_im.square())
                    / (self.aec_pow_e_ema * self.aec_pow_y_ema + 1e-18)
                ).clamp(0.0, 1.0)
                c_ef = (
                    (self.aec_cross_ef_re.square() + self.aec_cross_ef_im.square())
                    / (self.aec_pow_e_ema * self.aec_pow_f_ema + 1e-18)
                ).clamp(0.0, 1.0)

                f_out = ((torch.log(e_out_aec + 1e-12) + 10.0) * 0.2).clamp(-3.0, 3.0)
                f_ry = (torch.log((e_y_aec + 1e-12) / (e_out_aec + 1e-12)) * 0.25).clamp(-3.0, 3.0)
                f_rf = (torch.log((e_f_aec + 1e-12) / (e_out_aec + 1e-12)) * 0.25).clamp(-3.0, 3.0)
                f_re = (torch.log((e_out_aec + 1e-12) / (ex + 1e-12)) * 0.25).clamp(-3.0, 3.0)
                f_erle = torch.tensor(
                    [max(0.0, min(1.5, self.aec_erle_hist[aec_idx] * 0.04))], dtype=torch.float32
                )

                aec_feats = torch.cat([f_out, f_ry, f_rf, f_re, c_ey, c_ef, f_erle], dim=0)
                ah = F.silu(F.linear(aec_feats, p["aec.in.w"], p["aec.in.b"]))
                self.aec_gru_h = _gru_step(
                    ah,
                    self.aec_gru_h,
                    p["aec.gru.w_ih_l0"],
                    p["aec.gru.w_hh_l0"],
                    p["aec.gru.b_ih_l0"],
                    p["aec.gru.b_hh_l0"],
                )
                aec_raw = F.linear(self.aec_gru_h, p["aec.out.w"], p["aec.out.b"])
                g_aec_erb = AEC_MIN_GAIN + (1.0 - AEC_MIN_GAIN) * torch.sigmoid(aec_raw)
                g_aec_full = torch.matmul(g_aec_erb, self.erb_inv_fb)
                s_hat_re = s_hat_re * g_aec_full
                s_hat_im = s_hat_im * g_aec_full

        s_hat_c = torch.complex(s_hat_re, s_hat_im)
        time_frame = torch.fft.irfft(s_hat_c, n=FFT_SIZE) * (float(FFT_SIZE) * self.window)
        out = self.ola_buf + time_frame[:HOP_SIZE]
        self.ola_buf.copy_(time_frame[HOP_SIZE:])
        if self.signed_eq_enabled:
            knee = 0.95
            headroom = 0.049
            ax = out.abs()
            limited = torch.sign(out) * (knee + headroom * torch.tanh((ax - knee) / headroom))
            out = torch.where(ax > knee, limited, out)
        return out.numpy().astype(np.float32, copy=True)

    def process_wav(self, wav: np.ndarray | Tensor) -> np.ndarray:
        if isinstance(wav, Tensor):
            x = wav.detach().float().cpu().numpy()
        else:
            x = np.asarray(wav, dtype=np.float32)
        orig_len = len(x)
        latency = (self.lookahead + 1) * HOP_SIZE
        n_frames = int(math.ceil(orig_len / float(HOP_SIZE))) + self.lookahead + 1
        padded = np.zeros(n_frames * HOP_SIZE, dtype=np.float32)
        padded[:orig_len] = x
        out_full = np.zeros(n_frames * HOP_SIZE, dtype=np.float32)
        self.reset()
        for t in range(n_frames):
            s = t * HOP_SIZE
            out_full[s : s + HOP_SIZE] = self.process_frame(padded[s : s + HOP_SIZE])
        return out_full[latency : latency + orig_len].copy()
