import io
import math
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import init
from torch.nn.parameter import Parameter

from .df3_dsp import (
    CONV_LOOKAHEAD,
    DF_LOOKAHEAD,
    DF_ORDER,
    FFT_SIZE,
    FREQ_BINS,
    HOP_SIZE,
    LSNR_MAX,
    LSNR_MIN,
    MIN_NB_ERB_FREQS,
    NB_DF,
    NB_ERB,
    NORM_TAU,
    SAMPLE_RATE,
    build_erb_fb,
    calc_norm_alpha,
    compute_df3_features,
    df3_istft,
    df3_stft_streaming_compat,
    erb_widths,
    vorbis_window,
)


class Conv2dNormAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | Tuple[int, int],
        fstride: int = 1,
        dilation: int = 1,
        fpad: bool = True,
        bias: bool = True,
        separable: bool = False,
        norm_layer: Optional[type[nn.Module]] = nn.BatchNorm2d,
        activation_layer: Optional[type[nn.Module]] = nn.ReLU,
    ):
        k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        fpad_ = (k[1] // 2 + dilation - 1) if fpad else 0
        pad = (0, 0, k[0] - 1, 0)
        layers: List[nn.Module] = []
        if any(x > 0 for x in pad):
            layers.append(nn.ConstantPad2d(pad, 0.0))
        groups = math.gcd(in_ch, out_ch) if separable else 1
        if groups == 1 or max(k) == 1:
            separable = False
        layers.append(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=k,
                padding=(0, fpad_),
                stride=(1, fstride),
                dilation=(1, dilation),
                groups=groups,
                bias=bias,
            )
        )
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False))
        if norm_layer is not None:
            layers.append(norm_layer(out_ch))
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


class ConvTranspose2dNormAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | Tuple[int, int],
        fstride: int = 1,
        dilation: int = 1,
        fpad: bool = True,
        bias: bool = True,
        separable: bool = False,
        norm_layer: Optional[type[nn.Module]] = nn.BatchNorm2d,
        activation_layer: Optional[type[nn.Module]] = nn.ReLU,
    ):
        k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        fpad_ = (k[1] // 2) if fpad else 0
        pad = (0, 0, k[0] - 1, 0)
        layers: List[nn.Module] = []
        if any(x > 0 for x in pad):
            layers.append(nn.ConstantPad2d(pad, 0.0))
        groups = math.gcd(in_ch, out_ch) if separable else 1
        if groups == 1:
            separable = False
        layers.append(
            nn.ConvTranspose2d(
                in_ch,
                out_ch,
                kernel_size=k,
                padding=(k[0] - 1, fpad_ + dilation - 1),
                output_padding=(0, fpad_),
                stride=(1, fstride),
                dilation=(1, dilation),
                groups=groups,
                bias=bias,
            )
        )
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False))
        if norm_layer is not None:
            layers.append(norm_layer(out_ch))
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


class GroupedLinearEinsum(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, groups: int = 1):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.groups = groups
        if input_size % groups != 0:
            raise ValueError(f"input_size {input_size} not divisible by groups {groups}")
        if hidden_size % groups != 0:
            raise ValueError(f"hidden_size {hidden_size} not divisible by groups {groups}")
        self.ws = input_size // groups
        self.weight = Parameter(torch.zeros(groups, input_size // groups, hidden_size // groups))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        x = x.view(b, t, self.groups, self.ws)
        x = torch.einsum("btgi,gih->btgh", x, self.weight)
        return x.flatten(2, 3)


class SqueezedGRU_S(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: Optional[int] = None,
        num_layers: int = 1,
        linear_groups: int = 8,
        batch_first: bool = True,
        gru_skip_op: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear_in = nn.Sequential(
            GroupedLinearEinsum(input_size, hidden_size, linear_groups),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=batch_first)
        self.gru_skip = gru_skip_op
        if output_size is not None:
            self.linear_out: nn.Module = nn.Sequential(
                GroupedLinearEinsum(hidden_size, output_size, linear_groups),
                nn.ReLU(inplace=True),
            )
        else:
            self.linear_out = nn.Identity()

    def forward(self, inp: Tensor, h: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        self.gru.flatten_parameters()
        x = self.linear_in(inp)
        x, h = self.gru(x, h)
        x = self.linear_out(x)
        if self.gru_skip is not None:
            x = x + self.gru_skip(inp)
        return x, h


class Mask(nn.Module):
    def __init__(self, erb_inv_fb: Tensor):
        super().__init__()
        self.register_buffer("erb_inv_fb", erb_inv_fb)

    def forward(self, spec: Tensor, mask: Tensor) -> Tensor:
        full_mask = torch.matmul(mask, self.erb_inv_fb)
        if not spec.is_complex():
            full_mask = full_mask.unsqueeze(4)
        return spec * full_mask


class Encoder(nn.Module):
    def __init__(
        self,
        conv_ch: int = 64,
        nb_erb: int = NB_ERB,
        nb_df: int = NB_DF,
        emb_hidden_dim: int = 256,
        enc_lin_groups: int = 32,
        lin_groups: int = 16,
        lsnr_min: float = LSNR_MIN,
        lsnr_max: float = LSNR_MAX,
    ):
        super().__init__()
        self.erb_conv0 = Conv2dNormAct(1, conv_ch, kernel_size=(3, 3), bias=False, separable=True)
        self.erb_conv1 = Conv2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), fstride=2, bias=False, separable=True)
        self.erb_conv2 = Conv2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), fstride=2, bias=False, separable=True)
        self.erb_conv3 = Conv2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), fstride=1, bias=False, separable=True)
        self.df_conv0 = Conv2dNormAct(2, conv_ch, kernel_size=(3, 3), bias=False, separable=True)
        self.df_conv1 = Conv2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), fstride=2, bias=False, separable=True)
        emb_dim = conv_ch * nb_erb // 4
        self.df_fc_emb = nn.Sequential(
            GroupedLinearEinsum(conv_ch * nb_df // 2, emb_dim, groups=enc_lin_groups),
            nn.ReLU(inplace=True),
        )
        self.emb_gru = SqueezedGRU_S(
            emb_dim,
            emb_hidden_dim,
            output_size=emb_dim,
            num_layers=1,
            batch_first=True,
            gru_skip_op=None,
            linear_groups=lin_groups,
        )
        self.lsnr_fc = nn.Sequential(nn.Linear(emb_dim, 1), nn.Sigmoid())
        self.lsnr_scale = float(lsnr_max - lsnr_min)
        self.lsnr_offset = float(lsnr_min)

    def forward(
        self,
        feat_erb: Tensor,
        feat_spec: Tensor,
        film: Optional[Dict[str, Tuple[Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        e0 = self.erb_conv0(feat_erb)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        c0 = self.df_conv0(feat_spec)
        c1 = self.df_conv1(c0)
        cemb = self.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))
        emb = e3.permute(0, 2, 3, 1).flatten(2) + cemb
        if film is not None and "enc_pre" in film:
            g, b = film["enc_pre"]
            emb = emb * g.unsqueeze(1) + b.unsqueeze(1)
        emb, _ = self.emb_gru(emb)
        if film is not None and "enc_post" in film:
            g, b = film["enc_post"]
            emb = emb * g.unsqueeze(1) + b.unsqueeze(1)
        lsnr = self.lsnr_fc(emb) * self.lsnr_scale + self.lsnr_offset
        return e0, e1, e2, e3, emb, c0, lsnr


class ErbDecoder(nn.Module):
    def __init__(
        self,
        conv_ch: int = 64,
        nb_erb: int = NB_ERB,
        emb_hidden_dim: int = 256,
        emb_num_layers: int = 3,
        lin_groups: int = 16,
    ):
        super().__init__()
        emb_dim = conv_ch * nb_erb // 4
        self.emb_gru = SqueezedGRU_S(
            emb_dim,
            emb_hidden_dim,
            output_size=emb_dim,
            num_layers=emb_num_layers - 1,
            batch_first=True,
            gru_skip_op=None,
            linear_groups=lin_groups,
        )
        self.conv3p = Conv2dNormAct(conv_ch, conv_ch, kernel_size=1, bias=False, separable=True)
        self.convt3 = Conv2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), bias=False, separable=True)
        self.conv2p = Conv2dNormAct(conv_ch, conv_ch, kernel_size=1, bias=False, separable=True)
        self.convt2 = ConvTranspose2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), fstride=2, bias=False, separable=True)
        self.conv1p = Conv2dNormAct(conv_ch, conv_ch, kernel_size=1, bias=False, separable=True)
        self.convt1 = ConvTranspose2dNormAct(conv_ch, conv_ch, kernel_size=(1, 3), fstride=2, bias=False, separable=True)
        self.conv0p = Conv2dNormAct(conv_ch, conv_ch, kernel_size=1, bias=False, separable=True)
        self.conv0_out = Conv2dNormAct(
            conv_ch,
            1,
            kernel_size=(1, 3),
            bias=False,
            separable=True,
            activation_layer=nn.Sigmoid,
        )

    def forward(
        self,
        emb: Tensor,
        e3: Tensor,
        e2: Tensor,
        e1: Tensor,
        e0: Tensor,
        film: Optional[Dict[str, Tuple[Tensor, Tensor]]] = None,
    ) -> Tensor:
        b, _, t, f4 = e3.shape
        emb, _ = self.emb_gru(emb)
        if film is not None and "erb_dec" in film:
            g, bb = film["erb_dec"]
            emb = emb * g.unsqueeze(1) + bb.unsqueeze(1)
        emb = emb.view(b, t, f4, -1).permute(0, 3, 1, 2)
        e3 = self.convt3(self.conv3p(e3) + emb)
        e2 = self.convt2(self.conv2p(e2) + e3)
        e1 = self.convt1(self.conv1p(e1) + e2)
        return self.conv0_out(self.conv0p(e0) + e1)


class DfDecoder(nn.Module):
    def __init__(
        self,
        conv_ch: int = 64,
        nb_erb: int = NB_ERB,
        nb_df: int = NB_DF,
        df_order: int = DF_ORDER,
        df_hidden_dim: int = 256,
        df_num_layers: int = 2,
        df_pathway_kernel_size_t: int = 5,
        lin_groups: int = 16,
    ):
        super().__init__()
        emb_in_dim = conv_ch * nb_erb // 4
        self.df_bins = nb_df
        self.df_order = df_order
        self.df_out_ch = df_order * 2
        self.df_convp = Conv2dNormAct(
            conv_ch,
            self.df_out_ch,
            kernel_size=(df_pathway_kernel_size_t, 1),
            fstride=1,
            bias=False,
            separable=True,
        )
        self.df_gru = SqueezedGRU_S(
            emb_in_dim,
            df_hidden_dim,
            num_layers=df_num_layers,
            batch_first=True,
            gru_skip_op=None,
            linear_groups=8,
        )
        self.df_skip = GroupedLinearEinsum(emb_in_dim, df_hidden_dim, groups=lin_groups)
        self.df_out = nn.Sequential(
            GroupedLinearEinsum(df_hidden_dim, nb_df * self.df_out_ch, groups=lin_groups),
            nn.Tanh(),
        )
        self.df_fc_a = nn.Sequential(nn.Linear(df_hidden_dim, 1), nn.Sigmoid())

    def forward(
        self,
        emb: Tensor,
        c0: Tensor,
        film: Optional[Dict[str, Tuple[Tensor, Tensor]]] = None,
    ) -> Tensor:
        b, t, _ = emb.shape
        c, _ = self.df_gru(emb)
        c = c + self.df_skip(emb)
        if film is not None and "df_dec" in film:
            g, bb = film["df_dec"]
            c = c * g.unsqueeze(1) + bb.unsqueeze(1)
        c0_p = self.df_convp(c0).permute(0, 2, 3, 1)
        c = self.df_out(c).view(b, t, self.df_bins, self.df_out_ch)
        return c + c0_p


class DfOutputReshapeMF(nn.Module):
    def __init__(self, df_order: int, df_bins: int):
        super().__init__()
        self.df_order = df_order
        self.df_bins = df_bins

    def forward(self, coefs: Tensor) -> Tensor:
        new_shape = list(coefs.shape)
        new_shape[-1] = -1
        new_shape.append(2)
        return coefs.view(new_shape).permute(0, 3, 1, 2, 4)


class DfOp(nn.Module):
    def __init__(self, num_freqs: int = NB_DF, frame_size: int = DF_ORDER, lookahead: int = DF_LOOKAHEAD):
        super().__init__()
        self.num_freqs = num_freqs
        self.frame_size = frame_size
        self.lookahead = lookahead
        self.pad = nn.ConstantPad2d((0, 0, frame_size - 1 - lookahead, lookahead), 0.0)

    def forward(self, spec: Tensor, coefs: Tensor) -> Tensor:
        spec_c = torch.view_as_complex(spec.contiguous())
        spec_u = self.pad(spec_c).unfold(2, self.frame_size, 1)
        spec_f = spec_u.narrow(-2, 0, self.num_freqs)
        coefs_c = torch.view_as_complex(coefs.contiguous())
        coefs_c = coefs_c.view(coefs_c.shape[0], -1, self.frame_size, coefs_c.shape[2], coefs_c.shape[3])
        filtered = torch.einsum("...tfn,...ntf->...tf", spec_f, coefs_c)
        out = spec.clone()
        out[..., : self.num_freqs, :] = torch.view_as_real(filtered)
        return out


class DF3Core(nn.Module):
    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        fft_size: int = FFT_SIZE,
        hop_size: int = HOP_SIZE,
        nb_erb: int = NB_ERB,
        nb_df: int = NB_DF,
        min_nb_erb_freqs: int = MIN_NB_ERB_FREQS,
        df_order: int = DF_ORDER,
        df_lookahead: int = DF_LOOKAHEAD,
        conv_lookahead: int = CONV_LOOKAHEAD,
        norm_tau: float = NORM_TAU,
        lsnr_min: float = LSNR_MIN,
        lsnr_max: float = LSNR_MAX,
        conv_ch: int = 64,
    ):
        super().__init__()
        self.sr = sr
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.freq_bins = fft_size // 2 + 1
        self.nb_erb = nb_erb
        self.nb_df = nb_df
        self.df_order = df_order
        self.df_lookahead = df_lookahead
        self.conv_lookahead = conv_lookahead
        self.norm_alpha = calc_norm_alpha(sr, hop_size, norm_tau)

        widths = erb_widths(sr, fft_size, nb_erb, min_nb_erb_freqs)
        erb_fb_t = build_erb_fb(widths, normalized=True, inverse=False)
        erb_inv_fb_t = build_erb_fb(widths, normalized=True, inverse=True)

        self.register_buffer("erb_fb", erb_fb_t)
        self.register_buffer("window", vorbis_window(fft_size), persistent=False)

        self.pad_feat = nn.ConstantPad2d((0, 0, -conv_lookahead, conv_lookahead), 0.0)
        self.enc = Encoder(
            conv_ch=conv_ch,
            nb_erb=nb_erb,
            nb_df=nb_df,
            lsnr_min=lsnr_min,
            lsnr_max=lsnr_max,
        )
        self.erb_dec = ErbDecoder(conv_ch=conv_ch, nb_erb=nb_erb)
        self.mask = Mask(erb_inv_fb_t)
        self.df_op = DfOp(num_freqs=nb_df, frame_size=df_order, lookahead=df_lookahead)
        self.df_dec = DfDecoder(conv_ch=conv_ch, nb_erb=nb_erb, nb_df=nb_df, df_order=df_order)
        self.df_out_transform = DfOutputReshapeMF(df_order, nb_df)

    @property
    def erb_inv_fb(self) -> Tensor:
        return self.mask.erb_inv_fb

    def forward_spec(
        self,
        spec_c: Tensor,
        apply_lsnr_gating: bool = False,
        min_db_thresh: float = -10.0,
        max_db_erb_thresh: float = 30.0,
        max_db_df_thresh: float = 20.0,
        streaming_gru_init: bool = True,
        film: Optional[Dict[str, Tuple[Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        spec_f = spec_c.to(dtype=torch.complex64)
        feat_erb, feat_spec = compute_df3_features(spec_f, self.erb_fb, nb_df=self.nb_df, alpha=self.norm_alpha)
        spec_ri = torch.view_as_real(spec_f).unsqueeze(1)
        feat_spec_p = feat_spec.squeeze(1).permute(0, 3, 1, 2)

        if streaming_gru_init and self.conv_lookahead > 0:
            e0, e1, e2, e3, emb_full, c0, lsnr_full = self.enc(feat_erb, feat_spec_p, film=film)
            m_full = self.erb_dec(emb_full, e3, e2, e1, e0, film=film)
            df_full = self.df_out_transform(self.df_dec(emb_full, c0, film=film))
            la = self.conv_lookahead
            m = F.pad(m_full[:, :, la:, :], (0, 0, 0, la))
            df_coefs = F.pad(df_full[:, :, la:, :, :], (0, 0, 0, 0, 0, la))
            emb = F.pad(emb_full[:, la:, :], (0, 0, 0, la))
            lsnr = F.pad(lsnr_full[:, la:, :], (0, 0, 0, la))
        else:
            feat_erb_p = self.pad_feat(feat_erb)
            feat_spec_p = self.pad_feat(feat_spec_p)
            e0, e1, e2, e3, emb, c0, lsnr = self.enc(feat_erb_p, feat_spec_p, film=film)
            m = self.erb_dec(emb, e3, e2, e1, e0, film=film)
            df_coefs = self.df_out_transform(self.df_dec(emb, c0, film=film))

        spec_m = self.mask(spec_ri, m)
        spec_e = self.df_op(spec_ri, df_coefs)
        spec_e = torch.cat([spec_e[..., : self.nb_df, :], spec_m[..., self.nb_df :, :]], dim=-2)

        if apply_lsnr_gating:
            lsnr_val = lsnr.unsqueeze(1).unsqueeze(-1)
            zero_mask = lsnr_val < min_db_thresh
            bypass_all = lsnr_val > max_db_erb_thresh
            bypass_df = lsnr_val > max_db_df_thresh
            spec_low = torch.where(bypass_df, spec_m[..., : self.nb_df, :], spec_e[..., : self.nb_df, :])
            spec_e = torch.cat([spec_low, spec_m[..., self.nb_df :, :]], dim=-2)
            spec_e = torch.where(zero_mask, torch.zeros_like(spec_e), spec_e)
            spec_e = torch.where(bypass_all, spec_ri, spec_e)

        spec_out_c = torch.view_as_complex(spec_e.squeeze(1).contiguous())
        return spec_out_c, emb, m.squeeze(1), lsnr

    def forward(self, wav: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        squeeze = wav.ndim == 1
        x = wav.unsqueeze(0) if squeeze else wav
        spec_x, orig_len = df3_stft_streaming_compat(
            x,
            window=self.window,
            fft_size=self.fft_size,
            hop_size=self.hop_size,
            extra_frames=1,
        )
        spec_y, emb, m, lsnr = self.forward_spec(spec_x)
        wav_y = df3_istft(
            spec_y,
            window=self.window,
            fft_size=self.fft_size,
            hop_size=self.hop_size,
            length=orig_len,
            trim_front=self.fft_size - self.hop_size,
        )
        if squeeze:
            return wav_y.squeeze(0), spec_y.squeeze(0), emb.squeeze(0), lsnr.squeeze(0)
        return wav_y, spec_y, emb, lsnr

    def enhance_streaming_parity(
        self,
        wav: Tensor,
        compensate_delay: bool = True,
        apply_lsnr_gating: bool = False,
        min_db_thresh: float = -15.0,
        max_db_erb_thresh: float = 35.0,
        max_db_df_thresh: float = 35.0,
        silence_rms_thresh: float = 1e-7,
    ) -> Tensor:
        squeeze = wav.ndim == 1
        x = wav.unsqueeze(0) if squeeze else wav
        x = x.float()
        orig_len = int(x.shape[-1])
        pad_front = self.fft_size - self.hop_size
        spec_x, _ = df3_stft_streaming_compat(
            x,
            window=self.window,
            fft_size=self.fft_size,
            hop_size=self.hop_size,
            extra_frames=1,
        )
        n_frames = int(spec_x.shape[1])
        lead_skip = 0
        if silence_rms_thresh > 0.0 and x.shape[0] == 1:
            pad_back = max(0, n_frames * self.hop_size - orig_len)
            frames = F.pad(x[0], (0, pad_back)).view(n_frames, self.hop_size)
            frame_e = frames.square().mean(dim=-1)
            active_idx = torch.nonzero(frame_e >= silence_rms_thresh, as_tuple=False)
            if active_idx.numel() > 0:
                lead_skip = int(active_idx[0].item())
            else:
                lead_skip = n_frames

        if lead_skip >= n_frames:
            out_zero = torch.zeros_like(x)
            return out_zero.squeeze(0) if squeeze else out_zero

        spec_active = spec_x[:, lead_skip:]
        spec_y_a, _, _, _ = self.forward_spec(
            spec_active,
            apply_lsnr_gating=apply_lsnr_gating,
            min_db_thresh=min_db_thresh,
            max_db_erb_thresh=max_db_erb_thresh,
            max_db_df_thresh=max_db_df_thresh,
            streaming_gru_init=True,
        )
        if lead_skip > 0:
            spec_y = F.pad(spec_y_a, (0, 0, lead_skip, 0))
        else:
            spec_y = spec_y_a

        trim_front = pad_front if compensate_delay else 0
        wav_y = df3_istft(
            spec_y,
            window=self.window,
            fft_size=self.fft_size,
            hop_size=self.hop_size,
            length=None,
            trim_front=trim_front,
        )
        if wav_y.shape[-1] > orig_len:
            wav_y = wav_y[:, :orig_len]
        return wav_y.squeeze(0) if squeeze else wav_y


def load_df3_checkpoint(model: DF3Core, ckpt_bytes_or_path: bytes | str | Path, strict: bool = True) -> None:
    if isinstance(ckpt_bytes_or_path, (bytes, bytearray)):
        buf = io.BytesIO(ckpt_bytes_or_path)
        ckpt = torch.load(buf, map_location="cpu", weights_only=False)
    else:
        ckpt = torch.load(str(ckpt_bytes_or_path), map_location="cpu", weights_only=False)
    state_dict: Dict[str, Tensor] = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=strict)


def load_df3_from_zip(
    zip_path: str | Path,
    member: str = "DeepFilterNet3/checkpoints/model_120.ckpt.best",
    strict: bool = True,
    device: torch.device | str | None = None,
) -> DF3Core:
    model = DF3Core()
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        raw = zf.read(member)
    load_df3_checkpoint(model, raw, strict=strict)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model
