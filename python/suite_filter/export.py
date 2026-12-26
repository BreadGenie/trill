import argparse
import gzip
import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
from torch import Tensor

from .df3_dsp import (
    DF_ORDER,
    FFT_SIZE,
    HOP_SIZE,
    MIN_NB_ERB_FREQS,
    NB_DF,
    NB_ERB,
    NORM_TAU,
    SAMPLE_RATE,
    calc_norm_alpha,
    erb_widths,
)
from .model import SuiteFilterV5
from .streaming import StreamingSuiteFilterV5, extract_fused_params

MAGIC_SFLT = b"SFLT"
SFLT_VERSION = 5
SFLT_VERSION_V6 = 6
FLAG_ERB_BOOST = 1 << 0
FLAG_SIGNED_EQ = 1 << 1
FLAG_SPEAKER_FILM = 1 << 2
FLAG_BWE_DECLIP = 1 << 3
FLAG_AEC = 1 << 4
KNOWN_V6_FLAGS = FLAG_ERB_BOOST | FLAG_SIGNED_EQ | FLAG_SPEAKER_FILM | FLAG_BWE_DECLIP | FLAG_AEC
HEADER_SIZE = 64
ALIGN_BYTES = 16

DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_INT8 = 2

MAGIC_ERGV = b"ERGV"
ERGV_VERSION = 5

TENSOR_SPECS: List[Tuple[str, Tuple[int, ...], int]] = [
    ("enc.erb_conv0.w", (64, 1, 3, 3), DTYPE_FP16),
    ("enc.erb_conv0.b", (64,), DTYPE_FP32),
    ("enc.erb_conv1.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("enc.erb_conv1.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("enc.erb_conv1.b", (64,), DTYPE_FP32),
    ("enc.erb_conv2.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("enc.erb_conv2.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("enc.erb_conv2.b", (64,), DTYPE_FP32),
    ("enc.erb_conv3.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("enc.erb_conv3.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("enc.erb_conv3.b", (64,), DTYPE_FP32),
    ("enc.df_conv0.dw", (64, 1, 3, 3), DTYPE_FP16),
    ("enc.df_conv0.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("enc.df_conv0.b", (64,), DTYPE_FP32),
    ("enc.df_conv1.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("enc.df_conv1.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("enc.df_conv1.b", (64,), DTYPE_FP32),
    ("enc.df_fc_emb.w", (32, 16, 96), DTYPE_INT8),
    ("enc.emb_gru.linear_in.w", (16, 16, 32), DTYPE_FP16),
    ("enc.emb_gru.gru.w_ih_l0", (768, 256), DTYPE_INT8),
    ("enc.emb_gru.gru.w_hh_l0", (768, 256), DTYPE_INT8),
    ("enc.emb_gru.gru.b_ih_l0", (768,), DTYPE_FP32),
    ("enc.emb_gru.gru.b_hh_l0", (768,), DTYPE_FP32),
    ("enc.emb_gru.linear_out.w", (16, 32, 16), DTYPE_FP16),
    ("erb_dec.emb_gru.linear_in.w", (16, 16, 32), DTYPE_FP16),
    ("erb_dec.emb_gru.gru.w_ih_l0", (768, 256), DTYPE_INT8),
    ("erb_dec.emb_gru.gru.w_hh_l0", (768, 256), DTYPE_INT8),
    ("erb_dec.emb_gru.gru.b_ih_l0", (768,), DTYPE_FP32),
    ("erb_dec.emb_gru.gru.b_hh_l0", (768,), DTYPE_FP32),
    ("erb_dec.emb_gru.gru.w_ih_l1", (768, 256), DTYPE_INT8),
    ("erb_dec.emb_gru.gru.w_hh_l1", (768, 256), DTYPE_INT8),
    ("erb_dec.emb_gru.gru.b_ih_l1", (768,), DTYPE_FP32),
    ("erb_dec.emb_gru.gru.b_hh_l1", (768,), DTYPE_FP32),
    ("erb_dec.emb_gru.linear_out.w", (16, 32, 16), DTYPE_FP16),
    ("erb_dec.conv3p.w", (64, 1, 1, 1), DTYPE_FP16),
    ("erb_dec.conv3p.b", (64,), DTYPE_FP32),
    ("erb_dec.convt3.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("erb_dec.convt3.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("erb_dec.convt3.b", (64,), DTYPE_FP32),
    ("erb_dec.conv2p.w", (64, 1, 1, 1), DTYPE_FP16),
    ("erb_dec.conv2p.b", (64,), DTYPE_FP32),
    ("erb_dec.convt2.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("erb_dec.convt2.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("erb_dec.convt2.b", (64,), DTYPE_FP32),
    ("erb_dec.conv1p.w", (64, 1, 1, 1), DTYPE_FP16),
    ("erb_dec.conv1p.b", (64,), DTYPE_FP32),
    ("erb_dec.convt1.dw", (64, 1, 1, 3), DTYPE_FP16),
    ("erb_dec.convt1.pw", (64, 64, 1, 1), DTYPE_FP16),
    ("erb_dec.convt1.b", (64,), DTYPE_FP32),
    ("erb_dec.conv0p.w", (64, 1, 1, 1), DTYPE_FP16),
    ("erb_dec.conv0p.b", (64,), DTYPE_FP32),
    ("erb_dec.conv0_out.w", (1, 64, 1, 3), DTYPE_FP16),
    ("erb_dec.conv0_out.b", (1,), DTYPE_FP32),
    ("df_dec.df_convp.dw", (10, 32, 5, 1), DTYPE_FP16),
    ("df_dec.df_convp.pw", (10, 10, 1, 1), DTYPE_FP16),
    ("df_dec.df_convp.b", (10,), DTYPE_FP32),
    ("df_dec.df_gru.linear_in.w", (8, 32, 64), DTYPE_FP16),
    ("df_dec.df_gru.gru.w_ih_l0", (768, 256), DTYPE_FP16),
    ("df_dec.df_gru.gru.w_hh_l0", (768, 256), DTYPE_FP16),
    ("df_dec.df_gru.gru.b_ih_l0", (768,), DTYPE_FP32),
    ("df_dec.df_gru.gru.b_hh_l0", (768,), DTYPE_FP32),
    ("df_dec.df_gru.gru.w_ih_l1", (768, 256), DTYPE_FP16),
    ("df_dec.df_gru.gru.w_hh_l1", (768, 256), DTYPE_FP16),
    ("df_dec.df_gru.gru.b_ih_l1", (768,), DTYPE_FP32),
    ("df_dec.df_gru.gru.b_hh_l1", (768,), DTYPE_FP32),
    ("df_dec.df_skip.w", (16, 16, 32), DTYPE_FP16),
    ("df_dec.df_out.w", (16, 60, 16), DTYPE_FP16),
    ("corr.in.w", (64, 608), DTYPE_FP16),
    ("corr.in.b", (64,), DTYPE_FP32),
    ("corr.gru.w_ih_l0", (192, 64), DTYPE_FP16),
    ("corr.gru.w_hh_l0", (192, 64), DTYPE_FP16),
    ("corr.gru.b_ih_l0", (192,), DTYPE_FP32),
    ("corr.gru.b_hh_l0", (192,), DTYPE_FP32),
    ("corr.out.w", (256, 64), DTYPE_FP16),
    ("corr.out.b", (256,), DTYPE_FP32),
]


def _align_buf(buf: bytearray) -> None:
    rem = len(buf) % ALIGN_BYTES
    if rem != 0:
        buf.extend(b"\x00" * (ALIGN_BYTES - rem))


def _quantize_int8_per_row(arr: np.ndarray, rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    mat = arr.astype(np.float32, copy=False).reshape(rows, cols)
    max_abs = np.maximum(np.max(np.abs(mat), axis=1), 1e-8).astype(np.float32)
    scales = (max_abs / 127.0).astype(np.float32)
    q = np.clip(np.rint(mat / scales[:, None]), -127.0, 127.0).astype(np.int8)
    return q, scales


def _tensor_rows_cols(shape: Tuple[int, ...]) -> Tuple[int, int]:
    if len(shape) == 1:
        return int(shape[0]), 1
    if len(shape) == 2:
        return int(shape[0]), int(shape[1])
    if len(shape) == 3:
        return int(shape[0] * shape[1]), int(shape[2])
    rows = int(shape[0])
    cols = int(np.prod(shape[1:]))
    return rows, cols


def _tensor_specs_for_flags(flags: int) -> List[Tuple[str, Tuple[int, ...], int]]:
    specs = list(TENSOR_SPECS)
    if (flags & (FLAG_ERB_BOOST | FLAG_SIGNED_EQ)) != 0:
        if (flags & FLAG_SIGNED_EQ) != 0:
            corr_in = 512 + 4 * NB_ERB
            specs[-8] = ("corr.in.w", (64, corr_in), DTYPE_FP16)
        corr_out = 3 * NB_ERB + 2 * NB_DF
        specs[-2] = ("corr.out.w", (corr_out, 64), DTYPE_FP16)
        specs[-1] = ("corr.out.b", (corr_out,), DTYPE_FP32)
    if (flags & FLAG_SPEAKER_FILM) != 0:
        specs.extend(
            [
                ("spk.film.w1", (128, 128), DTYPE_FP16),
                ("spk.film.b1", (128,), DTYPE_FP32),
                ("spk.film.w2", (3712, 128), DTYPE_INT8),
                ("spk.film.b2", (3712,), DTYPE_FP32),
            ]
        )
    if (flags & FLAG_BWE_DECLIP) != 0:
        specs.extend(
            [
                ("declip.in.w", (16, 4, 5), DTYPE_FP16),
                ("declip.in.b", (16,), DTYPE_FP32),
            ]
        )
        for bi in range(5):
            specs.extend(
                [
                    (f"declip.b{bi}.dw.w", (16, 1, 5), DTYPE_FP16),
                    (f"declip.b{bi}.dw.b", (16,), DTYPE_FP32),
                    (f"declip.b{bi}.pw.w", (16, 16, 1), DTYPE_FP16),
                    (f"declip.b{bi}.pw.b", (16,), DTYPE_FP32),
                ]
            )
        specs.extend(
            [
                ("declip.out.w", (2, 16, 1), DTYPE_FP16),
                ("declip.out.b", (2,), DTYPE_FP32),
                ("bwe.in.w", (64, 128), DTYPE_FP16),
                ("bwe.in.b", (64,), DTYPE_FP32),
                ("bwe.gru.w_ih_l0", (192, 64), DTYPE_FP16),
                ("bwe.gru.w_hh_l0", (192, 64), DTYPE_FP16),
                ("bwe.gru.b_ih_l0", (192,), DTYPE_FP32),
                ("bwe.gru.b_hh_l0", (192,), DTYPE_FP32),
                ("bwe.out.w", (99, 64), DTYPE_FP16),
                ("bwe.out.b", (99,), DTYPE_FP32),
            ]
        )
    if (flags & FLAG_AEC) != 0:
        specs.extend(
            [
                ("aec.in.w", (64, 6 * NB_ERB + 1), DTYPE_FP16),
                ("aec.in.b", (64,), DTYPE_FP32),
                ("aec.gru.w_ih_l0", (192, 64), DTYPE_FP16),
                ("aec.gru.w_hh_l0", (192, 64), DTYPE_FP16),
                ("aec.gru.b_ih_l0", (192,), DTYPE_FP32),
                ("aec.gru.b_hh_l0", (192,), DTYPE_FP32),
                ("aec.out.w", (NB_ERB, 64), DTYPE_FP16),
                ("aec.out.b", (NB_ERB,), DTYPE_FP32),
            ]
        )
    return specs


def load_v5_checkpoint(df3_zip: Path, ckpt_path: Path) -> SuiteFilterV5:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    erb_boost = False
    max_eq_db: float | None = None
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            sd = dict(ckpt["model"])
            if "ema" in ckpt and isinstance(ckpt["ema"], dict):
                for k, v in ckpt["ema"].items():
                    if k in sd:
                        sd[k] = v
        elif "ema" in ckpt:
            sd = dict(ckpt["ema"])
        else:
            sd = dict(ckpt)
        if "erb_boost" in ckpt:
            erb_boost = bool(ckpt["erb_boost"])
        if "max_eq_db" in ckpt:
            max_eq_db = float(ckpt["max_eq_db"])
    else:
        sd = dict(ckpt)
    if not erb_boost and "correction.corr_out.bias" in sd:
        erb_boost = int(sd["correction.corr_out.bias"].shape[0]) == (3 * NB_ERB + 2 * NB_DF)
    if max_eq_db is None and "correction.corr_in.weight" in sd:
        in_dim = int(sd["correction.corr_in.weight"].shape[1])
        max_eq_db = 12.0 if in_dim == (512 + 4 * NB_ERB) else 0.0
    speaker_film = "spk_film.fc1.weight" in sd
    bwe_declip = "declip_net.in_conv.weight" in sd and "bwe_head.in_proj.weight" in sd
    enable_aec = "aec_head.in_proj.weight" in sd and "aec_head.out_proj.weight" in sd
    model = SuiteFilterV5.from_df3_zip(
        df3_zip,
        freeze_backbone=False,
        enable_erb_boost=erb_boost,
        max_eq_db=max_eq_db,
        enable_speaker_film=speaker_film,
        enable_bwe_declip=bwe_declip,
        enable_aec=enable_aec,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def export_sflt_v5(
    model: SuiteFilterV5,
    out_bin: Path,
    out_json: Path | None = None,
) -> Dict[str, object]:
    params = extract_fused_params(model)
    widths = erb_widths(SAMPLE_RATE, FFT_SIZE, NB_ERB, MIN_NB_ERB_FREQS).astype(np.uint32)
    norm_alpha = float(calc_norm_alpha(SAMPLE_RATE, HOP_SIZE, NORM_TAU))
    flags = 0
    if model.signed_eq_enabled:
        flags |= FLAG_SIGNED_EQ
    elif model.erb_boost_enabled:
        flags |= FLAG_ERB_BOOST
    if model.speaker_film_enabled:
        flags |= FLAG_SPEAKER_FILM
    if model.bwe_declip_enabled:
        flags |= FLAG_BWE_DECLIP
    if model.aec_enabled:
        flags |= FLAG_AEC
    version = SFLT_VERSION_V6 if flags != 0 else SFLT_VERSION
    specs = _tensor_specs_for_flags(flags)

    payload = bytearray()
    _align_buf(payload)
    payload.extend(widths.astype("<u4").tobytes())

    manifest_tensors: List[Dict[str, object]] = []
    n_int8 = 0
    n_fp16 = 0
    n_fp32 = 0

    for name, expected_shape, dtype_code in specs:
        t = params[name].detach().float().cpu().numpy()
        if not np.isfinite(t).all():
            raise ValueError(f"Tensor {name} contains non-finite values; refusing to export")
        if tuple(t.shape) != expected_shape:
            raise ValueError(f"Tensor {name} shape mismatch: {tuple(t.shape)} vs {expected_shape}")
        rows, cols = _tensor_rows_cols(expected_shape)
        _align_buf(payload)
        offset = HEADER_SIZE + len(payload)
        payload.extend(struct.pack("<IIII", dtype_code, rows, cols, 0))

        if dtype_code == DTYPE_FP32:
            raw = t.astype("<f4").tobytes()
            _align_buf(payload)
            payload.extend(raw)
            n_fp32 += 1
        elif dtype_code == DTYPE_FP16:
            raw = t.astype("<f2").tobytes()
            _align_buf(payload)
            payload.extend(raw)
            n_fp16 += 1
        elif dtype_code == DTYPE_INT8:
            q, scales = _quantize_int8_per_row(t, rows, cols)
            _align_buf(payload)
            payload.extend(q.tobytes())
            _align_buf(payload)
            payload.extend(scales.astype("<f4").tobytes())
            n_int8 += 1
        else:
            raise ValueError(f"Unknown dtype code {dtype_code}")

        manifest_tensors.append(
            {
                "name": name,
                "shape": list(expected_shape),
                "rows": rows,
                "cols": cols,
                "dtype": ["fp32", "fp16", "int8"][dtype_code],
                "offset": offset,
            }
        )

    header = struct.pack(
        "<4sIIIIIIIIIIIIfII",
        MAGIC_SFLT,
        version,
        SAMPLE_RATE,
        FFT_SIZE,
        HOP_SIZE,
        NB_ERB,
        NB_DF,
        DF_ORDER,
        64,
        256,
        256,
        64,
        len(specs),
        norm_alpha,
        flags,
        0,
    )
    if len(header) != HEADER_SIZE:
        raise ValueError(f"Header size mismatch: {len(header)}")

    blob = bytes(header) + bytes(payload)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(blob)

    gz_bytes = gzip.compress(blob, compresslevel=9)
    meta: Dict[str, object] = {
        "format": "SFLT",
        "version": version,
        "flags": flags,
        "erb_boost": bool(flags & FLAG_ERB_BOOST),
        "quant_scheme": "keep_df_mixed_int8_fp16",
        "sample_rate": SAMPLE_RATE,
        "fft_size": FFT_SIZE,
        "hop_size": HOP_SIZE,
        "nb_erb": NB_ERB,
        "nb_df": NB_DF,
        "df_order": DF_ORDER,
        "norm_alpha": norm_alpha,
        "raw_bytes": len(blob),
        "gzip_bytes": len(gz_bytes),
        "counts": {"int8": n_int8, "fp16": n_fp16, "fp32": n_fp32, "total": len(specs)},
        "erb_widths": [int(x) for x in widths.tolist()],
        "tensors": manifest_tensors,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _align_pos(pos: int) -> int:
    rem = pos % ALIGN_BYTES
    return pos if rem == 0 else pos + (ALIGN_BYTES - rem)


def load_exported_streaming(bin_path: Path) -> StreamingSuiteFilterV5:
    data = bin_path.read_bytes()
    if len(data) < HEADER_SIZE:
        raise ValueError("SFLT file too small")
    (
        magic,
        version,
        sr,
        fft_size,
        hop_size,
        nb_erb,
        nb_df,
        df_order,
        conv_ch,
        emb_hidden,
        df_hidden,
        corr_hidden,
        num_tensors,
        norm_alpha,
        _flags,
        _reserved,
    ) = struct.unpack_from("<4sIIIIIIIIIIIIfII", data, 0)
    if magic != MAGIC_SFLT or version not in (SFLT_VERSION, SFLT_VERSION_V6):
        raise ValueError(f"Invalid SFLT header: magic={magic!r}, version={version}")
    flags = 0 if version == SFLT_VERSION else int(_flags)
    if (flags & ~KNOWN_V6_FLAGS) != 0:
        raise ValueError(f"Unsupported SFLT v6 flags: {flags:#x}")
    specs = _tensor_specs_for_flags(flags)
    if (sr, fft_size, hop_size, nb_erb, nb_df, df_order) != (
        SAMPLE_RATE,
        FFT_SIZE,
        HOP_SIZE,
        NB_ERB,
        NB_DF,
        DF_ORDER,
    ):
        raise ValueError("Unexpected SFLT model dimensions")
    if (conv_ch, emb_hidden, df_hidden, corr_hidden) != (64, 256, 256, 64):
        raise ValueError("Unexpected SFLT hidden dimensions")
    if num_tensors != len(specs):
        raise ValueError(f"Expected {len(specs)} tensors, got {num_tensors}")

    pos = HEADER_SIZE
    pos = _align_pos(pos)
    widths = np.frombuffer(data, dtype="<u4", count=nb_erb, offset=pos).copy().astype(np.int64)
    pos += nb_erb * 4

    params: Dict[str, Tensor] = {}
    for name, expected_shape, expected_dtype in specs:
        pos = _align_pos(pos)
        dtype_code, rows, cols, _res = struct.unpack_from("<IIII", data, pos)
        pos += 16
        exp_rows, exp_cols = _tensor_rows_cols(expected_shape)
        if dtype_code != expected_dtype or rows != exp_rows or cols != exp_cols:
            raise ValueError(
                f"Tensor {name} header mismatch: got ({dtype_code},{rows},{cols}) expected ({expected_dtype},{exp_rows},{exp_cols})"
            )
        count = rows * cols
        if dtype_code == DTYPE_FP32:
            pos = _align_pos(pos)
            arr = np.frombuffer(data, dtype="<f4", count=count, offset=pos).copy()
            pos += count * 4
        elif dtype_code == DTYPE_FP16:
            pos = _align_pos(pos)
            arr = np.frombuffer(data, dtype="<f2", count=count, offset=pos).astype(np.float32)
            pos += count * 2
        elif dtype_code == DTYPE_INT8:
            pos = _align_pos(pos)
            q = np.frombuffer(data, dtype=np.int8, count=count, offset=pos).astype(np.float32).reshape(rows, cols)
            pos += count
            pos = _align_pos(pos)
            scales = np.frombuffer(data, dtype="<f4", count=rows, offset=pos).copy()
            pos += rows * 4
            arr = (q * scales[:, None]).reshape(count)
        else:
            raise ValueError(f"Unsupported dtype {dtype_code}")
        params[name] = torch.from_numpy(arr.reshape(expected_shape).copy())

    if pos != len(data):
        raise ValueError(f"Trailing bytes in SFLT file: pos={pos}, len={len(data)}")

    engine = StreamingSuiteFilterV5(
        params,
        widths=widths,
        enable_erb_boost=bool(flags & (FLAG_ERB_BOOST | FLAG_SIGNED_EQ)),
    )
    engine.norm_alpha = float(norm_alpha)
    return engine


def _set_conv_bn_from_fused(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d, w: Tensor, b: Tensor) -> None:
    """Place fused (w, b) into Conv2d(bias=False) + BatchNorm2d(eval) with exact eps compensation."""
    with torch.no_grad():
        conv.weight.copy_(w)
        if conv.bias is not None:
            conv.bias.zero_()
        bn.weight.fill_(1.0)
        bn.bias.copy_(b)
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0 - float(bn.eps))
        bn.num_batches_tracked.zero_()


def load_sflt_into_model(
    bin_path: Path,
    enable_aec: bool | None = None,
    device: torch.device | str = "cpu",
) -> SuiteFilterV5:
    """Reconstruct a PyTorch `SuiteFilterV5` batch model directly from a shipping SFLT v5/v6 binary.

    Preserves exact quantized weights (with eps-compensated identity BatchNorm2d in eval mode)
    so Stage 2 training on top of frozen shipping `trill_v6_m3.sflt` has zero backbone drift.
    """
    st = load_exported_streaming(bin_path)
    p = st.params
    has_aec_in_file = "aec.in.w" in p and "aec.out.w" in p
    use_aec = has_aec_in_file if enable_aec is None else bool(enable_aec)

    model = SuiteFilterV5(
        freeze_backbone=False,
        enable_erb_boost=st.erb_boost_enabled,
        max_eq_db=st.max_eq_db,
        max_boost=st.max_boost,
        enable_speaker_film=st.speaker_film_enabled,
        enable_bwe_declip=st.bwe_declip_enabled,
        enable_aec=use_aec,
    )
    enc = model.df3.enc
    erb_dec = model.df3.erb_dec
    df_dec = model.df3.df_dec
    corr = model.correction

    with torch.no_grad():
        _set_conv_bn_from_fused(enc.erb_conv0[1], enc.erb_conv0[2], p["enc.erb_conv0.w"], p["enc.erb_conv0.b"])
        for name in ("erb_conv1", "erb_conv2", "erb_conv3"):
            blk = getattr(enc, name)
            blk[0].weight.copy_(p[f"enc.{name}.dw"])
            _set_conv_bn_from_fused(blk[1], blk[2], p[f"enc.{name}.pw"], p[f"enc.{name}.b"])

        enc.df_conv0[1].weight.copy_(p["enc.df_conv0.dw"])
        _set_conv_bn_from_fused(enc.df_conv0[2], enc.df_conv0[3], p["enc.df_conv0.pw"], p["enc.df_conv0.b"])
        enc.df_conv1[0].weight.copy_(p["enc.df_conv1.dw"])
        _set_conv_bn_from_fused(enc.df_conv1[1], enc.df_conv1[2], p["enc.df_conv1.pw"], p["enc.df_conv1.b"])

        enc.df_fc_emb[0].weight.copy_(p["enc.df_fc_emb.w"].permute(0, 2, 1).contiguous())
        enc.emb_gru.linear_in[0].weight.copy_(p["enc.emb_gru.linear_in.w"].permute(0, 2, 1).contiguous())
        enc.emb_gru.gru.weight_ih_l0.copy_(p["enc.emb_gru.gru.w_ih_l0"])
        enc.emb_gru.gru.weight_hh_l0.copy_(p["enc.emb_gru.gru.w_hh_l0"])
        enc.emb_gru.gru.bias_ih_l0.copy_(p["enc.emb_gru.gru.b_ih_l0"])
        enc.emb_gru.gru.bias_hh_l0.copy_(p["enc.emb_gru.gru.b_hh_l0"])
        enc.emb_gru.linear_out[0].weight.copy_(p["enc.emb_gru.linear_out.w"].permute(0, 2, 1).contiguous())

        erb_dec.emb_gru.linear_in[0].weight.copy_(p["erb_dec.emb_gru.linear_in.w"].permute(0, 2, 1).contiguous())
        for lyr in (0, 1):
            getattr(erb_dec.emb_gru.gru, f"weight_ih_l{lyr}").copy_(p[f"erb_dec.emb_gru.gru.w_ih_l{lyr}"])
            getattr(erb_dec.emb_gru.gru, f"weight_hh_l{lyr}").copy_(p[f"erb_dec.emb_gru.gru.w_hh_l{lyr}"])
            getattr(erb_dec.emb_gru.gru, f"bias_ih_l{lyr}").copy_(p[f"erb_dec.emb_gru.gru.b_ih_l{lyr}"])
            getattr(erb_dec.emb_gru.gru, f"bias_hh_l{lyr}").copy_(p[f"erb_dec.emb_gru.gru.b_hh_l{lyr}"])
        erb_dec.emb_gru.linear_out[0].weight.copy_(p["erb_dec.emb_gru.linear_out.w"].permute(0, 2, 1).contiguous())

        for name in ("conv3p", "conv2p", "conv1p", "conv0p"):
            blk = getattr(erb_dec, name)
            _set_conv_bn_from_fused(blk[0], blk[1], p[f"erb_dec.{name}.w"], p[f"erb_dec.{name}.b"])
        for name in ("convt3", "convt2", "convt1"):
            blk = getattr(erb_dec, name)
            blk[0].weight.copy_(p[f"erb_dec.{name}.dw"])
            _set_conv_bn_from_fused(blk[1], blk[2], p[f"erb_dec.{name}.pw"], p[f"erb_dec.{name}.b"])
        _set_conv_bn_from_fused(
            erb_dec.conv0_out[0], erb_dec.conv0_out[1], p["erb_dec.conv0_out.w"], p["erb_dec.conv0_out.b"]
        )

        df_dec.df_convp[1].weight.copy_(p["df_dec.df_convp.dw"])
        _set_conv_bn_from_fused(df_dec.df_convp[2], df_dec.df_convp[3], p["df_dec.df_convp.pw"], p["df_dec.df_convp.b"])
        df_dec.df_gru.linear_in[0].weight.copy_(p["df_dec.df_gru.linear_in.w"].permute(0, 2, 1).contiguous())
        for lyr in (0, 1):
            getattr(df_dec.df_gru.gru, f"weight_ih_l{lyr}").copy_(p[f"df_dec.df_gru.gru.w_ih_l{lyr}"])
            getattr(df_dec.df_gru.gru, f"weight_hh_l{lyr}").copy_(p[f"df_dec.df_gru.gru.w_hh_l{lyr}"])
            getattr(df_dec.df_gru.gru, f"bias_ih_l{lyr}").copy_(p[f"df_dec.df_gru.gru.b_ih_l{lyr}"])
            getattr(df_dec.df_gru.gru, f"bias_hh_l{lyr}").copy_(p[f"df_dec.df_gru.gru.b_hh_l{lyr}"])
        df_dec.df_skip.weight.copy_(p["df_dec.df_skip.w"].permute(0, 2, 1).contiguous())
        df_dec.df_out[0].weight.copy_(p["df_dec.df_out.w"].permute(0, 2, 1).contiguous())

        corr.corr_in.weight.copy_(p["corr.in.w"])
        corr.corr_in.bias.copy_(p["corr.in.b"])
        corr.corr_gru.weight_ih_l0.copy_(p["corr.gru.w_ih_l0"])
        corr.corr_gru.weight_hh_l0.copy_(p["corr.gru.w_hh_l0"])
        corr.corr_gru.bias_ih_l0.copy_(p["corr.gru.b_ih_l0"])
        corr.corr_gru.bias_hh_l0.copy_(p["corr.gru.b_hh_l0"])
        corr.corr_out.weight.copy_(p["corr.out.w"])
        corr.corr_out.bias.copy_(p["corr.out.b"])

        if model.spk_film is not None and "spk.film.w1" in p:
            model.spk_film.fc1.weight.copy_(p["spk.film.w1"])
            model.spk_film.fc1.bias.copy_(p["spk.film.b1"])
            model.spk_film.fc2.weight.copy_(p["spk.film.w2"])
            model.spk_film.fc2.bias.copy_(p["spk.film.b2"])

        if model.declip_net is not None and "declip.in.w" in p:
            dn = model.declip_net
            dn.in_conv.weight.copy_(p["declip.in.w"])
            dn.in_conv.bias.copy_(p["declip.in.b"])
            for bi, blk in enumerate(dn.blocks):
                blk.dw.weight.copy_(p[f"declip.b{bi}.dw.w"])
                blk.dw.bias.copy_(p[f"declip.b{bi}.dw.b"])
                blk.pw.weight.copy_(p[f"declip.b{bi}.pw.w"])
                blk.pw.bias.copy_(p[f"declip.b{bi}.pw.b"])
            dn.out_conv.weight.copy_(p["declip.out.w"])
            dn.out_conv.bias.copy_(p["declip.out.b"])

        if model.bwe_head is not None and "bwe.in.w" in p:
            bh = model.bwe_head
            bh.in_proj.weight.copy_(p["bwe.in.w"])
            bh.in_proj.bias.copy_(p["bwe.in.b"])
            bh.gru.weight_ih_l0.copy_(p["bwe.gru.w_ih_l0"])
            bh.gru.weight_hh_l0.copy_(p["bwe.gru.w_hh_l0"])
            bh.gru.bias_ih_l0.copy_(p["bwe.gru.b_ih_l0"])
            bh.gru.bias_hh_l0.copy_(p["bwe.gru.b_hh_l0"])
            bh.out_proj.weight.copy_(p["bwe.out.w"])
            bh.out_proj.bias.copy_(p["bwe.out.b"])

        if model.aec_head is not None and has_aec_in_file:
            ah = model.aec_head
            ah.in_proj.weight.copy_(p["aec.in.w"])
            ah.in_proj.bias.copy_(p["aec.in.b"])
            ah.gru.weight_ih_l0.copy_(p["aec.gru.w_ih_l0"])
            ah.gru.weight_hh_l0.copy_(p["aec.gru.w_hh_l0"])
            ah.gru.bias_ih_l0.copy_(p["aec.gru.b_ih_l0"])
            ah.gru.bias_hh_l0.copy_(p["aec.gru.b_hh_l0"])
            ah.out_proj.weight.copy_(p["aec.out.w"])
            ah.out_proj.bias.copy_(p["aec.out.b"])

    model.eval()
    return model.to(device)


def export_golden_vectors(
    bin_path: Path,
    wav_path: Path,
    out_path: Path,
    num_frames: int = 48,
    offset_sec: float = 1.0,
    spk_emb: np.ndarray | None = None,
) -> Dict[str, object]:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr} Hz")
    start = int(round(offset_sec * sr))
    n_pcm = num_frames * HOP_SIZE
    if start + n_pcm > len(audio):
        raise ValueError(f"WAV too short for offset {offset_sec}s + {n_pcm} samples")
    inp = audio[start : start + n_pcm].astype(np.float32, copy=True)

    engine = load_exported_streaming(bin_path)
    if spk_emb is not None:
        engine.set_speaker_embedding(spk_emb)
    out = np.zeros_like(inp)
    for t in range(num_frames):
        s = t * HOP_SIZE
        out[s : s + HOP_SIZE] = engine.process_frame(inp[s : s + HOP_SIZE])

    flags = 1 if spk_emb is not None else 0
    header = struct.pack("<4sIIIII", MAGIC_ERGV, ERGV_VERSION, num_frames, HOP_SIZE, SAMPLE_RATE, flags)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = spk_emb.astype("<f4").tobytes() if spk_emb is not None else b""
    out_path.write_bytes(header + extra + inp.astype("<f4").tobytes() + out.astype("<f4").tobytes())
    return {
        "path": str(out_path),
        "num_frames": num_frames,
        "hop_len": HOP_SIZE,
        "sample_rate": SAMPLE_RATE,
        "has_spk_emb": spk_emb is not None,
        "input_rms": float(np.sqrt(np.mean(inp * inp))),
        "output_rms": float(np.sqrt(np.mean(out * out))),
        "bytes": len(header) + len(extra) + inp.nbytes + out.nbytes,
    }


def export_sflt_append_aec(
    base_sflt: Path,
    aec_head: torch.nn.Module,
    out_bin: Path,
    out_json: Path | None = None,
) -> Dict[str, object]:
    """Append trained `AecResHead` (`FLAG_AEC`, 8 tensors) to an existing `0x0E` SFLT v6 binary.

    Preserves the base M3.1 payload byte-for-byte (zero re-quantization drift).
    """
    base_data = base_sflt.read_bytes()
    if len(base_data) < HEADER_SIZE:
        raise ValueError("Base SFLT file too small")
    hdr_fields = list(struct.unpack_from("<4sIIIIIIIIIIIIfII", base_data, 0))
    magic, version = hdr_fields[0], hdr_fields[1]
    base_num_tensors = int(hdr_fields[12])
    base_flags = int(hdr_fields[14]) if version == SFLT_VERSION_V6 else 0
    if magic != MAGIC_SFLT or version != SFLT_VERSION_V6:
        raise ValueError(f"Expected SFLT v6 base binary, got magic={magic!r}, version={version}")
    if (base_flags & FLAG_AEC) != 0:
        raise ValueError("Base SFLT binary already has FLAG_AEC set")
    new_flags = base_flags | FLAG_AEC
    aec_specs = [
        ("aec.in.w", (64, 6 * NB_ERB + 1), DTYPE_FP16, aec_head.in_proj.weight),
        ("aec.in.b", (64,), DTYPE_FP32, aec_head.in_proj.bias),
        ("aec.gru.w_ih_l0", (192, 64), DTYPE_FP16, aec_head.gru.weight_ih_l0),
        ("aec.gru.w_hh_l0", (192, 64), DTYPE_FP16, aec_head.gru.weight_hh_l0),
        ("aec.gru.b_ih_l0", (192,), DTYPE_FP32, aec_head.gru.bias_ih_l0),
        ("aec.gru.b_hh_l0", (192,), DTYPE_FP32, aec_head.gru.bias_hh_l0),
        ("aec.out.w", (NB_ERB, 64), DTYPE_FP16, aec_head.out_proj.weight),
        ("aec.out.b", (NB_ERB,), DTYPE_FP32, aec_head.out_proj.bias),
    ]
    payload = bytearray(base_data[HEADER_SIZE:])
    manifest_aec: List[Dict[str, object]] = []
    for name, expected_shape, dtype_code, tensor in aec_specs:
        t = tensor.detach().float().cpu().numpy()
        if not np.isfinite(t).all():
            raise ValueError(f"AEC tensor {name} contains non-finite values")
        if tuple(t.shape) != expected_shape:
            raise ValueError(f"AEC tensor {name} shape mismatch: {tuple(t.shape)} vs {expected_shape}")
        rows, cols = _tensor_rows_cols(expected_shape)
        _align_buf(payload)
        offset = HEADER_SIZE + len(payload)
        payload.extend(struct.pack("<IIII", dtype_code, rows, cols, 0))
        _align_buf(payload)
        if dtype_code == DTYPE_FP32:
            payload.extend(t.astype("<f4").tobytes())
        elif dtype_code == DTYPE_FP16:
            payload.extend(t.astype("<f2").tobytes())
        else:
            raise ValueError(f"Unexpected AEC dtype {dtype_code}")
        manifest_aec.append(
            {
                "name": name,
                "shape": list(expected_shape),
                "rows": rows,
                "cols": cols,
                "dtype": ["fp32", "fp16", "int8"][dtype_code],
                "offset": offset,
            }
        )
    hdr_fields[12] = base_num_tensors + len(aec_specs)
    hdr_fields[14] = new_flags
    new_header = struct.pack("<4sIIIIIIIIIIIIfII", *hdr_fields)
    blob = bytes(new_header) + bytes(payload)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(blob)
    gz_bytes = gzip.compress(blob, compresslevel=9)
    meta: Dict[str, object] = {
        "format": "SFLT",
        "version": SFLT_VERSION_V6,
        "flags": new_flags,
        "base_sflt": str(base_sflt),
        "total_tensors": int(hdr_fields[12]),
        "raw_bytes": len(blob),
        "gzip_bytes": len(gz_bytes),
        "aec_tensors": manifest_aec,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


MAGIC_AEGV = b"AEGV"
AEGV_VERSION = 6


def export_aec_golden_vectors(
    bin_path: Path,
    mic: np.ndarray,
    far: np.ndarray,
    out_path: Path,
    num_frames: int,
) -> Dict[str, object]:
    """Export paired (mic, far -> expected out) AEC golden vector using exact Rust LinearAec + Python StreamingSuiteFilterV5."""
    n_pcm = num_frames * HOP_SIZE
    mic_f = np.asarray(mic[:n_pcm], dtype=np.float32).copy()
    far_f = np.asarray(far[:n_pcm], dtype=np.float32).copy()
    engine = load_exported_streaming(bin_path)
    out = engine.process_aec_sequence(mic_f, far_f)
    header = struct.pack("<4sIIIII", MAGIC_AEGV, AEGV_VERSION, num_frames, HOP_SIZE, SAMPLE_RATE, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        header + mic_f.astype("<f4").tobytes() + far_f.astype("<f4").tobytes() + out.astype("<f4").tobytes()
    )
    return {
        "path": str(out_path),
        "num_frames": num_frames,
        "mic_rms": float(np.sqrt(np.mean(mic_f * mic_f))),
        "far_rms": float(np.sqrt(np.mean(far_f * far_f))),
        "out_rms": float(np.sqrt(np.mean(out * out))),
        "bytes": len(header) + mic_f.nbytes + far_f.nbytes + out.nbytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SuiteFilter v5.2 to SFLT v5 binary format.")
    parser.add_argument("--df3-zip", type=Path, default=Path("/tmp/df3-eval/DeepFilterNet3.zip"))
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("tools/noise-suppression/artifacts/v5_wiseft_c30/best.pt"),
    )
    parser.add_argument(
        "--out-bin",
        type=Path,
        default=Path("tools/noise-suppression/artifacts/final/model_int8.bin"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("tools/noise-suppression/artifacts/final/model_int8.json"),
    )
    parser.add_argument(
        "--golden-wav",
        type=Path,
        default=Path("/tmp/dd-raw/airconditioning.wav"),
    )
    parser.add_argument(
        "--golden-out",
        type=Path,
        default=Path("/tmp/ns-golden-v5/golden_vectors.bin"),
    )
    parser.add_argument("--golden-frames", type=int, default=48)
    parser.add_argument("--golden-offset-sec", type=float, default=1.0)
    args = parser.parse_args()

    model = load_v5_checkpoint(args.df3_zip, args.ckpt)
    meta = export_sflt_v5(model, args.out_bin, args.out_json)
    print(
        f"Exported {args.out_bin}: raw={meta['raw_bytes']} B ({meta['raw_bytes'] / (1024 * 1024):.3f} MB), "
        f"gzip={meta['gzip_bytes']} B ({meta['gzip_bytes'] / (1024 * 1024):.3f} MB), "
        f"counts={meta['counts']}"
    )

    if args.golden_wav.is_file():
        g_meta = export_golden_vectors(
            args.out_bin,
            args.golden_wav,
            args.golden_out,
            num_frames=args.golden_frames,
            offset_sec=args.golden_offset_sec,
        )
        print(f"Exported golden vectors: {g_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
