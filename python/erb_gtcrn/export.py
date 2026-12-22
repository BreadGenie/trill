import json
import struct
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig
from .model import ERBGTCRN48k
from .streaming import StreamingERBGTCRN48k

MAGIC_WEIGHTS = b"ERBG"
MAGIC_GOLDEN = b"ERGV"
FORMAT_VERSION = 4
HEADER_FMT = "<4s15I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
DTYPE_CODES = {"fp32": 0, "fp16": 1, "int8": 2}
CODE_TO_DTYPE = {v: k for k, v in DTYPE_CODES.items()}
ALIGN_BYTES = 16


def _pad_align(buf: bytearray, align: int = ALIGN_BYTES) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _quantize_int8_per_channel(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = arr.astype(np.float32, copy=False)
    flat = f.reshape(f.shape[0], -1)
    scales = np.max(np.abs(flat), axis=1) / 127.0
    scales = np.maximum(scales, 1e-8).astype(np.float32)
    shape = (f.shape[0],) + (1,) * (f.ndim - 1)
    q = np.clip(np.round(f / scales.reshape(shape)), -127, 127).astype(np.int8)
    return q, scales


def _dequantize_int8_per_channel(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    qf = q.astype(np.float32)
    shape = (qf.shape[0],) + (1,) * (qf.ndim - 1)
    return qf * scales.reshape(shape)


def _should_quantize_tensor(name: str, arr: np.ndarray) -> bool:
    if name.startswith("erb."):
        return False
    return (arr.ndim >= 2 and name.endswith(".weight")) or (".weight_ih" in name or ".weight_hh" in name)


def export_weights(
    model: ERBGTCRN48k,
    out_path: Path,
    dtype: str = "fp16",
    manifest_path: Path | None = None,
) -> tuple[Path, Path]:
    if dtype not in DTYPE_CODES:
        raise ValueError(f"Unsupported export dtype: {dtype}")

    fused = model.fuse_bn().cpu().eval()
    cfg = fused.cfg
    state = fused.state_dict()

    payload = bytearray()
    tensors_meta = []

    for name, tensor in state.items():
        arr = tensor.detach().cpu().numpy()
        _pad_align(payload)
        offset = len(payload)

        if dtype == "fp32":
            raw = arr.astype("<f4", copy=False).tobytes()
            t_dtype = "fp32"
            scale_offset = None
            scale_count = 0
            quant_axis = None
            payload.extend(raw)
        elif dtype == "fp16":
            raw = arr.astype("<f2", copy=False).tobytes()
            t_dtype = "fp16"
            scale_offset = None
            scale_count = 0
            quant_axis = None
            payload.extend(raw)
        else:
            if _should_quantize_tensor(name, arr):
                q, scales = _quantize_int8_per_channel(arr)
                raw = q.tobytes()
                t_dtype = "int8"
                payload.extend(raw)
                _pad_align(payload)
                scale_offset = len(payload)
                scale_count = int(scales.size)
                quant_axis = 0
                payload.extend(scales.astype("<f4", copy=False).tobytes())
            else:
                raw = arr.astype("<f4", copy=False).tobytes()
                t_dtype = "fp32"
                scale_offset = None
                scale_count = 0
                quant_axis = None
                payload.extend(raw)

        tensors_meta.append(
            {
                "name": name,
                "shape": [int(s) for s in arr.shape],
                "dtype": t_dtype,
                "offset": offset,
                "nbytes": len(raw),
                "scale_offset": scale_offset,
                "scale_count": scale_count,
                "quant_axis": quant_axis,
            }
        )

    flags = 1 if cfg.use_postfilter else 0
    header = struct.pack(
        HEADER_FMT,
        MAGIC_WEIGHTS,
        FORMAT_VERSION,
        cfg.sample_rate,
        cfg.win_len,
        cfg.hop_len,
        cfg.n_fft,
        cfg.n_low_bins,
        cfg.n_erb_bands,
        cfg.hidden,
        cfg.df_taps,
        DTYPE_CODES[dtype],
        len(tensors_meta),
        int(round(cfg.pf_beta * 1000.0)),
        int(round(cfg.df_max_norm * 1000.0)),
        int(round(cfg.erb_min_gain * 10000.0)),
        flags,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)

    if manifest_path is None:
        manifest_path = out_path.with_suffix(".json")

    manifest = {
        "magic": MAGIC_WEIGHTS.decode("ascii"),
        "version": FORMAT_VERSION,
        "dtype": dtype,
        "header_size": HEADER_SIZE,
        "payload_bytes": len(payload),
        "total_bytes": HEADER_SIZE + len(payload),
        "alignment": ALIGN_BYTES,
        "config": {
            "sample_rate": cfg.sample_rate,
            "win_len": cfg.win_len,
            "hop_len": cfg.hop_len,
            "n_fft": cfg.n_fft,
            "n_low_bins": cfg.n_low_bins,
            "n_erb_bands": cfg.n_erb_bands,
            "hidden": cfg.hidden,
            "df_taps": cfg.df_taps,
            "df_max_norm": cfg.df_max_norm,
            "pf_beta": cfg.pf_beta,
            "use_postfilter": cfg.use_postfilter,
            "erb_min_gain": cfg.erb_min_gain,
            "power_exp": cfg.power_exp,
            "eps": cfg.eps,
            "band_ema_alpha": cfg.band_ema_alpha,
            "band_fast_alpha": cfg.band_fast_alpha,
            "noise_alpha_down": cfg.noise_alpha_down,
            "noise_alpha_up": cfg.noise_alpha_up,
            "band_attack_floor": cfg.band_attack_floor,
            "cplx_clamp": cfg.cplx_clamp,
            "spp_attack_prev": cfg.spp_attack_prev,
            "spp_release_prev": cfg.spp_release_prev,
        },
        "tensors": tensors_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path, manifest_path


def load_model_from_binary(bin_path: Path, manifest_path: Path | None = None) -> ERBGTCRN48k:
    data = bin_path.read_bytes()
    if len(data) < HEADER_SIZE:
        raise ValueError(f"Truncated ERBG file: {bin_path}")
    fields = struct.unpack(HEADER_FMT, data[:HEADER_SIZE])
    magic = fields[0]
    version = fields[1]
    quant_mode = fields[10]
    n_tensors = fields[11]
    if magic != MAGIC_WEIGHTS:
        raise ValueError(f"Invalid ERBG magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported ERBG version: {version}")
    if quant_mode not in CODE_TO_DTYPE:
        raise ValueError(f"Unknown ERBG dtype code: {quant_mode}")

    if manifest_path is None:
        manifest_path = bin_path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = ModelConfig(**manifest["config"])
    if len(manifest["tensors"]) != n_tensors:
        raise ValueError(f"Tensor count mismatch: header={n_tensors}, manifest={len(manifest['tensors'])}")

    payload = data[HEADER_SIZE:]
    expected_payload = int(manifest["payload_bytes"])
    if len(payload) != expected_payload:
        raise ValueError(f"Payload length mismatch: got {len(payload)}, expected {expected_payload}")

    state: dict[str, torch.Tensor] = {}
    for entry in manifest["tensors"]:
        name = entry["name"]
        shape = tuple(entry["shape"])
        t_dtype = entry["dtype"]
        off = entry["offset"]
        nb = entry["nbytes"]
        raw = payload[off : off + nb]

        if t_dtype == "fp32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif t_dtype == "fp16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
        elif t_dtype == "int8":
            q = np.frombuffer(raw, dtype=np.int8).reshape(shape)
            s_off = entry["scale_offset"]
            s_cnt = entry["scale_count"]
            scales = np.frombuffer(payload[s_off : s_off + s_cnt * 4], dtype="<f4").copy()
            arr = _dequantize_int8_per_channel(q, scales)
        else:
            raise ValueError(f"Unknown tensor dtype {t_dtype} for {name}")
        state[name] = torch.from_numpy(arr)

    model = ERBGTCRN48k(cfg).eval()
    model.load_state_dict(state, strict=True)
    return model


def _make_golden_input(num_frames: int, hop_len: int, sample_rate: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = num_frames * hop_len
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    sig = (
        0.22 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 7500.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 13500.0 * t)
    )
    noise = rng.standard_normal(n_samples).astype(np.float32) * 0.04
    wav = sig + noise
    click_pos = min(n_samples - 120, 5 * hop_len + 100)
    if click_pos > 0:
        wav[click_pos : click_pos + 64] += 0.35 * np.exp(-np.arange(64, dtype=np.float32) / 10.0)
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def _run_streaming_collect(model: ERBGTCRN48k, pcm: np.ndarray, num_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    streamer = StreamingERBGTCRN48k(model, device="cpu")
    hop = model.cfg.hop_len
    out_pcm = np.zeros(num_frames * hop, dtype=np.float32)
    out_spec = np.zeros((num_frames, model.cfg.n_bins), dtype=np.complex64)
    out_erb = np.zeros((num_frames, model.cfg.n_erb_bands), dtype=np.float32)
    for t in range(num_frames):
        frame = pcm[t * hop : (t + 1) * hop]
        spec = streamer.stft.process_frame(frame)
        enh_spec, g_erb = streamer.process_spec_frame(spec)
        out_spec[t] = enh_spec
        out_erb[t] = g_erb
        out_pcm[t * hop : (t + 1) * hop] = streamer.istft.process_frame(enh_spec)
    return out_pcm, out_spec, out_erb


def export_golden_vectors(
    model_fp32: ERBGTCRN48k,
    model_fp16: ERBGTCRN48k,
    model_int8: ERBGTCRN48k,
    out_dir: Path,
    num_frames: int = 24,
    seed: int = 1234,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = model_fp32.cfg
    input_pcm = _make_golden_input(num_frames, cfg.hop_len, cfg.sample_rate, seed)

    fp32_pcm, fp32_spec, fp32_erb = _run_streaming_collect(model_fp32, input_pcm, num_frames)
    fp16_pcm, _, fp16_erb = _run_streaming_collect(model_fp16, input_pcm, num_frames)
    int8_pcm, _, int8_erb = _run_streaming_collect(model_int8, input_pcm, num_frames)

    npz_path = out_dir / "golden_vectors.npz"
    np.savez(
        npz_path,
        input_pcm=input_pcm,
        fp32_out_pcm=fp32_pcm,
        fp16_out_pcm=fp16_pcm,
        int8_out_pcm=int8_pcm,
        fp32_spec_re=fp32_spec.real.astype(np.float32),
        fp32_spec_im=fp32_spec.imag.astype(np.float32),
        fp32_erb_gain=fp32_erb,
        fp16_erb_gain=fp16_erb,
        int8_erb_gain=int8_erb,
    )

    bin_path = out_dir / "golden_vectors.bin"
    header = struct.pack(
        "<4s5I",
        MAGIC_GOLDEN,
        FORMAT_VERSION,
        num_frames,
        cfg.hop_len,
        cfg.n_bins,
        cfg.n_erb_bands,
    )
    chunks = [
        input_pcm,
        fp32_pcm,
        fp16_pcm,
        int8_pcm,
        fp32_spec.real.astype(np.float32),
        fp32_spec.imag.astype(np.float32),
        fp32_erb,
        fp16_erb,
        int8_erb,
    ]
    buf = bytearray(header)
    for arr in chunks:
        buf.extend(arr.astype("<f4", copy=False).tobytes())
    bin_path.write_bytes(buf)
    return bin_path, npz_path


def export_all_artifacts(model: ERBGTCRN48k, out_dir: Path, num_frames: int = 24) -> dict[str, Path]:
    fused = model.fuse_bn().cpu().eval()
    fp16_bin, fp16_json = export_weights(fused, out_dir / "model_fp16.bin", dtype="fp16")
    int8_bin, int8_json = export_weights(fused, out_dir / "model_int8.bin", dtype="int8")
    model_fp16 = load_model_from_binary(fp16_bin, fp16_json)
    model_int8 = load_model_from_binary(int8_bin, int8_json)
    golden_bin, golden_npz = export_golden_vectors(
        fused, model_fp16, model_int8, out_dir, num_frames=num_frames
    )
    return {
        "fp16_bin": fp16_bin,
        "fp16_json": fp16_json,
        "int8_bin": int8_bin,
        "int8_json": int8_json,
        "golden_bin": golden_bin,
        "golden_npz": golden_npz,
    }
