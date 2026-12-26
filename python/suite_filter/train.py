import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import Tensor
from torch.utils.data import DataLoader

from .dataset import (
    ALL_BUCKET_NAMES,
    BUCKET_NAMES,
    BUCKET_TO_ID,
    NO_ANCHOR_BUCKETS,
    CurriculumDataset,
    FixedDevDataset,
    SyntheticSmokeDataset,
)
from .df3_core import DF3Core
from .df3_dsp import SAMPLE_RATE, df3_istft
from .losses import SuiteFilterLoss
from .model import SuiteFilterV5
from .perceptual import GuardedPerceptualLoss, apply_guarded_perceptual_step
from .qat import int8_weight_error_stats

POLY_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
POLY_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
POLY_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
DNSMOS_LEN_SAMPLES = int(9.01 * 16000)

MODE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "poc": {"lr_corr": 3e-4, "lr_dec": 0.0, "lr_enc": 0.0, "trust_weight": 0.0},
    "decoders": {"lr_corr": 1.5e-4, "lr_dec": 2e-5, "lr_enc": 0.0, "trust_weight": 0.03},
    "full": {"lr_corr": 1.2e-4, "lr_dec": 2e-5, "lr_enc": 5e-6, "trust_weight": 0.03},
    "perceptual": {"lr_corr": 5e-5, "lr_dec": 1e-5, "lr_enc": 3e-6, "trust_weight": 0.04},
    "qat": {"lr_corr": 2e-5, "lr_dec": 5e-6, "lr_enc": 2e-6, "trust_weight": 0.04},
}

NO_ANCHOR_BUCKET_IDS = frozenset(BUCKET_TO_ID[b] for b in NO_ANCHOR_BUCKETS)


def _build_no_anchor_mask(bucket_ids: Tensor, device: torch.device) -> Tensor:
    mask = torch.zeros(bucket_ids.shape, dtype=torch.bool, device=device)
    bids = bucket_ids.to(device=device)
    for bid in NO_ANCHOR_BUCKET_IDS:
        mask = mask | (bids == bid)
    return mask


def _hf_lsd_db_np(ref: np.ndarray, est: np.ndarray, sample_rate: int = SAMPLE_RATE, min_hz: float = 2000.0) -> float:
    n = min(len(ref), len(est))
    if n < 960:
        return float("nan")
    win = np.hanning(960).astype(np.float32)
    hop = 480
    freqs = np.fft.rfftfreq(960, d=1.0 / float(sample_rate))
    hf_mask = freqs >= min_hz
    diffs = []
    for i in range(0, n - 960 + 1, hop):
        pr = np.abs(np.fft.rfft(ref[i : i + 960] * win)[hf_mask]) ** 2
        pe = np.abs(np.fft.rfft(est[i : i + 960] * win)[hf_mask]) ** 2
        if float(np.mean(pr)) < 1e-10:
            continue
        lr = 10.0 * np.log10(pr + 1e-10)
        le = 10.0 * np.log10(pe + 1e-10)
        diffs.append(float(np.sqrt(np.mean((lr - le) ** 2))))
    return float(np.mean(diffs)) if diffs else float("nan")


class ModelEMA:
    def __init__(self, model: SuiteFilterV5, decay: float = 0.99):
        self.decay = float(decay)
        self.shadow: Dict[str, Tensor] = {
            name: param.detach().clone() for name, param in model.named_parameters()
        }
        self.backup: Dict[str, Tensor] = {}

    @torch.no_grad()
    def update(self, model: SuiteFilterV5) -> None:
        for name, param in model.named_parameters():
            if name not in self.shadow:
                self.shadow[name] = param.detach().clone()
            elif param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[name].copy_(param.detach())

    @torch.no_grad()
    def apply_to(self, model: SuiteFilterV5) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: SuiteFilterV5) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: Dict[str, Tensor], device: torch.device) -> None:
        for k, v in state.items():
            self.shadow[k] = v.to(device).detach().clone()


class OnnxDnsmosMonitor:
    def __init__(self, onnx_path: Path | None):
        self.session = None
        self.input_name = ""
        if onnx_path is None or not onnx_path.is_file():
            return
        try:
            import onnxruntime as ort
        except Exception:
            return
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    @property
    def available(self) -> bool:
        return self.session is not None

    def score(self, wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Dict[str, float]:
        if self.session is None:
            return {"sig": float("nan"), "bak": float("nan"), "ovrl": float("nan")}
        if sample_rate != 16000:
            gcd = math.gcd(sample_rate, 16000)
            audio_16k = resample_poly(wav.astype(np.float32), 16000 // gcd, sample_rate // gcd).astype(np.float32)
        else:
            audio_16k = wav.astype(np.float32)
        if len(audio_16k) == 0:
            return {"sig": float("nan"), "bak": float("nan"), "ovrl": float("nan")}
        while len(audio_16k) < DNSMOS_LEN_SAMPLES:
            audio_16k = np.concatenate([audio_16k, audio_16k])
        num_hops = max(1, int(math.floor(len(audio_16k) / 16000.0) - 9.01) + 1)
        sigs, baks, ovrs = [], [], []
        for i in range(num_hops):
            seg = audio_16k[i * 16000 : i * 16000 + DNSMOS_LEN_SAMPLES]
            if len(seg) < DNSMOS_LEN_SAMPLES:
                continue
            out = self.session.run(None, {self.input_name: seg[np.newaxis, :]})[0][0]
            sigs.append(float(POLY_SIG(float(out[0]))))
            baks.append(float(POLY_BAK(float(out[1]))))
            ovrs.append(float(POLY_OVR(float(out[2]))))
        return {
            "sig": float(np.mean(sigs)),
            "bak": float(np.mean(baks)),
            "ovrl": float(np.mean(ovrs)),
        }


def _compute_sisnr_np(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    if n == 0:
        return float("nan")
    s = ref[:n].astype(np.float64)
    x = est[:n].astype(np.float64)
    s = s - s.mean()
    x = x - x.mean()
    se = float(np.dot(s, s))
    if se < 1e-12:
        return float("nan")
    alpha = float(np.dot(x, s)) / se
    t = alpha * s
    e = x - t
    return float(10.0 * np.log10((float(np.dot(t, t)) + 1e-12) / (float(np.dot(e, e)) + 1e-12)))


def _try_load_pesq_fn():
    try:
        from pesq import pesq as pesq_fn

        def _score(ref_48k: np.ndarray, est_48k: np.ndarray) -> float | None:
            try:
                r16 = resample_poly(ref_48k.astype(np.float32), 1, 3)
                e16 = resample_poly(est_48k.astype(np.float32), 1, 3)
                val = float(pesq_fn(16000, r16, e16, "wb"))
                return val if math.isfinite(val) else None
            except Exception:
                return None

        return _score
    except Exception:
        pass
    try:
        from torch_pesq import PesqLoss

        pesq_mod = PesqLoss(1.0, sample_rate=16000)

        def _score(ref_48k: np.ndarray, est_48k: np.ndarray) -> float | None:
            try:
                r16 = torch.from_numpy(resample_poly(ref_48k.astype(np.float32), 1, 3)).unsqueeze(0)
                e16 = torch.from_numpy(resample_poly(est_48k.astype(np.float32), 1, 3)).unsqueeze(0)
                with torch.no_grad():
                    val = float(pesq_mod.mos(r16, e16).item())
                return val if math.isfinite(val) else None
            except Exception:
                return None

        return _score
    except Exception:
        return None


def _try_load_stoi_fn():
    try:
        from pystoi import stoi as stoi_fn

        def _score(ref_48k: np.ndarray, est_48k: np.ndarray) -> float | None:
            try:
                r16 = resample_poly(ref_48k.astype(np.float32), 1, 3).astype(np.float64)
                e16 = resample_poly(est_48k.astype(np.float32), 1, 3).astype(np.float64)
                val = float(stoi_fn(r16, e16, 16000, extended=False))
                return val if math.isfinite(val) else None
            except Exception:
                return None

        return _score
    except Exception:
        return None


def _erb_corr_proxy(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    if n < 960:
        return float("nan")
    win = np.hanning(960).astype(np.float32)
    hop = 480
    frames_r, frames_e = [], []
    for i in range(0, n - 960 + 1, hop):
        sr = np.abs(np.fft.rfft(ref[i : i + 960] * win)) ** 2
        se = np.abs(np.fft.rfft(est[i : i + 960] * win)) ** 2
        frames_r.append(np.log(sr + 1e-10))
        frames_e.append(np.log(se + 1e-10))
    fr = np.stack(frames_r, axis=0)
    fe = np.stack(frames_e, axis=0)
    fr -= fr.mean(axis=0, keepdims=True)
    fe -= fe.mean(axis=0, keepdims=True)
    num = (fr * fe).sum(axis=0)
    den = np.sqrt((fr * fr).sum(axis=0) * (fe * fe).sum(axis=0) + 1e-8)
    valid = (fr * fr).mean(axis=0) > 1e-6
    if not np.any(valid):
        return float("nan")
    return float(np.mean(num[valid] / den[valid]))


def _mean_finite(vals: List[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _diff(a: float | None, b: float | None) -> float | None:
    return (a - b) if (a is not None and b is not None) else None


@torch.no_grad()
def _render_ref_df3_wav(ref_df3: DF3Core, spec_x: Tensor, orig_len: int) -> Tensor:
    spec_y_ref, _, _, _ = ref_df3.forward_spec(spec_x, streaming_gru_init=True)
    trim = ref_df3.fft_size - ref_df3.hop_size
    return df3_istft(
        spec_y_ref,
        window=ref_df3.window,
        fft_size=ref_df3.fft_size,
        hop_size=ref_df3.hop_size,
        length=orig_len,
        trim_front=trim,
    )


def _compute_composite_score(val_stats: Dict[str, Any]) -> float:
    d_vbd_sisnr = float(val_stats.get("delta_vbd_sisnr_db") or 0.0)
    d_vbd_pesq = float(val_stats.get("delta_vbd_pesq") or 0.0)
    d_vbd_bak = float(val_stats.get("delta_vbd_bak") or 0.0)
    d_rest_bak = float(val_stats.get("delta_rest_bak") or 0.0)
    d_all_sisnr = float(val_stats.get("delta_sisnr_db") or 0.0)
    d_rev_sisnr = float(val_stats.get("delta_reverb_sisnr_db") or 0.0)
    d_rev_pesq = float(val_stats.get("delta_reverb_pesq") or 0.0)
    d_muf_sisnr = float(val_stats.get("delta_muffled_sisnr_db") or 0.0)
    d_muf_pesq = float(val_stats.get("delta_muffled_pesq") or 0.0)
    d_muf_lsd_improv = float(val_stats.get("delta_muffled_hf_lsd_improve_db") or 0.0)
    return (
        1.5 * d_vbd_sisnr
        + 4.0 * d_vbd_pesq
        + 3.5 * d_vbd_bak
        + 3.0 * d_rest_bak
        + 1.0 * d_all_sisnr
        + 1.2 * d_rev_sisnr
        + 3.5 * d_rev_pesq
        + 1.0 * d_muf_sisnr
        + 3.0 * d_muf_pesq
        + 0.8 * d_muf_lsd_improv
        - 4.0 * max(0.0, -d_vbd_bak)
        - 2.0 * max(0.0, -d_vbd_sisnr)
        - 4.0 * max(0.0, -d_vbd_pesq)
    )


@torch.no_grad()
def evaluate_dev(
    model: SuiteFilterV5,
    criterion: SuiteFilterLoss,
    dev_loader: DataLoader,
    device: torch.device,
    dnsmos: OnnxDnsmosMonitor,
    pesq_fn,
    stoi_fn,
    ref_df3: DF3Core | None = None,
) -> Dict[str, Any]:
    model.eval()
    if ref_df3 is not None:
        ref_df3.eval()
    crowd_id = BUCKET_TO_ID["crowd"]
    vbd_id = BUCKET_TO_ID["vctk_demand"]
    reverb_id = BUCKET_TO_ID["reverb_heavy"]
    muffled_id = BUCKET_TO_ID["muffled_mic"]

    losses: List[float] = []
    v5_sisnrs: List[float] = []
    df3_sisnrs: List[float] = []
    v5_pesqs: List[float | None] = []
    df3_pesqs: List[float | None] = []
    v5_stois: List[float | None] = []
    df3_stois: List[float | None] = []

    v5_vbd_sisnrs: List[float] = []
    df3_vbd_sisnrs: List[float] = []
    v5_vbd_pesqs: List[float | None] = []
    df3_vbd_pesqs: List[float | None] = []
    v5_vbd_stois: List[float | None] = []
    df3_vbd_stois: List[float | None] = []
    v5_vbd_bak: List[float] = []
    df3_vbd_bak: List[float] = []

    v5_rest_sig: List[float] = []
    v5_rest_bak: List[float] = []
    df3_rest_sig: List[float] = []
    df3_rest_bak: List[float] = []

    v5_rev_sisnrs: List[float] = []
    df3_rev_sisnrs: List[float] = []
    v5_rev_pesqs: List[float | None] = []
    df3_rev_pesqs: List[float | None] = []
    v5_rev_ovrl: List[float] = []
    df3_rev_ovrl: List[float] = []

    v5_muf_sisnrs: List[float] = []
    df3_muf_sisnrs: List[float] = []
    v5_muf_pesqs: List[float | None] = []
    df3_muf_pesqs: List[float | None] = []
    v5_muf_lsds: List[float] = []
    df3_muf_lsds: List[float] = []

    for noisy, clean, bucket_ids in dev_loader:
        noisy = noisy.to(device)
        clean = clean.to(device)
        no_anchor = _build_no_anchor_mask(bucket_ids, device)
        rev_mask = bucket_ids.to(device=device) == reverb_id
        est, aux = model(noisy, return_aux=True)
        if ref_df3 is not None:
            df3_wav = _render_ref_df3_wav(ref_df3, aux["spec_x"], int(noisy.shape[-1]))
        else:
            df3_wav = aux["df3_wav"]
        loss, _ = criterion(
            est,
            clean,
            noisy,
            df3_wav=df3_wav,
            no_anchor_mask=no_anchor,
            reverb_mask=rev_mask,
        )
        losses.append(float(loss.item()))

        est_np = est.cpu().numpy()
        df3_np = df3_wav.cpu().numpy()
        clean_np = clean.cpu().numpy()
        bids = bucket_ids.tolist() if torch.is_tensor(bucket_ids) else list(bucket_ids)

        for i in range(est_np.shape[0]):
            r = clean_np[i]
            if float(np.sqrt(np.mean(r * r))) < 1e-4:
                continue
            ev = est_np[i]
            ed = df3_np[i]
            s_v = _compute_sisnr_np(r, ev)
            s_d = _compute_sisnr_np(r, ed)
            v5_sisnrs.append(s_v)
            df3_sisnrs.append(s_d)

            p_v: float | None = None
            p_d: float | None = None
            if pesq_fn is not None:
                p_v = pesq_fn(r, ev)
                p_d = pesq_fn(r, ed)
                v5_pesqs.append(p_v)
                df3_pesqs.append(p_d)

            if stoi_fn is not None:
                st_v = stoi_fn(r, ev)
                st_d = stoi_fn(r, ed)
            else:
                st_v = _erb_corr_proxy(r, ev)
                st_d = _erb_corr_proxy(r, ed)
            v5_stois.append(st_v)
            df3_stois.append(st_d)

            if bids[i] == vbd_id:
                v5_vbd_sisnrs.append(s_v)
                df3_vbd_sisnrs.append(s_d)
                if pesq_fn is not None:
                    v5_vbd_pesqs.append(p_v)
                    df3_vbd_pesqs.append(p_d)
                v5_vbd_stois.append(st_v)
                df3_vbd_stois.append(st_d)
                if dnsmos.available:
                    v5_vbd_bak.append(dnsmos.score(ev, SAMPLE_RATE)["bak"])
                    df3_vbd_bak.append(dnsmos.score(ed, SAMPLE_RATE)["bak"])

            if bids[i] == crowd_id and dnsmos.available:
                sv = dnsmos.score(ev, SAMPLE_RATE)
                sd = dnsmos.score(ed, SAMPLE_RATE)
                v5_rest_sig.append(sv["sig"])
                v5_rest_bak.append(sv["bak"])
                df3_rest_sig.append(sd["sig"])
                df3_rest_bak.append(sd["bak"])

            if bids[i] == reverb_id:
                v5_rev_sisnrs.append(s_v)
                df3_rev_sisnrs.append(s_d)
                if pesq_fn is not None:
                    v5_rev_pesqs.append(p_v)
                    df3_rev_pesqs.append(p_d)
                if dnsmos.available:
                    v5_rev_ovrl.append(dnsmos.score(ev, SAMPLE_RATE)["ovrl"])
                    df3_rev_ovrl.append(dnsmos.score(ed, SAMPLE_RATE)["ovrl"])

            if bids[i] == muffled_id:
                v5_muf_sisnrs.append(s_v)
                df3_muf_sisnrs.append(s_d)
                if pesq_fn is not None:
                    v5_muf_pesqs.append(p_v)
                    df3_muf_pesqs.append(p_d)
                v5_muf_lsds.append(_hf_lsd_db_np(r, ev, SAMPLE_RATE))
                df3_muf_lsds.append(_hf_lsd_db_np(r, ed, SAMPLE_RATE))

    sisnr = _mean_finite(v5_sisnrs)
    df3_sisnr = _mean_finite(df3_sisnrs)
    pesq_m = _mean_finite(v5_pesqs)
    df3_pesq = _mean_finite(df3_pesqs)
    stoi_m = _mean_finite(v5_stois)
    df3_stoi = _mean_finite(df3_stois)

    vbd_sisnr = _mean_finite(v5_vbd_sisnrs)
    df3_vbd_sisnr = _mean_finite(df3_vbd_sisnrs)
    vbd_pesq = _mean_finite(v5_vbd_pesqs)
    df3_vbd_pesq = _mean_finite(df3_vbd_pesqs)
    vbd_stoi = _mean_finite(v5_vbd_stois)
    df3_vbd_stoi = _mean_finite(df3_vbd_stois)
    vbd_bak = _mean_finite(v5_vbd_bak)
    df3_vbd_bak = _mean_finite(df3_vbd_bak)

    r_sig = _mean_finite(v5_rest_sig)
    r_bak = _mean_finite(v5_rest_bak)
    dr_sig = _mean_finite(df3_rest_sig)
    dr_bak = _mean_finite(df3_rest_bak)

    rev_sisnr = _mean_finite(v5_rev_sisnrs)
    df3_rev_sisnr = _mean_finite(df3_rev_sisnrs)
    rev_pesq = _mean_finite(v5_rev_pesqs)
    df3_rev_pesq = _mean_finite(df3_rev_pesqs)
    rev_ovrl = _mean_finite(v5_rev_ovrl)
    df3_rev_ovrl = _mean_finite(df3_rev_ovrl)

    muf_sisnr = _mean_finite(v5_muf_sisnrs)
    df3_muf_sisnr = _mean_finite(df3_muf_sisnrs)
    muf_pesq = _mean_finite(v5_muf_pesqs)
    df3_muf_pesq = _mean_finite(df3_muf_pesqs)
    muf_lsd = _mean_finite(v5_muf_lsds)
    df3_muf_lsd = _mean_finite(df3_muf_lsds)

    return {
        "val_loss": _mean_finite(losses),
        "sisnr_db": sisnr,
        "df3_sisnr_db": df3_sisnr,
        "delta_sisnr_db": _diff(sisnr, df3_sisnr),
        "pesq_score": pesq_m,
        "df3_pesq": df3_pesq,
        "delta_pesq": _diff(pesq_m, df3_pesq),
        "stoi": stoi_m,
        "df3_stoi": df3_stoi,
        "delta_stoi": _diff(stoi_m, df3_stoi),
        "vbd_sisnr_db": vbd_sisnr,
        "df3_vbd_sisnr_db": df3_vbd_sisnr,
        "delta_vbd_sisnr_db": _diff(vbd_sisnr, df3_vbd_sisnr),
        "vbd_pesq": vbd_pesq,
        "df3_vbd_pesq": df3_vbd_pesq,
        "delta_vbd_pesq": _diff(vbd_pesq, df3_vbd_pesq),
        "vbd_stoi": vbd_stoi,
        "df3_vbd_stoi": df3_vbd_stoi,
        "delta_vbd_stoi": _diff(vbd_stoi, df3_vbd_stoi),
        "vbd_bak": vbd_bak,
        "df3_vbd_bak": df3_vbd_bak,
        "delta_vbd_bak": _diff(vbd_bak, df3_vbd_bak),
        "rest_sig": r_sig,
        "rest_bak": r_bak,
        "df3_rest_sig": dr_sig,
        "df3_rest_bak": dr_bak,
        "delta_rest_sig": _diff(r_sig, dr_sig),
        "delta_rest_bak": _diff(r_bak, dr_bak),
        "reverb_sisnr_db": rev_sisnr,
        "df3_reverb_sisnr_db": df3_rev_sisnr,
        "delta_reverb_sisnr_db": _diff(rev_sisnr, df3_rev_sisnr),
        "reverb_pesq": rev_pesq,
        "df3_reverb_pesq": df3_rev_pesq,
        "delta_reverb_pesq": _diff(rev_pesq, df3_rev_pesq),
        "reverb_ovrl": rev_ovrl,
        "df3_reverb_ovrl": df3_rev_ovrl,
        "delta_reverb_ovrl": _diff(rev_ovrl, df3_rev_ovrl),
        "muffled_sisnr_db": muf_sisnr,
        "df3_muffled_sisnr_db": df3_muf_sisnr,
        "delta_muffled_sisnr_db": _diff(muf_sisnr, df3_muf_sisnr),
        "muffled_pesq": muf_pesq,
        "df3_muffled_pesq": df3_muf_pesq,
        "delta_muffled_pesq": _diff(muf_pesq, df3_muf_pesq),
        "muffled_hf_lsd_db": muf_lsd,
        "df3_muffled_hf_lsd_db": df3_muf_lsd,
        "delta_muffled_hf_lsd_improve_db": _diff(df3_muf_lsd, muf_lsd),
    }


@torch.no_grad()
def evaluate_brutal_clips(
    model: SuiteFilterV5,
    brutal_dir: Path | None,
    device: torch.device,
    dnsmos: OnnxDnsmosMonitor,
    ref_df3: DF3Core | None = None,
) -> Dict[str, float] | None:
    if brutal_dir is None or not brutal_dir.is_dir() or not dnsmos.available:
        return None
    wavs = sorted(brutal_dir.glob("*.wav"))
    if not wavs:
        return None
    model.eval()
    if ref_df3 is not None:
        ref_df3.eval()
    sigs, baks, ovrs = [], [], []
    dsigs, dbaks, dovrs = [], [], []
    for p in wavs:
        audio, sr = sf.read(str(p), dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]
        if sr != SAMPLE_RATE:
            gcd = math.gcd(sr, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // gcd, sr // gcd).astype(np.float32)
        wav_t = torch.from_numpy(audio).to(device)
        est, aux = model(wav_t, return_aux=True)
        if ref_df3 is not None:
            ref_wav = _render_ref_df3_wav(ref_df3, aux["spec_x"].unsqueeze(0), int(wav_t.shape[-1])).squeeze(0)
        else:
            ref_wav = aux["df3_wav"]
        sv = dnsmos.score(est.cpu().numpy(), SAMPLE_RATE)
        sd = dnsmos.score(ref_wav.cpu().numpy(), SAMPLE_RATE)
        sigs.append(sv["sig"])
        baks.append(sv["bak"])
        ovrs.append(sv["ovrl"])
        dsigs.append(sd["sig"])
        dbaks.append(sd["bak"])
        dovrs.append(sd["ovrl"])
    return {
        "brutal_sig": float(np.mean(sigs)),
        "brutal_bak": float(np.mean(baks)),
        "brutal_ovrl": float(np.mean(ovrs)),
        "df3_brutal_sig": float(np.mean(dsigs)),
        "df3_brutal_bak": float(np.mean(dbaks)),
        "df3_brutal_ovrl": float(np.mean(dovrs)),
    }


def _configure_mode(model: SuiteFilterV5, mode: str, unfreeze_enc: bool = False) -> None:
    if mode == "poc":
        model.freeze_backbone()
        model.set_qat(False)
    elif mode == "full":
        model.unfreeze_all()
        model.set_qat(False)
    elif mode in ("decoders", "perceptual"):
        if unfreeze_enc:
            model.unfreeze_all()
        else:
            model.unfreeze_decoders()
        model.set_qat(False)
    elif mode == "qat":
        if unfreeze_enc:
            model.unfreeze_all()
        else:
            model.unfreeze_decoders()
        model.set_qat(True)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _build_optimizer(
    model: SuiteFilterV5,
    mode: str,
    lr_corr: float,
    lr_dec: float,
    lr_enc: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if mode == "poc":
        params = [p for p in model.correction.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr_corr, weight_decay=weight_decay)
    enc_params = [p for p in model.df3.enc.parameters() if p.requires_grad]
    dec_params = [
        p
        for mod in (model.df3.erb_dec, model.df3.df_dec)
        for p in mod.parameters()
        if p.requires_grad
    ]
    corr_params = [p for p in model.correction.parameters() if p.requires_grad]
    groups = []
    if enc_params and lr_enc > 0.0:
        groups.append({"params": enc_params, "lr": lr_enc})
    if dec_params:
        groups.append({"params": dec_params, "lr": lr_dec})
    if corr_params:
        groups.append({"params": corr_params, "lr": lr_corr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def load_weights_into_model(
    model: SuiteFilterV5,
    ckpt_path: Path,
    device: torch.device,
    prefer_ema: bool = True,
) -> None:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = dict(ckpt["model"]) if isinstance(ckpt, dict) and "model" in ckpt else dict(ckpt)
    if prefer_ema and isinstance(ckpt, dict) and "ema" in ckpt and isinstance(ckpt["ema"], dict):
        for k, v in ckpt["ema"].items():
            if k in state:
                state[k] = v
    model.load_state_dict(state, strict=True)


def _write_json(path: Path | None, payload: Dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--df3-zip", type=Path, default=Path("/tmp/df3-eval/DeepFilterNet3.zip"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("poc", "decoders", "full", "perceptual", "qat"), default="poc")
    ap.add_argument("--curriculum", choices=("v5", "m1"), default="v5")
    ap.add_argument("--erb-boost", action="store_true")
    ap.add_argument("--unfreeze-enc", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--epoch-size", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--segment-sec", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-dec", type=float, default=None)
    ap.add_argument("--lr-enc", type=float, default=None)
    ap.add_argument("--trust-weight", type=float, default=None)
    ap.add_argument("--max-perc-grad-ratio", type=float, default=0.15)
    ap.add_argument("--d-every", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-min", type=float, default=45.0)
    ap.add_argument("--brutal-dir", type=Path, default=None)
    ap.add_argument("--dnsmos-onnx", type=Path, default=None)
    ap.add_argument("--brutal-every", type=int, default=2)
    ap.add_argument("--status-json", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--resume-weights", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    defaults = MODE_DEFAULTS[args.mode]
    lr_corr = float(args.lr if args.lr is not None else defaults["lr_corr"])
    lr_dec = float(args.lr_dec if args.lr_dec is not None else defaults["lr_dec"])
    lr_enc = float(args.lr_enc if args.lr_enc is not None else defaults["lr_enc"])
    trust_weight = float(args.trust_weight if args.trust_weight is not None else defaults["trust_weight"])
    enable_erb_boost = bool(args.erb_boost or args.curriculum == "m1")
    unfreeze_enc = bool(args.unfreeze_enc or args.mode == "full")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_amp) and torch.cuda.is_bf16_supported()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = SuiteFilterV5.from_df3_zip(
        args.df3_zip,
        freeze_backbone=(args.mode == "poc"),
        device=device,
        enable_erb_boost=enable_erb_boost,
    )
    ref_df3: DF3Core | None = None
    if args.mode != "poc":
        ref_df3 = copy.deepcopy(model.df3).to(device)
        ref_df3.requires_grad_(False)
        ref_df3.eval()

    if args.resume_weights is not None and args.resume_weights.is_file():
        load_weights_into_model(model, args.resume_weights, device=device, prefer_ema=True)
        print(f"[train] loaded weights from {args.resume_weights}", flush=True)

    _configure_mode(model, args.mode, unfreeze_enc=unfreeze_enc)
    params = model.count_params()
    print(
        f"[train] mode={args.mode} curriculum={args.curriculum} erb_boost={enable_erb_boost} "
        f"device={device} bf16={use_bf16} "
        f"lr_corr={lr_corr:.2e} lr_dec={lr_dec:.2e} lr_enc={lr_enc:.2e} trust={trust_weight:.3f} params={params}",
        flush=True,
    )

    criterion = SuiteFilterLoss(
        trust_weight=trust_weight,
        w_eq_env=0.22 if args.curriculum == "m1" else 0.0,
        w_tail=0.16 if args.curriculum == "m1" else 0.0,
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = _build_optimizer(
        model,
        args.mode,
        lr_corr=lr_corr,
        lr_dec=lr_dec,
        lr_enc=lr_enc,
        weight_decay=args.weight_decay,
    )
    eta_min = min(g["lr"] for g in optimizer.param_groups) * 0.05
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=eta_min)
    ema = ModelEMA(model, decay=args.ema_decay)

    perceptual: GuardedPerceptualLoss | None = None
    d_optimizer: torch.optim.Optimizer | None = None
    if args.mode == "perceptual":
        perceptual = GuardedPerceptualLoss(sample_rate=SAMPLE_RATE).to(device)
        d_optimizer = torch.optim.AdamW(perceptual.mrd.parameters(), lr=1e-4, betas=(0.5, 0.9))

    start_epoch = 1
    best_score = -1e9
    history: List[Dict[str, Any]] = []
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"], device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", best_score))
        history = list(ckpt.get("history", []))

    if args.smoke:
        train_ds = SyntheticSmokeDataset(
            size=args.epoch_size,
            segment_sec=args.segment_sec,
            seed=args.seed,
            curriculum=args.curriculum,
        )
        dev_ds = SyntheticSmokeDataset(
            size=10 if args.curriculum == "m1" else 8,
            segment_sec=args.segment_sec,
            seed=args.seed + 1000,
            curriculum=args.curriculum,
        )
    else:
        manifests = args.data_dir / "manifests"
        clean_src = manifests / "clean.jsonl"
        noise_src = manifests / "noise.jsonl"
        rir_src = manifests / "rir.jsonl"
        rir_arg = rir_src if rir_src.exists() else None
        train_ds = CurriculumDataset(
            clean_source=clean_src,
            noise_source=noise_src,
            rir_source=rir_arg,
            segment_sec=args.segment_sec,
            epoch_size=args.epoch_size,
            curriculum=args.curriculum,
        )
        dev_ds = FixedDevDataset(
            clean_source=clean_src,
            noise_source=noise_src,
            rir_source=rir_arg,
            segment_sec=args.segment_sec,
            curriculum=args.curriculum,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=min(args.batch_size, 16),
        shuffle=False,
        num_workers=0,
    )

    dnsmos = OnnxDnsmosMonitor(args.dnsmos_onnx)
    pesq_fn = _try_load_pesq_fn()
    stoi_fn = _try_load_stoi_fn()

    t_start = time.time()
    max_sec = args.max_train_min * 60.0 if args.max_train_min > 0 else float("inf")
    status: Dict[str, Any] = {
        "phase": args.mode,
        "mode": args.mode,
        "params": params,
        "done": False,
        "elapsed_min": 0.0,
    }
    global_step = 0

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        agg: Dict[str, float] = {}
        steps = 0

        for noisy, clean, bucket_ids in train_loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            no_anchor = _build_no_anchor_mask(bucket_ids, device)
            rev_mask = bucket_ids.to(device=device) == BUCKET_TO_ID["reverb_heavy"]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                est, aux = model(noisy, return_aux=True)

            if ref_df3 is not None:
                ref_wav = _render_ref_df3_wav(ref_df3, aux["spec_x"].detach(), int(noisy.shape[-1]))
            else:
                ref_wav = aux["df3_wav"]

            loss_base, stats = criterion(
                est,
                clean,
                noisy,
                df3_wav=ref_wav,
                no_anchor_mask=no_anchor,
                reverb_mask=rev_mask,
            )
            if not torch.isfinite(loss_base):
                continue

            stepped = False
            if perceptual is not None and d_optimizer is not None:
                if args.d_every > 0 and (global_step % args.d_every == 0):
                    d_optimizer.zero_grad(set_to_none=True)
                    d_loss = perceptual.discriminator_loss(clean, est.detach())
                    if torch.isfinite(d_loss):
                        d_loss.backward()
                        d_norm = torch.nn.utils.clip_grad_norm_(perceptual.mrd.parameters(), 5.0)
                        if torch.isfinite(d_norm):
                            d_optimizer.step()
                    stats["d_loss"] = float(d_loss.detach().item())

                loss_perc, p_stats = perceptual.generator_loss(est, clean)
                if torch.isfinite(loss_perc):
                    tel = apply_guarded_perceptual_step(
                        loss_base,
                        loss_perc,
                        trainable,
                        optimizer,
                        max_ratio=args.max_perc_grad_ratio,
                        grad_clip=args.grad_clip,
                    )
                    stats.update(p_stats)
                    stats["perc_proj"] = tel["projected"]
                    stats["perc_cap"] = tel["capped"]
                    stepped = tel.get("skipped", 0.0) == 0.0
                else:
                    optimizer.zero_grad(set_to_none=True)
                    loss_base.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                    if torch.isfinite(grad_norm):
                        optimizer.step()
                        stepped = True
                    else:
                        optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss_base.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    stepped = True
                else:
                    optimizer.zero_grad(set_to_none=True)

            if stepped:
                ema.update(model)
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v
            steps += 1
            global_step += 1

        scheduler.step()
        train_stats = {f"train_{k}": v / max(1, steps) for k, v in agg.items()}

        ema.apply_to(model)
        val_stats = evaluate_dev(
            model,
            criterion,
            dev_loader,
            device,
            dnsmos,
            pesq_fn,
            stoi_fn,
            ref_df3=ref_df3,
        )
        brutal_stats = None
        if args.brutal_every > 0 and (epoch == 1 or epoch % args.brutal_every == 0 or epoch == args.epochs):
            brutal_stats = evaluate_brutal_clips(model, args.brutal_dir, device, dnsmos, ref_df3=ref_df3)

        ep_sec = time.time() - ep_t0
        elapsed_min = (time.time() - t_start) / 60.0
        score = _compute_composite_score(val_stats)
        row: Dict[str, Any] = {
            "epoch": epoch,
            "mode": args.mode,
            "lr_corr": float(optimizer.param_groups[-1]["lr"]),
            "lr_dec": float(optimizer.param_groups[0]["lr"]) if len(optimizer.param_groups) > 1 else 0.0,
            "score": round(score, 4),
            "epoch_sec": round(ep_sec, 2),
            "elapsed_min": round(elapsed_min, 2),
            **train_stats,
            **val_stats,
        }
        if brutal_stats is not None:
            row.update(brutal_stats)
        history.append(row)

        ckpt_payload = {
            "epoch": epoch,
            "mode": args.mode,
            "curriculum": args.curriculum,
            "erb_boost": enable_erb_boost,
            "max_atten": model.correction.max_atten,
            "max_boost": model.correction.max_boost,
            "max_eq_db": model.correction.max_eq_db,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_score": max(best_score, score),
            "metrics": row,
            "history": history,
            "params": params,
        }
        if row["val_loss"] is not None and score >= best_score:
            best_score = score
            torch.save(ckpt_payload, str(args.out_dir / "best.pt"))
        ema.restore(model)
        last_payload = copy.copy(ckpt_payload)
        last_payload["model"] = model.state_dict()
        torch.save(last_payload, str(args.out_dir / "last.pt"))
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        status.update(
            {
                "epoch": epoch,
                "total_epochs": args.epochs,
                "elapsed_min": round(elapsed_min, 2),
                "epoch_sec": round(ep_sec, 2),
                "train_loss": round(float(train_stats.get("train_loss", float("nan"))), 4),
                "val_loss": round(float(val_stats.get("val_loss") or float("nan")), 4),
                "delta_sisnr": val_stats.get("delta_sisnr_db"),
                "delta_pesq": val_stats.get("delta_pesq"),
                "delta_stoi": val_stats.get("delta_stoi"),
                "delta_vbd_sisnr": val_stats.get("delta_vbd_sisnr_db"),
                "delta_vbd_pesq": val_stats.get("delta_vbd_pesq"),
                "delta_vbd_stoi": val_stats.get("delta_vbd_stoi"),
                "delta_vbd_bak": val_stats.get("delta_vbd_bak"),
                "delta_rest_sig": val_stats.get("delta_rest_sig"),
                "delta_rest_bak": val_stats.get("delta_rest_bak"),
                "best_score": round(best_score, 4),
            }
        )
        if brutal_stats is not None:
            status.update(brutal_stats)
        _write_json(args.status_json, status)

        val_disp = row["val_loss"] if row["val_loss"] is not None else float("nan")
        msg = (
            f"[{args.mode} ep {epoch:02d}/{args.epochs}] loss={row['train_loss']:.4f} "
            f"val={val_disp:.4f} "
            f"dVbd={row['delta_vbd_sisnr_db'] or 0:+.3f}dB/"
            f"{row['delta_vbd_pesq'] or 0:+.3f}/"
            f"{row['delta_vbd_bak'] or 0:+.3f} "
            f"dRestBAK={row['delta_rest_bak'] or 0:+.3f} "
            f"dSISNR={row['delta_sisnr_db'] or 0:+.3f}dB "
        )
        if row.get("reverb_sisnr_db") is not None:
            msg += (
                f"dRev={row['delta_reverb_sisnr_db'] or 0:+.2f}dB/"
                f"{row['delta_reverb_pesq'] or 0:+.3f} "
            )
        if row.get("muffled_sisnr_db") is not None:
            msg += (
                f"dMuf={row['delta_muffled_sisnr_db'] or 0:+.2f}dB/"
                f"LSD{row['delta_muffled_hf_lsd_improve_db'] or 0:+.2f}dB "
            )
        msg += f"score={score:+.3f} ({ep_sec:.1f}s)"
        if brutal_stats is not None:
            msg += (
                f" | brutal={brutal_stats['brutal_sig']:.3f}/"
                f"{brutal_stats['brutal_bak']:.3f}/{brutal_stats['brutal_ovrl']:.3f}"
            )
        print(msg, flush=True)

        if (time.time() - t_start) >= max_sec:
            print(f"[train] Reached time cap {args.max_train_min:.1f}m; stopping cleanly.", flush=True)
            break

    if args.mode == "qat":
        model.set_qat(False)
        ema.apply_to(model)
        fp32_dev = evaluate_dev(model, criterion, dev_loader, device, dnsmos, pesq_fn, stoi_fn, ref_df3=ref_df3)
        w_stats = int8_weight_error_stats(model)
        with model.eval_simulated_int8():
            int8_dev = evaluate_dev(model, criterion, dev_loader, device, dnsmos, pesq_fn, stoi_fn, ref_df3=ref_df3)
            int8_brutal = evaluate_brutal_clips(model, args.brutal_dir, device, dnsmos, ref_df3=ref_df3)
        ema.restore(model)
        delta_int8_sisnr = _diff(int8_dev.get("sisnr_db"), fp32_dev.get("sisnr_db"))
        qat_report = {
            "weight_stats": w_stats,
            "fp32_sisnr_db": fp32_dev.get("sisnr_db"),
            "int8_sisnr_db": int8_dev.get("sisnr_db"),
            "delta_int8_vs_fp32_sisnr_db": delta_int8_sisnr,
            "int8_delta_vbd_sisnr_db": int8_dev.get("delta_vbd_sisnr_db"),
            "int8_delta_vbd_pesq": int8_dev.get("delta_vbd_pesq"),
            "int8_delta_vbd_bak": int8_dev.get("delta_vbd_bak"),
            "int8_delta_rest_bak": int8_dev.get("delta_rest_bak"),
            "int8_brutal": int8_brutal,
        }
        (args.out_dir / "qat_report.json").write_text(json.dumps(qat_report, indent=2), encoding="utf-8")
        status["qat_report"] = qat_report
        if int8_brutal is not None:
            status["int8_brutal_sig"] = int8_brutal["brutal_sig"]
            status["int8_brutal_bak"] = int8_brutal["brutal_bak"]
            status["int8_brutal_ovrl"] = int8_brutal["brutal_ovrl"]
        print(
            f"[qat] SQNR={w_stats['weight_sqnr_db']:.2f}dB "
            f"dINT8_vs_FP32={delta_int8_sisnr or 0:+.4f}dB "
            f"int8_brutal={int8_brutal['brutal_ovrl'] if int8_brutal else 'n/a'}",
            flush=True,
        )

    model.set_qat(False)
    status["phase"] = "done"
    status["done"] = True
    _write_json(args.status_json, status)


if __name__ == "__main__":
    main()
