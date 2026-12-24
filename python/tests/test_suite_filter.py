import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from suite_filter import DF3Core, build_erb_fb, df3_istft, df3_stft_streaming_compat, erb_widths, load_df3_from_zip, vorbis_window
from suite_filter.dataset import (
    BUCKET_NAMES,
    CURRICULUM_PROBS,
    DEV_BUCKET_COUNTS,
    SyntheticSmokeDataset,
    is_excluded_path,
)
from suite_filter.losses import SuiteFilterLoss
from suite_filter.model import SuiteFilterV5
from suite_filter.perceptual import GuardedPerceptualLoss, combine_projected_gradients
from suite_filter.qat import int8_weight_error_stats

DF3_ZIP = Path("/tmp/df3-eval/DeepFilterNet3.zip")
BRUTAL_DIR = Path("/tmp/dd-raw")
DF3_SINGLE_DIR = Path("/tmp/df3-eval/dbg_single")


def _si_sdr_np(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64) - np.mean(ref[:n])
    e = est[:n].astype(np.float64) - np.mean(est[:n])
    alpha = float(np.dot(e, r)) / (float(np.dot(r, r)) + 1e-12)
    t = alpha * r
    err = e - t
    return float(10.0 * np.log10((float(np.dot(t, t)) + 1e-12) / (float(np.dot(err, err)) + 1e-12)))


def test_vorbis_cola_and_stft_roundtrip():
    win = vorbis_window(960)
    cola_err = (win[:480].square() + win[480:].square() - 1.0).abs().max().item()
    assert cola_err < 1e-6

    rng = torch.Generator().manual_seed(7)
    x = torch.randn(48000, generator=rng)
    spec, orig_len = df3_stft_streaming_compat(x, window=win, extra_frames=1)
    rec = df3_istft(spec, window=win, length=orig_len, trim_front=480)
    assert (x - rec).abs().max().item() < 1e-5


def test_erb_filterbank_widths_and_partition():
    widths = erb_widths(48000, 960, 32, 2)
    assert len(widths) == 32
    assert int(widths.sum()) == 481
    assert int(widths.min()) >= 2
    fb = build_erb_fb(widths, normalized=True, inverse=False)
    inv_fb = build_erb_fb(widths, normalized=True, inverse=True)
    assert fb.shape == (481, 32)
    assert inv_fb.shape == (32, 481)
    assert torch.allclose(fb.sum(dim=0), torch.ones(32), atol=1e-6)
    assert torch.allclose(inv_fb.sum(dim=0), torch.ones(481), atol=1e-6)


def test_suite_filter_param_counts_and_curriculum():
    v5 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True)
    counts = v5.count_params()
    assert counts["correction"] == 80576
    assert counts["trainable"] == 80576
    assert counts["df3"] == 2135484
    assert counts["total"] == 2216060
    assert v5.correction.max_recover == pytest.approx(0.20)
    assert v5.correction.max_cplx_scale == pytest.approx(0.15)
    assert len(BUCKET_NAMES) == 7
    assert math.isclose(sum(p for _, p in CURRICULUM_PROBS), 1.0, abs_tol=1e-9)
    probs = dict(CURRICULUM_PROBS)
    assert probs["vctk_demand"] == pytest.approx(0.25)
    assert probs["crowd"] == pytest.approx(0.22)
    dev_counts = dict(DEV_BUCKET_COUNTS)
    assert dev_counts["vctk_demand"] == 24
    assert dev_counts["crowd"] == 24
    assert sum(c for _, c in DEV_BUCKET_COUNTS) == 96


def test_exclusions_filter_test_speakers_and_envs():
    assert is_excluded_path(Path("/data/vctk/p232/p232_001.wav"))
    assert is_excluded_path(Path("/data/vctk/p257/p257_099.wav"))
    assert is_excluded_path(Path("/data/demand_48k/PCAFETER/ch01.wav"))
    assert is_excluded_path(Path("/data/demand_48k/OOFFICE/ch01.wav"))
    assert is_excluded_path(Path("/data/demand_48k/DLIVING/ch01.wav"))
    assert is_excluded_path(Path("/data/demand_48k/TBUS/ch01.wav"))
    assert is_excluded_path(Path("/data/demand_48k/SPSQUARE/ch01.wav"))
    assert not is_excluded_path(Path("/data/vctk/p225/p225_001.wav"))
    assert not is_excluded_path(Path("/data/demand_48k/DKITCHEN/ch01.wav"))


@pytest.mark.skipif(not DF3_ZIP.is_file(), reason="DeepFilterNet3.zip missing")
def test_df3_strict_load_and_brutal_parity():
    df3 = load_df3_from_zip(DF3_ZIP, strict=True)
    assert sum(p.numel() for p in df3.parameters()) == 2135484
    if not (BRUTAL_DIR.is_dir() and DF3_SINGLE_DIR.is_dir()):
        pytest.skip("Brutal reference wavs missing")
    scores = []
    for ref_path in sorted(DF3_SINGLE_DIR.glob("*.wav")):
        raw_path = BRUTAL_DIR / ref_path.name
        if not raw_path.is_file():
            continue
        raw, _ = sf.read(str(raw_path), dtype="float32")
        ref, _ = sf.read(str(ref_path), dtype="float32")
        with torch.no_grad():
            est = df3.enhance_streaming_parity(torch.from_numpy(raw)).numpy()
        scores.append(_si_sdr_np(ref, est))
    assert len(scores) == 5
    assert min(scores) >= 60.0


@pytest.mark.skipif(not DF3_ZIP.is_file(), reason="DeepFilterNet3.zip missing")
def test_identity_init_and_phase_relative_cplx_properties():
    v5 = SuiteFilterV5.from_df3_zip(DF3_ZIP, freeze_backbone=True)
    v5.eval()
    ds = SyntheticSmokeDataset(size=4, segment_sec=1.5, seed=99)
    noisy, clean, _ = ds[0]
    with torch.no_grad():
        est, aux = v5(noisy, return_aux=True)
    id_sisdr = _si_sdr_np(aux["df3_wav"].numpy(), est.numpy())
    assert id_sisdr >= 50.0

    taper = v5.correction.w_taper
    assert torch.allclose(taper[:80], torch.ones(80), atol=1e-6)
    assert taper[95].item() == pytest.approx(0.0, abs=1e-6)
    assert torch.all(taper[80:95] >= taper[81:96])

    v5.train()
    crit = SuiteFilterLoss()
    batch_n = torch.stack([noisy, ds[1][0]])
    batch_c = torch.stack([clean, ds[1][1]])
    est_b, aux_b = v5(batch_n, return_aux=True)
    loss, _ = crit(est_b, batch_c, batch_n, df3_wav=aux_b["df3_wav"])
    loss.backward()
    cplx_start = 2 * v5.correction.nb_erb
    cplx_w_grad = v5.correction.corr_out.weight.grad[cplx_start:]
    cplx_b_grad = v5.correction.corr_out.bias.grad[cplx_start:]
    assert torch.isfinite(cplx_w_grad).all()
    assert cplx_w_grad.abs().sum().item() > 0.0
    assert cplx_b_grad.abs().sum().item() > 0.0
    v5.zero_grad(set_to_none=True)

    v5.eval()
    with torch.no_grad():
        spec_x, _ = df3_stft_streaming_compat(noisy, window=v5.df3.window, extra_frames=1)
        spec_y, emb, _, _ = v5.df3.forward_spec(spec_x.unsqueeze(0), streaming_gru_init=True)
        spec_x = spec_x.unsqueeze(0)
        torch.manual_seed(5)
        v5.correction.corr_out.weight.normal_(0.0, 0.08)
        out1 = v5.correction(spec_x, spec_y, emb, v5.df3.erb_fb, v5.df3.erb_inv_fb)
        out_lo = v5.correction(spec_x * 0.25, spec_y * 0.25, emb, v5.df3.erb_fb, v5.df3.erb_inv_fb) / 0.25
        out_hi = v5.correction(spec_x * 4.0, spec_y * 4.0, emb, v5.df3.erb_fb, v5.df3.erb_inv_fb) / 4.0
        v5.correction.corr_out.weight.zero_()
        v5.correction.corr_out.bias[: 2 * v5.correction.nb_erb].fill_(-40.0)
        v5.correction.corr_out.bias[cplx_start:].fill_(10.0)
        out_cplx_only = v5.correction(spec_x, spec_y, emb, v5.df3.erb_fb, v5.df3.erb_inv_fb)
        assert (out_cplx_only[..., 95:] - spec_y[..., 95:]).abs().max().item() < 1e-6

    ref_scale = out1.abs().max().item() + 1e-12
    assert (out1 - out_lo).abs().max().item() / ref_scale < 1e-4
    assert (out1 - out_hi).abs().max().item() / ref_scale < 1e-4


def test_freeze_backbone_preserves_weights_and_bn_stats():
    v5 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True)
    bn_before = {
        k: v.detach().clone()
        for k, v in v5.df3.state_dict().items()
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
    }
    w_before = {k: v.detach().clone() for k, v in v5.df3.named_parameters()}
    corr_before = {k: v.detach().clone() for k, v in v5.correction.named_parameters()}

    v5.train()
    assert not v5.df3.training
    assert v5.correction.training

    opt = torch.optim.AdamW([p for p in v5.parameters() if p.requires_grad], lr=1e-3)
    crit = SuiteFilterLoss()
    ds = SyntheticSmokeDataset(size=8, segment_sec=0.5, seed=17)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    for noisy, clean, _ in loader:
        opt.zero_grad(set_to_none=True)
        est, aux = v5(noisy, return_aux=True)
        loss, _ = crit(est, clean, noisy, df3_wav=aux["df3_wav"])
        loss.backward()
        opt.step()

    for k, before in bn_before.items():
        assert torch.equal(before, v5.df3.state_dict()[k]), f"BN stat drifted: {k}"
    for k, before in w_before.items():
        assert torch.equal(before, dict(v5.df3.named_parameters())[k]), f"DF3 weight drifted: {k}"
    assert any(
        not torch.equal(before, dict(v5.correction.named_parameters())[k])
        for k, before in corr_before.items()
    )


def test_unfreeze_decoders_freezes_encoder_and_updates_decoders():
    v5 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True)
    v5.unfreeze_decoders()
    v5.train()
    assert not v5.df3.enc.training
    assert v5.df3.erb_dec.training
    assert v5.df3.df_dec.training
    assert v5.correction.training

    enc_bn_before = {
        k: v.detach().clone()
        for k, v in v5.df3.enc.state_dict().items()
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
    }
    enc_w_before = {k: v.detach().clone() for k, v in v5.df3.enc.named_parameters()}
    erb_before = {k: v.detach().clone() for k, v in v5.df3.erb_dec.named_parameters()}
    df_before = {k: v.detach().clone() for k, v in v5.df3.df_dec.named_parameters()}
    corr_before = {k: v.detach().clone() for k, v in v5.correction.named_parameters()}

    opt = torch.optim.AdamW([p for p in v5.parameters() if p.requires_grad], lr=5e-4)
    crit = SuiteFilterLoss(trust_weight=0.03)
    ds = SyntheticSmokeDataset(size=8, segment_sec=0.5, seed=29)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    for noisy, clean, _ in loader:
        opt.zero_grad(set_to_none=True)
        est, aux = v5(noisy, return_aux=True)
        loss, _ = crit(est, clean, noisy, df3_wav=aux["df3_wav"].detach())
        loss.backward()
        opt.step()

    for k, before in enc_bn_before.items():
        assert torch.equal(before, v5.df3.enc.state_dict()[k]), f"Encoder BN drifted: {k}"
    for k, before in enc_w_before.items():
        assert torch.equal(before, dict(v5.df3.enc.named_parameters())[k]), f"Encoder weight drifted: {k}"
    assert any(not torch.equal(before, dict(v5.df3.erb_dec.named_parameters())[k]) for k, before in erb_before.items())
    assert any(not torch.equal(before, dict(v5.df3.df_dec.named_parameters())[k]) for k, before in df_before.items())
    assert any(not torch.equal(before, dict(v5.correction.named_parameters())[k]) for k, before in corr_before.items())


def test_guarded_perceptual_projection_and_mrd():
    g_fid = [torch.tensor([3.0, 4.0]), torch.tensor([0.0, 0.0])]
    g_perc_oppose = [torch.tensor([-6.0, -8.0]), torch.tensor([10.0, 0.0])]
    combined, tel = combine_projected_gradients(g_fid, g_perc_oppose, max_ratio=0.15)
    assert tel["projected"] == 1.0
    assert tel["capped"] == 1.0

    fid_norm_sq = sum((gf * gf).sum().item() for gf in g_fid)
    fid_norm = math.sqrt(fid_norm_sq)
    dot_comb = sum((gc * gf).sum().item() for gc, gf in zip(combined, g_fid))
    perc_proj = [gc - gf for gc, gf in zip(combined, g_fid)]
    perc_proj_norm = math.sqrt(sum((gp * gp).sum().item() for gp in perc_proj))
    assert dot_comb >= fid_norm_sq - 1e-5
    assert perc_proj_norm <= 0.15 * fid_norm + 1e-5

    perc = GuardedPerceptualLoss()
    rng = torch.Generator().manual_seed(33)
    tgt = torch.randn(2, 24000, generator=rng) * 0.1
    est = (tgt + 0.02 * torch.randn(2, 24000, generator=rng)).requires_grad_(True)
    d_loss = perc.discriminator_loss(tgt, est.detach())
    assert torch.isfinite(d_loss)
    d_loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in perc.mrd.parameters())
    perc.zero_grad(set_to_none=True)

    g_loss, g_stats = perc.generator_loss(est, tgt)
    assert torch.isfinite(g_loss)
    assert all(math.isfinite(v) for v in g_stats.values())
    g_loss.backward()
    assert est.grad is not None and torch.isfinite(est.grad).all()
    assert all(p.grad is None for p in perc.mrd.parameters())


def test_simulated_int8_qat_forward_backward_and_restore():
    v5 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True)
    v5.unfreeze_decoders()
    v5.eval()
    keys_before = list(v5.state_dict().keys())
    rng = torch.Generator().manual_seed(41)
    noisy = torch.randn(2, 24000, generator=rng) * 0.1
    clean = torch.randn(2, 24000, generator=rng) * 0.08
    master_before = {k: v.detach().clone() for k, v in v5.named_parameters()}

    with torch.no_grad():
        fp32_out = v5(noisy)
    v5.set_qat(True)
    assert list(v5.state_dict().keys()) == keys_before
    with torch.no_grad():
        qat_out = v5(noisy)
    assert (fp32_out - qat_out).abs().max().item() > 0.0
    for k, before in master_before.items():
        assert torch.equal(before, dict(v5.named_parameters())[k]), f"Master weight mutated by QAT forward: {k}"

    v5.set_qat(False)
    with v5.eval_simulated_int8(), torch.no_grad():
        sim_out = v5(noisy)
    assert torch.allclose(qat_out, sim_out, atol=1e-5)
    for k, before in master_before.items():
        assert torch.equal(before, dict(v5.named_parameters())[k]), f"Master weight not restored: {k}"

    v5.set_qat(True)
    v5.train()
    crit = SuiteFilterLoss()
    est, aux = v5(noisy, return_aux=True)
    loss, _ = crit(est, clean, noisy, df3_wav=aux["df3_wav"].detach())
    loss.backward()
    for name, p in v5.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite QAT grad: {name}"
    assert v5.df3.erb_dec.convt2[1].weight.grad is not None
    assert v5.df3.df_dec.df_gru.gru.weight_ih_l0.grad is not None
    assert v5.correction.corr_gru.weight_ih_l0.grad is not None
    assert v5.df3.df_dec.df_skip.weight.grad is not None

    w_stats = int8_weight_error_stats(v5)
    assert w_stats["n_tensors"] > 10
    assert w_stats["weight_sqnr_db"] > 30.0
    v5.set_qat(False)


def test_loss_nan_free_on_clean_noise_and_mixed_batches():
    crit = SuiteFilterLoss(trust_weight=0.03)
    v5 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True)
    rng = torch.Generator().manual_seed(21)

    speech = torch.randn(2, 24000, generator=rng) * 0.1
    noise = torch.randn(2, 24000, generator=rng) * 0.08
    zero = torch.zeros_like(noise)

    batches = [
        (speech, speech),
        (noise, zero),
        (torch.stack([speech[0], noise[0]]), torch.stack([speech[0], zero[0]])),
        (speech + noise, speech),
    ]
    for noisy, clean in batches:
        est, aux = v5(noisy, return_aux=True)
        loss, stats = crit(est, clean, noisy, df3_wav=aux["df3_wav"])
        assert torch.isfinite(loss), f"Non-finite loss: {stats}"
        assert all(math.isfinite(v) for v in stats.values())
        assert "resid" in stats and "trust" in stats
        loss.backward()
        for name, p in v5.correction.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad: {name}"
        for p in v5.df3.parameters():
            assert p.grad is None
        v5.zero_grad(set_to_none=True)


def test_smoke_resume_chain_poc_decoders_perceptual_qat(tmp_path: Path):
    if not DF3_ZIP.is_file():
        pytest.skip("DeepFilterNet3.zip missing")
    cwd = Path(__file__).resolve().parents[1]
    prev_ckpt: Path | None = None
    for mode, epochs in (("poc", "2"), ("decoders", "1"), ("perceptual", "1"), ("qat", "1")):
        out_dir = tmp_path / f"smoke_{mode}"
        cmd = [
            sys.executable,
            "-m",
            "suite_filter.train",
            "--df3-zip",
            str(DF3_ZIP),
            "--out-dir",
            str(out_dir),
            "--mode",
            mode,
            "--epochs",
            epochs,
            "--epoch-size",
            "8",
            "--batch-size",
            "4",
            "--num-workers",
            "0",
            "--segment-sec",
            "0.5",
            "--brutal-every",
            "0",
            "--smoke",
            "--no-amp",
        ]
        if prev_ckpt is not None:
            cmd.extend(["--resume-weights", str(prev_ckpt)])
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
        hist_path = out_dir / "history.json"
        best_path = out_dir / "best.pt"
        assert hist_path.is_file(), res.stdout + res.stderr
        assert best_path.is_file(), res.stdout + res.stderr
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        assert len(hist) == int(epochs)
        assert math.isfinite(hist[-1]["train_loss"])
        assert "delta_vbd_sisnr_db" in hist[-1]
        if mode == "poc":
            assert hist[-1]["train_loss"] <= hist[0]["train_loss"] + 1e-4
        if mode == "qat":
            qat_report_path = out_dir / "qat_report.json"
            assert qat_report_path.is_file()
            report = json.loads(qat_report_path.read_text(encoding="utf-8"))
            assert math.isfinite(report["weight_stats"]["weight_sqnr_db"])
        prev_ckpt = best_path


@pytest.mark.skipif(not DF3_ZIP.is_file(), reason="DeepFilterNet3.zip missing")
def test_streaming_v5_matches_offline_and_reset_exact(tmp_path: Path):
    from suite_filter.export import export_sflt_v5, load_exported_streaming, load_v5_checkpoint
    from suite_filter.streaming import StreamingSuiteFilterV5

    ckpt_path = Path(__file__).resolve().parents[2] / "artifacts" / "v5_wiseft_c30" / "best.pt"
    if ckpt_path.is_file():
        v5 = load_v5_checkpoint(DF3_ZIP, ckpt_path)
    else:
        v5 = SuiteFilterV5.from_df3_zip(DF3_ZIP, freeze_backbone=True)
        v5.eval()

    rng = torch.Generator().manual_seed(123)
    wav = torch.randn(480 * 48, generator=rng) * 0.15
    with torch.no_grad():
        offline = v5(wav).numpy()

    streamer = StreamingSuiteFilterV5.from_model(v5)
    n_frames = len(wav) // 480
    raw_stream = np.zeros(len(wav), dtype=np.float32)
    wav_np = wav.numpy()
    for t in range(n_frames):
        s = t * 480
        raw_stream[s : s + 480] = streamer.process_frame(wav_np[s : s + 480])

    latency = 3 * 480
    assert np.max(np.abs(raw_stream[: 2 * 480])) == 0.0
    stream_aligned = raw_stream[latency:]
    offline_prefix = offline[: len(stream_aligned)]
    max_err = float(np.max(np.abs(stream_aligned - offline_prefix)))
    assert max_err < 1e-5, f"Streaming vs offline max_abs_err={max_err}"

    streamer.reset()
    raw_stream_2 = np.zeros(len(wav), dtype=np.float32)
    for t in range(n_frames):
        s = t * 480
        raw_stream_2[s : s + 480] = streamer.process_frame(wav_np[s : s + 480])
    assert float(np.max(np.abs(raw_stream - raw_stream_2))) == 0.0

    bin_path = tmp_path / "model_int8.bin"
    json_path = tmp_path / "model_int8.json"
    meta = export_sflt_v5(v5, bin_path, json_path)
    assert meta["gzip_bytes"] <= 3 * 1024 * 1024
    reloaded = load_exported_streaming(bin_path)
    q_out = reloaded.process_wav(wav_np)
    assert q_out.shape == offline.shape
    assert np.all(np.isfinite(q_out))
    ref_wav = BRUTAL_DIR / "airconditioning.wav"
    if ref_wav.is_file():
        speech, sr = sf.read(str(ref_wav), dtype="float32")
        speech = speech[: sr * 2]
        with torch.no_grad():
            speech_ref = v5(torch.from_numpy(speech)).numpy()
        speech_q = reloaded.process_wav(speech)
        assert _si_sdr_np(speech_ref, speech_q) >= 25.0


def test_m1_erb_boost_streaming_and_sflt_v6_roundtrip(tmp_path: Path):
    from suite_filter.dataset import M1_CURRICULUM_PROBS, M1_DEV_BUCKET_COUNTS, _apply_muffled_mic, _apply_reverb_pair
    from suite_filter.export import FLAG_SIGNED_EQ, SFLT_VERSION_V6, export_sflt_v5, load_exported_streaming
    from suite_filter.streaming import StreamingSuiteFilterV5

    assert math.isclose(sum(p for _, p in M1_CURRICULUM_PROBS), 1.0, abs_tol=1e-9)
    assert dict(M1_DEV_BUCKET_COUNTS)["reverb_heavy"] > 0
    assert dict(M1_DEV_BUCKET_COUNTS)["muffled_mic"] > 0

    rng_np = np.random.default_rng(7)
    t = np.arange(48000, dtype=np.float32) / 48000.0
    speech = (0.2 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * np.sin(2 * np.pi * 4200.0 * t)).astype(np.float32)
    wet, tgt = _apply_reverb_pair(speech, None, 48000, rng_np)
    assert wet.shape == speech.shape and tgt.shape == speech.shape
    assert np.all(np.isfinite(wet)) and np.all(np.isfinite(tgt))
    muf = _apply_muffled_mic(speech, 48000, rng_np)
    assert muf.shape == speech.shape and np.all(np.isfinite(muf))
    # Verify muffled mic actually attenuates high frequency (4.2 kHz) relative to 440 Hz.
    freqs = np.fft.rfftfreq(len(speech), d=1.0 / 48000.0)
    sp_c = np.abs(np.fft.rfft(speech))
    sp_m = np.abs(np.fft.rfft(muf))
    hf_c = sp_c[(freqs > 3500) & (freqs < 5000)].max()
    lf_c = sp_c[(freqs > 300) & (freqs < 600)].max()
    hf_m = sp_m[(freqs > 3500) & (freqs < 5000)].max()
    lf_m = sp_m[(freqs > 300) & (freqs < 600)].max()
    assert (hf_m / lf_m) < (hf_c / lf_c) * 0.75

    # Verify M1.2 model with signed 12*tanh dB EQ head matches streaming + SFLT v6 export.
    v6 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True, enable_erb_boost=True)
    assert v6.erb_boost_enabled and v6.signed_eq_enabled
    assert v6.correction.max_atten == pytest.approx(0.85)
    assert v6.correction.max_eq_db == pytest.approx(12.0)
    assert v6.correction.corr_in.weight.shape[1] == 512 + 4 * 32
    assert v6.correction.corr_out.bias.shape[0] == 3 * 32 + 2 * 96
    with torch.no_grad():
        torch.manual_seed(11)
        v6.correction.corr_out.weight.normal_(0.0, 0.05)
        v6.correction.corr_out.bias[64:80].fill_(-0.3)
        v6.correction.corr_out.bias[80:96].fill_(0.6)
    v6.eval()

    wav = torch.randn(480 * 24, generator=torch.Generator().manual_seed(19)) * 0.15
    with torch.no_grad():
        offline = v6(wav).numpy()
    streamer = StreamingSuiteFilterV5.from_model(v6)
    streamed = streamer.process_wav(wav.numpy())
    latency = 3 * 480
    assert float(np.max(np.abs(streamed[:-latency] - offline[:-latency]))) < 1e-4

    bin_path = tmp_path / "model_v6.sflt"
    meta = export_sflt_v5(v6, bin_path)
    assert meta["version"] == SFLT_VERSION_V6
    assert meta["flags"] == FLAG_SIGNED_EQ
    reloaded = load_exported_streaming(bin_path)
    assert reloaded.signed_eq_enabled
    q_out = reloaded.process_wav(wav.numpy())
    assert q_out.shape == offline.shape and np.all(np.isfinite(q_out))

    # Verify no_anchor_mask zeroes out trust/anchor loss and eq_env/tail losses are positive & finite.
    crit = SuiteFilterLoss(trust_weight=0.05, w_eq_env=0.22, w_tail=0.16)
    est = wav.unsqueeze(0)
    tgt_t = wav.unsqueeze(0) * 0.9
    noisy_t = wav.unsqueeze(0)
    df3_t = wav.unsqueeze(0) * 0.5
    _, stats_masked = crit(
        est,
        tgt_t,
        noisy_t,
        df3_wav=df3_t,
        no_anchor_mask=torch.tensor([True]),
        reverb_mask=torch.tensor([True]),
    )
    _, stats_unmasked = crit(est, tgt_t, noisy_t, df3_wav=df3_t, no_anchor_mask=torch.tensor([False]))
    assert stats_masked["trust"] == 0.0
    assert stats_masked["anchor"] == 0.0
    assert stats_unmasked["trust"] > 0.0
    assert math.isfinite(stats_masked["eq_env"])
    assert math.isfinite(stats_masked["tail"])


def test_m2_speaker_encoder_and_film_streaming_roundtrip(tmp_path: Path):
    from suite_filter.export import (
        FLAG_SIGNED_EQ,
        FLAG_SPEAKER_FILM,
        SFLT_VERSION_V6,
        export_sflt_v5,
        load_exported_streaming,
    )
    from suite_filter.speaker_encoder import (
        AAMSoftmaxLoss,
        SPK_EMB_DIM,
        TrillSpeakerEncoder,
        export_speaker_encoder,
        load_speaker_encoder_fused,
        run_speaker_encoder_fused,
    )
    from suite_filter.streaming import StreamingSuiteFilterV5

    # 1. TrillSpeakerEncoder forward, CMN gain invariance, AAM-Softmax grad, and SPKE binary roundtrip.
    torch.manual_seed(42)
    spk_enc = TrillSpeakerEncoder()
    spk_enc.train()
    wav_batch = torch.randn(4, 48000) * 0.15
    emb_batch = spk_enc(wav_batch)
    assert emb_batch.shape == (4, SPK_EMB_DIM)
    assert torch.allclose(emb_batch.norm(dim=-1), torch.ones(4), atol=1e-5)

    aam = AAMSoftmaxLoss(SPK_EMB_DIM, num_speakers=10)
    loss_spk = aam(emb_batch, torch.tensor([0, 1, 2, 3]))
    loss_spk.backward()
    assert spk_enc.stem_conv.weight.grad is not None and torch.isfinite(spk_enc.stem_conv.weight.grad).all()
    assert spk_enc.fc.weight.grad is not None and torch.isfinite(spk_enc.fc.weight.grad).all()

    spk_enc.eval()
    with torch.no_grad():
        e1 = spk_enc(wav_batch[0])
        e1_loud = spk_enc(wav_batch[0] * 3.0)
        assert float(torch.dot(e1, e1_loud).item()) > 0.9999

    spke_path = tmp_path / "spkenc.sflt"
    spke_meta = export_speaker_encoder(spk_enc, spke_path)
    assert spke_meta["gzip_bytes"] < 800_000
    fused = load_speaker_encoder_fused(spke_path)
    e1_fused = run_speaker_encoder_fused(fused, wav_batch[0])
    assert float((e1 - e1_fused).abs().max().item()) < 2e-3

    # 2. SuiteFilterV5 with FLAG_SIGNED_EQ | FLAG_SPEAKER_FILM: bypass, live grads, streaming parity, SFLT v6 export.
    v6m2 = SuiteFilterV5(df3=DF3Core(), freeze_backbone=True, enable_erb_boost=True, enable_speaker_film=True)
    assert v6m2.speaker_film_enabled and v6m2.spk_film is not None

    # Verify live gradients into both fc1 and fc2 at step 0 even with frozen backbone.
    v6m2.train()
    mix = torch.randn(2, 480 * 16) * 0.12
    spk_e = torch.nn.functional.normalize(torch.randn(2, SPK_EMB_DIM), p=2, dim=-1)
    est = v6m2(mix, spk_emb=spk_e, spk_mask=torch.tensor([1.0, 0.0]))
    est.pow(2).mean().backward()
    assert v6m2.spk_film.fc1.weight.grad is not None and float(v6m2.spk_film.fc1.weight.grad.abs().max()) > 0.0
    assert v6m2.spk_film.fc2.weight.grad is not None and float(v6m2.spk_film.fc2.weight.grad.abs().max()) > 0.0

    # Amplify FiLM weights so conditioning has a strong measurable effect, then test streaming parity.
    with torch.no_grad():
        v6m2.spk_film.fc2.weight.normal_(0.0, 0.15)
        v6m2.spk_film.fc2.bias.normal_(0.0, 0.05)
        v6m2.correction.corr_out.weight.normal_(0.0, 0.05)
    v6m2.eval()

    wav = torch.randn(480 * 24, generator=torch.Generator().manual_seed(99)) * 0.12
    spk_vec = torch.nn.functional.normalize(torch.randn(SPK_EMB_DIM, generator=torch.Generator().manual_seed(77)), p=2, dim=-1)
    with torch.no_grad():
        off_none = v6m2(wav).numpy()
        off_zero_mask = v6m2(wav.unsqueeze(0), spk_emb=spk_vec.unsqueeze(0), spk_mask=torch.tensor([0.0])).squeeze(0).numpy()
        off_spk = v6m2(wav, spk_emb=spk_vec).numpy()
    assert float(np.max(np.abs(off_none - off_zero_mask))) < 1e-6
    assert float(np.max(np.abs(off_spk - off_none))) > 1e-3

    streamer = StreamingSuiteFilterV5.from_model(v6m2)
    latency = 3 * 480
    str_none = streamer.process_wav(wav.numpy())
    assert float(np.max(np.abs(str_none[:-latency] - off_none[:-latency]))) < 1e-4

    streamer.set_speaker_embedding(spk_vec)
    str_spk = streamer.process_wav(wav.numpy())
    assert float(np.max(np.abs(str_spk[:-latency] - off_spk[:-latency]))) < 1e-4

    # Export SFLT v6 with FLAG_SIGNED_EQ | FLAG_SPEAKER_FILM and verify reload.
    bin_path = tmp_path / "model_v6_m2.sflt"
    meta = export_sflt_v5(v6m2, bin_path)
    assert meta["version"] == SFLT_VERSION_V6
    assert meta["flags"] == (FLAG_SIGNED_EQ | FLAG_SPEAKER_FILM)
    reloaded = load_exported_streaming(bin_path)
    assert reloaded.signed_eq_enabled and reloaded.speaker_film_enabled
    reloaded.set_speaker_embedding(spk_vec)
    q_spk = reloaded.process_wav(wav.numpy())
    assert q_spk.shape == off_spk.shape and np.all(np.isfinite(q_spk))
    assert float(np.max(np.abs(q_spk - reloaded.process_wav(wav.numpy())))) == 0.0
    reloaded.clear_speaker_embedding()
    q_none = reloaded.process_wav(wav.numpy())
    assert float(np.max(np.abs(q_spk - q_none))) > 1e-3



