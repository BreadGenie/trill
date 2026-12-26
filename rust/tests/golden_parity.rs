use std::fs;
use std::path::{Path, PathBuf};

use trill_wasm::fft::{RealFft960, FREQ_BINS, N_FFT};
use trill_wasm::math::{exp_f32, pow_f32, sigmoid_f32, sin_cos_f64, sqrt_f32, tanh_f32};
use trill_wasm::{NsEngine, HOP_LEN};

struct GoldenVectors {
    num_frames: usize,
    hop_len: usize,
    input_pcm: Vec<f32>,
    out_pcm: Vec<f32>,
}

fn weights_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("assets")
        .join("trill_v5.sflt")
}

fn read_u32_le(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn read_f32_slice(data: &[u8], off: usize, count: usize) -> (Vec<f32>, usize) {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = off + i * 4;
        out.push(f32::from_le_bytes([
            data[p],
            data[p + 1],
            data[p + 2],
            data[p + 3],
        ]));
    }
    (out, off + count * 4)
}

fn load_golden(path: &Path) -> GoldenVectors {
    let data = fs::read(path).expect("failed to read golden_vectors.bin");
    assert_eq!(&data[0..4], b"ERGV");
    assert_eq!(read_u32_le(&data, 4), 5);
    let num_frames = read_u32_le(&data, 8) as usize;
    let hop_len = read_u32_le(&data, 12) as usize;
    let n_pcm = num_frames * hop_len;

    let off = 24;
    let (input_pcm, next) = read_f32_slice(&data, off, n_pcm);
    let (out_pcm, end) = read_f32_slice(&data, next, n_pcm);
    assert_eq!(end, data.len());

    GoldenVectors {
        num_frames,
        hop_len,
        input_pcm,
        out_pcm,
    }
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value in parity comparison: x={x}, y={y}");
        let d = (x - y).abs();
        if d > m {
            m = d;
        }
    }
    m
}

#[test]
fn test_math_accuracy() {
    for i in -200..=200 {
        let x = i as f32 * 0.1;
        let e = (exp_f32(x) - x.exp()).abs();
        let rel = e / x.exp().max(1e-30);
        assert!(rel < 1e-5, "exp mismatch at {x}: {rel}");
        assert!((sigmoid_f32(x) - 1.0 / (1.0 + (-x).exp())).abs() < 1e-6);
        assert!((tanh_f32(x) - x.tanh()).abs() < 1e-5);
    }
    for &x in &[1e-12f32, 1e-8, 1e-4, 0.01, 0.5, 1.0, 2.5, 100.0, 1e6] {
        let r_sqrt = (sqrt_f32(x) - x.sqrt()).abs() / x.sqrt();
        assert!(r_sqrt < 1e-6, "sqrt mismatch at {x}: {r_sqrt}");
        let r_p = (pow_f32(x, 0.3) - x.powf(0.3)).abs() / x.powf(0.3);
        assert!(r_p < 1e-5, "pow(0.3) mismatch at {x}: {r_p}");
        let r_m = (pow_f32(x, -0.7) - x.powf(-0.7)).abs() / x.powf(-0.7);
        assert!(r_m < 1e-5, "pow(-0.7) mismatch at {x}: {r_m}");
    }
    for i in -100..=100 {
        let x = i as f64 * 0.37;
        let (s, c) = sin_cos_f64(x);
        assert!((s - x.sin()).abs() < 1e-12);
        assert!((c - x.cos()).abs() < 1e-12);
    }
}

#[test]
fn test_fft960_roundtrip_and_dft_bins() {
    let mut fft = RealFft960::new();
    let mut input = [0.0f32; N_FFT];
    for i in 0..N_FFT {
        let t = i as f64 / N_FFT as f64;
        input[i] = (2.0 * std::f64::consts::PI * 5.0 * t).sin() as f32
            + 0.3 * (2.0 * std::f64::consts::PI * 137.0 * t).cos() as f32
            + 0.1 * ((i as f32 * 0.73).sin());
    }
    let mut re = [0.0f32; FREQ_BINS];
    let mut im = [0.0f32; FREQ_BINS];
    let mut out = [0.0f32; N_FFT];
    fft.rfft(&input, &mut re, &mut im);

    for &k in &[0usize, 1, 5, 7, 19, 120, 137, 240, 241, 377, 480] {
        let mut ref_r = 0.0f64;
        let mut ref_i = 0.0f64;
        for (n, &x) in input.iter().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * (k * n) as f64 / N_FFT as f64;
            ref_r += (x as f64) * ang.cos();
            ref_i += (x as f64) * ang.sin();
        }
        assert!(
            (re[k] - ref_r as f32).abs() < 2e-3,
            "bin {k} re: {} vs {}",
            re[k],
            ref_r
        );
        assert!(
            (im[k] - ref_i as f32).abs() < 2e-3,
            "bin {k} im: {} vs {}",
            im[k],
            ref_i
        );
    }

    fft.irfft(&re, &im, &mut out);
    let err = max_abs_err(&input, &out);
    assert!(err < 1e-6, "fft960 roundtrip max err = {err}");
}

#[test]
fn test_invalid_weights_rejected() {
    assert!(NsEngine::from_weights_bytes(&[]).is_none());
    assert!(NsEngine::from_weights_bytes(b"NOPE").is_none());
    let mut bad = vec![0u8; 64];
    bad[0..4].copy_from_slice(b"SFLT");
    bad[4] = 99;
    assert!(NsEngine::from_weights_bytes(&bad).is_none());
    let mut truncated = fs::read(weights_path()).expect("failed to read weights");
    truncated.truncate(truncated.len() - 16);
    assert!(NsEngine::from_weights_bytes(&truncated).is_none());
}

#[test]
fn test_golden_parity_v5() {
    let golden_path = Path::new("/tmp/ns-golden-v5/golden_vectors.bin");
    if !golden_path.exists() {
        println!(
            "skipping golden parity check: {} not present",
            golden_path.display()
        );
        return;
    }
    let golden = load_golden(golden_path);
    let weights = fs::read(weights_path()).expect("failed to read weights");
    let mut engine = NsEngine::from_weights_bytes(&weights).expect("failed to create engine");
    assert_eq!(golden.hop_len, HOP_LEN);

    let mut out = vec![0.0f32; golden.num_frames * HOP_LEN];
    let mut in_frame = [0.0f32; HOP_LEN];
    let mut out_frame = [0.0f32; HOP_LEN];

    for t in 0..golden.num_frames {
        in_frame.copy_from_slice(&golden.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }

    let err = max_abs_err(&out, &golden.out_pcm);
    println!("SFLT v5 max abs error vs PyTorch: {err:.3e}");
    assert!(err < 1e-4, "SFLT v5 parity failed: max abs err = {err}");

    engine.reset();
    let mut out2 = vec![0.0f32; golden.num_frames * HOP_LEN];
    for t in 0..golden.num_frames {
        in_frame.copy_from_slice(&golden.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out2[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }
    assert_eq!(out, out2, "reset() did not produce bit-identical output");
}

#[test]
fn test_golden_parity_v6() {
    let weights_v6 = Path::new("/tmp/ns-golden-v6/model_v6.sflt");
    let golden_path = Path::new("/tmp/ns-golden-v6/golden_vectors.bin");
    if !weights_v6.exists() || !golden_path.exists() {
        println!(
            "skipping v6 golden parity check: {} or {} not present",
            weights_v6.display(),
            golden_path.display()
        );
        return;
    }
    let golden = load_golden(golden_path);
    let weights = fs::read(weights_v6).expect("failed to read v6 weights");
    let mut engine = NsEngine::from_weights_bytes(&weights).expect("failed to create v6 engine");
    assert_eq!(golden.hop_len, HOP_LEN);

    let mut out = vec![0.0f32; golden.num_frames * HOP_LEN];
    let mut in_frame = [0.0f32; HOP_LEN];
    let mut out_frame = [0.0f32; HOP_LEN];

    for t in 0..golden.num_frames {
        in_frame.copy_from_slice(&golden.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }

    let err = max_abs_err(&out, &golden.out_pcm);
    println!("SFLT v6 max abs error vs PyTorch: {err:.3e}");
    assert!(err < 1e-4, "SFLT v6 parity failed: max abs err = {err}");
}

#[test]
fn test_v6_soft_limiter_prevents_hot_clipping() {
    for rel in [
        "../assets/trill_v6_m2.sflt",
        "../assets/trill_v6_m3.sflt",
        "../assets/trill_v6_m4.sflt",
    ] {
        let weights_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        assert!(
            weights_path.exists(),
            "expected shipped v6 weights at {}",
            weights_path.display()
        );
        let weights = fs::read(&weights_path).expect("failed to read v6 weights");
        let mut engine = NsEngine::from_weights_bytes(&weights).expect("failed to create v6 engine");

        // Hot muffled speech-like input (pitch-modulated harmonic voice bursts, peak ~0.95)
        // exercises signed EQ / restoration; without a soft limiter output peaks exceed 1.0.
        let mut in_frame = [0.0f32; HOP_LEN];
        let mut out_frame = [0.0f32; HOP_LEN];
        let mut max_out = 0.0f32;
        let mut phase = 0.0f32;
        for t in 0..80 {
            for i in 0..HOP_LEN {
                let sec = (t * HOP_LEN + i) as f32 / 48000.0;
                let f0 = 150.0 + 35.0 * (2.0 * std::f32::consts::PI * 1.7 * sec).sin();
                phase += 2.0 * std::f32::consts::PI * f0 / 48000.0;
                let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.2 * sec).sin();
                let mut s = 0.0f32;
                for h in 1..=28 {
                    let hf = h as f32;
                    let freq = f0 * hf;
                    // Muffled spectral rolloff above 2 kHz
                    let rolloff = if freq > 2000.0 { 0.25 } else { 1.0 };
                    s += (rolloff / hf.powf(0.85)) * (hf * phase).sin();
                }
                in_frame[i] = (s * 0.72 * env).clamp(-0.98, 0.98);
            }
            engine.process_frame(&in_frame, &mut out_frame);
            for &v in &out_frame {
                assert!(v.is_finite(), "non-finite output sample");
                max_out = max_out.max(v.abs());
            }
        }
        println!("v6 ({rel}) hot muffled max_out = {max_out:.6}");
        assert!(
            max_out < 0.9995,
            "hot v6 ({rel}) output clipped/exceeded soft-limiter ceiling: max_out={max_out}"
        );
        assert!(
            max_out > 0.5,
            "hot v6 ({rel}) output unexpectedly attenuated: max_out={max_out}"
        );
    }
}

#[test]
fn test_golden_parity_m2_and_spkenc() {
    let spk_weights_path = Path::new("/tmp/ns-golden-m2/trill_spkenc.sflt");
    let spk_golden_path = Path::new("/tmp/ns-golden-m2/golden_spkenc.bin");
    if spk_weights_path.exists() && spk_golden_path.exists() {
        let w = fs::read(spk_weights_path).expect("read spkenc weights");
        let mut enc = trill_wasm::SpkEncoder::from_weights_bytes(&w).expect("create spkenc");
        let raw = fs::read(spk_golden_path).expect("read golden_spkenc");
        assert_eq!(&raw[0..4], b"SPKG");
        let n_pcm = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let emb_dim = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        assert_eq!(emb_dim, trill_wasm::SPK_EMB_DIM);
        let pcm_bytes = &raw[20..20 + n_pcm * 4];
        let emb_bytes = &raw[20 + n_pcm * 4..20 + (n_pcm + emb_dim) * 4];
        let pcm: Vec<f32> = pcm_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ref_emb: Vec<f32> = emb_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut out_emb = [0.0f32; trill_wasm::SPK_EMB_DIM];
        assert!(enc.enroll_pcm(&pcm, &mut out_emb));
        let err = max_abs_err(&out_emb, &ref_emb);
        let dot: f32 = out_emb.iter().zip(ref_emb.iter()).map(|(a, b)| a * b).sum();
        println!("SpkEnc max abs error vs PyTorch: {err:.3e}, cosine={dot:.6}");
        assert!(err < 1e-3, "SpkEnc parity failed: err={err}");
        assert!(dot > 0.9999, "SpkEnc cosine parity failed: dot={dot}");
    } else {
        println!("skipping SpkEnc golden parity: /tmp/ns-golden-m2/golden_spkenc.bin not present");
    }

    let m2_weights_path = Path::new("/tmp/ns-golden-m2/model_v6_m2.sflt");
    let gen_golden_path = Path::new("/tmp/ns-golden-m2/golden_m2_general.bin");
    let enr_golden_path = Path::new("/tmp/ns-golden-m2/golden_m2_enrolled.bin");
    if !m2_weights_path.exists() || !gen_golden_path.exists() || !enr_golden_path.exists() {
        println!("skipping M2 golden parity: /tmp/ns-golden-m2 fixtures not present");
        return;
    }
    let weights = fs::read(m2_weights_path).expect("read m2 weights");
    let mut engine = NsEngine::from_weights_bytes(&weights).expect("create m2 engine");

    // 1. General mode (no speaker embedding)
    let g_gen = load_golden(gen_golden_path);
    let mut out = vec![0.0f32; g_gen.num_frames * HOP_LEN];
    let mut in_frame = [0.0f32; HOP_LEN];
    let mut out_frame = [0.0f32; HOP_LEN];
    for t in 0..g_gen.num_frames {
        in_frame.copy_from_slice(&g_gen.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }
    let err_gen = max_abs_err(&out, &g_gen.out_pcm);
    println!("SFLT v6 M2 (general) max abs error vs PyTorch: {err_gen:.3e}");
    assert!(err_gen < 1e-4, "M2 general parity failed: {err_gen}");

    // 2. Enrolled mode (128-d speaker embedding prefixed in ERGV flags=1)
    let raw = fs::read(enr_golden_path).expect("read golden_m2_enrolled");
    assert_eq!(&raw[0..4], b"ERGV");
    let num_frames = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(raw[20..24].try_into().unwrap());
    assert_eq!(flags, 1, "expected speaker embedding flag in golden_m2_enrolled");
    let emb_off = 24;
    let pcm_off = emb_off + trill_wasm::SPK_EMB_DIM * 4;
    let n_pcm = num_frames * HOP_LEN;
    let emb: Vec<f32> = raw[emb_off..pcm_off]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let inp_pcm: Vec<f32> = raw[pcm_off..pcm_off + n_pcm * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ref_out: Vec<f32> = raw[pcm_off + n_pcm * 4..pcm_off + 2 * n_pcm * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    engine.reset();
    assert!(engine.set_speaker_embedding(&emb));
    let mut out_enr = vec![0.0f32; n_pcm];
    for t in 0..num_frames {
        in_frame.copy_from_slice(&inp_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out_enr[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }
    let err_enr = max_abs_err(&out_enr, &ref_out);
    println!("SFLT v6 M2 (enrolled) max abs error vs PyTorch: {err_enr:.3e}");
    assert!(err_enr < 1e-4, "M2 enrolled parity failed: {err_enr}");
}

#[test]
fn test_m2_enrollment_input_validation_guards() {
    let m2_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/trill_v6_m2.sflt");
    let spk_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/trill_spkenc.sflt");
    assert!(m2_path.exists() && spk_path.exists());

    // 1. NsEngine must reject NaN, Inf, zero-norm, and wrong-length embeddings without poisoning audio.
    let mut engine = NsEngine::from_weights_bytes(&fs::read(&m2_path).unwrap()).unwrap();
    let mut nan_emb = [0.0f32; trill_wasm::SPK_EMB_DIM];
    nan_emb[0] = f32::NAN;
    nan_emb[1] = 1.0;
    assert!(!engine.set_speaker_embedding(&nan_emb), "must reject NaN embedding");

    let mut inf_emb = [0.0f32; trill_wasm::SPK_EMB_DIM];
    inf_emb[0] = f32::INFINITY;
    assert!(!engine.set_speaker_embedding(&inf_emb), "must reject Inf embedding");

    let zero_emb = [0.0f32; trill_wasm::SPK_EMB_DIM];
    assert!(!engine.set_speaker_embedding(&zero_emb), "must reject zero-norm embedding");

    assert!(!engine.set_speaker_embedding(&[1.0f32; 16]), "must reject wrong-length embedding");

    // Process frames after rejected embeddings: output must remain completely finite.
    let mut in_frame = [0.0f32; HOP_LEN];
    for i in 0..HOP_LEN {
        in_frame[i] = 0.15 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 48000.0).sin();
    }
    let mut out_frame = [0.0f32; HOP_LEN];
    for _ in 0..8 {
        engine.process_frame(&in_frame, &mut out_frame);
        assert!(out_frame.iter().all(|v| v.is_finite()), "audio poisoned after invalid embedding");
    }

    // 1b. WASM FFI null-ptr or zero-len replacement must clear prior speaker conditioning (no stale speaker).
    let weights_bytes = fs::read(&m2_path).unwrap();
    let ptr = trill_wasm::wasm_api::ns_create(weights_bytes.as_ptr(), weights_bytes.len());
    assert!(!ptr.is_null());
    let mut valid_emb = [0.0f32; trill_wasm::SPK_EMB_DIM];
    valid_emb[0] = 1.0;

    // Baseline general-mode output
    let mut gen_out = [0.0f32; HOP_LEN];
    for _ in 0..6 {
        trill_wasm::wasm_api::ns_process_frame(ptr, in_frame.as_ptr(), gen_out.as_mut_ptr());
    }

    // Activate speaker, then attempt null-ptr replacement -> must return 0 AND revert to general mode.
    assert_eq!(trill_wasm::wasm_api::ns_set_speaker_embedding(ptr, valid_emb.as_ptr(), valid_emb.len()), 1);
    assert_eq!(trill_wasm::wasm_api::ns_set_speaker_embedding(ptr, std::ptr::null(), valid_emb.len()), 0);
    trill_wasm::wasm_api::ns_reset(ptr);
    let mut after_null_out = [0.0f32; HOP_LEN];
    for _ in 0..6 {
        trill_wasm::wasm_api::ns_process_frame(ptr, in_frame.as_ptr(), after_null_out.as_mut_ptr());
    }
    assert_eq!(max_abs_err(&gen_out, &after_null_out), 0.0, "null-ptr replacement retained stale speaker");

    // Activate speaker, then attempt zero-len replacement -> must return 0 AND revert to general mode.
    assert_eq!(trill_wasm::wasm_api::ns_set_speaker_embedding(ptr, valid_emb.as_ptr(), valid_emb.len()), 1);
    assert_eq!(trill_wasm::wasm_api::ns_set_speaker_embedding(ptr, valid_emb.as_ptr(), 0), 0);
    trill_wasm::wasm_api::ns_reset(ptr);
    let mut after_zero_out = [0.0f32; HOP_LEN];
    for _ in 0..6 {
        trill_wasm::wasm_api::ns_process_frame(ptr, in_frame.as_ptr(), after_zero_out.as_mut_ptr());
    }
    assert_eq!(max_abs_err(&gen_out, &after_zero_out), 0.0, "zero-len replacement retained stale speaker");
    trill_wasm::wasm_api::ns_destroy(ptr);

    // 2. SpkEncoder must reject silence, too-short audio, and non-finite PCM.
    let mut enc = trill_wasm::SpkEncoder::from_weights_bytes(&fs::read(&spk_path).unwrap()).unwrap();
    let mut out_emb = [0.0f32; trill_wasm::SPK_EMB_DIM];

    let sr = trill_wasm::SAMPLE_RATE;
    let silence_1s = vec![0.0f32; sr];
    assert!(!enc.enroll_pcm(&silence_1s, &mut out_emb), "must reject 1s silence");

    let mut nan_pcm = vec![0.05f32; sr];
    nan_pcm[100] = f32::NAN;
    assert!(!enc.enroll_pcm(&nan_pcm, &mut out_emb), "must reject NaN PCM");

    let short_pcm = vec![0.1f32; 4800]; // 0.1s
    assert!(!enc.enroll_pcm(&short_pcm, &mut out_emb), "must reject <0.5s audio");

    // Valid voiced signal (>=1s) must succeed and return finite unit vector.
    let mut voiced = vec![0.0f32; sr];
    for i in 0..sr {
        let t = i as f32 / sr as f32;
        voiced[i] = 0.12 * (2.0 * std::f32::consts::PI * 160.0 * t).sin()
            + 0.06 * (2.0 * std::f32::consts::PI * 320.0 * t).sin();
    }
    assert!(enc.enroll_pcm(&voiced, &mut out_emb), "must accept valid speech-like PCM");
    assert!(out_emb.iter().all(|v| v.is_finite()));
    let norm: f32 = out_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
}

#[test]
fn test_golden_parity_m3_bwe_declip() {
    let m3_weights_path = Path::new("/tmp/ns-golden-m3/model_v6_m3.sflt");
    let gen_golden_path = Path::new("/tmp/ns-golden-m3/golden_m3_general.bin");
    let enr_golden_path = Path::new("/tmp/ns-golden-m3/golden_m3_enrolled.bin");
    if !m3_weights_path.exists() || !gen_golden_path.exists() || !enr_golden_path.exists() {
        println!("skipping M3 golden parity: /tmp/ns-golden-m3 fixtures not present");
        return;
    }
    let weights = fs::read(m3_weights_path).expect("read m3 weights");
    let mut engine = NsEngine::from_weights_bytes(&weights).expect("create m3 engine");

    // 1. General mode (BWE + Declip active, no speaker embedding)
    let g_gen = load_golden(gen_golden_path);
    let mut out = vec![0.0f32; g_gen.num_frames * HOP_LEN];
    let mut in_frame = [0.0f32; HOP_LEN];
    let mut out_frame = [0.0f32; HOP_LEN];
    for t in 0..g_gen.num_frames {
        in_frame.copy_from_slice(&g_gen.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }
    let err_gen = max_abs_err(&out, &g_gen.out_pcm);
    println!("SFLT v6 M3 (general) max abs error vs PyTorch: {err_gen:.3e}");
    assert!(err_gen < 1e-4, "M3 general parity failed: {err_gen}");

    // Verify reset() restores exact bit-identical output (all Declip/BWE/PRNG state cleared)
    engine.reset();
    let mut out2 = vec![0.0f32; g_gen.num_frames * HOP_LEN];
    for t in 0..g_gen.num_frames {
        in_frame.copy_from_slice(&g_gen.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out2[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }
    assert_eq!(max_abs_err(&out, &out2), 0.0, "M3 reset() did not restore exact state");

    // 2. Enrolled mode (M3 BWE+Declip + M2 Speaker FiLM active simultaneously)
    let raw = fs::read(enr_golden_path).expect("read golden_m3_enrolled");
    assert_eq!(&raw[0..4], b"ERGV");
    let num_frames = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(raw[20..24].try_into().unwrap());
    assert_eq!(flags, 1, "expected speaker embedding flag in golden_m3_enrolled");
    let emb_off = 24;
    let pcm_off = emb_off + trill_wasm::SPK_EMB_DIM * 4;
    let n_pcm = num_frames * HOP_LEN;
    let emb: Vec<f32> = raw[emb_off..pcm_off]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let inp_pcm: Vec<f32> = raw[pcm_off..pcm_off + n_pcm * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ref_out: Vec<f32> = raw[pcm_off + n_pcm * 4..pcm_off + 2 * n_pcm * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    engine.reset();
    assert!(engine.set_speaker_embedding(&emb));
    let mut out_enr = vec![0.0f32; n_pcm];
    for t in 0..num_frames {
        in_frame.copy_from_slice(&inp_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
        engine.process_frame(&in_frame, &mut out_frame);
        out_enr[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
    }
    let err_enr = max_abs_err(&out_enr, &ref_out);
    println!("SFLT v6 M3 (enrolled) max abs error vs PyTorch: {err_enr:.3e}");
    assert!(err_enr < 1e-4, "M3 enrolled parity failed: {err_enr}");

    // 3. Optional active 8 kHz / 16 kHz / combined BWE golden vectors (exercises active HF synthesis)
    for (label, fname) in [
        ("active 8k BWE", "golden_m3_bwe8k.bin"),
        ("active 16k BWE", "golden_m3_bwe16k.bin"),
        ("combined 8k+clip", "golden_m3_comb.bin"),
    ] {
        let p = Path::new("/tmp/ns-golden-m3").join(fname);
        if p.exists() {
            let g = load_golden(&p);
            engine.reset();
            engine.clear_speaker_embedding();
            let mut out_g = vec![0.0f32; g.num_frames * HOP_LEN];
            for t in 0..g.num_frames {
                in_frame.copy_from_slice(&g.input_pcm[t * HOP_LEN..(t + 1) * HOP_LEN]);
                engine.process_frame(&in_frame, &mut out_frame);
                out_g[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_frame);
            }
            let err_g = max_abs_err(&out_g, &g.out_pcm);
            println!("SFLT v6 M3 ({label}) max abs error vs PyTorch: {err_g:.3e}");
            assert!(err_g < 1e-4, "M3 {label} parity failed: {err_g}");
        }
    }

    // 4. NaN PCM injection must NOT persistently poison M3 state across subsequent valid frames!
    engine.reset();
    let mut nan_frame = [0.05f32; HOP_LEN];
    nan_frame[42] = f32::NAN;
    engine.process_frame(&nan_frame, &mut out_frame);
    assert!(out_frame.iter().all(|v| v.is_finite()), "NaN PCM poisoned immediate frame");
    let valid_frame = [0.05f32; HOP_LEN];
    for t in 0..100 {
        engine.process_frame(&valid_frame, &mut out_frame);
        assert!(
            out_frame.iter().all(|v| v.is_finite()),
            "NaN PCM persistently poisoned M3 state at valid frame {t}"
        );
    }
}

#[test]
fn test_golden_parity_m4_aec() {
    let m4_weights_path = Path::new("/tmp/ns-golden-m4/model_v6_m4.sflt");
    if !m4_weights_path.exists() {
        println!("skipping M4 golden parity: /tmp/ns-golden-m4/model_v6_m4.sflt not present");
        return;
    }
    let m4_bytes = fs::read(m4_weights_path).expect("read m4 weights");
    let mut engine = NsEngine::from_weights_bytes(&m4_bytes).expect("create m4 engine");
    assert!(engine.has_aec(), "M4 engine must report has_aec() == true");

    // 1. Single-mic legacy `process_frame` must be BIT-EXACT (0.0) with shipping M3.1!
    let m3_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/trill_v6_m3.sflt");
    let mut m3_engine =
        NsEngine::from_weights_bytes(&fs::read(&m3_path).expect("read m3")).expect("create m3");
    assert!(!m3_engine.has_aec(), "M3 engine must report has_aec() == false");
    let mut in_frame = [0.0f32; HOP_LEN];
    let mut out_m4 = [0.0f32; HOP_LEN];
    let mut out_m3 = [0.0f32; HOP_LEN];
    for t in 0..32 {
        for i in 0..HOP_LEN {
            let n = (t * HOP_LEN + i) as f32 / 48000.0;
            in_frame[i] = 0.18 * (2.0 * std::f32::consts::PI * 210.0 * n).sin()
                + 0.05 * (2.0 * std::f32::consts::PI * 840.0 * n).cos();
        }
        engine.process_frame(&in_frame, &mut out_m4);
        m3_engine.process_frame(&in_frame, &mut out_m3);
        assert!(out_m4.iter().all(|v| v.is_finite()));
        assert_eq!(
            max_abs_err(&out_m4, &out_m3),
            0.0,
            "M4 single-mic process_frame drifted from M3.1 at hop {t}"
        );
    }
    println!("SFLT v6 M4 single-mic legacy parity vs M3.1: 0.000e0 (bit-exact)");

    // 2. Paired AEGV golden vectors (silent render, active nonlinear far-end, severe nonlinear double-talk)
    for (label, fname) in [
        ("silent render bypass", "golden_m4_silent_render.bin"),
        ("active nonlinear far-end", "golden_m4_active_far.bin"),
        ("severe nonlinear double-talk", "golden_m4_dt_jump.bin"),
    ] {
        let p = Path::new("/tmp/ns-golden-m4").join(fname);
        assert!(p.exists(), "missing M4 golden vector: {}", p.display());
        let raw = fs::read(&p).expect("read aegv");
        assert_eq!(&raw[0..4], b"AEGV");
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        assert_eq!(version, 6);
        let num_frames = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let hop_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        assert_eq!(hop_len, HOP_LEN);
        let n_pcm = num_frames * HOP_LEN;
        let read_vec = |byte_off: usize| -> Vec<f32> {
            raw[byte_off..byte_off + n_pcm * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mic = read_vec(24);
        let far = read_vec(24 + n_pcm * 4);
        let ref_out = read_vec(24 + 2 * n_pcm * 4);

        engine.reset();
        let mut out = vec![0.0f32; n_pcm];
        let mut mic_f = [0.0f32; HOP_LEN];
        let mut far_f = [0.0f32; HOP_LEN];
        let mut out_f = [0.0f32; HOP_LEN];
        for t in 0..num_frames {
            mic_f.copy_from_slice(&mic[t * HOP_LEN..(t + 1) * HOP_LEN]);
            far_f.copy_from_slice(&far[t * HOP_LEN..(t + 1) * HOP_LEN]);
            engine.process_frame_aec(&mic_f, &far_f, &mut out_f);
            assert!(out_f.iter().all(|v| v.is_finite()), "Non-finite output on M4 {label} frame {t}");
            out[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_f);
        }
        let err = max_abs_err(&out, &ref_out);
        println!("SFLT v6 M4 ({label}) max abs error vs PyTorch: {err:.3e}");
        assert!(err < 1e-4, "M4 {label} parity failed: {err}");

        // Verify reset() restores exact bit-identical AEC output
        engine.reset();
        let mut out2 = vec![0.0f32; n_pcm];
        for t in 0..num_frames {
            mic_f.copy_from_slice(&mic[t * HOP_LEN..(t + 1) * HOP_LEN]);
            far_f.copy_from_slice(&far[t * HOP_LEN..(t + 1) * HOP_LEN]);
            engine.process_frame_aec(&mic_f, &far_f, &mut out_f);
            out2[t * HOP_LEN..(t + 1) * HOP_LEN].copy_from_slice(&out_f);
        }
        assert_eq!(max_abs_err(&out, &out2), 0.0, "M4 reset() not bit-identical on {label}");
    }

    // 3. Active NaN / Inf / extreme-finite injection on process_frame_aec
    engine.reset();
    let mut mic_f = [0.05f32; HOP_LEN];
    let mut far_f = [0.04f32; HOP_LEN];
    let mut out_f = [0.0f32; HOP_LEN];
    for _ in 0..20 {
        engine.process_frame_aec(&mic_f, &far_f, &mut out_f);
    }
    mic_f[5] = f32::NAN;
    mic_f[6] = f32::INFINITY;
    far_f[7] = f32::NEG_INFINITY;
    far_f[8] = 1e30;
    engine.process_frame_aec(&mic_f, &far_f, &mut out_f);
    assert!(out_f.iter().all(|v| v.is_finite()), "NaN/Inf poisoned immediate AEC frame");
    mic_f.fill(0.05);
    far_f.fill(0.04);
    for t in 0..100 {
        engine.process_frame_aec(&mic_f, &far_f, &mut out_f);
        assert!(out_f.iter().all(|v| v.is_finite()), "NaN/Inf poisoned AEC frame {t}");
    }
}
