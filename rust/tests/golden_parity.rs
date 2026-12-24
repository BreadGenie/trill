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
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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
    let weights_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/trill_v6_m1.sflt");
    assert!(
        weights_path.exists(),
        "expected shipped v6 weights at {}",
        weights_path.display()
    );
    let weights = fs::read(&weights_path).expect("failed to read v6 weights");
    let mut engine = NsEngine::from_weights_bytes(&weights).expect("failed to create v6 engine");

    // Hot muffled speech-like input (pitch-modulated harmonic voice bursts, peak ~0.95)
    // triggers positive HF EQ boost in M1.2; without a soft limiter output peaks exceed 1.0.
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
    println!("v6 hot muffled max_out = {max_out:.6}");
    assert!(
        max_out < 0.9995,
        "hot v6 output clipped/exceeded soft-limiter ceiling: max_out={max_out}"
    );
    assert!(
        max_out > 0.5,
        "hot v6 output unexpectedly attenuated: max_out={max_out}"
    );
}
