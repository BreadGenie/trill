//! Deterministic Stage 1 DSP probes for Trill M4 Stage A (Linear PBFDAF + Coarse Delay Estimator).

use trill_wasm::aec::LinearAec;
use trill_wasm::engine::HOP_LEN;
use trill_wasm::fft::RealFft960;

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 32) as u32) as f32 / (u32::MAX as f32);
        u * 2.0 - 1.0
    }
}

fn gen_white(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..n).map(|_| rng.next_f32() * scale).collect()
}

/// Speech-like modulated harmonic + formant excitation (stationary & non-stationary voiced bursts).
fn gen_speech_like(n: usize, seed: u64, base_f0: f32) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    let mut out = vec![0.0f32; n];
    let mut phase = 0.0f32;
    let mut lp = 0.0f32;
    for i in 0..n {
        let t = i as f32 / 48000.0;
        let f0 = base_f0 + 25.0 * (2.0 * std::f32::consts::PI * 1.4 * t).sin();
        phase += 2.0 * std::f32::consts::PI * f0 / 48000.0;
        // Syllable envelope with pauses
        let syl = (2.0 * std::f32::consts::PI * 2.1 * t).sin();
        let env = if syl > -0.25 { (syl + 0.25).powf(0.8) } else { 0.0 };
        let mut s = 0.0f32;
        for h in 1..=16 {
            let hf = h as f32;
            s += (1.0 / hf.powf(0.75)) * (hf * phase).sin();
        }
        let nse = rng.next_f32() * 0.25;
        lp = 0.7 * lp + 0.3 * (s * 0.14 + nse);
        out[i] = lp * env * 0.45;
    }
    out
}

fn convolve_fir(x: &[f32], ir: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    for n in 0..x.len() {
        let k_max = ir.len().min(n + 1);
        let mut acc = 0.0f64;
        for k in 0..k_max {
            acc += (x[n - k] as f64) * (ir[k] as f64);
        }
        y[n] = acc as f32;
    }
    y
}

fn make_room_ir(delay_samples: usize, tail_samples: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    let len = delay_samples + tail_samples;
    let mut ir = vec![0.0f32; len];
    if delay_samples < len {
        ir[delay_samples] = 0.65;
    }
    for i in 1..tail_samples {
        let decay = (-4.5 * (i as f32) / (tail_samples as f32)).exp();
        ir[delay_samples + i] = rng.next_f32() * 0.12 * decay;
    }
    ir
}

fn rms(x: &[f32]) -> f64 {
    let s: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (s / (x.len().max(1) as f64)).sqrt()
}

fn erle_db(mic: &[f32], err: &[f32]) -> f64 {
    let em: f64 = mic.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let ee: f64 = err.iter().map(|&v| (v as f64) * (v as f64)).sum();
    10.0 * ((em + 1e-18) / (ee + 1e-18)).log10()
}

#[test]
fn probe_01_fft_convolution_matches_direct_fir() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    // Multi-partition random FIR spanning 6 partitions (2,880 samples)
    let ir = gen_white(6 * HOP_LEN, 101, 0.08);
    aec.load_main_ir_for_test(&ir, &mut fft);

    let x = gen_white(20 * HOP_LEN, 202, 0.3);
    let y_ref = convolve_fir(&x, &ir);
    let mut y_fft = Vec::with_capacity(x.len());
    for chunk in x.chunks_exact(HOP_LEN) {
        let arr: &[f32; HOP_LEN] = chunk.try_into().unwrap();
        y_fft.extend_from_slice(&aec.filter_only_for_test(arr, &mut fft));
    }

    let diff: Vec<f32> = y_ref.iter().zip(&y_fft).map(|(a, b)| a - b).collect();
    let rel_err = rms(&diff) / (rms(&y_ref) + 1e-12);
    println!("Probe 1 FIR rel RMS err = {rel_err:.3e}");
    assert!(rel_err <= 1e-5, "FFT conv mismatch: rel_err={rel_err}");
}

#[test]
fn probe_02_impulse_delays_across_partition_boundaries() {
    for delay in [0usize, 1, 479, 480, 481, 959, 960, 961, 2400] {
        let mut aec = LinearAec::new();
        let mut fft = RealFft960::new();
        let mut ir = vec![0.0f32; delay + 1];
        ir[delay] = 1.0;
        aec.load_main_ir_for_test(&ir, &mut fft);

        let n = 10 * HOP_LEN;
        let mut x = vec![0.0f32; n];
        x[123] = 1.0;
        let mut y = Vec::with_capacity(n);
        for chunk in x.chunks_exact(HOP_LEN) {
            let arr: &[f32; HOP_LEN] = chunk.try_into().unwrap();
            y.extend_from_slice(&aec.filter_only_for_test(arr, &mut fft));
        }

        let (peak_idx, &peak_val) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap();
        assert_eq!(peak_idx, 123 + delay, "Wrong peak index for delay {delay}");
        assert!((peak_val - 1.0).abs() < 1e-5, "Wrong peak val {peak_val} for delay {delay}");
    }
    println!("Probe 2 partition boundary delays (0,1,479,480,481,959,960,961,2400): PASS");
}

#[test]
fn probe_03_white_noise_stationary_linear_erle() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 300; // 3.0s
    let far = gen_white(n_hops * HOP_LEN, 303, 0.25);
    let ir = make_room_ir(720, 2400, 304); // 15 ms delay + 50 ms tail
    let mic = convolve_fir(&far, &ir);

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }

    // Steady-state last 1.0s
    let s0 = 200 * HOP_LEN;
    let erle = erle_db(&mic[s0..], &errs[s0..]);
    println!("Probe 3 white noise linear ERLE = {erle:.2} dB (delay_hops={})", aec.delay_hops());
    assert!(erle >= 35.0, "White noise ERLE too low: {erle:.2} dB");
}

#[test]
fn probe_04_speech_stationary_linear_erle() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 400; // 4.0s
    let far = gen_speech_like(n_hops * HOP_LEN, 404, 140.0);
    let ir = make_room_ir(960, 2400, 405); // 20 ms delay + 50 ms tail
    let mic = convolve_fir(&far, &ir);

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }

    let s0 = 250 * HOP_LEN;
    let erle = erle_db(&mic[s0..], &errs[s0..]);
    println!("Probe 4 speech linear ERLE = {erle:.2} dB (delay_hops={})", aec.delay_hops());
    assert!(erle >= 22.0, "Speech ERLE too low: {erle:.2} dB");
}

#[test]
fn probe_05_delay_sweep_0_to_400ms() {
    let n_hops = 350; // 3.5s
    let far = gen_speech_like(n_hops * HOP_LEN, 505, 165.0);
    for delay_ms in [0usize, 80, 180, 300, 380] {
        let mut aec = LinearAec::new();
        let mut fft = RealFft960::new();
        let delay_samples = delay_ms * 48;
        let ir = make_room_ir(delay_samples, 1920, 506 + delay_ms as u64);
        let mic = convolve_fir(&far, &ir);

        let mut errs = Vec::with_capacity(mic.len());
        let mut switches = 0usize;
        let mut prev_d = 0usize;
        let mut first_lock_h = 999usize;
        for h in 0..n_hops {
            let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
            let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
            let out = aec.process_hop(m, Some(f), &mut fft);
            if out.delay_hops != prev_d {
                if first_lock_h == 999 {
                    first_lock_h = h;
                }
                if h > 50 {
                    switches += 1;
                }
                prev_d = out.delay_hops;
            }
            errs.extend_from_slice(&out.lin_err);
        }

        let s0 = 220 * HOP_LEN;
        let erle = erle_db(&mic[s0..], &errs[s0..]);
        println!(
            "Probe 5 delay={delay_ms:3}ms -> est_delay_hops={}, first_lock_h={first_lock_h}, switches_after_0.5s={switches}, ERLE={erle:.2} dB",
            aec.delay_hops()
        );
        assert!(erle >= 20.0, "Delay {delay_ms}ms failed ERLE: {erle:.2} dB");
        assert!(switches <= 1, "Unstable delay switching ({switches}) at {delay_ms}ms");
    }
}

#[test]
fn probe_06_double_talk_stability_and_near_end_preservation() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 500; // 5.0s: 0-2s far-only converge, 2-4s double-talk, 4-5s far-only check
    let far = gen_speech_like(n_hops * HOP_LEN, 601, 130.0);
    let near = gen_speech_like(n_hops * HOP_LEN, 602, 215.0);
    let ir = make_room_ir(960, 1920, 603);
    let echo = convolve_fir(&far, &ir);

    let mut mic = echo.clone();
    let dt_start = 200 * HOP_LEN;
    let dt_end = 400 * HOP_LEN;
    for i in dt_start..dt_end {
        mic[i] += near[i];
    }

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }
    let near_rms = rms(&near[dt_start..dt_end]);
    let err_dt_rms = rms(&errs[dt_start..dt_end]);
    let gain_db = 20.0 * ((err_dt_rms + 1e-12) / (near_rms + 1e-12)).log10();
    // Measure near-end correlation / SI-SDR during double-talk
    let dot: f64 = near[dt_start..dt_end]
        .iter()
        .zip(&errs[dt_start..dt_end])
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let ne: f64 = near[dt_start..dt_end].iter().map(|&a| (a as f64) * (a as f64)).sum();
    let alpha = dot / (ne + 1e-12);
    let target_e = alpha * alpha * ne;
    let noise_e: f64 = near[dt_start..dt_end]
        .iter()
        .zip(&errs[dt_start..dt_end])
        .map(|(&a, &b)| {
            let d = (b as f64) - alpha * (a as f64);
            d * d
        })
        .sum();
    let dt_sisdr = 10.0 * ((target_e + 1e-12) / (noise_e + 1e-12)).log10();
    let post_dt_erle = erle_db(&mic[420 * HOP_LEN..], &errs[420 * HOP_LEN..]);
    println!(
        "Probe 6 double-talk: gain_err={gain_db:+.2} dB, DT SI-SDR={dt_sisdr:.2} dB, post-DT ERLE={post_dt_erle:.2} dB"
    );
    assert!(gain_db >= -1.0 && gain_db <= 1.5, "Near-end gain distorted during DT: {gain_db:+.2} dB");
    assert!(dt_sisdr >= 12.0, "Double-talk SI-SDR degraded: {dt_sisdr:.2} dB");
    assert!(post_dt_erle >= 18.0, "Filter diverged after double-talk: post-DT ERLE={post_dt_erle:.2} dB");
}

#[test]
fn probe_07_sudden_delay_and_path_change_recovery() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 500; // 0-2.0s path A (40ms), 2.0-5.0s path B (220ms)
    let far = gen_speech_like(n_hops * HOP_LEN, 701, 150.0);
    let ir_a = make_room_ir(40 * 48, 1440, 702);
    let ir_b = make_room_ir(220 * 48, 1440, 703);
    let mic_a = convolve_fir(&far, &ir_a);
    let mic_b = convolve_fir(&far, &ir_b);

    let split = 200 * HOP_LEN;
    let mut mic = Vec::with_capacity(far.len());
    mic.extend_from_slice(&mic_a[..split]);
    mic.extend_from_slice(&mic_b[split..]);

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }

    // Must recover >= 20 dB ERLE within 2 seconds (by 4.0s -> measure 4.0..5.0s)
    let rec_erle = erle_db(&mic[400 * HOP_LEN..], &errs[400 * HOP_LEN..]);
    println!(
        "Probe 7 path-change 40ms->220ms recovery ERLE (at +2.0s) = {rec_erle:.2} dB (est_delay={} hops)",
        aec.delay_hops()
    );
    assert!(rec_erle >= 20.0, "Path-change recovery ERLE too low: {rec_erle:.2} dB");
}

#[test]
fn probe_08_nonlinear_clipped_echo_stability() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 300;
    let far = gen_speech_like(n_hops * HOP_LEN, 801, 145.0);
    // Hard-clip speaker before room IR
    let far_clip: Vec<f32> = far.iter().map(|&v| v.clamp(-0.08, 0.08) * 2.5).collect();
    let ir = make_room_ir(60 * 48, 1920, 802);
    let mic = convolve_fir(&far_clip, &ir);

    let mut errs = Vec::with_capacity(mic.len());
    let mut max_abs = 0.0f32;
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        for &v in &out.lin_err {
            assert!(v.is_finite(), "Non-finite output on nonlinear clipped echo");
            max_abs = max_abs.max(v.abs());
        }
        errs.extend_from_slice(&out.lin_err);
    }
    let erle = erle_db(&mic[180 * HOP_LEN..], &errs[180 * HOP_LEN..]);
    println!("Probe 8 nonlinear clipped echo: linear ERLE = {erle:.2} dB, max_abs = {max_abs:.3}");
    assert!(erle >= 6.0, "Linear AEC failed to cancel linear part of clipped echo: {erle:.2} dB");
    assert!(max_abs < 2.0, "Unbounded output on clipped echo: {max_abs}");
}

#[test]
fn probe_09_bypass_silent_render_nan_inf_and_reset_determinism() {
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let mic = gen_speech_like(20 * HOP_LEN, 901, 170.0);
    let zeros = [0.0f32; HOP_LEN];

    // 1. Legacy None and from-reset zero render must both be bit-exact identity!
    for h in 0..20 {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out_none = aec.process_hop(m, None, &mut fft);
        let out_zero = aec.process_hop(m, Some(&zeros), &mut fft);
        assert_eq!(out_none.lin_err, *m);
        assert_eq!(out_zero.lin_err, *m);
        assert!(!out_zero.far_active);
    }

    // 2. NaN / Inf / extreme-finite / subnormal injection DURING ACTIVE ADAPTATION
    //    followed by 100 valid frames must remain finite and recover cleanly!
    let valid_far = gen_white(220 * HOP_LEN, 902, 0.25);
    let ir_active = make_room_ir(480, 960, 903);
    let valid_mic = convolve_fir(&valid_far, &ir_active);
    // Warm up active filter for 80 hops so weights are nonzero
    for h in 0..80 {
        let m: &[f32; HOP_LEN] = valid_mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = valid_far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let _ = aec.process_hop(m, Some(f), &mut fft);
    }
    // Inject corruptions on an active frame
    let mut bad_mic: [f32; HOP_LEN] = valid_mic[80 * HOP_LEN..81 * HOP_LEN].try_into().unwrap();
    let mut bad_far: [f32; HOP_LEN] = valid_far[80 * HOP_LEN..81 * HOP_LEN].try_into().unwrap();
    bad_mic[7] = f32::NAN;
    bad_mic[8] = f32::INFINITY;
    bad_mic[9] = 1e30;
    bad_mic[10] = 1e-40; // subnormal
    bad_far[13] = f32::NEG_INFINITY;
    bad_far[14] = f32::NAN;
    bad_far[15] = -1e30;
    bad_far[16] = f32::MIN_POSITIVE * 0.1; // subnormal
    let out_bad = aec.process_hop(&bad_mic, Some(&bad_far), &mut fft);
    for &v in &out_bad.lin_err {
        assert!(v.is_finite(), "Non-finite on active injection frame");
    }
    let mut rec_errs = Vec::new();
    for h in 81..220 {
        let m: &[f32; HOP_LEN] = valid_mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = valid_far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        for &v in &out.lin_err {
            assert!(v.is_finite(), "Non-finite after active NaN/Inf/extreme recovery at hop {h}");
        }
        rec_errs.extend_from_slice(&out.lin_err);
    }
    let post_corrupt_erle = erle_db(&valid_mic[180 * HOP_LEN..220 * HOP_LEN], &rec_errs[99 * HOP_LEN..]);
    assert!(
        post_corrupt_erle >= 20.0,
        "Active filter failed to maintain/recover ERLE after corruption: {post_corrupt_erle:.2} dB"
    );

    // 3. Reset determinism: two replays after reset() must be bit-identical!
    aec.reset();
    let mut run1 = Vec::new();
    for h in 0..40 {
        let m: &[f32; HOP_LEN] = valid_mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = valid_far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        run1.extend_from_slice(&aec.process_hop(m, Some(f), &mut fft).lin_err);
    }
    aec.reset();
    let mut run2 = Vec::new();
    for h in 0..40 {
        let m: &[f32; HOP_LEN] = valid_mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = valid_far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        run2.extend_from_slice(&aec.process_hop(m, Some(f), &mut fft).lin_err);
    }
    assert_eq!(run1, run2, "reset() was not bit-identical");
    println!("Probe 9 bypass, silent-render, NaN/Inf recovery, reset determinism: PASS");
}

#[test]
fn probe_10_clock_drift_50ppm_stability() {
    // Simulate +50 ppm microphone-vs-speaker clock drift over 10 seconds (24 samples drift total).
    // PBFDAF with 10 ms leading margin must track fractional sample drift smoothly without blowing up.
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 1000; // 10.0s
    let total = n_hops * HOP_LEN + 64;
    let far = gen_speech_like(total, 1001, 155.0);
    let ir = make_room_ir(80 * 48, 1440, 1002); // 80 ms delay + 30 ms tail
    let echo_base = convolve_fir(&far, &ir);

    // Linearly resample echo_base by (1 + 50e-6) to simulate +50 ppm sample-rate mismatch
    let drift_rate = 1.0f64 + 50e-6;
    let mut mic = vec![0.0f32; n_hops * HOP_LEN];
    for i in 0..mic.len() {
        let pos = (i as f64) * drift_rate;
        let idx = pos as usize;
        let frac = (pos - idx as f64) as f32;
        if idx + 1 < echo_base.len() {
            mic[i] = echo_base[idx] * (1.0 - frac) + echo_base[idx + 1] * frac;
        }
    }

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }

    let erle_mid = erle_db(&mic[400 * HOP_LEN..600 * HOP_LEN], &errs[400 * HOP_LEN..600 * HOP_LEN]);
    let erle_end = erle_db(&mic[800 * HOP_LEN..], &errs[800 * HOP_LEN..]);
    println!(
        "Probe 10 +50ppm clock drift (10s): mid ERLE={erle_mid:.2} dB, end ERLE={erle_end:.2} dB (delay_hops={})",
        aec.delay_hops()
    );
    assert!(erle_mid >= 15.0 && erle_end >= 15.0, "Clock drift degraded ERLE: mid={erle_mid:.2}, end={erle_end:.2}");
}

#[test]
fn probe_11_loud_gain_jump_delay_reacquisition_regression() {
    // Regression for loud replacement echo outside original tail:
    // 0-4s: 40 ms delay, gain 0.04 -> 4-9s: 350 ms delay, gain 0.80 (20x louder).
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 900; // 9.0s
    let far = gen_white(n_hops * HOP_LEN, 1101, 0.25);

    let mut ir_a = vec![0.0f32; 40 * 48 + 480];
    ir_a[40 * 48] = 0.04;
    let mut ir_b = vec![0.0f32; 350 * 48 + 480];
    ir_b[350 * 48] = 0.80;

    let mic_a = convolve_fir(&far, &ir_a);
    let mic_b = convolve_fir(&far, &ir_b);
    let split = 400 * HOP_LEN;
    let mut mic = Vec::with_capacity(far.len());
    mic.extend_from_slice(&mic_a[..split]);
    mic.extend_from_slice(&mic_b[split..]);

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }

    let final_erle = erle_db(&mic[800 * HOP_LEN..], &errs[800 * HOP_LEN..]);
    println!(
        "Probe 11 loud gain-jump 40ms(0.04)->350ms(0.80): delay_hops={}, final ERLE={final_erle:.2} dB",
        aec.delay_hops()
    );
    assert!(
        (33..=35).contains(&aec.delay_hops()),
        "Failed to reacquire 350ms delay: got {} hops",
        aec.delay_hops()
    );
    assert!(final_erle >= 35.0, "Final ERLE too low after loud delay jump: {final_erle:.2} dB");
}

#[test]
fn probe_12_same_delay_abrupt_path_change_and_gain_jump() {
    // 0-3s: 40 ms IR_A (gain 0.04) -> 3-6s: 40 ms inverted/different IR_B (gain 0.80).
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 600;
    let far = gen_white(n_hops * HOP_LEN, 1201, 0.25);

    let ir_a: Vec<f32> = make_room_ir(40 * 48, 1440, 1202)
        .into_iter()
        .map(|v| v * 0.06)
        .collect();
    let ir_b: Vec<f32> = make_room_ir(40 * 48, 1440, 1203)
        .into_iter()
        .map(|v| -v * 1.1)
        .collect();
    let mic_a = convolve_fir(&far, &ir_a);
    let mic_b = convolve_fir(&far, &ir_b);
    let split = 300 * HOP_LEN;
    let mut mic = Vec::with_capacity(far.len());
    mic.extend_from_slice(&mic_a[..split]);
    mic.extend_from_slice(&mic_b[split..]);

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        errs.extend_from_slice(&out.lin_err);
    }

    let rec_erle = erle_db(&mic[500 * HOP_LEN..], &errs[500 * HOP_LEN..]);
    println!(
        "Probe 12 same-delay abrupt path+gain jump (40ms): delay_hops={}, recovery ERLE={rec_erle:.2} dB",
        aec.delay_hops()
    );
    assert!(rec_erle >= 25.0, "Same-delay path-change recovery too low: {rec_erle:.2} dB");
}

#[test]
fn probe_13_cold_start_dt_and_loud_near_end_transition() {
    // Part A: Cold-start double-talk (near-end present from hop 0..100, then far-only 100..300)
    // Part B: Quiet render + sudden 5x loud near-end onset during active convergence (300..450),
    //         then far-only check (450..550) to verify h_main stayed uncontaminated.
    let mut aec = LinearAec::new();
    let mut fft = RealFft960::new();
    let n_hops = 550;
    let far = gen_speech_like(n_hops * HOP_LEN, 1301, 140.0);
    let near = gen_speech_like(n_hops * HOP_LEN, 1302, 225.0);
    let ir = make_room_ir(60 * 48, 1440, 1303);
    let echo: Vec<f32> = convolve_fir(&far, &ir).into_iter().map(|v| v * 0.35).collect();

    let mut mic = echo.clone();
    // Cold-start DT (0..1.0s)
    for i in 0..(100 * HOP_LEN) {
        mic[i] += near[i];
    }
    // Loud near-end burst (3.0..4.5s) at ~4x echo amplitude
    let loud_s = 300 * HOP_LEN;
    let loud_e = 450 * HOP_LEN;
    for i in loud_s..loud_e {
        mic[i] += near[i] * 1.4;
    }

    let mut errs = Vec::with_capacity(mic.len());
    for h in 0..n_hops {
        let m: &[f32; HOP_LEN] = mic[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let f: &[f32; HOP_LEN] = far[h * HOP_LEN..(h + 1) * HOP_LEN].try_into().unwrap();
        let out = aec.process_hop(m, Some(f), &mut fft);
        for &v in &out.lin_err {
            assert!(v.is_finite());
        }
        errs.extend_from_slice(&out.lin_err);
    }

    let pre_erle = erle_db(&mic[230 * HOP_LEN..300 * HOP_LEN], &errs[230 * HOP_LEN..300 * HOP_LEN]);
    let near_loud: Vec<f32> = near[loud_s..loud_e].iter().map(|&v| v * 1.4).collect();
    let gain_db = 20.0 * ((rms(&errs[loud_s..loud_e]) + 1e-12) / (rms(&near_loud) + 1e-12)).log10();
    let post_erle = erle_db(&mic[470 * HOP_LEN..], &errs[470 * HOP_LEN..]);
    println!(
        "Probe 13 cold-start DT + loud near-end burst: pre-DT ERLE={pre_erle:.2} dB, loud-DT gain_err={gain_db:+.2} dB, post-DT ERLE={post_erle:.2} dB (delay_hops={})",
        aec.delay_hops()
    );
    assert!(gain_db >= -1.0 && gain_db <= 1.5, "Near-end gain distorted on loud burst: {gain_db:+.2} dB");
    assert!(
        post_erle >= pre_erle - 1.0 && post_erle >= 15.0,
        "Filter contaminated by loud near-end onset: pre={pre_erle:.2} dB, post={post_erle:.2} dB"
    );
}
