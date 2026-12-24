use alloc::vec;
use alloc::vec::Vec;

use crate::fft::{RealFft960, FREQ_BINS, N_FFT};
use crate::math::{exp_f32, ln_f32, pow_f32, sigmoid_f32, sqrt_f32, tanh_f32};
use crate::simd::{gru_step, matvec_bias, silu_inplace};
use crate::weights::BweDeclipWeights;

pub const HOP_LEN: usize = 480;
const NB_ERB: usize = 32;
const DF_ORDER: usize = 5;
const DF_LOOKAHEAD: usize = 2;
const WNORM: f32 = 1.0 / (N_FFT as f32);
const TEN_OVER_LN10: f32 = 4.342944819032518;
const INV_LN10: f32 = 0.4342944819032518;

const DECLIP_CH: usize = 16;
const DECLIP_K: usize = 5;
const DECLIP_DILATIONS: [usize; 5] = [1, 2, 4, 8, 16];
const DECLIP_ENV_WIN: usize = 960;
const DECLIP_FLAT_WIN: usize = 6;
const DECLIP_CTX_WIN: usize = 64;
const DECLIP_MAX_DELTA: f32 = 8.0;

const BWE_HID: usize = 64;
const BWE_OUT: usize = 3 + 3 * NB_ERB;
const BWE_MAX_AMP: f32 = 4.0;
const BWE_RMS_WIN: usize = 960;
const PRNG_SEED: u32 = 0x1234_5678;
const SQRT3_F64: f64 = 1.7320508075688772;

/// Fixed-capacity O(1) amortized sliding-window maximum deque (zero heap allocation during streaming).
struct SlidingMax {
    cap: usize,
    win: usize,
    idxs: Vec<u64>,
    vals: Vec<f32>,
    head: usize,
    tail: usize,
    len: usize,
    step: u64,
}

impl SlidingMax {
    fn new(win: usize) -> Self {
        let cap = win + 1;
        Self {
            cap,
            win,
            idxs: vec![0; cap],
            vals: vec![0.0; cap],
            head: 0,
            tail: 0,
            len: 0,
            step: 0,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.len = 0;
        self.step = 0;
    }

    #[inline(always)]
    fn push_and_max(&mut self, val: f32) -> f32 {
        let cur = self.step;
        self.step = cur + 1;
        // Evict entries <= val from back
        while self.len > 0 {
            let back = if self.tail == 0 { self.cap - 1 } else { self.tail - 1 };
            if self.vals[back] <= val {
                self.tail = back;
                self.len -= 1;
            } else {
                break;
            }
        }
        self.idxs[self.tail] = cur;
        self.vals[self.tail] = val;
        self.tail = if self.tail + 1 == self.cap { 0 } else { self.tail + 1 };
        self.len += 1;
        // Evict entries outside [cur - win + 1, cur] from front
        while self.len > 0 && cur >= self.idxs[self.head] + (self.win as u64) {
            self.head = if self.head + 1 == self.cap { 0 } else { self.head + 1 };
            self.len -= 1;
        }
        self.vals[self.head]
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn relu_f32(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// SIMD-accelerated `dst[t] += s * src[t]` over `len = 480` (multiple of 4).
#[inline]
fn axpy_480(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let vs = f32x4_splat(scale);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut t = 0usize;
        while t < HOP_LEN {
            let vd = v128_load(dp.add(t) as *const v128);
            let vx = v128_load(sp.add(t) as *const v128);
            v128_store(dp.add(t) as *mut v128, f32x4_add(vd, f32x4_mul(vs, vx)));
            t += 4;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for t in 0..HOP_LEN {
            dst[t] += scale * src[t];
        }
    }
}

/// SIMD-accelerated `dst[t] = max(0, dst[t])` over `len = 480`.
#[inline]
fn relu_inplace_480(dst: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let vz = f32x4_splat(0.0);
        let dp = dst.as_mut_ptr();
        let mut t = 0usize;
        while t < HOP_LEN {
            let v = v128_load(dp.add(t) as *const v128);
            v128_store(dp.add(t) as *mut v128, f32x4_max(v, vz));
            t += 4;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for t in 0..HOP_LEN {
            dst[t] = relu_f32(dst[t]);
        }
    }
}

/// SIMD-accelerated `dst[t] += max(0, tmp[t])` over `len = 480`.
#[inline]
fn add_relu_480(dst: &mut [f32], tmp: &[f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let vz = f32x4_splat(0.0);
        let dp = dst.as_mut_ptr();
        let tp = tmp.as_ptr();
        let mut t = 0usize;
        while t < HOP_LEN {
            let vd = v128_load(dp.add(t) as *const v128);
            let vt = f32x4_max(v128_load(tp.add(t) as *const v128), vz);
            v128_store(dp.add(t) as *mut v128, f32x4_add(vd, vt));
            t += 4;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for t in 0..HOP_LEN {
            dst[t] += relu_f32(tmp[t]);
        }
    }
}

#[inline(always)]
fn splitmix32_noise(sample_idx: u64) -> f32 {
    let mut z = (sample_idx as u32).wrapping_add(PRNG_SEED);
    z = z.wrapping_mul(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^= z >> 16;
    ((z as f64) * (2.0 / 4294967296.0) - 1.0) as f32 * (SQRT3_F64 as f32)
}

fn build_bin_ramp(f_start_hz: f32, f_end_hz: f32) -> [f32; FREQ_BINS] {
    let mut m = [0.0f32; FREQ_BINS];
    let step = 48000.0 / (N_FFT as f32);
    let inv = 1.0 / (f_end_hz - f_start_hz).max(1.0);
    for f in 0..FREQ_BINS {
        let hz = (f as f32) * step;
        m[f] = ((hz - f_start_hz) * inv).clamp(0.0, 1.0);
    }
    m
}

pub struct BweDeclipState {
    // Declip feature state
    prev_x: f32,
    env_max: SlidingMax,
    flat_ring: [f32; DECLIP_FLAT_WIN],
    flat_pos: usize,
    ctx_max: SlidingMax,
    // Declip conv histories (channel-major: [ch][pad])
    in_hist: [f32; 4 * (DECLIP_K - 1)],
    blk_hists: [Vec<f32>; 5],
    // Declip per-hop scratch
    feats: Vec<f32>,    // [4, HOP_LEN]
    envs: [f32; HOP_LEN],
    pconfs: [f32; HOP_LEN],
    in_cat: Vec<f32>,   // [4, 4 + HOP_LEN]
    h_cur: Vec<f32>,    // [16, HOP_LEN]
    h_dw: Vec<f32>,     // [16, HOP_LEN]
    h_pw_tmp: [f32; HOP_LEN],
    blk_cat: Vec<f32>,  // [16, 64 + HOP_LEN] (max pad = 4*16 = 64)
    declip_out: [f32; HOP_LEN],

    // Continuous harmonic exciter + PRNG state
    x2_ring: Vec<f64>,
    x2_sum: f64,
    x2_pos: usize,
    u2_ring: Vec<f64>,
    u2_sum: f64,
    u2_pos: usize,
    prev_harm: [f32; HOP_LEN],
    prev_noise: [f32; HOP_LEN],
    prng_idx: u64,
    harm_hop: [f32; HOP_LEN],
    noise_hop: [f32; HOP_LEN],
    tmp_stft_in: [f32; N_FFT],
    tmp_re: [f32; FREQ_BINS],
    tmp_im: [f32; FREQ_BINS],
    harm_hist_re: Vec<f32>,
    harm_hist_im: Vec<f32>,
    noise_hist_re: Vec<f32>,
    noise_hist_im: Vec<f32>,
    hist_head: usize,

    // BWE head state + scratch
    mask_8k: [f32; FREQ_BINS],
    mask_16k: [f32; FREQ_BINS],
    trim_mask: [f32; FREQ_BINS],
    bwe_gru_h: [f32; BWE_HID],
    bwe_mic_tilt: [f32; NB_ERB],
    bwe_lvl_state: f32,
    bwe_in_vec: [f32; 4 * NB_ERB],
    bwe_h: [f32; BWE_HID],
    bwe_gi: [f32; 3 * BWE_HID],
    bwe_gh: [f32; 3 * BWE_HID],
    bwe_next: [f32; BWE_HID],
    bwe_raw: [f32; BWE_OUT],
}

impl BweDeclipState {
    pub fn new() -> Self {
        let blk_hists = [
            vec![0.0; DECLIP_CH * (DECLIP_K - 1) * DECLIP_DILATIONS[0]],
            vec![0.0; DECLIP_CH * (DECLIP_K - 1) * DECLIP_DILATIONS[1]],
            vec![0.0; DECLIP_CH * (DECLIP_K - 1) * DECLIP_DILATIONS[2]],
            vec![0.0; DECLIP_CH * (DECLIP_K - 1) * DECLIP_DILATIONS[3]],
            vec![0.0; DECLIP_CH * (DECLIP_K - 1) * DECLIP_DILATIONS[4]],
        ];
        let max_pad = (DECLIP_K - 1) * DECLIP_DILATIONS[4];
        Self {
            prev_x: 0.0,
            env_max: SlidingMax::new(DECLIP_ENV_WIN),
            flat_ring: [0.0; DECLIP_FLAT_WIN],
            flat_pos: 0,
            ctx_max: SlidingMax::new(DECLIP_CTX_WIN),
            in_hist: [0.0; 4 * (DECLIP_K - 1)],
            blk_hists,
            feats: vec![0.0; 4 * HOP_LEN],
            envs: [0.0; HOP_LEN],
            pconfs: [0.0; HOP_LEN],
            in_cat: vec![0.0; 4 * ((DECLIP_K - 1) + HOP_LEN)],
            h_cur: vec![0.0; DECLIP_CH * HOP_LEN],
            h_dw: vec![0.0; DECLIP_CH * HOP_LEN],
            h_pw_tmp: [0.0; HOP_LEN],
            blk_cat: vec![0.0; DECLIP_CH * (max_pad + HOP_LEN)],
            declip_out: [0.0; HOP_LEN],
            x2_ring: vec![0.0; BWE_RMS_WIN],
            x2_sum: 0.0,
            x2_pos: 0,
            u2_ring: vec![0.0; BWE_RMS_WIN],
            u2_sum: 0.0,
            u2_pos: 0,
            prev_harm: [0.0; HOP_LEN],
            prev_noise: [0.0; HOP_LEN],
            prng_idx: 0,
            harm_hop: [0.0; HOP_LEN],
            noise_hop: [0.0; HOP_LEN],
            tmp_stft_in: [0.0; N_FFT],
            tmp_re: [0.0; FREQ_BINS],
            tmp_im: [0.0; FREQ_BINS],
            harm_hist_re: vec![0.0; DF_ORDER * FREQ_BINS],
            harm_hist_im: vec![0.0; DF_ORDER * FREQ_BINS],
            noise_hist_re: vec![0.0; DF_ORDER * FREQ_BINS],
            noise_hist_im: vec![0.0; DF_ORDER * FREQ_BINS],
            hist_head: DF_ORDER - 1,
            mask_8k: build_bin_ramp(3350.0, 3850.0),
            mask_16k: build_bin_ramp(7100.0, 7700.0),
            trim_mask: build_bin_ramp(3500.0, 4000.0),
            bwe_gru_h: [0.0; BWE_HID],
            bwe_mic_tilt: [0.0; NB_ERB],
            bwe_lvl_state: 0.0,
            bwe_in_vec: [0.0; 4 * NB_ERB],
            bwe_h: [0.0; BWE_HID],
            bwe_gi: [0.0; 3 * BWE_HID],
            bwe_gh: [0.0; 3 * BWE_HID],
            bwe_next: [0.0; BWE_HID],
            bwe_raw: [0.0; BWE_OUT],
        }
    }

    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.env_max.reset();
        self.flat_ring = [0.0; DECLIP_FLAT_WIN];
        self.flat_pos = 0;
        self.ctx_max.reset();
        self.in_hist = [0.0; 4 * (DECLIP_K - 1)];
        for h in &mut self.blk_hists {
            h.fill(0.0);
        }
        self.x2_ring.fill(0.0);
        self.x2_sum = 0.0;
        self.x2_pos = 0;
        self.u2_ring.fill(0.0);
        self.u2_sum = 0.0;
        self.u2_pos = 0;
        self.prev_harm = [0.0; HOP_LEN];
        self.prev_noise = [0.0; HOP_LEN];
        self.prng_idx = 0;
        self.harm_hist_re.fill(0.0);
        self.harm_hist_im.fill(0.0);
        self.noise_hist_re.fill(0.0);
        self.noise_hist_im.fill(0.0);
        self.hist_head = DF_ORDER - 1;
        self.bwe_gru_h = [0.0; BWE_HID];
        self.bwe_mic_tilt = [0.0; NB_ERB];
        self.bwe_lvl_state = 0.0;
    }

    /// Run pre-DF3 causal declipper + continuous harmonic/noise STFT analysis.
    /// Returns repaired 480-sample hop for DF3 STFT analysis.
    pub fn pre_process_hop(
        &mut self,
        input: &[f32; HOP_LEN],
        w: &BweDeclipWeights,
        window: &[f32; N_FFT],
        fft: &mut RealFft960,
    ) -> &[f32; HOP_LEN] {
        // 1. Gain-invariant causal sample-level features (true PCM delta)
        let inv_flat = 1.0 / (DECLIP_FLAT_WIN as f32);
        for i in 0..HOP_LEN {
            let xi = input[i];
            let env = self.env_max.push_and_max(xi.abs()).max(1e-4);
            let xn = xi / env;
            let dx = ((xi - self.prev_x).abs() / env).min(2.0);
            self.prev_x = xi;
            let npk = sigmoid_f32((xn.abs() - 0.95) * 50.0);
            let fl = npk * exp_f32(-dx / 0.005);
            self.flat_ring[self.flat_pos] = fl;
            self.flat_pos = (self.flat_pos + 1) % DECLIP_FLAT_WIN;
            let mut fsum = 0.0f32;
            for &v in &self.flat_ring {
                fsum += v;
            }
            let frun = fsum * inv_flat;
            let fctx = self.ctx_max.push_and_max(frun);
            let pc = sigmoid_f32((fctx - 0.55) * 32.0);
            self.feats[i] = xn;
            self.feats[HOP_LEN + i] = dx;
            self.feats[2 * HOP_LEN + i] = fl;
            self.feats[3 * HOP_LEN + i] = frun;
            self.envs[i] = env;
            self.pconfs[i] = pc;
        }

        // 2. DeclipPreNet: in_conv (4 -> 16, k=5) + ReLU (SIMD-accelerated over t)
        let in_pad = DECLIP_K - 1;
        let in_tot = in_pad + HOP_LEN;
        for c in 0..4 {
            let h_off = c * in_pad;
            let c_off = c * in_tot;
            let f_off = c * HOP_LEN;
            self.in_cat[c_off..c_off + in_pad].copy_from_slice(&self.in_hist[h_off..h_off + in_pad]);
            self.in_cat[c_off + in_pad..c_off + in_tot].copy_from_slice(&self.feats[f_off..f_off + HOP_LEN]);
            self.in_hist[h_off..h_off + in_pad].copy_from_slice(&self.in_cat[c_off + HOP_LEN..c_off + in_tot]);
        }
        for oc in 0..DECLIP_CH {
            let bias = w.declip_in_b[oc];
            let out_row = &mut self.h_cur[oc * HOP_LEN..(oc + 1) * HOP_LEN];
            out_row.fill(bias);
            for ic in 0..4 {
                let w_off = (oc * 4 + ic) * DECLIP_K;
                let src = &self.in_cat[ic * in_tot..(ic + 1) * in_tot];
                for k in 0..DECLIP_K {
                    axpy_480(out_row, &src[k..k + HOP_LEN], w.declip_in_w[w_off + k]);
                }
            }
            relu_inplace_480(out_row);
        }

        // 3. Five dilated causal DS-Conv residual blocks (d = 1, 2, 4, 8, 16) + ReLU (SIMD over t)
        for bi in 0..5 {
            let d = DECLIP_DILATIONS[bi];
            let pad = (DECLIP_K - 1) * d;
            let tot = pad + HOP_LEN;
            let blk = &w.declip_blocks[bi];
            for c in 0..DECLIP_CH {
                let hist = &mut self.blk_hists[bi][c * pad..(c + 1) * pad];
                let cat = &mut self.blk_cat[c * tot..(c + 1) * tot];
                let cur = &self.h_cur[c * HOP_LEN..(c + 1) * HOP_LEN];
                cat[..pad].copy_from_slice(hist);
                cat[pad..tot].copy_from_slice(cur);
                hist.copy_from_slice(&cat[HOP_LEN..tot]);

                let w_off = c * DECLIP_K;
                let dst = &mut self.h_dw[c * HOP_LEN..(c + 1) * HOP_LEN];
                dst.fill(blk.dw_b[c]);
                for k in 0..DECLIP_K {
                    let off = k * d;
                    axpy_480(dst, &cat[off..off + HOP_LEN], blk.dw_w[w_off + k]);
                }
                relu_inplace_480(dst);
            }
            // Pointwise 16->16 + ReLU + residual into h_cur (contiguous SIMD over t!)
            for oc in 0..DECLIP_CH {
                let pw_row = &blk.pw_w[oc * DECLIP_CH..(oc + 1) * DECLIP_CH];
                self.h_pw_tmp.fill(blk.pw_b[oc]);
                for ic in 0..DECLIP_CH {
                    axpy_480(
                        &mut self.h_pw_tmp,
                        &self.h_dw[ic * HOP_LEN..(ic + 1) * HOP_LEN],
                        pw_row[ic],
                    );
                }
                add_relu_480(&mut self.h_cur[oc * HOP_LEN..(oc + 1) * HOP_LEN], &self.h_pw_tmp);
            }
        }

        // 4. Out conv (16 -> 2, k=1) + scale-equivariant gated residual
        let mut o0_buf = [w.declip_out_b[0]; HOP_LEN];
        let mut o1_buf = [w.declip_out_b[1]; HOP_LEN];
        for ic in 0..DECLIP_CH {
            let h_row = &self.h_cur[ic * HOP_LEN..(ic + 1) * HOP_LEN];
            axpy_480(&mut o0_buf, h_row, w.declip_out_w[ic]);
            axpy_480(&mut o1_buf, h_row, w.declip_out_w[DECLIP_CH + ic]);
        }
        for t in 0..HOP_LEN {
            let delta = DECLIP_MAX_DELTA * tanh_f32(o0_buf[t]);
            let gate = sigmoid_f32(o1_buf[t]);
            let env = self.envs[t];
            let sil_guard = sigmoid_f32((ln_f32(env + 1e-8) * INV_LN10 + 3.7) * 6.0);
            let eff_gate = gate * self.pconfs[t] * sil_guard;
            self.declip_out[t] = input[t] + env * eff_gate * delta;
        }

        // 5. Continuous harmonic exciter (float64 960-sample boxcar) + continuous SplitMix32 PRNG
        let inv_win = 1.0 / (BWE_RMS_WIN as f64);
        for i in 0..HOP_LEN {
            let xi = self.declip_out[i] as f64;
            let x2 = xi * xi;
            self.x2_sum += x2 - self.x2_ring[self.x2_pos];
            self.x2_ring[self.x2_pos] = x2;
            self.x2_pos = (self.x2_pos + 1) % BWE_RMS_WIN;
            let r2 = (self.x2_sum * inv_win).max(1e-10) as f32;
            let u = self.declip_out[i] / sqrt_f32(r2 + 1e-8);
            let u_soft = u / sqrt_f32(1.0 + 0.25 * u * u);
            let u2 = (u_soft as f64) * (u_soft as f64);
            self.u2_sum += u2 - self.u2_ring[self.u2_pos];
            self.u2_ring[self.u2_pos] = u2;
            self.u2_pos = (self.u2_pos + 1) % BWE_RMS_WIN;
            let u2_mean = (self.u2_sum * inv_win) as f32;
            let u2_f = u_soft * u_soft;
            self.harm_hop[i] = u_soft * u2_f + 0.6 * (u2_f - u2_mean);

            self.noise_hop[i] = splitmix32_noise(self.prng_idx);
            self.prng_idx += 1;
        }

        // 6. Vorbis STFT analysis of harmonic & noise streams -> 2-hop aligned ring buffers
        self.hist_head = (self.hist_head + 1) % DF_ORDER;
        let off = self.hist_head * FREQ_BINS;

        for i in 0..HOP_LEN {
            self.tmp_stft_in[i] = self.prev_harm[i] * window[i];
            self.tmp_stft_in[HOP_LEN + i] = self.harm_hop[i] * window[HOP_LEN + i];
        }
        self.prev_harm.copy_from_slice(&self.harm_hop);
        fft.rfft(&self.tmp_stft_in, &mut self.tmp_re, &mut self.tmp_im);
        for f in 0..FREQ_BINS {
            self.harm_hist_re[off + f] = self.tmp_re[f] * WNORM;
            self.harm_hist_im[off + f] = self.tmp_im[f] * WNORM;
        }

        for i in 0..HOP_LEN {
            self.tmp_stft_in[i] = self.prev_noise[i] * window[i];
            self.tmp_stft_in[HOP_LEN + i] = self.noise_hop[i] * window[HOP_LEN + i];
        }
        self.prev_noise.copy_from_slice(&self.noise_hop);
        fft.rfft(&self.tmp_stft_in, &mut self.tmp_re, &mut self.tmp_im);
        for f in 0..FREQ_BINS {
            self.noise_hist_re[off + f] = self.tmp_re[f] * WNORM;
            self.noise_hist_im[off + f] = self.tmp_im[f] * WNORM;
        }

        &self.declip_out
    }

    /// Post-correction BWE synthesis on DF3's 2-hop delayed spectral frame.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_bwe_frame(
        &mut self,
        w: &BweDeclipWeights,
        s_hat_re: &mut [f32; FREQ_BINS],
        s_hat_im: &mut [f32; FREQ_BINS],
        ex: &[f32; NB_ERB],
        f_tilt: &[f32],
        eps_t: f32,
        erb_starts: &[usize; NB_ERB],
        erb_lens: &[usize; NB_ERB],
        bin_to_erb: &[u8; FREQ_BINS],
    ) {
        let mut ey = [0.0f32; NB_ERB];
        let mut log_ey = [0.0f32; NB_ERB];
        let mut mean_log_ey = 0.0f32;
        for b in 0..NB_ERB {
            let s = erb_starts[b];
            let l = erb_lens[b];
            let mut sum = 0.0f32;
            for f in s..s + l {
                sum += s_hat_re[f] * s_hat_re[f] + s_hat_im[f] * s_hat_im[f];
            }
            let e = sum / (l as f32);
            ey[b] = e;
            let ley = ln_f32(e + eps_t);
            log_ey[b] = ley;
            mean_log_ey += ley;
        }
        mean_log_ey /= NB_ERB as f32;

        let mut ey_base = 0.0f32;
        let mut ex_base = 0.0f32;
        for b in 1..19 {
            ey_base += ey[b];
            ex_base += ex[b];
        }
        ey_base /= 18.0;
        ex_base /= 18.0;

        let frame_keep = (ey_base / (ex_base + 1e-12)).clamp(0.0, 1.0);
        let frame_db = ln_f32(ey_base + 1e-12) * TEN_OVER_LN10;
        let sil_gate = if ey_base > 1e-9 {
            sigmoid_f32((frame_db + 52.0) * 0.30)
        } else {
            0.0
        };
        let lr = 0.06 * frame_keep * sil_gate;
        let one_minus_lr = 1.0 - lr;
        for b in 0..NB_ERB {
            let ty = (log_ey[b] - mean_log_ey).clamp(-6.0, 6.0);
            self.bwe_mic_tilt[b] = one_minus_lr * self.bwe_mic_tilt[b] + lr * ty;
            self.bwe_in_vec[b] = ((log_ey[b] + 10.0) * 0.2).clamp(-3.0, 3.0);
            self.bwe_in_vec[NB_ERB + b] = ty;
            self.bwe_in_vec[2 * NB_ERB + b] = f_tilt[b];
            self.bwe_in_vec[3 * NB_ERB + b] = self.bwe_mic_tilt[b];
        }
        self.bwe_lvl_state = 0.85 * self.bwe_lvl_state + 0.15 * ey_base;
        let ey_ref = 0.5 * ey_base + 0.5 * self.bwe_lvl_state;

        matvec_bias(
            &mut self.bwe_h,
            &w.bwe_in.weight,
            &self.bwe_in_vec,
            &w.bwe_in.bias,
            BWE_HID,
            4 * NB_ERB,
        );
        silu_inplace(&mut self.bwe_h);
        gru_step(
            &self.bwe_h,
            &self.bwe_gru_h,
            &w.bwe_gru.w_ih,
            &w.bwe_gru.w_hh,
            &w.bwe_gru.b_ih,
            &w.bwe_gru.b_hh,
            BWE_HID,
            BWE_HID,
            &mut self.bwe_gi,
            &mut self.bwe_gh,
            &mut self.bwe_next,
        );
        self.bwe_gru_h = self.bwe_next;
        matvec_bias(
            &mut self.bwe_raw,
            &w.bwe_out.weight,
            &self.bwe_gru_h,
            &w.bwe_out.bias,
            BWE_OUT,
            BWE_HID,
        );

        // Softmax over 3 bandwidth logits [8k, 16k, fullband]
        let m0 = self.bwe_raw[0].max(self.bwe_raw[1]).max(self.bwe_raw[2]);
        let e0 = exp_f32(self.bwe_raw[0] - m0);
        let e1 = exp_f32(self.bwe_raw[1] - m0);
        let e2 = exp_f32(self.bwe_raw[2] - m0);
        let inv_s = 1.0 / (e0 + e1 + e2);
        let p_8k = e0 * inv_s;
        let p_16k = e1 * inv_s;
        let p_full = e2 * inv_s;

        let fb_supp = sigmoid_f32((0.92 - p_full) * 35.0);
        let p_8k_eff = p_8k * fb_supp;
        let p_16k_eff = p_16k * fb_supp;
        let bwe_active = (p_8k_eff + p_16k_eff).clamp(0.0, 1.0);

        let mut amp_erb = [0.0f32; NB_ERB];
        let mut v_erb = [0.0f32; NB_ERB];
        let mut trim_db_erb = [0.0f32; NB_ERB];
        let trim_scale = bwe_active * sil_gate;
        for b in 0..NB_ERB {
            let sa = sigmoid_f32(self.bwe_raw[3 + b]);
            amp_erb[b] = BWE_MAX_AMP * sa * sa;
            v_erb[b] = sigmoid_f32(self.bwe_raw[3 + NB_ERB + b]).clamp(0.02, 0.98);
            trim_db_erb[b] = (12.0 * tanh_f32(self.bwe_raw[3 + 2 * NB_ERB + b])).clamp(-12.0, 3.0) * trim_scale;
        }

        // Delayed 2-hop harmonic & noise spectra (exact alignment with DF3's spec_hist!)
        let idx = (self.hist_head + DF_ORDER - DF_LOOKAHEAD) % DF_ORDER;
        let off = idx * FREQ_BINS;
        let sh_re = &self.harm_hist_re[off..off + FREQ_BINS];
        let sh_im = &self.harm_hist_im[off..off + FREQ_BINS];
        let sn_re = &self.noise_hist_re[off..off + FREQ_BINS];
        let sn_im = &self.noise_hist_im[off..off + FREQ_BINS];

        let mut eh = [0.0f32; NB_ERB];
        let mut en = [0.0f32; NB_ERB];
        let mut eh_mean = 0.0f32;
        for b in 0..NB_ERB {
            let s = erb_starts[b];
            let l = erb_lens[b];
            let mut sh_s = 0.0f32;
            let mut sn_s = 0.0f32;
            for f in s..s + l {
                sh_s += sh_re[f] * sh_re[f] + sh_im[f] * sh_im[f];
                sn_s += sn_re[f] * sn_re[f] + sn_im[f] * sn_im[f];
            }
            let inv_l = 1.0 / (l as f32);
            eh[b] = sh_s * inv_l;
            en[b] = sn_s * inv_l;
            eh_mean += eh[b];
        }
        eh_mean /= NB_ERB as f32;
        let eh_floor = (eh_mean * 1e-4).max(1e-12);
        let mut harm_inv = [0.0f32; NB_ERB];
        let mut noise_inv = [0.0f32; NB_ERB];
        for b in 0..NB_ERB {
            harm_inv[b] = 1.0 / sqrt_f32(eh[b] + eh_floor);
            noise_inv[b] = 1.0 / sqrt_f32(en[b] + 1e-12);
        }

        let scale = sqrt_f32(ey_ref + 1e-12) * sil_gate;
        for f in 0..FREQ_BINS {
            let b = bin_to_erb[f] as usize;
            let tm = self.trim_mask[f];
            if tm > 0.0 {
                let tdb = trim_db_erb[b] * tm;
                let tlin = pow_f32(10.0, tdb * 0.05);
                s_hat_re[f] *= tlin;
                s_hat_im[f] *= tlin;
            }
            let bm = p_8k_eff * self.mask_8k[f] + p_16k_eff * self.mask_16k[f];
            if bm > 0.0 {
                let g = scale * bm * amp_erb[b];
                let v = v_erb[b];
                let nv = sqrt_f32((1.0 - v * v).max(1e-4));
                let hi = harm_inv[b];
                let ni = noise_inv[b];
                s_hat_re[f] += g * (v * sh_re[f] * hi + nv * sn_re[f] * ni);
                s_hat_im[f] += g * (v * sh_im[f] * hi + nv * sn_im[f] * ni);
            }
        }
    }
}
