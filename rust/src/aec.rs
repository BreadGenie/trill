//! Milestone 4 (Stage A): Zero-dependency Causal Coarse Delay Estimator +
//! Two-Path Shadow/Main Partitioned-Block Frequency-Domain Adaptive Filter (PBFDAF).
//!
//! Operates at 48 kHz on 480-sample (10 ms) hops with 960-pt rectangular overlap-save
//! FFTs (0 ms extra algorithmic latency):
//! - Causal 2 kHz zero-padded 4096-pt linear GCC-PHAT coarse delay estimator over
//!   0..420 ms with peak confidence, confirmation hysteresis, and 10 ms leading margin.
//! - 24-partition (240 ms) two-path shadow/main ES-PBFDAF with constant-step shadow
//!   adaptation, local-neighbor spectral regularization, full 24-partition causal
//!   projection, pre-update evaluated shadow->main promotion, divergence recovery,
//!   and click-free same-hop promotion crossfading.
//! - Strict NaN/Inf/subnormal/extreme-value sanitization on both mic and far-end streams
//!   and bit-exact bypass when far-end is absent or silent across the entire render history.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::HOP_LEN;
use crate::fft::{RealFft960, FREQ_BINS, N_FFT};
use crate::math::{ln_f32, sigmoid_f32, sin_cos_f64, sqrt_f32, PI_F64};
use crate::simd::{gru_step, matvec_bias, silu_inplace};
use crate::weights::AecResWeights;

pub const AEC_PARTITIONS: usize = 24; // 240 ms adaptive filter tail
pub const AEC_RENDER_HIST_HOPS: usize = 68; // 680 ms raw far-end ring buffer
pub const AEC_MAX_DELAY_HOPS: usize = 42; // 420 ms coarse delay search range
pub const AEC_DELAY_MARGIN_HOPS: usize = 1; // 10 ms leading margin for fine/fractional delay

// 2 kHz decimation for causal GCC-PHAT coarse delay estimation (48000 / 24 = 2000 Hz).
// 2048-sample (1024 ms) Tukey-windowed buffer zero-padded to 4096-pt FFT gives strictly linear
// cross-correlation with >600 ms of full-amplitude overlap even at the 420 ms maximum lag.
const DECIM_FACTOR: usize = 24;
const DECIM_HOP: usize = HOP_LEN / DECIM_FACTOR; // 20 samples / 10 ms hop
const DELAY_WIN_N: usize = 2048; // 1024 ms analysis window at 2 kHz
const DELAY_FFT_N: usize = 4096; // zero-padded 2x -> strictly linear correlation (zero wrap-around)
const DELAY_FFT_BINS: usize = DELAY_FFT_N / 2 + 1;
const DELAY_SEARCH_MAX_LAG: usize = AEC_MAX_DELAY_HOPS * DECIM_HOP; // 840 samples = 420 ms
const DELAY_UPDATE_INTERVAL_HOPS: usize = 4; // run GCC-PHAT every 40 ms

const SILENCE_ENERGY_FLOOR: f32 = 1e-10;
const MAX_PCM_ABS: f32 = 16.0;
const MAX_WEIGHT_ABS: f32 = 25.0;

/// Gentle Makino exponentially-weighted PBFDAF partition step weights:
/// `exp(-0.04 * p)` normalized to mean 1.0 (1.53x on partition 0, 0.61x at 240 ms).
/// Accelerates direct-path & early-reverb convergence without starving tail partitions or destabilizing speech.
const ES_PARTITION_WEIGHTS: [f32; AEC_PARTITIONS] = [
    1.532, 1.472, 1.414, 1.359, 1.306, 1.254, 1.205, 1.158,
    1.113, 1.069, 1.027, 0.987, 0.948, 0.911, 0.875, 0.841,
    0.808, 0.776, 0.746, 0.717, 0.689, 0.662, 0.636, 0.611,
];

#[inline]
pub fn sanitize_pcm_sample(v: f32) -> f32 {
    if v.is_finite() {
        if v > MAX_PCM_ABS {
            MAX_PCM_ABS
        } else if v < -MAX_PCM_ABS {
            -MAX_PCM_ABS
        } else if v > -1e-30 && v < 1e-30 {
            0.0
        } else {
            v
        }
    } else {
        0.0
    }
}

/// Lightweight radix-2 complex FFT of length 4096 for zero-padded 4 kHz GCC-PHAT delay estimation.
struct Radix2Fft4096 {
    bitrev: [u16; DELAY_FFT_N],
    tw_re: [f32; DELAY_FFT_N / 2],
    tw_im: [f32; DELAY_FFT_N / 2],
    hann: [f32; DELAY_WIN_N],
}

impl Radix2Fft4096 {
    fn new() -> Box<Self> {
        let mut bitrev = [0u16; DELAY_FFT_N];
        let bits = 12; // 2^12 = 4096
        for i in 0..DELAY_FFT_N {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..bits {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = r as u16;
        }
        let mut tw_re = [0.0f32; DELAY_FFT_N / 2];
        let mut tw_im = [0.0f32; DELAY_FFT_N / 2];
        let two_pi = 2.0f64 * PI_F64;
        for k in 0..(DELAY_FFT_N / 2) {
            let ang = -two_pi * (k as f64) / (DELAY_FFT_N as f64);
            let (s, c) = sin_cos_f64(ang);
            tw_re[k] = c as f32;
            tw_im[k] = s as f32;
        }
        // Gentle 12 ms Tukey edge taper (24 samples at 2 kHz), flat 1.0 across 97.6% of window
        // so both newly-arriving audio and 300-420 ms lags have full correlation amplitude.
        let mut hann = [1.0f32; DELAY_WIN_N];
        let taper = 24usize;
        for i in 0..taper {
            let (_, c) = sin_cos_f64(PI_F64 * (i as f64) / (taper as f64));
            let w = (0.5 * (1.0 - c)) as f32;
            hann[i] = w;
            hann[DELAY_WIN_N - 1 - i] = w;
        }
        Box::new(Self {
            bitrev,
            tw_re,
            tw_im,
            hann,
        })
    }

    fn fft(&self, re: &mut [f32; DELAY_FFT_N], im: &mut [f32; DELAY_FFT_N], inverse: bool) {
        for i in 0..DELAY_FFT_N {
            let j = self.bitrev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= DELAY_FFT_N {
            let half = len >> 1;
            let step = DELAY_FFT_N / len;
            let mut i = 0usize;
            while i < DELAY_FFT_N {
                for j in 0..half {
                    let tw = j * step;
                    let wr = self.tw_re[tw];
                    let wi = if inverse { -self.tw_im[tw] } else { self.tw_im[tw] };
                    let k = i + j + half;
                    let tr = wr * re[k] - wi * im[k];
                    let ti = wr * im[k] + wi * re[k];
                    let ur = re[i + j];
                    let ui = im[i + j];
                    re[i + j] = ur + tr;
                    im[i + j] = ui + ti;
                    re[k] = ur - tr;
                    im[k] = ui - ti;
                }
                i += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0f32 / (DELAY_FFT_N as f32);
            for i in 0..DELAY_FFT_N {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}

/// Causal 4 kHz GCC-PHAT coarse delay estimator covering 0..420 ms.
struct CoarseDelayEstimator {
    fft: Box<Radix2Fft4096>,
    far_ring: [f32; DELAY_WIN_N],
    mic_ring: [f32; DELAY_WIN_N],
    ring_pos: usize,
    hops_seen: usize,
    hops_since_eval: usize,
    locked: bool,
    current_delay_hops: usize,
    candidate_delay_hops: usize,
    candidate_streak: usize,
    last_confidence: f32,
    // Scratch buffers (heap-allocated once at init)
    far_re: Box<[f32; DELAY_FFT_N]>,
    far_im: Box<[f32; DELAY_FFT_N]>,
    mic_re: Box<[f32; DELAY_FFT_N]>,
    mic_im: Box<[f32; DELAY_FFT_N]>,
}

impl CoarseDelayEstimator {
    fn new() -> Self {
        Self {
            fft: Radix2Fft4096::new(),
            far_ring: [0.0; DELAY_WIN_N],
            mic_ring: [0.0; DELAY_WIN_N],
            ring_pos: 0,
            hops_seen: 0,
            hops_since_eval: 0,
            locked: false,
            current_delay_hops: 0,
            candidate_delay_hops: 0,
            candidate_streak: 0,
            last_confidence: 0.0,
            far_re: Box::new([0.0; DELAY_FFT_N]),
            far_im: Box::new([0.0; DELAY_FFT_N]),
            mic_re: Box::new([0.0; DELAY_FFT_N]),
            mic_im: Box::new([0.0; DELAY_FFT_N]),
        }
    }

    fn reset(&mut self) {
        self.far_ring.fill(0.0);
        self.mic_ring.fill(0.0);
        self.ring_pos = 0;
        self.hops_seen = 0;
        self.hops_since_eval = 0;
        self.locked = false;
        self.current_delay_hops = 0;
        self.candidate_delay_hops = 0;
        self.candidate_streak = 0;
        self.last_confidence = 0.0;
    }

    /// Push one 480-sample 48 kHz hop of sanitized mic & far PCM.
    /// Returns `Some(new_delay_hops)` only when a confirmed coarse delay change occurs.
    fn update(
        &mut self,
        mic: &[f32; HOP_LEN],
        far: &[f32; HOP_LEN],
        freeze_updates: bool,
    ) -> Option<usize> {
        // 12x boxcar decimation (48 kHz -> 4 kHz, 40 samples/hop)
        let inv = 1.0f32 / (DECIM_FACTOR as f32);
        for i in 0..DECIM_HOP {
            let base = i * DECIM_FACTOR;
            let mut sm = 0.0f32;
            let mut sf = 0.0f32;
            for j in 0..DECIM_FACTOR {
                sm += mic[base + j];
                sf += far[base + j];
            }
            self.mic_ring[self.ring_pos] = sm * inv;
            self.far_ring[self.ring_pos] = sf * inv;
            self.ring_pos = (self.ring_pos + 1) & (DELAY_WIN_N - 1);
        }
        self.hops_seen += 1;
        self.hops_since_eval += 1;

        if freeze_updates || self.hops_seen < 12 || self.hops_since_eval < DELAY_UPDATE_INTERVAL_HOPS {
            return None;
        }
        self.hops_since_eval = 0;

        // Unroll circular buffers chronologically into [0..DELAY_WIN_N] and zero-pad [DELAY_WIN_N..DELAY_FFT_N]
        let mut far_mean = 0.0f32;
        let mut mic_mean = 0.0f32;
        for i in 0..DELAY_WIN_N {
            let idx = (self.ring_pos + i) & (DELAY_WIN_N - 1);
            far_mean += self.far_ring[idx];
            mic_mean += self.mic_ring[idx];
        }
        far_mean /= DELAY_WIN_N as f32;
        mic_mean /= DELAY_WIN_N as f32;

        let mut far_e = 0.0f32;
        let mut mic_e = 0.0f32;
        for i in 0..DELAY_WIN_N {
            let idx = (self.ring_pos + i) & (DELAY_WIN_N - 1);
            let w = self.fft.hann[i];
            let f = (self.far_ring[idx] - far_mean) * w;
            let m = (self.mic_ring[idx] - mic_mean) * w;
            self.far_re[i] = f;
            self.far_im[i] = 0.0;
            self.mic_re[i] = m;
            self.mic_im[i] = 0.0;
            far_e += f * f;
            mic_e += m * m;
        }
        self.far_re[DELAY_WIN_N..].fill(0.0);
        self.far_im[DELAY_WIN_N..].fill(0.0);
        self.mic_re[DELAY_WIN_N..].fill(0.0);
        self.mic_im[DELAY_WIN_N..].fill(0.0);

        if far_e < 1e-6 || mic_e < 1e-7 {
            self.last_confidence = 0.0;
            self.candidate_streak = 0;
            return None;
        }

        self.fft.fft(&mut self.far_re, &mut self.far_im, false);
        self.fft.fft(&mut self.mic_re, &mut self.mic_im, false);

        // Compute regularized GCC-PHAT cross-spectrum: G = M * conj(F) / (|G| + reg)
        let mut mag_sum = 0.0f32;
        for k in 1..(DELAY_FFT_BINS - 1) {
            let mr = self.mic_re[k];
            let mi = self.mic_im[k];
            let fr = self.far_re[k];
            let fi = self.far_im[k];
            let gr = mr * fr + mi * fi;
            let gi = mi * fr - mr * fi;
            mag_sum += sqrt_f32(gr * gr + gi * gi);
        }
        let reg = 0.08 * (mag_sum / ((DELAY_FFT_BINS - 2) as f32)) + 1e-9;

        // Zero DC & Nyquist and build full Hermitian-symmetric spectrum
        self.mic_re[0] = 0.0;
        self.mic_im[0] = 0.0;
        self.mic_re[DELAY_FFT_N / 2] = 0.0;
        self.mic_im[DELAY_FFT_N / 2] = 0.0;
        for k in 1..(DELAY_FFT_N / 2) {
            // Focus on 100 Hz..900 Hz (at 2 kHz / 4096 -> bin ~0.488 Hz)
            if k < 205 || k > 1843 {
                self.mic_re[k] = 0.0;
                self.mic_im[k] = 0.0;
                self.mic_re[DELAY_FFT_N - k] = 0.0;
                self.mic_im[DELAY_FFT_N - k] = 0.0;
                continue;
            }
            let mr = self.mic_re[k];
            let mi = self.mic_im[k];
            let fr = self.far_re[k];
            let fi = self.far_im[k];
            let gr = mr * fr + mi * fi;
            let gi = mi * fr - mr * fi;
            let inv_d = 1.0f32 / (sqrt_f32(gr * gr + gi * gi) + reg);
            let pr = gr * inv_d;
            let pi = gi * inv_d;
            self.mic_re[k] = pr;
            self.mic_im[k] = pi;
            self.mic_re[DELAY_FFT_N - k] = pr;
            self.mic_im[DELAY_FFT_N - k] = -pi;
        }

        self.fft.fft(&mut self.mic_re, &mut self.mic_im, true);

        // Search causal positive lags tau in [0..=DELAY_SEARCH_MAX_LAG]
        // Positive lag tau means mic(t) correlates with far(t - tau).
        let mut best_lag = 0usize;
        let mut best_val = 0.0f32;
        let mut sum_sq = 0.0f32;
        for lag in 0..=DELAY_SEARCH_MAX_LAG {
            let v = self.mic_re[lag];
            let a = if v < 0.0 { -v } else { v };
            sum_sq += v * v;
            if a > best_val {
                best_val = a;
                best_lag = lag;
            }
        }
        let rms = sqrt_f32(sum_sq / ((DELAY_SEARCH_MAX_LAG + 1) as f32) + 1e-18);
        let conf = best_val / rms;
        self.last_confidence = conf;

        // Peak confidence gate (uncorrelated double-talk / silence stays well below ~4.2).
        // Reset any stale candidate streak on low-confidence observations.
        if conf < 4.8 {
            self.candidate_streak = 0;
            return None;
        }

        let est_hops = (best_lag / DECIM_HOP)
            .saturating_sub(AEC_DELAY_MARGIN_HOPS)
            .min(AEC_MAX_DELAY_HOPS - AEC_DELAY_MARGIN_HOPS);

        // Hysteresis deadband: ignore +/-1 hop jitter once locked since the 10 ms margin +
        // 240 ms adaptive filter already covers small shifts. For >=2 hop shifts, require
        // the candidate peak to beat the immediate current-delay region (>1.35x) while
        // excluding the candidate lag itself so valid 2-3 hop forward shifts remain confirmable.
        if self.locked {
            let diff = if est_hops >= self.current_delay_hops {
                est_hops - self.current_delay_hops
            } else {
                self.current_delay_hops - est_hops
            };
            if diff <= 1 {
                self.candidate_streak = 0;
                return None;
            }
            let cur_lo = self.current_delay_hops * DECIM_HOP;
            let cur_hi = ((self.current_delay_hops + 2) * DECIM_HOP).min(DELAY_SEARCH_MAX_LAG);
            let mut cur_peak = 0.0f32;
            for lag in cur_lo..=cur_hi {
                let d_lag = if lag >= best_lag { lag - best_lag } else { best_lag - lag };
                if d_lag <= DECIM_HOP / 2 {
                    continue;
                }
                let v = self.mic_re[lag];
                let a = if v < 0.0 { -v } else { v };
                if a > cur_peak {
                    cur_peak = a;
                }
            }
            if best_val < 1.35 * cur_peak {
                self.candidate_streak = 0;
                return None;
            }
        }

        // Fast acquisition on cold start if peak is unmistakable (conf >= 6.5)
        if !self.locked && conf >= 6.5 {
            self.locked = true;
            self.current_delay_hops = est_hops;
            self.candidate_streak = 0;
            return Some(est_hops);
        }

        let cand_diff = if est_hops >= self.candidate_delay_hops {
            est_hops - self.candidate_delay_hops
        } else {
            self.candidate_delay_hops - est_hops
        };
        if self.candidate_streak > 0 && cand_diff <= 1 {
            self.candidate_streak += 1;
            self.candidate_delay_hops = est_hops;
        } else {
            self.candidate_delay_hops = est_hops;
            self.candidate_streak = 1;
        }

        let needed = if self.locked { 3 } else { 2 };
        if self.candidate_streak >= needed {
            let changed = !self.locked || self.current_delay_hops != est_hops;
            self.locked = true;
            self.current_delay_hops = est_hops;
            self.candidate_streak = 0;
            if changed {
                return Some(est_hops);
            }
        }
        None
    }
}

/// Output of one 10 ms hop of Stage A linear AEC.
pub struct LinearAecFrameOut {
    pub lin_err: [f32; HOP_LEN],
    pub echo_est: [f32; HOP_LEN],
    pub far_aligned: [f32; HOP_LEN],
    pub far_active: bool,
    pub delay_hops: usize,
    pub erle_db_est: f32,
}

/// Stage A: Two-path Shadow/Main 24-partition PBFDAF with causal coarse delay estimation.
pub struct LinearAec {
    delay_est: CoarseDelayEstimator,
    // Raw 48 kHz render ring buffer (68 hops = 680 ms)
    far_pcm_ring: Vec<f32>, // AEC_RENDER_HIST_HOPS * HOP_LEN
    far_pcm_head: usize,    // next hop slot to write
    far_energy_ring: [f32; AEC_RENDER_HIST_HOPS],
    // Previous aligned far hop for 50% overlap-save block [prev, curr]
    prev_far_aligned: [f32; HOP_LEN],
    // Partitioned reference spectra X_{t-p}[k]
    x_hist_re: Vec<f32>, // AEC_PARTITIONS * FREQ_BINS
    x_hist_im: Vec<f32>,
    x_hist_head: usize,
    // Main and Shadow filter weights H_p[k]
    h_main_re: Vec<f32>, // AEC_PARTITIONS * FREQ_BINS
    h_main_im: Vec<f32>,
    h_shad_re: Vec<f32>,
    h_shad_im: Vec<f32>,
    // Smoothed summed partition far-end power D_t[k]
    power_smooth: [f32; FREQ_BINS],
    power_initialized: bool,
    // Energy trackers for two-path promotion & double-talk gating
    e_mic_ema: f32,
    e_main_ema: f32,
    e_shad_ema: f32,
    e_ymain_ema: f32,
    main_converged: bool,
    path_break_streak: usize,
    shad_win_streak: usize,
    shad_div_streak: usize,
    delay_hops: usize,
    // Reusable scratch buffers
    fft_time: [f32; N_FFT],
    spec_re_a: [f32; FREQ_BINS],
    spec_im_a: [f32; FREQ_BINS],
    spec_re_b: [f32; FREQ_BINS],
    spec_im_b: [f32; FREQ_BINS],
    y_main_time: [f32; N_FFT],
    y_shad_time: [f32; N_FFT],
}

impl LinearAec {
    pub fn new() -> Self {
        let p_bins = AEC_PARTITIONS * FREQ_BINS;
        Self {
            delay_est: CoarseDelayEstimator::new(),
            far_pcm_ring: vec![0.0; AEC_RENDER_HIST_HOPS * HOP_LEN],
            far_pcm_head: 0,
            far_energy_ring: [0.0; AEC_RENDER_HIST_HOPS],
            prev_far_aligned: [0.0; HOP_LEN],
            x_hist_re: vec![0.0; p_bins],
            x_hist_im: vec![0.0; p_bins],
            x_hist_head: 0,
            h_main_re: vec![0.0; p_bins],
            h_main_im: vec![0.0; p_bins],
            h_shad_re: vec![0.0; p_bins],
            h_shad_im: vec![0.0; p_bins],
            power_smooth: [0.0; FREQ_BINS],
            power_initialized: false,
            e_mic_ema: 0.0,
            e_main_ema: 0.0,
            e_shad_ema: 0.0,
            e_ymain_ema: 0.0,
            main_converged: false,
            path_break_streak: 0,
            shad_win_streak: 0,
            shad_div_streak: 0,
            delay_hops: 0,
            fft_time: [0.0; N_FFT],
            spec_re_a: [0.0; FREQ_BINS],
            spec_im_a: [0.0; FREQ_BINS],
            spec_re_b: [0.0; FREQ_BINS],
            spec_im_b: [0.0; FREQ_BINS],
            y_main_time: [0.0; N_FFT],
            y_shad_time: [0.0; N_FFT],
        }
    }

    pub fn reset(&mut self) {
        self.delay_est.reset();
        self.far_pcm_ring.fill(0.0);
        self.far_pcm_head = 0;
        self.far_energy_ring.fill(0.0);
        self.prev_far_aligned.fill(0.0);
        self.x_hist_re.fill(0.0);
        self.x_hist_im.fill(0.0);
        self.x_hist_head = 0;
        self.h_main_re.fill(0.0);
        self.h_main_im.fill(0.0);
        self.h_shad_re.fill(0.0);
        self.h_shad_im.fill(0.0);
        self.power_smooth.fill(0.0);
        self.power_initialized = false;
        self.e_mic_ema = 0.0;
        self.e_main_ema = 0.0;
        self.e_shad_ema = 0.0;
        self.e_ymain_ema = 0.0;
        self.main_converged = false;
        self.path_break_streak = 0;
        self.shad_win_streak = 0;
        self.shad_div_streak = 0;
        self.delay_hops = 0;
    }

    pub fn delay_hops(&self) -> usize {
        self.delay_hops
    }

    pub fn delay_confidence(&self) -> f32 {
        self.delay_est.last_confidence
    }

    fn reset_filters_for_delay_change(&mut self, new_delay_hops: usize, fft: &mut RealFft960) {
        self.delay_hops = new_delay_hops;
        self.h_main_re.fill(0.0);
        self.h_main_im.fill(0.0);
        self.h_shad_re.fill(0.0);
        self.h_shad_im.fill(0.0);
        self.power_smooth.fill(0.0);
        self.power_initialized = false;
        self.e_main_ema = self.e_mic_ema;
        self.e_shad_ema = self.e_mic_ema;
        self.e_ymain_ema = 0.0;
        self.main_converged = false;
        self.path_break_streak = 0;
        self.shad_win_streak = 0;
        self.shad_div_streak = 0;

        // Rebuild the 24-partition X history cleanly from raw render ring at the new delay!
        self.x_hist_re.fill(0.0);
        self.x_hist_im.fill(0.0);
        self.x_hist_head = 0;
        self.prev_far_aligned.fill(0.0);

        // Replay the previous (AEC_PARTITIONS - 1) hops before the current hop so partition
        // spectra are immediately populated without waiting 240 ms!
        let cur_written_slot = (self.far_pcm_head + AEC_RENDER_HIST_HOPS - 1) % AEC_RENDER_HIST_HOPS;
        for back in (1..AEC_PARTITIONS).rev() {
            let lag_curr = new_delay_hops + back;
            let lag_prev = lag_curr + 1;
            if lag_prev < AEC_RENDER_HIST_HOPS {
                let s_prev = (cur_written_slot + AEC_RENDER_HIST_HOPS - lag_prev) % AEC_RENDER_HIST_HOPS;
                let s_curr = (cur_written_slot + AEC_RENDER_HIST_HOPS - lag_curr) % AEC_RENDER_HIST_HOPS;
                let p_off = s_prev * HOP_LEN;
                let c_off = s_curr * HOP_LEN;
                self.fft_time[..HOP_LEN].copy_from_slice(&self.far_pcm_ring[p_off..p_off + HOP_LEN]);
                self.fft_time[HOP_LEN..].copy_from_slice(&self.far_pcm_ring[c_off..c_off + HOP_LEN]);
                fft.rfft(&self.fft_time, &mut self.spec_re_a, &mut self.spec_im_a);
                let dst_off = self.x_hist_head * FREQ_BINS;
                self.x_hist_re[dst_off..dst_off + FREQ_BINS].copy_from_slice(&self.spec_re_a);
                self.x_hist_im[dst_off..dst_off + FREQ_BINS].copy_from_slice(&self.spec_im_a);
                self.x_hist_head = (self.x_hist_head + 1) % AEC_PARTITIONS;
                if back == 1 {
                    self.prev_far_aligned.copy_from_slice(&self.far_pcm_ring[c_off..c_off + HOP_LEN]);
                }
            }
        }
    }

    /// Directly load an impulse response `ir` (up to `AEC_PARTITIONS * HOP_LEN` samples)
    /// into the main filter (for deterministic FIR convolution verification probes).
    pub fn load_main_ir_for_test(&mut self, ir: &[f32], fft: &mut RealFft960) {
        self.h_main_re.fill(0.0);
        self.h_main_im.fill(0.0);
        let max_len = AEC_PARTITIONS * HOP_LEN;
        let len = ir.len().min(max_len);
        for p in 0..AEC_PARTITIONS {
            let start = p * HOP_LEN;
            if start >= len {
                break;
            }
            let end = (start + HOP_LEN).min(len);
            self.fft_time.fill(0.0);
            self.fft_time[..(end - start)].copy_from_slice(&ir[start..end]);
            fft.rfft(&self.fft_time, &mut self.spec_re_a, &mut self.spec_im_a);
            let off = p * FREQ_BINS;
            self.h_main_re[off..off + FREQ_BINS].copy_from_slice(&self.spec_re_a);
            self.h_main_im[off..off + FREQ_BINS].copy_from_slice(&self.spec_im_a);
        }
    }

    /// Convolve a single hop through the current main filter without adaptation (for FIR test).
    pub fn filter_only_for_test(
        &mut self,
        far_in: &[f32; HOP_LEN],
        fft: &mut RealFft960,
    ) -> [f32; HOP_LEN] {
        self.fft_time[..HOP_LEN].copy_from_slice(&self.prev_far_aligned);
        self.fft_time[HOP_LEN..].copy_from_slice(far_in);
        self.prev_far_aligned.copy_from_slice(far_in);
        fft.rfft(&self.fft_time, &mut self.spec_re_a, &mut self.spec_im_a);

        let cur_x_slot = self.x_hist_head;
        let x_off = cur_x_slot * FREQ_BINS;
        self.x_hist_re[x_off..x_off + FREQ_BINS].copy_from_slice(&self.spec_re_a);
        self.x_hist_im[x_off..x_off + FREQ_BINS].copy_from_slice(&self.spec_im_a);
        self.x_hist_head = (self.x_hist_head + 1) % AEC_PARTITIONS;

        self.spec_re_a.fill(0.0);
        self.spec_im_a.fill(0.0);
        for p in 0..AEC_PARTITIONS {
            let xs = (cur_x_slot + AEC_PARTITIONS - p) % AEC_PARTITIONS;
            let xo = xs * FREQ_BINS;
            let ho = p * FREQ_BINS;
            for k in 0..FREQ_BINS {
                let xr = self.x_hist_re[xo + k];
                let xi = self.x_hist_im[xo + k];
                let hr = self.h_main_re[ho + k];
                let hi = self.h_main_im[ho + k];
                self.spec_re_a[k] += hr * xr - hi * xi;
                self.spec_im_a[k] += hr * xi + hi * xr;
            }
        }
        self.spec_im_a[0] = 0.0;
        self.spec_im_a[FREQ_BINS - 1] = 0.0;
        fft.irfft(&self.spec_re_a, &self.spec_im_a, &mut self.y_main_time);
        let mut out = [0.0f32; HOP_LEN];
        out.copy_from_slice(&self.y_main_time[HOP_LEN..N_FFT]);
        out
    }

    /// Process one 10 ms hop of raw mic & far-end PCM.
    /// `far_in`: `None` represents legacy single-mic mode (exact bypass without advancing AEC).
    pub fn process_hop(
        &mut self,
        mic_in: &[f32; HOP_LEN],
        far_in: Option<&[f32; HOP_LEN]>,
        fft: &mut RealFft960,
    ) -> LinearAecFrameOut {
        let mut mic = [0.0f32; HOP_LEN];
        for i in 0..HOP_LEN {
            mic[i] = sanitize_pcm_sample(mic_in[i]);
        }

        let Some(far_raw) = far_in else {
            return LinearAecFrameOut {
                lin_err: mic,
                echo_est: [0.0; HOP_LEN],
                far_aligned: [0.0; HOP_LEN],
                far_active: false,
                delay_hops: self.delay_hops,
                erle_db_est: 0.0,
            };
        };

        let mut far = [0.0f32; HOP_LEN];
        let mut far_hop_e = 0.0f32;
        for i in 0..HOP_LEN {
            let s = sanitize_pcm_sample(far_raw[i]);
            far[i] = s;
            far_hop_e += s * s;
        }
        far_hop_e /= HOP_LEN as f32;

        // Store raw render hop into 680 ms ring buffer
        let write_slot = self.far_pcm_head;
        let w_off = write_slot * HOP_LEN;
        self.far_pcm_ring[w_off..w_off + HOP_LEN].copy_from_slice(&far);
        self.far_energy_ring[write_slot] = far_hop_e;
        self.far_pcm_head = (self.far_pcm_head + 1) % AEC_RENDER_HIST_HOPS;

        // Check whether ANY energy exists across the full render ring (covers delay + 240 ms tail!)
        let mut max_ring_e = 0.0f32;
        for &e in &self.far_energy_ring {
            if e > max_ring_e {
                max_ring_e = e;
            }
        }
        if max_ring_e <= SILENCE_ENERGY_FLOOR {
            // Exact bypass on silent render stream from reset (preserves bit-exact parity!)
            self.delay_est.update(&mic, &far, true);
            return LinearAecFrameOut {
                lin_err: mic,
                echo_est: [0.0; HOP_LEN],
                far_aligned: [0.0; HOP_LEN],
                far_active: false,
                delay_hops: self.delay_hops,
                erle_db_est: 0.0,
            };
        }

        // Freeze coarse delay estimation ONLY while main filter is actively canceling echo
        // (e_main_ema < 0.55 * e_mic_ema, i.e. > 2.6 dB ERLE). During sustained loss of
        // cancellation (including a much louder replacement echo at a new delay), retain
        // periodic confidence-gated delay verification; uncorrelated double-talk still peaks
        // at the existing lag or fails the 4.8 confidence + 3-streak hysteresis gate.
        let freeze_delay = self.main_converged && self.e_main_ema < 0.55 * self.e_mic_ema;

        if let Some(new_delay) = self.delay_est.update(&mic, &far, freeze_delay) {
            self.reset_filters_for_delay_change(new_delay, fft);
        }

        // Read delay-aligned far hop from raw ring
        let aligned_slot =
            (write_slot + AEC_RENDER_HIST_HOPS - self.delay_hops) % AEC_RENDER_HIST_HOPS;
        let a_off = aligned_slot * HOP_LEN;
        let mut far_aligned = [0.0f32; HOP_LEN];
        far_aligned.copy_from_slice(&self.far_pcm_ring[a_off..a_off + HOP_LEN]);

        // Check active energy specifically across the aligned 24-partition tail (+ 2-hop hangover)
        let mut aligned_tail_e = 0.0f32;
        for p in 0..(AEC_PARTITIONS + 2) {
            let s = (aligned_slot + AEC_RENDER_HIST_HOPS - p) % AEC_RENDER_HIST_HOPS;
            aligned_tail_e += self.far_energy_ring[s];
        }
        let far_active = aligned_tail_e > SILENCE_ENERGY_FLOOR;

        // Overlap-save rectangular FFT of [prev_far_aligned, far_aligned]
        self.fft_time[..HOP_LEN].copy_from_slice(&self.prev_far_aligned);
        self.fft_time[HOP_LEN..].copy_from_slice(&far_aligned);
        self.prev_far_aligned.copy_from_slice(&far_aligned);
        fft.rfft(&self.fft_time, &mut self.spec_re_a, &mut self.spec_im_a);

        let cur_x_slot = self.x_hist_head;
        let x_off = cur_x_slot * FREQ_BINS;
        self.x_hist_re[x_off..x_off + FREQ_BINS].copy_from_slice(&self.spec_re_a);
        self.x_hist_im[x_off..x_off + FREQ_BINS].copy_from_slice(&self.spec_im_a);
        self.x_hist_head = (self.x_hist_head + 1) % AEC_PARTITIONS;

        // Filter both Main and Shadow banks simultaneously and accumulate summed partition power
        self.spec_re_a.fill(0.0); // Y_main_re
        self.spec_im_a.fill(0.0); // Y_main_im
        self.spec_re_b.fill(0.0); // Y_shad_re
        self.spec_im_b.fill(0.0); // Y_shad_im
        let mut p_inst = [0.0f32; FREQ_BINS];

        for p in 0..AEC_PARTITIONS {
            let xs = (cur_x_slot + AEC_PARTITIONS - p) % AEC_PARTITIONS;
            let xo = xs * FREQ_BINS;
            let ho = p * FREQ_BINS;
            let gs = ES_PARTITION_WEIGHTS[p];
            for k in 0..FREQ_BINS {
                let xr = self.x_hist_re[xo + k];
                let xi = self.x_hist_im[xo + k];
                p_inst[k] += gs * (xr * xr + xi * xi);

                let hmr = self.h_main_re[ho + k];
                let hmi = self.h_main_im[ho + k];
                self.spec_re_a[k] += hmr * xr - hmi * xi;
                self.spec_im_a[k] += hmr * xi + hmi * xr;

                let hsr = self.h_shad_re[ho + k];
                let hsi = self.h_shad_im[ho + k];
                self.spec_re_b[k] += hsr * xr - hsi * xi;
                self.spec_im_b[k] += hsr * xi + hsi * xr;
            }
        }
        self.spec_im_a[0] = 0.0;
        self.spec_im_a[FREQ_BINS - 1] = 0.0;
        self.spec_im_b[0] = 0.0;
        self.spec_im_b[FREQ_BINS - 1] = 0.0;

        fft.irfft(&self.spec_re_a, &self.spec_im_a, &mut self.y_main_time);
        fft.irfft(&self.spec_re_b, &self.spec_im_b, &mut self.y_shad_time);

        let mut e_main = [0.0f32; HOP_LEN];
        let mut e_shad = [0.0f32; HOP_LEN];
        let mut e_mic_hop = 0.0f32;
        let mut e_main_hop = 0.0f32;
        let mut e_shad_hop = 0.0f32;
        let mut e_ymain_hop = 0.0f32;
        for i in 0..HOP_LEN {
            let m = mic[i];
            let ym = self.y_main_time[HOP_LEN + i];
            let ys = self.y_shad_time[HOP_LEN + i];
            let em = m - ym;
            let es = m - ys;
            e_main[i] = em;
            e_shad[i] = es;
            e_mic_hop += m * m;
            e_main_hop += em * em;
            e_shad_hop += es * es;
            e_ymain_hop += ym * ym;
        }
        e_mic_hop /= HOP_LEN as f32;
        e_main_hop /= HOP_LEN as f32;
        e_shad_hop /= HOP_LEN as f32;
        e_ymain_hop /= HOP_LEN as f32;

        // Update smoothed energy trackers
        let ema_a = 0.85f32;
        self.e_mic_ema = ema_a * self.e_mic_ema + (1.0 - ema_a) * e_mic_hop;
        self.e_main_ema = ema_a * self.e_main_ema + (1.0 - ema_a) * e_main_hop;
        self.e_shad_ema = ema_a * self.e_shad_ema + (1.0 - ema_a) * e_shad_hop;
        self.e_ymain_ema = ema_a * self.e_ymain_ema + (1.0 - ema_a) * e_ymain_hop;

        // Track latched convergence state: enter converged state once main filter achieves
        // >= 9.2 dB ERLE (e_main_ema < 0.12 * e_mic_ema). Release if smoothed error clearly
        // exceeds mic energy (uncorrelated echo prediction = path/delay change, immune to DT).
        if self.e_ymain_ema > 1e-7 && self.e_main_ema < 0.12 * self.e_mic_ema {
            self.main_converged = true;
            self.path_break_streak = 0;
        } else if self.main_converged
            && self.e_ymain_ema > 1e-7
            && self.e_main_ema > 1.08 * self.e_mic_ema
        {
            self.path_break_streak += 1;
            if self.path_break_streak >= 8 {
                self.main_converged = false;
                self.path_break_streak = 0;
            }
        } else {
            self.path_break_streak = 0;
        }

        // Update smoothed weighted partition power D_t[k] (cold-start safe!)
        if !self.power_initialized && far_active {
            self.power_smooth.copy_from_slice(&p_inst);
            self.power_initialized = true;
        } else {
            for k in 0..FREQ_BINS {
                self.power_smooth[k] = 0.50 * self.power_smooth[k] + 0.50 * p_inst[k];
            }
        }

        // Two-path shadow -> main promotion & divergence recovery MUST happen BEFORE applying
        // the current hop's gradient update to h_shad! That guarantees:
        // 1. Only evaluated pre-update shadow weights are ever promoted into h_main (a sudden
        //    loud near-end onset on a winning hop cannot contaminate h_main).
        // 2. The same-hop promotion crossfade (y_main -> y_shad) ends on the exact h_main
        //    filter that runs on the next hop.
        let mut promoted_this_hop = false;
        if far_active {
            let shad_better = if !self.main_converged {
                e_shad_hop < 0.96 * e_main_hop && e_shad_hop < 0.98 * e_mic_hop
            } else {
                e_shad_hop < 0.94 * e_main_hop
                    && self.e_shad_ema < 0.96 * self.e_main_ema
                    && self.e_shad_ema < 0.30 * self.e_mic_ema
                    && e_shad_hop < 0.95 * e_mic_hop
            };
            let shad_diverged = self.e_shad_ema > 1.15 * self.e_main_ema + 1e-7
                && self.e_main_ema < 0.90 * self.e_mic_ema;
            let needed_streak = if self.main_converged { 3 } else { 1 };

            if shad_better {
                self.shad_win_streak += 1;
                self.shad_div_streak = 0;
                if self.shad_win_streak >= needed_streak {
                    self.h_main_re.copy_from_slice(&self.h_shad_re);
                    self.h_main_im.copy_from_slice(&self.h_shad_im);
                    self.e_main_ema = self.e_shad_ema;
                    self.shad_win_streak = 0;
                    promoted_this_hop = true;
                }
            } else {
                self.shad_win_streak = 0;
                if shad_diverged {
                    self.shad_div_streak += 1;
                    if self.shad_div_streak >= 3 {
                        self.h_shad_re.copy_from_slice(&self.h_main_re);
                        self.h_shad_im.copy_from_slice(&self.h_main_im);
                        self.e_shad_ema = self.e_main_ema;
                        e_shad.copy_from_slice(&e_main);
                        self.shad_div_streak = 0;
                    }
                } else {
                    self.shad_div_streak = 0;
                }
            }

            // Strictly stable single-path shadow step size (1.14 compensates the 1.16x broadband
            // denominator from 4-neighbor local_reg, giving effective ~0.98 on white noise while
            // still crushing inter-harmonic sinc-leakage blow-up on voiced speech).
            let mu = 1.14f32;

            // Compute shadow error spectrum E_t = FFT([0_L, e_shad])
            self.fft_time[..HOP_LEN].fill(0.0);
            self.fft_time[HOP_LEN..].copy_from_slice(&e_shad);
            fft.rfft(&self.fft_time, &mut self.spec_re_b, &mut self.spec_im_b);

            // Power-dependent global + local-neighbor regularization floor:
            // - Global floor (mean_d * 2e-4) protects silent/HF bins while allowing 40+ dB white-noise ERLE.
            // - Local neighbor power (0.04 * avg of k-2..k+2) eliminates inter-harmonic sinc-leakage
            //   blow-up on voiced speech without slowing broadband white-noise convergence (~4% effect).
            let mut mean_d = 0.0f32;
            let mut d_base = [0.0f32; FREQ_BINS];
            for k in 0..FREQ_BINS {
                let dk = p_inst[k].max(self.power_smooth[k]);
                d_base[k] = dk;
                mean_d += self.power_smooth[k];
            }
            mean_d /= FREQ_BINS as f32;
            let reg_floor = (mean_d * 2e-4).max(1e-5);

            let mut inv_denom = [0.0f32; FREQ_BINS];
            for k in 0..FREQ_BINS {
                let km2 = if k >= 2 { d_base[k - 2] } else { d_base[0] };
                let km1 = if k >= 1 { d_base[k - 1] } else { d_base[0] };
                let kp1 = if k + 1 < FREQ_BINS { d_base[k + 1] } else { d_base[FREQ_BINS - 1] };
                let kp2 = if k + 2 < FREQ_BINS { d_base[k + 2] } else { d_base[FREQ_BINS - 1] };
                let local_reg = 0.04 * (km2 + km1 + kp1 + kp2);
                inv_denom[k] = mu / (d_base[k] + local_reg + reg_floor);
            }

            // Strictly constrained ES-PBFDAF gradient update across all 24 partitions
            for p in 0..AEC_PARTITIONS {
                let xs = (cur_x_slot + AEC_PARTITIONS - p) % AEC_PARTITIONS;
                let xo = xs * FREQ_BINS;
                let ho = p * FREQ_BINS;
                let gs = ES_PARTITION_WEIGHTS[p];
                for k in 0..FREQ_BINS {
                    let xr = self.x_hist_re[xo + k];
                    let xi = self.x_hist_im[xo + k];
                    let er = self.spec_re_b[k];
                    let ei = self.spec_im_b[k];
                    // conj(X) * E = (xr - j xi)(er + j ei) = (xr*er + xi*ei) + j(xr*ei - xi*er)
                    let g = inv_denom[k] * gs;
                    let dr = (xr * er + xi * ei) * g;
                    let di = (xr * ei - xi * er) * g;
                    let nr = (self.h_shad_re[ho + k] + dr).clamp(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS);
                    let ni = (self.h_shad_im[ho + k] + di).clamp(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS);
                    self.spec_re_a[k] = nr;
                    self.spec_im_a[k] = ni;
                }
                self.spec_im_a[0] = 0.0;
                self.spec_im_a[FREQ_BINS - 1] = 0.0;
                // Project partition p into causal [0..HOP_LEN] support immediately
                fft.irfft(&self.spec_re_a, &self.spec_im_a, &mut self.fft_time);
                self.fft_time[HOP_LEN..].fill(0.0);
                fft.rfft(&self.fft_time, &mut self.spec_re_a, &mut self.spec_im_a);
                self.h_shad_re[ho..ho + FREQ_BINS].copy_from_slice(&self.spec_re_a);
                self.h_shad_im[ho..ho + FREQ_BINS].copy_from_slice(&self.spec_im_a);
                self.h_shad_im[ho] = 0.0;
                self.h_shad_im[ho + FREQ_BINS - 1] = 0.0;
            }
        }

        // Output selection with click-free same-hop promotion crossfade & divergence safety guard.
        // Guard uses smoothed EMA + generous single-hop ceiling so random negative <near, echo>
        // inner products during double-talk NEVER falsely bypass a converged main filter!
        let mut echo_out = [0.0f32; HOP_LEN];
        let use_main =
            self.e_main_ema <= 1.25 * self.e_mic_ema + 1e-8 && e_main_hop <= 3.0 * e_mic_hop + 1e-6;
        let use_shad =
            self.e_shad_ema <= 1.25 * self.e_mic_ema + 1e-8 && e_shad_hop <= 3.0 * e_mic_hop + 1e-6;
        if promoted_this_hop && use_shad {
            if use_main {
                let ramp = 64usize.min(HOP_LEN);
                let inv_r = 1.0f32 / (ramp as f32);
                for i in 0..ramp {
                    let w = (i as f32) * inv_r;
                    echo_out[i] =
                        (1.0 - w) * self.y_main_time[HOP_LEN + i] + w * self.y_shad_time[HOP_LEN + i];
                }
                echo_out[ramp..].copy_from_slice(&self.y_shad_time[HOP_LEN + ramp..N_FFT]);
            } else {
                echo_out.copy_from_slice(&self.y_shad_time[HOP_LEN..N_FFT]);
            }
        } else if use_main {
            echo_out.copy_from_slice(&self.y_main_time[HOP_LEN..N_FFT]);
        } else if use_shad {
            echo_out.copy_from_slice(&self.y_shad_time[HOP_LEN..N_FFT]);
        }

        let mut lin_err = [0.0f32; HOP_LEN];
        for i in 0..HOP_LEN {
            lin_err[i] = mic[i] - echo_out[i];
        }

        let erle_db_est = if self.e_mic_ema > 1e-9 && self.e_main_ema > 1e-12 {
            let ratio = self.e_mic_ema / self.e_main_ema;
            if ratio > 1.0 {
                // Fast approx 10 * log10(ratio) via ln
                4.3429448 * ln_f32(ratio)
            } else {
                0.0
            }
        } else {
            0.0
        };

        LinearAecFrameOut {
            lin_err,
            echo_est: echo_out,
            far_aligned,
            far_active,
            delay_hops: self.delay_hops,
            erle_db_est,
        }
    }
}

// ---------------------------------------------------------------------------
// Stage B: Downstream Rust InputLeveler + Aligned Neural Residual Echo Head
// ---------------------------------------------------------------------------

const NB_ERB: usize = 32;
const DF_ORDER: usize = 5;
const DF_LOOKAHEAD: usize = 2;
const WNORM: f32 = 1.0 / (N_FFT as f32);

pub const AEC_RES_IN_DIM: usize = 6 * NB_ERB + 1; // 193
pub const AEC_RES_HID_DIM: usize = 64;
pub const AEC_COH_ALPHA: f32 = 0.65;
pub const AEC_MIN_GAIN: f32 = 0.001; // -60 dB floor

const ENGINE_DELAY_FRAMES: usize = 3;
const LEVEL_TARGET: f64 = 0.1; // 10^(-20/20)
const LEVEL_FLOOR: f64 = 0.001; // 10^(-60/20)
const LEVEL_RELEASE: f64 = 0.9965521163547198; // 10^(-3 / 20 / 100) for 100 Hz hop rate

#[inline]
fn sqrt_f64_newton(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = sqrt_f32(x as f32) as f64;
    if y == 0.0 || !y.is_finite() {
        y = 1.0;
    }
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Rust port of the AudioWorklet `InputLeveler`, placed downstream of `LinearAec`
/// so time-varying microphone gain never breaks adaptive filter stationarity.
/// Applies identical gain ramps to `lin_err`, `echo_est`, and `far_aligned`, and restores
/// output gain with exact 3-hop engine delay.
pub struct RustInputLeveler {
    level: f64,
    started: bool,
    gains: [f64; ENGINE_DELAY_FRAMES + 2],
}

impl RustInputLeveler {
    pub fn new() -> Self {
        let mut s = Self {
            level: LEVEL_FLOOR,
            started: false,
            gains: [1.0; ENGINE_DELAY_FRAMES + 2],
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.level = LEVEL_FLOOR;
        self.started = false;
        self.gains = [1.0; ENGINE_DELAY_FRAMES + 2];
    }

    /// Boost `lin_err` (and identically scale `echo_est` and `far_aligned` to match units).
    /// If `out_gains` is `Some`, writes the per-sample applied gain curve (for training parity).
    pub fn boost(
        &mut self,
        lin_err: &mut [f32; HOP_LEN],
        echo_est: &mut [f32; HOP_LEN],
        far_aligned: &mut [f32; HOP_LEN],
        mut out_gains: Option<&mut [f32; HOP_LEN]>,
    ) {
        let mut energy = 0.0f64;
        for i in 0..HOP_LEN {
            let v = lin_err[i] as f64;
            energy += v * v;
        }
        let rms = sqrt_f64_newton(energy / (HOP_LEN as f64));
        if rms > LEVEL_FLOOR {
            let decayed = self.level * LEVEL_RELEASE;
            self.level = if rms > decayed { rms } else { decayed };
        }
        let raw_gain = LEVEL_TARGET / self.level;
        let gain = if raw_gain > 1.0 { raw_gain } else { 1.0 };

        for i in 0..(self.gains.len() - 1) {
            self.gains[i] = self.gains[i + 1];
        }
        self.gains[self.gains.len() - 1] = gain;
        if !self.started {
            self.gains.fill(gain);
            self.started = true;
        }
        let from = self.gains[self.gains.len() - 2];
        let step = (gain - from) / (HOP_LEN as f64);
        for i in 0..HOP_LEN {
            let g = (from + step * ((i + 1) as f64)) as f32;
            lin_err[i] *= g;
            echo_est[i] *= g;
            far_aligned[i] *= g;
            if let Some(ref mut og) = out_gains {
                og[i] = g;
            }
        }
    }

    /// Restore the 3-hop delayed gain ramp on synthesized output PCM.
    pub fn restore(&self, out: &mut [f32; HOP_LEN]) {
        let from = self.gains[0];
        let step = (self.gains[1] - from) / (HOP_LEN as f64);
        for i in 0..HOP_LEN {
            let g = (from + step * ((i + 1) as f64)) as f32;
            out[i] /= g;
        }
    }
}

/// Complete Stage A + Stage B AEC pipeline state owned by `NsEngine` (allocated lazily).
pub struct AecPipelineState {
    pub linear: LinearAec,
    pub leveler: RustInputLeveler,
    // 5-slot ring buffers aligned with NsEngine::spec_hist (DF_ORDER=5, DF_LOOKAHEAD=2)
    prev_echo_pcm: [f32; HOP_LEN],
    prev_far_pcm: [f32; HOP_LEN],
    echo_spec_re: Vec<f32>, // DF_ORDER * FREQ_BINS
    echo_spec_im: Vec<f32>,
    far_spec_re: Vec<f32>,
    far_spec_im: Vec<f32>,
    far_active_hist: [bool; DF_ORDER],
    erle_db_hist: [f32; DF_ORDER],
    hist_head: usize,
    // Temporally smoothed ERB cross-spectral coherence state (EMA alpha = 0.65)
    cross_ey_re: [f32; NB_ERB],
    cross_ey_im: [f32; NB_ERB],
    cross_ef_re: [f32; NB_ERB],
    cross_ef_im: [f32; NB_ERB],
    pow_e_ema: [f32; NB_ERB],
    pow_y_ema: [f32; NB_ERB],
    pow_f_ema: [f32; NB_ERB],
    // Neural residual suppressor GRU state & scratch buffers
    aec_gru_h: [f32; AEC_RES_HID_DIM],
    feats: [f32; AEC_RES_IN_DIM],
    hid: [f32; AEC_RES_HID_DIM],
    gru_gi: [f32; 3 * AEC_RES_HID_DIM],
    gru_gh: [f32; 3 * AEC_RES_HID_DIM],
    gru_next: [f32; AEC_RES_HID_DIM],
    out_raw: [f32; NB_ERB],
    stft_tmp: [f32; N_FFT],
    spec_tmp_re: [f32; FREQ_BINS],
    spec_tmp_im: [f32; FREQ_BINS],
    echo_nonzero: bool,
    far_nonzero: bool,
}

impl AecPipelineState {
    pub fn new() -> Self {
        Self {
            linear: LinearAec::new(),
            leveler: RustInputLeveler::new(),
            prev_echo_pcm: [0.0; HOP_LEN],
            prev_far_pcm: [0.0; HOP_LEN],
            echo_spec_re: vec![0.0; DF_ORDER * FREQ_BINS],
            echo_spec_im: vec![0.0; DF_ORDER * FREQ_BINS],
            far_spec_re: vec![0.0; DF_ORDER * FREQ_BINS],
            far_spec_im: vec![0.0; DF_ORDER * FREQ_BINS],
            far_active_hist: [false; DF_ORDER],
            erle_db_hist: [0.0; DF_ORDER],
            hist_head: DF_ORDER - 1,
            cross_ey_re: [0.0; NB_ERB],
            cross_ey_im: [0.0; NB_ERB],
            cross_ef_re: [0.0; NB_ERB],
            cross_ef_im: [0.0; NB_ERB],
            pow_e_ema: [0.0; NB_ERB],
            pow_y_ema: [0.0; NB_ERB],
            pow_f_ema: [0.0; NB_ERB],
            aec_gru_h: [0.0; AEC_RES_HID_DIM],
            feats: [0.0; AEC_RES_IN_DIM],
            hid: [0.0; AEC_RES_HID_DIM],
            gru_gi: [0.0; 3 * AEC_RES_HID_DIM],
            gru_gh: [0.0; 3 * AEC_RES_HID_DIM],
            gru_next: [0.0; AEC_RES_HID_DIM],
            out_raw: [0.0; NB_ERB],
            stft_tmp: [0.0; N_FFT],
            spec_tmp_re: [0.0; FREQ_BINS],
            spec_tmp_im: [0.0; FREQ_BINS],
            echo_nonzero: false,
            far_nonzero: false,
        }
    }

    pub fn reset(&mut self) {
        self.linear.reset();
        self.leveler.reset();
        self.prev_echo_pcm.fill(0.0);
        self.prev_far_pcm.fill(0.0);
        self.echo_spec_re.fill(0.0);
        self.echo_spec_im.fill(0.0);
        self.far_spec_re.fill(0.0);
        self.far_spec_im.fill(0.0);
        self.far_active_hist.fill(false);
        self.erle_db_hist.fill(0.0);
        self.hist_head = DF_ORDER - 1;
        self.cross_ey_re.fill(0.0);
        self.cross_ey_im.fill(0.0);
        self.cross_ef_re.fill(0.0);
        self.cross_ef_im.fill(0.0);
        self.pow_e_ema.fill(0.0);
        self.pow_y_ema.fill(0.0);
        self.pow_f_ema.fill(0.0);
        self.aec_gru_h.fill(0.0);
        self.echo_nonzero = false;
        self.far_nonzero = false;
    }

    /// Analyze leveled `echo_est` and `far_aligned` with the exact DF3 Vorbis window & WNORM
    /// and enqueue into the 5-frame ring buffers aligned with `NsEngine::spec_hist`.
    pub fn push_aligned_signals(
        &mut self,
        leveled_echo: &[f32; HOP_LEN],
        leveled_far: &[f32; HOP_LEN],
        far_active: bool,
        erle_db: f32,
        window: &[f32; N_FFT],
        fft: &mut RealFft960,
    ) {
        self.hist_head = (self.hist_head + 1) % DF_ORDER;
        let off = self.hist_head * FREQ_BINS;
        self.far_active_hist[self.hist_head] = far_active;
        self.erle_db_hist[self.hist_head] = erle_db;

        let cur_echo_nz = leveled_echo.iter().any(|&v| v != 0.0);
        if cur_echo_nz || self.echo_nonzero {
            for i in 0..HOP_LEN {
                self.stft_tmp[i] = self.prev_echo_pcm[i] * window[i];
                self.stft_tmp[HOP_LEN + i] = leveled_echo[i] * window[HOP_LEN + i];
            }
            fft.rfft(&self.stft_tmp, &mut self.spec_tmp_re, &mut self.spec_tmp_im);
            for f in 0..FREQ_BINS {
                self.echo_spec_re[off + f] = self.spec_tmp_re[f] * WNORM;
                self.echo_spec_im[off + f] = self.spec_tmp_im[f] * WNORM;
            }
            self.prev_echo_pcm.copy_from_slice(leveled_echo);
            self.echo_nonzero = cur_echo_nz;
        } else {
            self.echo_spec_re[off..off + FREQ_BINS].fill(0.0);
            self.echo_spec_im[off..off + FREQ_BINS].fill(0.0);
        }

        let cur_far_nz = leveled_far.iter().any(|&v| v != 0.0);
        if cur_far_nz || self.far_nonzero {
            for i in 0..HOP_LEN {
                self.stft_tmp[i] = self.prev_far_pcm[i] * window[i];
                self.stft_tmp[HOP_LEN + i] = leveled_far[i] * window[HOP_LEN + i];
            }
            fft.rfft(&self.stft_tmp, &mut self.spec_tmp_re, &mut self.spec_tmp_im);
            for f in 0..FREQ_BINS {
                self.far_spec_re[off + f] = self.spec_tmp_re[f] * WNORM;
                self.far_spec_im[off + f] = self.spec_tmp_im[f] * WNORM;
            }
            self.prev_far_pcm.copy_from_slice(leveled_far);
            self.far_nonzero = cur_far_nz;
        } else {
            self.far_spec_re[off..off + FREQ_BINS].fill(0.0);
            self.far_spec_im[off..off + FREQ_BINS].fill(0.0);
        }
    }

    /// Apply post-BWE 32-band neural residual echo suppression mask at delayed frame `t - 2`.
    /// When `far_active` at `t - 2` is false, decays coherence/GRU state and bypasses `s_hat` identically.
    pub fn apply_res_frame(
        &mut self,
        w: &AecResWeights,
        s_hat_re: &mut [f32; FREQ_BINS],
        s_hat_im: &mut [f32; FREQ_BINS],
        spec_err_re: &[f32], // FREQ_BINS at cur_slot (post-declip linear error spectrum)
        spec_err_im: &[f32],
        ex_err: &[f32; NB_ERB],
        erb_starts: &[usize; NB_ERB],
        erb_lens: &[usize; NB_ERB],
        bin_to_erb: &[u8; FREQ_BINS],
    ) {
        let cur_slot = (self.hist_head + 1 + (DF_ORDER - 1 - DF_LOOKAHEAD)) % DF_ORDER;
        if !self.far_active_hist[cur_slot] {
            // Exact identity bypass on near-end-only / silent-render streams; gently decay state
            for b in 0..NB_ERB {
                self.cross_ey_re[b] *= AEC_COH_ALPHA;
                self.cross_ey_im[b] *= AEC_COH_ALPHA;
                self.cross_ef_re[b] *= AEC_COH_ALPHA;
                self.cross_ef_im[b] *= AEC_COH_ALPHA;
                self.pow_e_ema[b] *= AEC_COH_ALPHA;
                self.pow_y_ema[b] *= AEC_COH_ALPHA;
                self.pow_f_ema[b] *= AEC_COH_ALPHA;
            }
            for h in self.aec_gru_h.iter_mut() {
                *h *= 0.85;
            }
            return;
        }

        let off = cur_slot * FREQ_BINS;
        let one_m_a = 1.0f32 - AEC_COH_ALPHA;

        for b in 0..NB_ERB {
            let s = erb_starts[b];
            let l = erb_lens[b];
            let inv_l = 1.0f32 / (l as f32);

            let mut sum_out = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut sum_f = 0.0f32;
            let mut cy_re = 0.0f32;
            let mut cy_im = 0.0f32;
            let mut cf_re = 0.0f32;
            let mut cf_im = 0.0f32;

            for f in s..(s + l) {
                let or = s_hat_re[f];
                let oi = s_hat_im[f];
                sum_out += or * or + oi * oi;

                let er = spec_err_re[f];
                let ei = spec_err_im[f];
                let yr = self.echo_spec_re[off + f];
                let yi = self.echo_spec_im[off + f];
                let fr = self.far_spec_re[off + f];
                let fi = self.far_spec_im[off + f];

                sum_y += yr * yr + yi * yi;
                sum_f += fr * fr + fi * fi;
                // E * conj(Y) and E * conj(F)
                cy_re += er * yr + ei * yi;
                cy_im += ei * yr - er * yi;
                cf_re += er * fr + ei * fi;
                cf_im += ei * fr - er * fi;
            }

            let e_out = sum_out * inv_l;
            let e_err = ex_err[b];
            let e_y = sum_y * inv_l;
            let e_f = sum_f * inv_l;
            let sum_e = e_err * (l as f32);

            self.cross_ey_re[b] = AEC_COH_ALPHA * self.cross_ey_re[b] + one_m_a * cy_re;
            self.cross_ey_im[b] = AEC_COH_ALPHA * self.cross_ey_im[b] + one_m_a * cy_im;
            self.cross_ef_re[b] = AEC_COH_ALPHA * self.cross_ef_re[b] + one_m_a * cf_re;
            self.cross_ef_im[b] = AEC_COH_ALPHA * self.cross_ef_im[b] + one_m_a * cf_im;
            self.pow_e_ema[b] = AEC_COH_ALPHA * self.pow_e_ema[b] + one_m_a * sum_e;
            self.pow_y_ema[b] = AEC_COH_ALPHA * self.pow_y_ema[b] + one_m_a * sum_y;
            self.pow_f_ema[b] = AEC_COH_ALPHA * self.pow_f_ema[b] + one_m_a * sum_f;

            let num_ey = self.cross_ey_re[b] * self.cross_ey_re[b]
                + self.cross_ey_im[b] * self.cross_ey_im[b];
            let c_ey = (num_ey / (self.pow_e_ema[b] * self.pow_y_ema[b] + 1e-18)).clamp(0.0, 1.0);

            let num_ef = self.cross_ef_re[b] * self.cross_ef_re[b]
                + self.cross_ef_im[b] * self.cross_ef_im[b];
            let c_ef = (num_ef / (self.pow_e_ema[b] * self.pow_f_ema[b] + 1e-18)).clamp(0.0, 1.0);

            self.feats[b] = ((ln_f32(e_out + 1e-12) + 10.0) * 0.2).clamp(-3.0, 3.0);
            self.feats[NB_ERB + b] =
                (ln_f32((e_y + 1e-12) / (e_out + 1e-12)) * 0.25).clamp(-3.0, 3.0);
            self.feats[2 * NB_ERB + b] =
                (ln_f32((e_f + 1e-12) / (e_out + 1e-12)) * 0.25).clamp(-3.0, 3.0);
            self.feats[3 * NB_ERB + b] =
                (ln_f32((e_out + 1e-12) / (e_err + 1e-12)) * 0.25).clamp(-3.0, 3.0);
            self.feats[4 * NB_ERB + b] = c_ey;
            self.feats[5 * NB_ERB + b] = c_ef;
        }
        self.feats[6 * NB_ERB] = (self.erle_db_hist[cur_slot] * 0.04).clamp(0.0, 1.5);

        matvec_bias(
            &mut self.hid,
            &w.aec_in.weight,
            &self.feats,
            &w.aec_in.bias,
            AEC_RES_HID_DIM,
            AEC_RES_IN_DIM,
        );
        silu_inplace(&mut self.hid);
        gru_step(
            &self.hid,
            &self.aec_gru_h,
            &w.aec_gru.w_ih,
            &w.aec_gru.w_hh,
            &w.aec_gru.b_ih,
            &w.aec_gru.b_hh,
            AEC_RES_HID_DIM,
            AEC_RES_HID_DIM,
            &mut self.gru_gi,
            &mut self.gru_gh,
            &mut self.gru_next,
        );
        self.aec_gru_h = self.gru_next;
        matvec_bias(
            &mut self.out_raw,
            &w.aec_out.weight,
            &self.aec_gru_h,
            &w.aec_out.bias,
            NB_ERB,
            AEC_RES_HID_DIM,
        );

        let mut g_erb = [1.0f32; NB_ERB];
        for b in 0..NB_ERB {
            g_erb[b] = AEC_MIN_GAIN + (1.0 - AEC_MIN_GAIN) * sigmoid_f32(self.out_raw[b]);
        }
        for f in 0..FREQ_BINS {
            let g = g_erb[bin_to_erb[f] as usize];
            s_hat_re[f] *= g;
            s_hat_im[f] *= g;
        }
    }
}

/// Native-only C-ABI batch runner for Python training data generation (bit-exact with WASM!).
/// Compiled into `libtrill_wasm.so` on Linux/macOS; omitted from `wasm32` targets (0 bytes WASM cost).
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub unsafe extern "C" fn trill_linear_aec_run_batch(
    mic_ptr: *const f32,
    far_ptr: *const f32,
    n_hops: usize,
    out_lin_err: *mut f32,
    out_echo_est: *mut f32,
    out_far_aligned: *mut f32,
    out_far_active: *mut u8,
    out_erle_db: *mut f32,
    out_leveler_gains: *mut f32,
    apply_leveler: u32,
) {
    if mic_ptr.is_null()
        || far_ptr.is_null()
        || out_lin_err.is_null()
        || out_echo_est.is_null()
        || out_far_aligned.is_null()
        || out_far_active.is_null()
        || out_erle_db.is_null()
        || n_hops == 0
    {
        return;
    }
    let mut aec = LinearAec::new();
    let mut leveler = RustInputLeveler::new();
    let mut fft = RealFft960::new();
    let total = n_hops * HOP_LEN;
    let mic_all = core::slice::from_raw_parts(mic_ptr, total);
    let far_all = core::slice::from_raw_parts(far_ptr, total);
    let err_all = core::slice::from_raw_parts_mut(out_lin_err, total);
    let echo_all = core::slice::from_raw_parts_mut(out_echo_est, total);
    let far_al_all = core::slice::from_raw_parts_mut(out_far_aligned, total);
    let active_all = core::slice::from_raw_parts_mut(out_far_active, n_hops);
    let erle_all = core::slice::from_raw_parts_mut(out_erle_db, n_hops);
    let mut gains_all = if out_leveler_gains.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(out_leveler_gains, total))
    };

    let mut gains_buf = [1.0f32; HOP_LEN];
    for h in 0..n_hops {
        let s = h * HOP_LEN;
        let m: &[f32; HOP_LEN] = &*(mic_all[s..s + HOP_LEN].as_ptr() as *const [f32; HOP_LEN]);
        let f: &[f32; HOP_LEN] = &*(far_all[s..s + HOP_LEN].as_ptr() as *const [f32; HOP_LEN]);
        let mut res = aec.process_hop(m, Some(f), &mut fft);
        if apply_leveler != 0 {
            leveler.boost(
                &mut res.lin_err,
                &mut res.echo_est,
                &mut res.far_aligned,
                Some(&mut gains_buf),
            );
        } else {
            gains_buf.fill(1.0);
        }
        err_all[s..s + HOP_LEN].copy_from_slice(&res.lin_err);
        echo_all[s..s + HOP_LEN].copy_from_slice(&res.echo_est);
        far_al_all[s..s + HOP_LEN].copy_from_slice(&res.far_aligned);
        active_all[h] = if res.far_active { 1 } else { 0 };
        erle_all[h] = res.erle_db_est;
        if let Some(ref mut g_slice) = gains_all {
            g_slice[s..s + HOP_LEN].copy_from_slice(&gains_buf);
        }
    }
}
