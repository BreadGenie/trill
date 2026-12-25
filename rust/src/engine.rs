use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::aec::AecPipelineState;
use crate::bwe_declip::BweDeclipState;
use crate::fft::{RealFft960, FREQ_BINS, N_FFT};
use crate::math::{ln_f32, pow_f32, sigmoid_f32, sin_cos_f64, sin_f64, sqrt_f32, tanh_f32, PI_F64};
use crate::simd::{
    conv3x3_fpad1, df_convp_dw, dw_conv1x3, dw_convt1x3_s2, grouped_linear, gru_step, matvec_bias,
    pw_conv_relu, sigmoid_inplace, silu_inplace, tanh_inplace,
};
use crate::weights::{
    Weights, FILM_TOTAL_DIM, FLAG_AEC, FLAG_BWE_DECLIP, FLAG_ERB_BOOST, FLAG_SIGNED_EQ,
    FLAG_SPEAKER_FILM, SPK_EMB_DIM,
};

pub const SAMPLE_RATE: usize = 48000;
pub const HOP_LEN: usize = 480;
const NB_ERB: usize = 32;
const NB_DF: usize = 96;
const DF_ORDER: usize = 5;
const DF_LOOKAHEAD: usize = 2;
const CONV_CH: usize = 64;
const EMB_DIM: usize = 512;
const HID_DIM: usize = 256;
const CORR_HID: usize = 64;
const CORR_IN_V5: usize = EMB_DIM + 3 * NB_ERB;
const CORR_IN_MAX: usize = EMB_DIM + 4 * NB_ERB;
const CORR_OUT_V5: usize = 2 * NB_ERB + 2 * NB_DF;
const CORR_OUT_MAX: usize = 3 * NB_ERB + 2 * NB_DF;
const MIC_TILT_ALPHA: f32 = 0.04;
const EQ_SMOOTH_ALPHA: f32 = 0.85;
const FILM_SCALE: f32 = 1.5;
const FILM_OFF_ENC_PRE: usize = 0;
const FILM_OFF_ENC_POST: usize = 512;
const FILM_OFF_ERB_DEC: usize = 1024;
const FILM_OFF_DF_DEC: usize = 1536;
const FILM_OFF_CORR: usize = 1792;
const WNORM: f32 = 1.0 / (N_FFT as f32);
const TEN_OVER_LN10: f32 = 4.342944819032518;

pub struct NsEngine {
    weights: Weights,
    fft: Box<RealFft960>,
    window: [f32; N_FFT],
    w_taper: [f32; NB_DF],
    erb_init: [f32; NB_ERB],
    unit_init: [f32; NB_DF],
    erb_starts: [usize; NB_ERB],
    erb_lens: [usize; NB_ERB],
    bin_to_erb: [u8; FREQ_BINS],

    prev_pcm: [f32; HOP_LEN],
    ola_buf: [f32; HOP_LEN],
    erb_state: [f32; NB_ERB],
    unit_state: [f32; NB_DF],

    erb_conv0_buf: Vec<f32>,
    erb_conv0_head: usize,
    df_conv0_buf: Vec<f32>,
    df_conv0_head: usize,
    df_convp_buf: Vec<f32>,
    df_convp_head: usize,

    spec_hist_re: Vec<f32>,
    spec_hist_im: Vec<f32>,
    spec_hist_head: usize,

    enc_gru_h: [f32; HID_DIM],
    erb_gru_h0: [f32; HID_DIM],
    erb_gru_h1: [f32; HID_DIM],
    df_gru_h0: [f32; HID_DIM],
    df_gru_h1: [f32; HID_DIM],
    corr_gru_h: [f32; CORR_HID],
    frame_idx: usize,

    stft_in: [f32; N_FFT],
    spec_re: [f32; FREQ_BINS],
    spec_im: [f32; FREQ_BINS],
    time_out: [f32; N_FFT],

    feat_erb: [f32; NB_ERB],
    feat_spec: [f32; 2 * NB_DF],
    e0: Vec<f32>,
    e1: Vec<f32>,
    e2: Vec<f32>,
    e3: Vec<f32>,
    c0: Vec<f32>,
    c1: Vec<f32>,
    tmp_64_96: Vec<f32>,
    tmp_64_48: Vec<f32>,
    tmp_64_32: Vec<f32>,
    tmp_64_16: Vec<f32>,
    tmp_64_8: Vec<f32>,
    c1_t: Vec<f32>,
    e3_t: [f32; EMB_DIM],
    cemb: [f32; EMB_DIM],
    emb_h: [f32; HID_DIM],
    emb: [f32; EMB_DIM],
    d_emb: [f32; EMB_DIM],
    skip_sum: Vec<f32>,
    c0p_dw: Vec<f32>,
    c0p: Vec<f32>,
    fout: Vec<f32>,
    df_coefs: Vec<f32>,
    mask_erb: [f32; NB_ERB],
    gru_gi: Vec<f32>,
    gru_gh: Vec<f32>,
    gru_next: [f32; HID_DIM],
    fskip: [f32; HID_DIM],

    sy_re: [f32; FREQ_BINS],
    sy_im: [f32; FREQ_BINS],
    sr_re: [f32; FREQ_BINS],
    sr_im: [f32; FREQ_BINS],
    s_hat_re: [f32; FREQ_BINS],
    s_hat_im: [f32; FREQ_BINS],
    corr_in_vec: [f32; CORR_IN_MAX],
    corr_in_dim: usize,
    corr_h: [f32; CORR_HID],
    corr_raw: [f32; CORR_OUT_MAX],
    corr_out_dim: usize,
    has_erb_boost: bool,
    has_signed_eq: bool,
    has_speaker_film: bool,
    film_active: bool,
    film_g: Vec<f32>,
    film_b: Vec<f32>,
    max_atten: f32,
    max_boost: f32,
    max_eq_db: f32,
    mic_tilt_state: [f32; NB_ERB],
    eq_db_state: [f32; NB_ERB],
    corr_gi: [f32; 3 * CORR_HID],
    corr_gh: [f32; 3 * CORR_HID],
    corr_next: [f32; CORR_HID],
    a_erb: [f32; NB_ERB],
    b_erb: [f32; NB_ERB],
    g_erb: [f32; NB_ERB],
    bwe_declip: Option<Box<BweDeclipState>>,
    has_aec: bool,
    aec_pipe: Option<Box<AecPipelineState>>,
}

impl NsEngine {
    pub fn from_weights_bytes(bytes: &[u8]) -> Option<Self> {
        let weights = Weights::from_bytes(bytes)?;
        let has_signed_eq = (weights.cfg.flags & FLAG_SIGNED_EQ) != 0;
        let has_erb_boost = (weights.cfg.flags & FLAG_ERB_BOOST) != 0 || has_signed_eq;
        let has_speaker_film = (weights.cfg.flags & FLAG_SPEAKER_FILM) != 0 && weights.spk_film.is_some();
        let has_bwe_declip = (weights.cfg.flags & FLAG_BWE_DECLIP) != 0 && weights.bwe_declip.is_some();
        let has_aec = (weights.cfg.flags & FLAG_AEC) != 0 && weights.aec_res.is_some();
        let corr_in_dim = if has_signed_eq {
            CORR_IN_MAX
        } else {
            CORR_IN_V5
        };
        let corr_out_dim = if has_erb_boost {
            CORR_OUT_MAX
        } else {
            CORR_OUT_V5
        };
        let max_atten = if has_erb_boost { 0.85 } else { 0.75 };
        let max_boost = if has_erb_boost && !has_signed_eq { 1.5 } else { 0.0 };
        let max_eq_db = if has_signed_eq { 12.0 } else { 0.0 };
        let mut window = [0.0f32; N_FFT];
        let half = (N_FFT / 2) as f64;
        for i in 0..N_FFT {
            let inner = sin_f64(0.5 * PI_F64 * ((i as f64) + 0.5) / half);
            window[i] = sin_f64(0.5 * PI_F64 * inner * inner) as f32;
        }

        let mut w_taper = [1.0f32; NB_DF];
        let fade_len = NB_DF - 1 - 80;
        for i in 0..=fade_len {
            let angle = PI_F64 * (i as f64) / (fade_len as f64);
            let (_, c) = sin_cos_f64(angle);
            w_taper[80 + i] = (0.5 * (1.0 + c)) as f32;
        }

        let mut erb_init = [0.0f32; NB_ERB];
        for i in 0..NB_ERB {
            let t = (i as f32) / ((NB_ERB - 1) as f32);
            erb_init[i] = -60.0 + (-90.0 - -60.0) * t;
        }

        let mut unit_init = [0.0f32; NB_DF];
        for i in 0..NB_DF {
            let t = (i as f32) / ((NB_DF - 1) as f32);
            unit_init[i] = 0.001 + (0.0001 - 0.001) * t;
        }

        let mut erb_starts = [0usize; NB_ERB];
        let mut erb_lens = [0usize; NB_ERB];
        let mut bin_to_erb = [0u8; FREQ_BINS];
        let mut cur = 0usize;
        for b in 0..NB_ERB {
            let w = weights.erb_widths[b] as usize;
            erb_starts[b] = cur;
            erb_lens[b] = w;
            for f in cur..cur + w {
                bin_to_erb[f] = b as u8;
            }
            cur += w;
        }

        let mut engine = Self {
            weights,
            fft: Box::new(RealFft960::new()),
            window,
            w_taper,
            erb_init,
            unit_init,
            erb_starts,
            erb_lens,
            bin_to_erb,
            prev_pcm: [0.0; HOP_LEN],
            ola_buf: [0.0; HOP_LEN],
            erb_state: erb_init,
            unit_state: unit_init,
            erb_conv0_buf: vec![0.0; 3 * NB_ERB],
            erb_conv0_head: 2,
            df_conv0_buf: vec![0.0; 2 * 3 * NB_DF],
            df_conv0_head: 2,
            df_convp_buf: vec![0.0; DF_ORDER * CONV_CH * NB_DF],
            df_convp_head: DF_ORDER - 1,
            spec_hist_re: vec![0.0; DF_ORDER * FREQ_BINS],
            spec_hist_im: vec![0.0; DF_ORDER * FREQ_BINS],
            spec_hist_head: DF_ORDER - 1,
            enc_gru_h: [0.0; HID_DIM],
            erb_gru_h0: [0.0; HID_DIM],
            erb_gru_h1: [0.0; HID_DIM],
            df_gru_h0: [0.0; HID_DIM],
            df_gru_h1: [0.0; HID_DIM],
            corr_gru_h: [0.0; CORR_HID],
            frame_idx: 0,
            stft_in: [0.0; N_FFT],
            spec_re: [0.0; FREQ_BINS],
            spec_im: [0.0; FREQ_BINS],
            time_out: [0.0; N_FFT],
            feat_erb: [0.0; NB_ERB],
            feat_spec: [0.0; 2 * NB_DF],
            e0: vec![0.0; CONV_CH * 32],
            e1: vec![0.0; CONV_CH * 16],
            e2: vec![0.0; CONV_CH * 8],
            e3: vec![0.0; CONV_CH * 8],
            c0: vec![0.0; CONV_CH * NB_DF],
            c1: vec![0.0; CONV_CH * 48],
            tmp_64_96: vec![0.0; CONV_CH * NB_DF],
            tmp_64_48: vec![0.0; CONV_CH * 48],
            tmp_64_32: vec![0.0; CONV_CH * 32],
            tmp_64_16: vec![0.0; CONV_CH * 16],
            tmp_64_8: vec![0.0; CONV_CH * 8],
            c1_t: vec![0.0; CONV_CH * 48],
            e3_t: [0.0; EMB_DIM],
            cemb: [0.0; EMB_DIM],
            emb_h: [0.0; HID_DIM],
            emb: [0.0; EMB_DIM],
            d_emb: [0.0; EMB_DIM],
            skip_sum: vec![0.0; CONV_CH * 32],
            c0p_dw: vec![0.0; 10 * NB_DF],
            c0p: vec![0.0; 10 * NB_DF],
            fout: vec![0.0; NB_DF * 10],
            df_coefs: vec![0.0; NB_DF * 10],
            mask_erb: [0.0; NB_ERB],
            gru_gi: vec![0.0; 3 * HID_DIM],
            gru_gh: vec![0.0; 3 * HID_DIM],
            gru_next: [0.0; HID_DIM],
            fskip: [0.0; HID_DIM],
            sy_re: [0.0; FREQ_BINS],
            sy_im: [0.0; FREQ_BINS],
            sr_re: [0.0; FREQ_BINS],
            sr_im: [0.0; FREQ_BINS],
            s_hat_re: [0.0; FREQ_BINS],
            s_hat_im: [0.0; FREQ_BINS],
            corr_in_vec: [0.0; CORR_IN_MAX],
            corr_in_dim,
            corr_h: [0.0; CORR_HID],
            corr_raw: [0.0; CORR_OUT_MAX],
            corr_out_dim,
            has_erb_boost,
            has_signed_eq,
            has_speaker_film,
            film_active: false,
            film_g: vec![1.0; FILM_TOTAL_DIM],
            film_b: vec![0.0; FILM_TOTAL_DIM],
            max_atten,
            max_boost,
            max_eq_db,
            mic_tilt_state: [0.0; NB_ERB],
            eq_db_state: [0.0; NB_ERB],
            corr_gi: [0.0; 3 * CORR_HID],
            corr_gh: [0.0; 3 * CORR_HID],
            corr_next: [0.0; CORR_HID],
            a_erb: [0.0; NB_ERB],
            b_erb: [0.0; NB_ERB],
            g_erb: [1.0; NB_ERB],
            bwe_declip: if has_bwe_declip {
                Some(Box::new(BweDeclipState::new()))
            } else {
                None
            },
            has_aec,
            aec_pipe: if has_aec {
                Some(Box::new(AecPipelineState::new()))
            } else {
                None
            },
        };
        engine.reset();
        Some(engine)
    }

    pub fn has_aec(&self) -> bool {
        self.has_aec
    }

    pub fn reset(&mut self) {
        self.prev_pcm = [0.0; HOP_LEN];
        self.ola_buf = [0.0; HOP_LEN];
        self.erb_state = self.erb_init;
        self.unit_state = self.unit_init;
        self.erb_conv0_buf.fill(0.0);
        self.erb_conv0_head = 2;
        self.df_conv0_buf.fill(0.0);
        self.df_conv0_head = 2;
        self.df_convp_buf.fill(0.0);
        self.df_convp_head = DF_ORDER - 1;
        self.spec_hist_re.fill(0.0);
        self.spec_hist_im.fill(0.0);
        self.spec_hist_head = DF_ORDER - 1;
        self.enc_gru_h = [0.0; HID_DIM];
        self.erb_gru_h0 = [0.0; HID_DIM];
        self.erb_gru_h1 = [0.0; HID_DIM];
        self.df_gru_h0 = [0.0; HID_DIM];
        self.df_gru_h1 = [0.0; HID_DIM];
        self.corr_gru_h = [0.0; CORR_HID];
        self.mic_tilt_state = [0.0; NB_ERB];
        self.eq_db_state = [0.0; NB_ERB];
        if let Some(bd) = self.bwe_declip.as_mut() {
            bd.reset();
        }
        if let Some(pipe) = self.aec_pipe.as_mut() {
            pipe.reset();
        }
        self.frame_idx = 0;
    }

    pub fn set_speaker_embedding(&mut self, emb: &[f32]) -> bool {
        if !self.has_speaker_film || emb.len() != SPK_EMB_DIM {
            self.film_active = false;
            return false;
        }
        let mut norm_sq = 0.0f32;
        for &v in emb {
            if !v.is_finite() {
                self.film_active = false;
                return false;
            }
            norm_sq += v * v;
        }
        if !norm_sq.is_finite() || norm_sq < 0.01 || norm_sq > 100.0 {
            self.film_active = false;
            return false;
        }
        let spk_w = match self.weights.spk_film.as_ref() {
            Some(w) => w,
            None => {
                self.film_active = false;
                return false;
            }
        };
        let inv_norm = 1.0 / sqrt_f32(norm_sq);
        let mut unit_emb = [0.0f32; SPK_EMB_DIM];
        for i in 0..SPK_EMB_DIM {
            unit_emb[i] = emb[i] * inv_norm;
        }
        let mut h = [0.0f32; 128];
        matvec_bias(&mut h, &spk_w.fc1.weight, &unit_emb, &spk_w.fc1.bias, 128, SPK_EMB_DIM);
        silu_inplace(&mut h);
        let mut raw = vec![0.0f32; 2 * FILM_TOTAL_DIM];
        matvec_bias(&mut raw, &spk_w.fc2.weight, &h, &spk_w.fc2.bias, 2 * FILM_TOTAL_DIM, 128);
        let mut next_g = vec![0.0f32; FILM_TOTAL_DIM];
        let mut next_b = vec![0.0f32; FILM_TOTAL_DIM];
        for i in 0..FILM_TOTAL_DIM {
            let g = 1.0 + FILM_SCALE * tanh_f32(raw[i]);
            let b = FILM_SCALE * tanh_f32(raw[FILM_TOTAL_DIM + i]);
            if !g.is_finite() || !b.is_finite() {
                self.film_active = false;
                return false;
            }
            next_g[i] = g;
            next_b[i] = b;
        }
        self.film_g.copy_from_slice(&next_g);
        self.film_b.copy_from_slice(&next_b);
        self.film_active = true;
        true
    }

    pub fn clear_speaker_embedding(&mut self) {
        self.film_active = false;
    }

    pub fn process_frame(&mut self, input: &[f32; HOP_LEN], output: &mut [f32; HOP_LEN]) {
        self.process_frame_core(input, output, false);
    }

    /// Two-input Hybrid Neural AEC frame step:
    /// raw mic + raw far -> Linear PBFDAF -> downstream RustInputLeveler ->
    /// Declip -> DF3 -> Correction -> BWE -> AecResHead -> iSTFT -> delayed gain restore.
    pub fn process_frame_aec(
        &mut self,
        mic: &[f32; HOP_LEN],
        far: &[f32; HOP_LEN],
        output: &mut [f32; HOP_LEN],
    ) {
        if self.aec_pipe.is_none() {
            self.aec_pipe = Some(Box::new(AecPipelineState::new()));
        }
        let lin_err = {
            let pipe = self.aec_pipe.as_mut().unwrap();
            let mut res = pipe.linear.process_hop(mic, Some(far), &mut self.fft);
            pipe.leveler
                .boost(&mut res.lin_err, &mut res.echo_est, &mut res.far_aligned, None);
            pipe.push_aligned_signals(
                &res.echo_est,
                &res.far_aligned,
                res.far_active,
                res.erle_db_est,
                &self.window,
                &mut self.fft,
            );
            res.lin_err
        };
        self.process_frame_core(&lin_err, output, true);
        if let Some(pipe) = self.aec_pipe.as_ref() {
            pipe.leveler.restore(output);
        }
    }

    fn process_frame_core(
        &mut self,
        input: &[f32; HOP_LEN],
        output: &mut [f32; HOP_LEN],
        aec_mode: bool,
    ) {
        let mut sanitized = [0.0f32; HOP_LEN];
        for i in 0..HOP_LEN {
            let v = input[i];
            sanitized[i] = if v.is_finite() { v } else { 0.0 };
        }
        let frame_in: &[f32; HOP_LEN] = if let (Some(bd), Some(bd_w)) =
            (self.bwe_declip.as_mut(), self.weights.bwe_declip.as_ref())
        {
            bd.pre_process_hop(&sanitized, bd_w, &self.window, &mut self.fft)
        } else {
            &sanitized
        };
        for i in 0..HOP_LEN {
            self.stft_in[i] = self.prev_pcm[i] * self.window[i];
            self.stft_in[HOP_LEN + i] = frame_in[i] * self.window[HOP_LEN + i];
        }
        self.prev_pcm.copy_from_slice(frame_in);

        self.fft.rfft(&self.stft_in, &mut self.spec_re, &mut self.spec_im);
        for f in 0..FREQ_BINS {
            self.spec_re[f] *= WNORM;
            self.spec_im[f] *= WNORM;
        }

        self.spec_hist_head = (self.spec_hist_head + 1) % DF_ORDER;
        let sh_off = self.spec_hist_head * FREQ_BINS;
        self.spec_hist_re[sh_off..sh_off + FREQ_BINS].copy_from_slice(&self.spec_re);
        self.spec_hist_im[sh_off..sh_off + FREQ_BINS].copy_from_slice(&self.spec_im);

        let alpha = self.weights.cfg.norm_alpha;
        let one_minus_alpha = 1.0 - alpha;

        for b in 0..NB_ERB {
            let s = self.erb_starts[b];
            let l = self.erb_lens[b];
            let mut sum_p = 0.0f32;
            for f in s..s + l {
                let re = self.spec_re[f];
                let im = self.spec_im[f];
                sum_p += re * re + im * im;
            }
            let e = sum_p / (l as f32);
            let db = ln_f32(e + 1e-10) * TEN_OVER_LN10;
            let st = db * one_minus_alpha + self.erb_state[b] * alpha;
            self.erb_state[b] = st;
            self.feat_erb[b] = (db - st) * (1.0 / 40.0);
        }

        for f in 0..NB_DF {
            let re = self.spec_re[f];
            let im = self.spec_im[f];
            let mag = sqrt_f32(re * re + im * im);
            let st = mag * one_minus_alpha + self.unit_state[f] * alpha;
            self.unit_state[f] = st;
            let d = sqrt_f32(st);
            let denom = if d < 1e-12 { 1e-12 } else { d };
            self.feat_spec[f] = re / denom;
            self.feat_spec[NB_DF + f] = im / denom;
        }

        let w = &self.weights;

        self.erb_conv0_head = (self.erb_conv0_head + 1) % 3;
        self.erb_conv0_buf[self.erb_conv0_head * NB_ERB..(self.erb_conv0_head + 1) * NB_ERB]
            .copy_from_slice(&self.feat_erb);
        let t_slots = [
            (self.erb_conv0_head + 1) % 3,
            (self.erb_conv0_head + 2) % 3,
            self.erb_conv0_head,
        ];
        conv3x3_fpad1(
            &mut self.e0,
            &self.erb_conv0_buf,
            &w.enc_erb_conv0_w,
            Some(&w.enc_erb_conv0_b),
            t_slots,
            CONV_CH,
            1,
            NB_ERB,
            true,
        );

        dw_conv1x3(&mut self.tmp_64_16, &self.e0, &w.enc_erb_conv1.dw, CONV_CH, 32, 2);
        pw_conv_relu(
            &mut self.e1,
            &self.tmp_64_16,
            &w.enc_erb_conv1.pw,
            &w.enc_erb_conv1.bias,
            CONV_CH,
            CONV_CH,
            16,
        );

        dw_conv1x3(&mut self.tmp_64_8, &self.e1, &w.enc_erb_conv2.dw, CONV_CH, 16, 2);
        pw_conv_relu(
            &mut self.e2,
            &self.tmp_64_8,
            &w.enc_erb_conv2.pw,
            &w.enc_erb_conv2.bias,
            CONV_CH,
            CONV_CH,
            8,
        );

        dw_conv1x3(&mut self.tmp_64_8, &self.e2, &w.enc_erb_conv3.dw, CONV_CH, 8, 1);
        pw_conv_relu(
            &mut self.e3,
            &self.tmp_64_8,
            &w.enc_erb_conv3.pw,
            &w.enc_erb_conv3.bias,
            CONV_CH,
            CONV_CH,
            8,
        );

        self.df_conv0_head = (self.df_conv0_head + 1) % 3;
        let d_off = self.df_conv0_head * NB_DF;
        self.df_conv0_buf[d_off..d_off + NB_DF].copy_from_slice(&self.feat_spec[..NB_DF]);
        let d1_off = (3 + self.df_conv0_head) * NB_DF;
        self.df_conv0_buf[d1_off..d1_off + NB_DF].copy_from_slice(&self.feat_spec[NB_DF..]);
        let dt_slots = [
            (self.df_conv0_head + 1) % 3,
            (self.df_conv0_head + 2) % 3,
            self.df_conv0_head,
        ];
        conv3x3_fpad1(
            &mut self.tmp_64_96,
            &self.df_conv0_buf,
            &w.enc_df_conv0.dw,
            None,
            dt_slots,
            CONV_CH,
            2,
            NB_DF,
            false,
        );
        pw_conv_relu(
            &mut self.c0,
            &self.tmp_64_96,
            &w.enc_df_conv0.pw,
            &w.enc_df_conv0.bias,
            CONV_CH,
            CONV_CH,
            NB_DF,
        );

        dw_conv1x3(&mut self.tmp_64_48, &self.c0, &w.enc_df_conv1.dw, CONV_CH, NB_DF, 2);
        pw_conv_relu(
            &mut self.c1,
            &self.tmp_64_48,
            &w.enc_df_conv1.pw,
            &w.enc_df_conv1.bias,
            CONV_CH,
            CONV_CH,
            48,
        );

        for f in 0..48 {
            for c in 0..CONV_CH {
                self.c1_t[f * CONV_CH + c] = self.c1[c * 48 + f];
            }
        }
        grouped_linear(&mut self.cemb, &w.enc_df_fc_emb_w, &self.c1_t, 32, 96, 16, true);

        for f in 0..8 {
            for c in 0..CONV_CH {
                self.e3_t[f * CONV_CH + c] = self.e3[c * 8 + f] + self.cemb[f * CONV_CH + c];
            }
        }
        if self.film_active {
            apply_film(&mut self.e3_t, &self.film_g[FILM_OFF_ENC_PRE..], &self.film_b[FILM_OFF_ENC_PRE..]);
        }
        grouped_linear(&mut self.emb_h, &w.enc_emb_gru_in_w, &self.e3_t, 16, 32, 16, true);
        gru_step(
            &self.emb_h,
            &self.enc_gru_h,
            &w.enc_emb_gru.w_ih,
            &w.enc_emb_gru.w_hh,
            &w.enc_emb_gru.b_ih,
            &w.enc_emb_gru.b_hh,
            HID_DIM,
            HID_DIM,
            &mut self.gru_gi,
            &mut self.gru_gh,
            &mut self.gru_next,
        );
        self.enc_gru_h = self.gru_next;
        grouped_linear(&mut self.emb, &w.enc_emb_gru_out_w, &self.enc_gru_h, 16, 16, 32, true);
        if self.film_active {
            apply_film(&mut self.emb, &self.film_g[FILM_OFF_ENC_POST..], &self.film_b[FILM_OFF_ENC_POST..]);
        }

        grouped_linear(&mut self.emb_h, &w.erb_dec_gru_in_w, &self.emb, 16, 32, 16, true);
        gru_step(
            &self.emb_h,
            &self.erb_gru_h0,
            &w.erb_dec_gru0.w_ih,
            &w.erb_dec_gru0.w_hh,
            &w.erb_dec_gru0.b_ih,
            &w.erb_dec_gru0.b_hh,
            HID_DIM,
            HID_DIM,
            &mut self.gru_gi,
            &mut self.gru_gh,
            &mut self.gru_next,
        );
        self.erb_gru_h0 = self.gru_next;
        gru_step(
            &self.erb_gru_h0,
            &self.erb_gru_h1,
            &w.erb_dec_gru1.w_ih,
            &w.erb_dec_gru1.w_hh,
            &w.erb_dec_gru1.b_ih,
            &w.erb_dec_gru1.b_hh,
            HID_DIM,
            HID_DIM,
            &mut self.gru_gi,
            &mut self.gru_gh,
            &mut self.gru_next,
        );
        self.erb_gru_h1 = self.gru_next;
        grouped_linear(&mut self.d_emb, &w.erb_dec_gru_out_w, &self.erb_gru_h1, 16, 16, 32, true);
        if self.film_active {
            apply_film(&mut self.d_emb, &self.film_g[FILM_OFF_ERB_DEC..], &self.film_b[FILM_OFF_ERB_DEC..]);
        }

        for c in 0..CONV_CH {
            let sw = w.erb_dec_conv3p_w[c];
            let sb = w.erb_dec_conv3p_b[c];
            for f in 0..8 {
                let p = self.e3[c * 8 + f] * sw + sb;
                let pr = if p > 0.0 { p } else { 0.0 };
                self.skip_sum[c * 8 + f] = pr + self.d_emb[f * CONV_CH + c];
            }
        }
        dw_conv1x3(
            &mut self.tmp_64_8,
            &self.skip_sum[..CONV_CH * 8],
            &w.erb_dec_convt3.dw,
            CONV_CH,
            8,
            1,
        );
        pw_conv_relu(
            &mut self.skip_sum[..CONV_CH * 8],
            &self.tmp_64_8,
            &w.erb_dec_convt3.pw,
            &w.erb_dec_convt3.bias,
            CONV_CH,
            CONV_CH,
            8,
        );

        for c in 0..CONV_CH {
            let sw = w.erb_dec_conv2p_w[c];
            let sb = w.erb_dec_conv2p_b[c];
            for f in 0..8 {
                let p = self.e2[c * 8 + f] * sw + sb;
                let pr = if p > 0.0 { p } else { 0.0 };
                self.skip_sum[c * 8 + f] += pr;
            }
        }
        dw_convt1x3_s2(&mut self.tmp_64_16, &self.skip_sum[..CONV_CH * 8], &w.erb_dec_convt2.dw, CONV_CH, 8);
        pw_conv_relu(
            &mut self.skip_sum[..CONV_CH * 16],
            &self.tmp_64_16,
            &w.erb_dec_convt2.pw,
            &w.erb_dec_convt2.bias,
            CONV_CH,
            CONV_CH,
            16,
        );

        for c in 0..CONV_CH {
            let sw = w.erb_dec_conv1p_w[c];
            let sb = w.erb_dec_conv1p_b[c];
            for f in 0..16 {
                let p = self.e1[c * 16 + f] * sw + sb;
                let pr = if p > 0.0 { p } else { 0.0 };
                self.skip_sum[c * 16 + f] += pr;
            }
        }
        dw_convt1x3_s2(&mut self.tmp_64_32, &self.skip_sum[..CONV_CH * 16], &w.erb_dec_convt1.dw, CONV_CH, 16);
        pw_conv_relu(
            &mut self.skip_sum[..CONV_CH * 32],
            &self.tmp_64_32,
            &w.erb_dec_convt1.pw,
            &w.erb_dec_convt1.bias,
            CONV_CH,
            CONV_CH,
            32,
        );

        for c in 0..CONV_CH {
            let sw = w.erb_dec_conv0p_w[c];
            let sb = w.erb_dec_conv0p_b[c];
            for f in 0..32 {
                let p = self.e0[c * 32 + f] * sw + sb;
                let pr = if p > 0.0 { p } else { 0.0 };
                self.skip_sum[c * 32 + f] += pr;
            }
        }
        let m_bias = w.erb_dec_conv0_out_b[0];
        for f in 0..32 {
            let mut s = m_bias;
            for c in 0..CONV_CH {
                let wb = c * 3;
                let xb = c * 32;
                if f > 0 {
                    s += w.erb_dec_conv0_out_w[wb] * self.skip_sum[xb + f - 1];
                }
                s += w.erb_dec_conv0_out_w[wb + 1] * self.skip_sum[xb + f];
                if f + 1 < 32 {
                    s += w.erb_dec_conv0_out_w[wb + 2] * self.skip_sum[xb + f + 1];
                }
            }
            self.mask_erb[f] = s;
        }
        sigmoid_inplace(&mut self.mask_erb);

        self.df_convp_head = (self.df_convp_head + 1) % DF_ORDER;
        let cp_dst = self.df_convp_head * CONV_CH * NB_DF;
        self.df_convp_buf[cp_dst..cp_dst + CONV_CH * NB_DF].copy_from_slice(&self.c0);
        let cp_t = [
            (self.df_convp_head + 1) % DF_ORDER,
            (self.df_convp_head + 2) % DF_ORDER,
            (self.df_convp_head + 3) % DF_ORDER,
            (self.df_convp_head + 4) % DF_ORDER,
            self.df_convp_head,
        ];
        df_convp_dw(
            &mut self.c0p_dw,
            &self.df_convp_buf,
            &w.df_dec_convp.dw,
            cp_t,
            CONV_CH,
            NB_DF,
        );
        pw_conv_relu(
            &mut self.c0p,
            &self.c0p_dw,
            &w.df_dec_convp.pw,
            &w.df_dec_convp.bias,
            10,
            10,
            NB_DF,
        );

        grouped_linear(&mut self.emb_h, &w.df_dec_gru_in_w, &self.emb, 8, 64, 32, true);
        gru_step(
            &self.emb_h,
            &self.df_gru_h0,
            &w.df_dec_gru0.w_ih,
            &w.df_dec_gru0.w_hh,
            &w.df_dec_gru0.b_ih,
            &w.df_dec_gru0.b_hh,
            HID_DIM,
            HID_DIM,
            &mut self.gru_gi,
            &mut self.gru_gh,
            &mut self.gru_next,
        );
        self.df_gru_h0 = self.gru_next;
        gru_step(
            &self.df_gru_h0,
            &self.df_gru_h1,
            &w.df_dec_gru1.w_ih,
            &w.df_dec_gru1.w_hh,
            &w.df_dec_gru1.b_ih,
            &w.df_dec_gru1.b_hh,
            HID_DIM,
            HID_DIM,
            &mut self.gru_gi,
            &mut self.gru_gh,
            &mut self.gru_next,
        );
        self.df_gru_h1 = self.gru_next;

        grouped_linear(&mut self.fskip, &w.df_dec_skip_w, &self.emb, 16, 32, 16, false);
        for i in 0..HID_DIM {
            self.fskip[i] += self.df_gru_h1[i];
        }
        if self.film_active {
            apply_film(&mut self.fskip, &self.film_g[FILM_OFF_DF_DEC..], &self.film_b[FILM_OFF_DF_DEC..]);
        }
        grouped_linear(&mut self.fout, &w.df_dec_out_w, &self.fskip, 16, 16, 60, false);
        tanh_inplace(&mut self.fout);
        for f in 0..NB_DF {
            for k in 0..10 {
                self.df_coefs[f * 10 + k] = self.fout[f * 10 + k] + self.c0p[k * NB_DF + f];
            }
        }

        let t = self.frame_idx;
        self.frame_idx += 1;
        if t < DF_LOOKAHEAD {
            output.fill(0.0);
            return;
        }

        let cur_slot = (self.spec_hist_head + 1 + (DF_ORDER - 1 - DF_LOOKAHEAD)) % DF_ORDER;
        let cur_off = cur_slot * FREQ_BINS;

        for f in 0..FREQ_BINS {
            let m = self.mask_erb[self.bin_to_erb[f] as usize];
            self.sy_re[f] = self.spec_hist_re[cur_off + f] * m;
            self.sy_im[f] = self.spec_hist_im[cur_off + f] * m;
        }

        let sh_slots = [
            ((self.spec_hist_head + 1) % DF_ORDER) * FREQ_BINS,
            ((self.spec_hist_head + 2) % DF_ORDER) * FREQ_BINS,
            ((self.spec_hist_head + 3) % DF_ORDER) * FREQ_BINS,
            ((self.spec_hist_head + 4) % DF_ORDER) * FREQ_BINS,
            self.spec_hist_head * FREQ_BINS,
        ];
        for f in 0..NB_DF {
            let mut ar = 0.0f32;
            let mut ai = 0.0f32;
            let cb = f * 10;
            for n in 0..DF_ORDER {
                let so = sh_slots[n] + f;
                let sr = self.spec_hist_re[so];
                let si = self.spec_hist_im[so];
                let cr = self.df_coefs[cb + 2 * n];
                let ci = self.df_coefs[cb + 2 * n + 1];
                ar += sr * cr - si * ci;
                ai += sr * ci + si * cr;
            }
            self.sy_re[f] = ar;
            self.sy_im[f] = ai;
        }

        for f in 0..FREQ_BINS {
            self.sr_re[f] = self.spec_hist_re[cur_off + f] - self.sy_re[f];
            self.sr_im[f] = self.spec_hist_im[cur_off + f] - self.sy_im[f];
        }

        let mut ex = [0.0f32; NB_ERB];
        let mut ey = [0.0f32; NB_ERB];
        let mut er = [0.0f32; NB_ERB];
        let mut mean_ex = 0.0f32;
        for b in 0..NB_ERB {
            let s = self.erb_starts[b];
            let l = self.erb_lens[b];
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sr = 0.0f32;
            for f in s..s + l {
                let xr = self.spec_hist_re[cur_off + f];
                let xi = self.spec_hist_im[cur_off + f];
                let yr = self.sy_re[f];
                let yi = self.sy_im[f];
                let rr = self.sr_re[f];
                let ri = self.sr_im[f];
                sx += xr * xr + xi * xi;
                sy += yr * yr + yi * yi;
                sr += rr * rr + ri * ri;
            }
            let inv_l = 1.0 / (l as f32);
            ex[b] = sx * inv_l;
            ey[b] = sy * inv_l;
            er[b] = sr * inv_l;
            mean_ex += ex[b];
        }
        mean_ex /= NB_ERB as f32;
        let eps_t = (mean_ex * 1e-8).max(1e-20);

        self.corr_in_vec[..EMB_DIM].copy_from_slice(&self.emb);
        let mut log_ex = [0.0f32; NB_ERB];
        let mut mean_log_ex = 0.0f32;
        let mut speech_keep = [0.0f32; NB_ERB];
        for b in 0..NB_ERB {
            let fy = ln_f32((ey[b] + eps_t) / (ex[b] + eps_t)).clamp(-6.0, 2.0);
            let fr = ln_f32((er[b] + eps_t) / (ex[b] + eps_t)).clamp(-6.0, 2.0);
            let lex = ln_f32(ex[b] + eps_t);
            self.corr_in_vec[EMB_DIM + b] = fy;
            self.corr_in_vec[EMB_DIM + NB_ERB + b] = fr;
            log_ex[b] = lex;
            mean_log_ex += lex;
            speech_keep[b] = (ey[b] / (ex[b] + eps_t)).clamp(0.0, 1.0);
        }
        mean_log_ex /= NB_ERB as f32;
        for b in 0..NB_ERB {
            self.corr_in_vec[EMB_DIM + 2 * NB_ERB + b] = (log_ex[b] - mean_log_ex).clamp(-6.0, 6.0);
        }

        if self.has_signed_eq {
            let mut log_ey = [0.0f32; NB_ERB];
            let mut mean_log_ey = 0.0f32;
            let mut mean_ey = 0.0f32;
            for b in 0..NB_ERB {
                let ley = ln_f32(ey[b] + eps_t);
                log_ey[b] = ley;
                mean_log_ey += ley;
                mean_ey += ey[b];
            }
            mean_log_ey /= NB_ERB as f32;
            mean_ey /= NB_ERB as f32;
            let frame_keep = (mean_ey / (mean_ex + 1e-12)).clamp(0.0, 1.0);
            let frame_db = ln_f32(mean_ey + 1e-12) * TEN_OVER_LN10;
            let energy_gate = sigmoid_f32((frame_db + 55.0) * 0.2);
            let lr_t = MIC_TILT_ALPHA * frame_keep * energy_gate;
            let one_minus_lr = 1.0 - lr_t;
            for b in 0..NB_ERB {
                let ty = (log_ey[b] - mean_log_ey).clamp(-6.0, 6.0);
                self.mic_tilt_state[b] = one_minus_lr * self.mic_tilt_state[b] + lr_t * ty;
                self.corr_in_vec[EMB_DIM + 3 * NB_ERB + b] = self.mic_tilt_state[b];
            }
        }

        matvec_bias(
            &mut self.corr_h,
            &w.corr_in.weight,
            &self.corr_in_vec[..self.corr_in_dim],
            &w.corr_in.bias,
            CORR_HID,
            self.corr_in_dim,
        );
        silu_inplace(&mut self.corr_h);
        if self.film_active {
            apply_film(&mut self.corr_h, &self.film_g[FILM_OFF_CORR..], &self.film_b[FILM_OFF_CORR..]);
        }
        gru_step(
            &self.corr_h,
            &self.corr_gru_h,
            &w.corr_gru.w_ih,
            &w.corr_gru.w_hh,
            &w.corr_gru.b_ih,
            &w.corr_gru.b_hh,
            CORR_HID,
            CORR_HID,
            &mut self.corr_gi,
            &mut self.corr_gh,
            &mut self.corr_next,
        );
        self.corr_gru_h = self.corr_next;
        matvec_bias(
            &mut self.corr_raw[..self.corr_out_dim],
            &w.corr_out.weight,
            &self.corr_gru_h,
            &w.corr_out.bias,
            self.corr_out_dim,
            CORR_HID,
        );

        let max_atten = self.max_atten;
        let max_boost = self.max_boost;
        let max_eq_db = self.max_eq_db;
        let has_erb_boost = self.has_erb_boost;
        let has_signed_eq = self.has_signed_eq;
        for b in 0..NB_ERB {
            let a = max_atten * sigmoid_f32(self.corr_raw[b]);
            let bb = 0.20 * sigmoid_f32(self.corr_raw[NB_ERB + b]) * (1.0 - a);
            self.a_erb[b] = a;
            self.b_erb[b] = bb;
            if has_signed_eq {
                let raw_db = max_eq_db * tanh_f32(self.corr_raw[2 * NB_ERB + b]);
                let sm = EQ_SMOOTH_ALPHA * self.eq_db_state[b] + (1.0 - EQ_SMOOTH_ALPHA) * raw_db;
                self.eq_db_state[b] = sm;
                let applied_db = if sm > 0.0 {
                    sm * speech_keep[b] * (1.0 - a)
                } else {
                    sm
                };
                self.g_erb[b] = pow_f32(10.0, applied_db * 0.05);
            } else if has_erb_boost {
                self.g_erb[b] = 1.0 + max_boost * sigmoid_f32(self.corr_raw[2 * NB_ERB + b]) * (1.0 - a);
            }
        }

        if has_erb_boost {
            for f in 0..FREQ_BINS {
                let b = self.bin_to_erb[f] as usize;
                let one_minus_a = 1.0 - self.a_erb[b];
                let bb = self.b_erb[b];
                let g = self.g_erb[b];
                self.s_hat_re[f] = g * (one_minus_a * self.sy_re[f] + bb * self.sr_re[f]);
                self.s_hat_im[f] = g * (one_minus_a * self.sy_im[f] + bb * self.sr_im[f]);
            }
        } else {
            for f in 0..FREQ_BINS {
                let b = self.bin_to_erb[f] as usize;
                let one_minus_a = 1.0 - self.a_erb[b];
                let bb = self.b_erb[b];
                self.s_hat_re[f] = one_minus_a * self.sy_re[f] + bb * self.sr_re[f];
                self.s_hat_im[f] = one_minus_a * self.sy_im[f] + bb * self.sr_im[f];
            }
        }

        let cplx_off = if has_erb_boost { 3 * NB_ERB } else { 2 * NB_ERB };
        for f in 0..NB_DF {
            let dr = 0.15 * tanh_f32(self.corr_raw[cplx_off + 2 * f]);
            let di = 0.15 * tanh_f32(self.corr_raw[cplx_off + 2 * f + 1]);
            let tp = self.w_taper[f];
            let yr = self.sy_re[f];
            let yi = self.sy_im[f];
            self.s_hat_re[f] += (dr * yr - di * yi) * tp;
            self.s_hat_im[f] += (dr * yi + di * yr) * tp;
        }

        if let (Some(bd), Some(bd_w)) =
            (self.bwe_declip.as_mut(), self.weights.bwe_declip.as_ref())
        {
            let f_tilt_slice = &self.corr_in_vec[EMB_DIM + 2 * NB_ERB..EMB_DIM + 3 * NB_ERB];
            bd.apply_bwe_frame(
                bd_w,
                &mut self.s_hat_re,
                &mut self.s_hat_im,
                &ex,
                f_tilt_slice,
                eps_t,
                &self.erb_starts,
                &self.erb_lens,
                &self.bin_to_erb,
            );
        }

        if aec_mode {
            if let (Some(pipe), Some(aec_w)) =
                (self.aec_pipe.as_mut(), self.weights.aec_res.as_ref())
            {
                pipe.apply_res_frame(
                    aec_w,
                    &mut self.s_hat_re,
                    &mut self.s_hat_im,
                    &self.spec_hist_re[cur_off..cur_off + FREQ_BINS],
                    &self.spec_hist_im[cur_off..cur_off + FREQ_BINS],
                    &ex,
                    &self.erb_starts,
                    &self.erb_lens,
                    &self.bin_to_erb,
                );
            }
        }

        self.fft.irfft_unscaled(&self.s_hat_re, &self.s_hat_im, &mut self.time_out);
        if has_signed_eq {
            for i in 0..HOP_LEN {
                let y = self.ola_buf[i] + self.time_out[i] * self.window[i];
                output[i] = soft_limit(y);
                self.ola_buf[i] = self.time_out[HOP_LEN + i] * self.window[HOP_LEN + i];
            }
        } else {
            for i in 0..HOP_LEN {
                output[i] = self.ola_buf[i] + self.time_out[i] * self.window[i];
                self.ola_buf[i] = self.time_out[HOP_LEN + i] * self.window[HOP_LEN + i];
            }
        }
    }
}

#[inline]
fn apply_film(x: &mut [f32], g: &[f32], b: &[f32]) {
    for i in 0..x.len() {
        x[i] = x[i] * g[i] + b[i];
    }
}

/// C1-smooth soft-knee peak limiter: exact identity for |x| <= 0.95,
/// smoothly saturates |x| > 0.95 toward 0.999 to prevent hard int16 clipping
/// when signed EQ boosts hot inputs.
#[inline]
fn soft_limit(x: f32) -> f32 {
    const KNEE: f32 = 0.95;
    const HEADROOM: f32 = 0.049;
    let ax = x.abs();
    if ax <= KNEE {
        x
    } else {
        let y = KNEE + HEADROOM * tanh_f32((ax - KNEE) / HEADROOM);
        if x < 0.0 { -y } else { y }
    }
}
