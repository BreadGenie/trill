use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::fft::{RealFft960, FREQ_BINS, N_FFT};
use crate::math::{exp_f32, ln_f32, ln_f64, sigmoid_f32, sin_f64, sqrt_f32, tanh_f32, PI_F64};
use crate::simd::{matvec_bias, silu_inplace};
use crate::weights::fp16_to_f32;

pub const SPK_EMB_DIM: usize = 128;
const SPK_N_MELS: usize = 64;
const SPK_CH: usize = 128;
const SPK_MFA_DIM: usize = 256;
const SPK_ASP_DIM: usize = 64;
const SPK_SE_DIM: usize = 32;
const SPK_HOP: usize = 480;
const SPK_SR: usize = 48000;
const MAGIC_SPKE: [u8; 4] = *b"SPKE";
const SPKE_VERSION: u32 = 1;
const HEADER_SIZE: usize = 64;
const ALIGN_BYTES: usize = 16;

#[inline]
fn read_u32_le(data: &[u8], off: usize) -> Option<u32> {
    let s = data.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_f32_le(data: &[u8], off: usize) -> f32 {
    f32::from_bits(u32::from_le_bytes([
        data[off],
        data[off + 1],
        data[off + 2],
        data[off + 3],
    ]))
}

#[inline]
fn read_u16_le(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

fn exp_f64(x: f64) -> f64 {
    const LN2: f64 = 0.69314718055994530942;
    let k = if x >= 0.0 {
        (x / LN2 + 0.5) as i64
    } else {
        (x / LN2 - 0.5) as i64
    };
    let r = x - (k as f64) * LN2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in 1..=14 {
        term *= r / (i as f64);
        sum += term;
    }
    let pow2 = f64::from_bits(((k + 1023) as u64) << 52);
    sum * pow2
}

fn pow10_f64(x: f64) -> f64 {
    const LN10: f64 = 2.30258509299404568402;
    exp_f64(x * LN10)
}

fn log10_f64(x: f64) -> f64 {
    const INV_LN10: f64 = 0.43429448190325182765;
    ln_f64(x) * INV_LN10
}

struct SpkeCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SpkeCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: HEADER_SIZE,
        }
    }

    fn align(&mut self) {
        let rem = self.pos % ALIGN_BYTES;
        if rem != 0 {
            self.pos += ALIGN_BYTES - rem;
        }
    }

    fn read_fp16(&mut self, count: usize) -> Option<Vec<f32>> {
        self.align();
        let nbytes = count.checked_mul(2)?;
        let end = self.pos.checked_add(nbytes)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(fp16_to_f32(read_u16_le(slice, i * 2)));
        }
        Some(out)
    }

    fn read_fp32(&mut self, count: usize) -> Option<Vec<f32>> {
        self.align();
        let nbytes = count.checked_mul(4)?;
        let end = self.pos.checked_add(nbytes)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(read_f32_le(slice, i * 4));
        }
        Some(out)
    }
}

struct SeDsBlockWeights {
    dw: Vec<f32>,    // [128, 3]
    pw: Vec<f32>,    // [128, 128]
    bias: Vec<f32>,  // [128]
    se1_w: Vec<f32>, // [32, 128]
    se1_b: Vec<f32>, // [32]
    se2_w: Vec<f32>, // [128, 32]
    se2_b: Vec<f32>, // [128]
}

struct MelBand {
    start: usize,
    weights: Vec<f32>,
}

pub struct SpkEncoder {
    fft: Box<RealFft960>,
    window: [f32; N_FFT],
    mel_bands: Vec<MelBand>,
    stem_w: Vec<f32>, // [128, 64, 5]
    stem_b: Vec<f32>, // [128]
    blocks: [SeDsBlockWeights; 3],
    mfa_w: Vec<f32>,  // [256, 384]
    mfa_b: Vec<f32>,  // [256]
    asp1_w: Vec<f32>, // [64, 256]
    asp1_b: Vec<f32>, // [64]
    asp2_w: Vec<f32>, // [256, 64]
    asp2_b: Vec<f32>, // [256]
    fc_w: Vec<f32>,   // [128, 512]
    fc_b: Vec<f32>,   // [128]
}

fn build_sparse_mel_fb(fmin: f64, fmax: f64) -> Vec<MelBand> {
    let m_min = 2595.0 * log10_f64(1.0 + fmin / 700.0);
    let m_max = 2595.0 * log10_f64(1.0 + fmax / 700.0);
    let mut hz_pts = [0.0f64; SPK_N_MELS + 2];
    for i in 0..SPK_N_MELS + 2 {
        let m = m_min + (m_max - m_min) * (i as f64) / ((SPK_N_MELS + 1) as f64);
        hz_pts[i] = 700.0 * (pow10_f64(m / 2595.0) - 1.0);
    }

    let mut bands = Vec::with_capacity(SPK_N_MELS);
    let nyq = (SPK_SR as f64) * 0.5;
    let inv_bins = nyq / ((FREQ_BINS - 1) as f64);

    for m in 0..SPK_N_MELS {
        let f_l = hz_pts[m];
        let f_c = hz_pts[m + 1];
        let f_r = hz_pts[m + 2];
        let mut raw = [0.0f64; FREQ_BINS];
        let mut sum = 0.0f64;
        let mut first = FREQ_BINS;
        let mut last = 0usize;
        for k in 0..FREQ_BINS {
            let freq = (k as f64) * inv_bins;
            let up = (freq - f_l) / (f_c - f_l).max(1e-12);
            let down = (f_r - freq) / (f_r - f_c).max(1e-12);
            let w = up.min(down).max(0.0);
            if w > 0.0 {
                raw[k] = w;
                sum += w;
                if first == FREQ_BINS {
                    first = k;
                }
                last = k + 1;
            }
        }
        let norm = sum.max(1e-12);
        let mut weights = Vec::new();
        let start = if first < last {
            weights.reserve(last - first);
            for k in first..last {
                weights.push((raw[k] / norm) as f32);
            }
            first
        } else {
            0
        };
        bands.push(MelBand { start, weights });
    }
    bands
}

impl SpkEncoder {
    pub fn from_weights_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < HEADER_SIZE || data[0..4] != MAGIC_SPKE {
            return None;
        }
        let version = read_u32_le(data, 4)?;
        let flags = read_u32_le(data, 8)?;
        let sr = read_u32_le(data, 12)? as usize;
        let fft_size = read_u32_le(data, 16)? as usize;
        let hop = read_u32_le(data, 20)? as usize;
        let n_mels = read_u32_le(data, 24)? as usize;
        let ch = read_u32_le(data, 28)? as usize;
        let mfa = read_u32_le(data, 32)? as usize;
        let emb_dim = read_u32_le(data, 36)? as usize;
        let n_tensors = read_u32_le(data, 40)? as usize;
        let fmin = read_f32_le(data, 44) as f64;
        let fmax = read_f32_le(data, 48) as f64;
        if version != SPKE_VERSION
            || flags != 0
            || sr != SPK_SR
            || fft_size != N_FFT
            || hop != SPK_HOP
            || n_mels != SPK_N_MELS
            || ch != SPK_CH
            || mfa != SPK_MFA_DIM
            || emb_dim != SPK_EMB_DIM
            || n_tensors != 31
        {
            return None;
        }

        let mut cur = SpkeCursor::new(data);
        let stem_w = cur.read_fp16(SPK_CH * SPK_N_MELS * 5)?;
        let stem_b = cur.read_fp32(SPK_CH)?;

        let read_blk = |c: &mut SpkeCursor| -> Option<SeDsBlockWeights> {
            Some(SeDsBlockWeights {
                dw: c.read_fp16(SPK_CH * 3)?,
                pw: c.read_fp16(SPK_CH * SPK_CH)?,
                bias: c.read_fp32(SPK_CH)?,
                se1_w: c.read_fp16(SPK_SE_DIM * SPK_CH)?,
                se1_b: c.read_fp32(SPK_SE_DIM)?,
                se2_w: c.read_fp16(SPK_CH * SPK_SE_DIM)?,
                se2_b: c.read_fp32(SPK_CH)?,
            })
        };
        let b1 = read_blk(&mut cur)?;
        let b2 = read_blk(&mut cur)?;
        let b3 = read_blk(&mut cur)?;

        let mfa_w = cur.read_fp16(SPK_MFA_DIM * (SPK_CH * 3))?;
        let mfa_b = cur.read_fp32(SPK_MFA_DIM)?;
        let asp1_w = cur.read_fp16(SPK_ASP_DIM * SPK_MFA_DIM)?;
        let asp1_b = cur.read_fp32(SPK_ASP_DIM)?;
        let asp2_w = cur.read_fp16(SPK_MFA_DIM * SPK_ASP_DIM)?;
        let asp2_b = cur.read_fp32(SPK_MFA_DIM)?;
        let fc_w = cur.read_fp16(SPK_EMB_DIM * (SPK_MFA_DIM * 2))?;
        let fc_b = cur.read_fp32(SPK_EMB_DIM)?;

        let mut window = [0.0f32; N_FFT];
        let half = (N_FFT / 2) as f64;
        for i in 0..N_FFT {
            let inner = sin_f64(0.5 * PI_F64 * ((i as f64) + 0.5) / half);
            window[i] = sin_f64(0.5 * PI_F64 * inner * inner) as f32;
        }

        Some(Self {
            fft: Box::new(RealFft960::new()),
            window,
            mel_bands: build_sparse_mel_fb(fmin, fmax),
            stem_w,
            stem_b,
            blocks: [b1, b2, b3],
            mfa_w,
            mfa_b,
            asp1_w,
            asp1_b,
            asp2_w,
            asp2_b,
            fc_w,
            fc_b,
        })
    }

    pub fn enroll_pcm(&mut self, pcm: &[f32], out_emb: &mut [f32; SPK_EMB_DIM]) -> bool {
        // Require at least 0.5 s of finite audio with >= 150 ms of active speech (> -60 dBFS).
        const MIN_SAMPLES: usize = SPK_SR / 2;
        const MIN_ACTIVE_FRAMES: usize = 15;
        const MIN_FRAME_ENERGY: f32 = 1e-6; // RMS >= 1e-3 (-60 dBFS)
        const MIN_TOTAL_ENERGY: f32 = 1e-8; // RMS >= 1e-4 (-80 dBFS)

        if pcm.len() < MIN_SAMPLES {
            return false;
        }
        let mut total_e = 0.0f32;
        let mut active_frames = 0usize;
        for chunk in pcm.chunks(SPK_HOP) {
            let mut fe = 0.0f32;
            for &s in chunk {
                if !s.is_finite() {
                    return false;
                }
                fe += s * s;
            }
            total_e += fe;
            if chunk.len() == SPK_HOP && (fe / (SPK_HOP as f32)) >= MIN_FRAME_ENERGY {
                active_frames += 1;
            }
        }
        if (total_e / (pcm.len() as f32)) < MIN_TOTAL_ENERGY || active_frames < MIN_ACTIVE_FRAMES {
            return false;
        }

        let padded_len = pcm.len().max(N_FFT);
        let n_frames = (padded_len - N_FFT) / SPK_HOP + 1;
        if n_frames == 0 {
            return false;
        }

        // 1. Frame STFT + 64-band log-mel [T, 64]
        let mut log_mel = vec![0.0f32; n_frames * SPK_N_MELS];
        let mut frame_e = vec![0.0f32; n_frames];
        let mut peak_e = f32::NEG_INFINITY;

        let mut stft_in = [0.0f32; N_FFT];
        let mut spec_re = [0.0f32; FREQ_BINS];
        let mut spec_im = [0.0f32; FREQ_BINS];
        let mut power = [0.0f32; FREQ_BINS];

        for t in 0..n_frames {
            let start = t * SPK_HOP;
            for i in 0..N_FFT {
                let s = if start + i < pcm.len() { pcm[start + i] } else { 0.0 };
                stft_in[i] = s * self.window[i];
            }
            self.fft.rfft(&stft_in, &mut spec_re, &mut spec_im);
            for k in 0..FREQ_BINS {
                power[k] = spec_re[k] * spec_re[k] + spec_im[k] * spec_im[k];
            }
            let row = &mut log_mel[t * SPK_N_MELS..(t + 1) * SPK_N_MELS];
            let mut sum_m = 0.0f32;
            for (m, band) in self.mel_bands.iter().enumerate() {
                let mut e = 0.0f32;
                for (j, &w) in band.weights.iter().enumerate() {
                    e += power[band.start + j] * w;
                }
                let lm = ln_f32(e + 1e-8);
                row[m] = lm;
                sum_m += lm;
            }
            let fe = sum_m / (SPK_N_MELS as f32);
            frame_e[t] = fe;
            if fe > peak_e {
                peak_e = fe;
            }
        }

        // Speech-weighted CMN
        let mut mean = [0.0f32; SPK_N_MELS];
        let mut w_sum = 0.0f32;
        for t in 0..n_frames {
            let w = sigmoid_f32((frame_e[t] - (peak_e - 6.0)) * 2.0);
            w_sum += w;
            let row = &log_mel[t * SPK_N_MELS..(t + 1) * SPK_N_MELS];
            for m in 0..SPK_N_MELS {
                mean[m] += row[m] * w;
            }
        }
        let inv_w = 1.0 / w_sum.max(1e-4);
        for m in 0..SPK_N_MELS {
            mean[m] *= inv_w;
        }
        for t in 0..n_frames {
            let row = &mut log_mel[t * SPK_N_MELS..(t + 1) * SPK_N_MELS];
            for m in 0..SPK_N_MELS {
                row[m] = (row[m] - mean[m]).clamp(-10.0, 10.0);
            }
        }

        // 2. Stem Conv1d(64 -> 128, k=5, pad=2) + SiLU -> h[T, 128]
        let mut h = vec![0.0f32; n_frames * SPK_CH];
        for t in 0..n_frames {
            let out_row = &mut h[t * SPK_CH..(t + 1) * SPK_CH];
            for oc in 0..SPK_CH {
                let mut acc = self.stem_b[oc];
                let w_oc = oc * SPK_N_MELS * 5;
                for k in 0..5usize {
                    let ti = (t as isize) + (k as isize) - 2;
                    if ti >= 0 && (ti as usize) < n_frames {
                        let in_row = &log_mel[(ti as usize) * SPK_N_MELS..(ti as usize + 1) * SPK_N_MELS];
                        for ic in 0..SPK_N_MELS {
                            acc += in_row[ic] * self.stem_w[w_oc + ic * 5 + k];
                        }
                    }
                }
                out_row[oc] = acc;
            }
            silu_inplace(out_row);
        }

        // 3. Three dilated SE-DSResBlocks (dilations 1, 2, 3), saving each output for MFA
        let mut b_outs = [
            vec![0.0f32; n_frames * SPK_CH],
            vec![0.0f32; n_frames * SPK_CH],
            vec![0.0f32; n_frames * SPK_CH],
        ];
        let mut dw_buf = vec![0.0f32; n_frames * SPK_CH];
        let mut pw_buf = vec![0.0f32; n_frames * SPK_CH];
        let mut se_h = [0.0f32; SPK_SE_DIM];
        let mut se_s = [0.0f32; SPK_CH];

        for (b_idx, &dil) in [1usize, 2, 3].iter().enumerate() {
            let blk = &self.blocks[b_idx];
            // Depthwise conv1d k=3, dilation=dil, pad=dil
            for t in 0..n_frames {
                let dst = &mut dw_buf[t * SPK_CH..(t + 1) * SPK_CH];
                for c in 0..SPK_CH {
                    let mut acc = 0.0f32;
                    for k in 0..3usize {
                        let ti = (t as isize) + ((k as isize) - 1) * (dil as isize);
                        if ti >= 0 && (ti as usize) < n_frames {
                            acc += h[(ti as usize) * SPK_CH + c] * blk.dw[c * 3 + k];
                        }
                    }
                    dst[c] = acc;
                }
            }
            // Pointwise conv1d 128 -> 128 + SiLU + mean accumulation for SE
            let mut mean_ch = [0.0f32; SPK_CH];
            for t in 0..n_frames {
                let src = &dw_buf[t * SPK_CH..(t + 1) * SPK_CH];
                let dst = &mut pw_buf[t * SPK_CH..(t + 1) * SPK_CH];
                matvec_bias(dst, &blk.pw, src, &blk.bias, SPK_CH, SPK_CH);
                silu_inplace(dst);
                for c in 0..SPK_CH {
                    mean_ch[c] += dst[c];
                }
            }
            let inv_t = 1.0 / (n_frames as f32);
            for c in 0..SPK_CH {
                mean_ch[c] *= inv_t;
            }
            matvec_bias(&mut se_h, &blk.se1_w, &mean_ch, &blk.se1_b, SPK_SE_DIM, SPK_CH);
            silu_inplace(&mut se_h);
            matvec_bias(&mut se_s, &blk.se2_w, &se_h, &blk.se2_b, SPK_CH, SPK_SE_DIM);
            for c in 0..SPK_CH {
                se_s[c] = sigmoid_f32(se_s[c]);
            }
            // Residual + SE gate
            for t in 0..n_frames {
                let off = t * SPK_CH;
                for c in 0..SPK_CH {
                    let v = h[off + c] + pw_buf[off + c] * se_s[c];
                    h[off + c] = v;
                    b_outs[b_idx][off + c] = v;
                }
            }
        }

        // 4. MFA Conv1d(384 -> 256, k=1) + SiLU -> mfa[T, 256], plus ASP logits[T, 256]
        let mut mfa = vec![0.0f32; n_frames * SPK_MFA_DIM];
        let mut att_logits = vec![0.0f32; n_frames * SPK_MFA_DIM];
        let mut cat_in = [0.0f32; SPK_CH * 3];
        let mut asp_h = [0.0f32; SPK_ASP_DIM];
        let mut max_logit = [f32::NEG_INFINITY; SPK_MFA_DIM];

        for t in 0..n_frames {
            let off = t * SPK_CH;
            cat_in[0..SPK_CH].copy_from_slice(&b_outs[0][off..off + SPK_CH]);
            cat_in[SPK_CH..2 * SPK_CH].copy_from_slice(&b_outs[1][off..off + SPK_CH]);
            cat_in[2 * SPK_CH..3 * SPK_CH].copy_from_slice(&b_outs[2][off..off + SPK_CH]);

            let m_dst = &mut mfa[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            matvec_bias(m_dst, &self.mfa_w, &cat_in, &self.mfa_b, SPK_MFA_DIM, SPK_CH * 3);
            silu_inplace(m_dst);

            matvec_bias(&mut asp_h, &self.asp1_w, m_dst, &self.asp1_b, SPK_ASP_DIM, SPK_MFA_DIM);
            for i in 0..SPK_ASP_DIM {
                asp_h[i] = tanh_f32(asp_h[i]);
            }
            let l_dst = &mut att_logits[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            matvec_bias(l_dst, &self.asp2_w, &asp_h, &self.asp2_b, SPK_MFA_DIM, SPK_ASP_DIM);
            for c in 0..SPK_MFA_DIM {
                if l_dst[c] > max_logit[c] {
                    max_logit[c] = l_dst[c];
                }
            }
        }

        // 5. Attentive Statistics Pooling (softmax over time per channel)
        let mut sum_exp = [0.0f32; SPK_MFA_DIM];
        for t in 0..n_frames {
            let l_row = &mut att_logits[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            for c in 0..SPK_MFA_DIM {
                let e = exp_f32(l_row[c] - max_logit[c]);
                l_row[c] = e;
                sum_exp[c] += e;
            }
        }
        let mut p_mean = [0.0f32; SPK_MFA_DIM];
        for t in 0..n_frames {
            let m_row = &mfa[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            let a_row = &att_logits[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            for c in 0..SPK_MFA_DIM {
                p_mean[c] += m_row[c] * (a_row[c] / sum_exp[c]);
            }
        }
        let mut p_var = [0.0f32; SPK_MFA_DIM];
        for t in 0..n_frames {
            let m_row = &mfa[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            let a_row = &att_logits[t * SPK_MFA_DIM..(t + 1) * SPK_MFA_DIM];
            for c in 0..SPK_MFA_DIM {
                let d = m_row[c] - p_mean[c];
                p_var[c] += d * d * (a_row[c] / sum_exp[c]);
            }
        }
        let mut pooled = [0.0f32; SPK_MFA_DIM * 2];
        for c in 0..SPK_MFA_DIM {
            pooled[c] = p_mean[c];
            pooled[SPK_MFA_DIM + c] = sqrt_f32(p_var[c].max(1e-6));
        }

        // 6. FC(512 -> 128) + L2 normalize
        matvec_bias(out_emb, &self.fc_w, &pooled, &self.fc_b, SPK_EMB_DIM, SPK_MFA_DIM * 2);
        let mut norm_sq = 0.0f32;
        for i in 0..SPK_EMB_DIM {
            if !out_emb[i].is_finite() {
                return false;
            }
            norm_sq += out_emb[i] * out_emb[i];
        }
        if !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return false;
        }
        let inv_norm = 1.0 / sqrt_f32(norm_sq);
        for i in 0..SPK_EMB_DIM {
            out_emb[i] *= inv_norm;
        }
        true
    }
}
