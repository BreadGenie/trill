use crate::math::{sin_cos_f64, PI_F64};

pub const N_FFT: usize = 960;
pub const HALF_N: usize = 480;
pub const QUARTER_N: usize = 240;
pub const FREQ_BINS: usize = HALF_N + 1;

const RADICES: [usize; 5] = [2, 3, 4, 4, 5];
const SIN_60_F32: f32 = 0.8660254;
const C5_1_F32: f32 = 0.309017;
const C5_2_F32: f32 = -0.809017;
const S5_1_F32: f32 = 0.95105654;
const S5_2_F32: f32 = 0.58778524;

pub struct RealFft960 {
    tw_re: [f32; HALF_N * 4],
    tw_im: [f32; HALF_N * 4],
    stage_offsets: [usize; 5],
    rfft_tw_re: [f32; QUARTER_N + 1],
    rfft_tw_im: [f32; QUARTER_N + 1],
    buf_a_re: [f32; HALF_N],
    buf_a_im: [f32; HALF_N],
    buf_b_re: [f32; HALF_N],
    buf_b_im: [f32; HALF_N],
}

impl RealFft960 {
    pub fn new() -> Self {
        let mut tw_re = [0.0f32; HALF_N * 4];
        let mut tw_im = [0.0f32; HALF_N * 4];
        let mut stage_offsets = [0usize; 5];
        let mut off = 0usize;
        let mut m = 1usize;
        for (s, &r) in RADICES.iter().enumerate() {
            stage_offsets[s] = off;
            let l = m * r;
            for q in 1..r {
                for k in 0..m {
                    let angle = -2.0 * PI_F64 * ((q * k) as f64) / (l as f64);
                    let (sv, cv) = sin_cos_f64(angle);
                    tw_re[off] = cv as f32;
                    tw_im[off] = sv as f32;
                    off += 1;
                }
            }
            m = l;
        }

        let mut rfft_tw_re = [0.0f32; QUARTER_N + 1];
        let mut rfft_tw_im = [0.0f32; QUARTER_N + 1];
        for k in 0..=QUARTER_N {
            let angle = -2.0 * PI_F64 * (k as f64) / (N_FFT as f64);
            let (sv, cv) = sin_cos_f64(angle);
            rfft_tw_re[k] = cv as f32;
            rfft_tw_im[k] = sv as f32;
        }

        Self {
            tw_re,
            tw_im,
            stage_offsets,
            rfft_tw_re,
            rfft_tw_im,
            buf_a_re: [0.0; HALF_N],
            buf_a_im: [0.0; HALF_N],
            buf_b_re: [0.0; HALF_N],
            buf_b_im: [0.0; HALF_N],
        }
    }

    #[inline(always)]
    fn cmul(ar: f32, ai: f32, br: f32, bi: f32) -> (f32, f32) {
        (ar * br - ai * bi, ar * bi + ai * br)
    }

    fn cfft480(&mut self, inverse: bool) {
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut src_is_a = true;
        let mut m = 1usize;

        for (s, &r) in RADICES.iter().enumerate() {
            let l = m * r;
            let ns = HALF_N / l;
            let tw_base = self.stage_offsets[s];
            let (src_re, src_im, dst_re, dst_im) = if src_is_a {
                (
                    &self.buf_a_re,
                    &self.buf_a_im,
                    &mut self.buf_b_re,
                    &mut self.buf_b_im,
                )
            } else {
                (
                    &self.buf_b_re,
                    &self.buf_b_im,
                    &mut self.buf_a_re,
                    &mut self.buf_a_im,
                )
            };

            match r {
                2 => {
                    for j in 0..ns {
                        let d_base = j * l;
                        let s0 = j * m;
                        let s1 = (ns + j) * m;
                        for k in 0..m {
                            let u0r = src_re[s0 + k];
                            let u0i = src_im[s0 + k];
                            let t = tw_base + k;
                            let (u1r, u1i) = Self::cmul(
                                src_re[s1 + k],
                                src_im[s1 + k],
                                self.tw_re[t],
                                sign * self.tw_im[t],
                            );
                            dst_re[d_base + k] = u0r + u1r;
                            dst_im[d_base + k] = u0i + u1i;
                            dst_re[d_base + m + k] = u0r - u1r;
                            dst_im[d_base + m + k] = u0i - u1i;
                        }
                    }
                }
                3 => {
                    let s3 = -sign * SIN_60_F32;
                    for j in 0..ns {
                        let d_base = j * l;
                        let s0 = j * m;
                        let s1 = (ns + j) * m;
                        let s2 = (2 * ns + j) * m;
                        for k in 0..m {
                            let u0r = src_re[s0 + k];
                            let u0i = src_im[s0 + k];
                            let t1 = tw_base + k;
                            let t2 = tw_base + m + k;
                            let (u1r, u1i) = Self::cmul(
                                src_re[s1 + k],
                                src_im[s1 + k],
                                self.tw_re[t1],
                                sign * self.tw_im[t1],
                            );
                            let (u2r, u2i) = Self::cmul(
                                src_re[s2 + k],
                                src_im[s2 + k],
                                self.tw_re[t2],
                                sign * self.tw_im[t2],
                            );
                            let sum_r = u1r + u2r;
                            let sum_i = u1i + u2i;
                            let dif_r = u1r - u2r;
                            let dif_i = u1i - u2i;
                            let tr = u0r - 0.5 * sum_r;
                            let ti = u0i - 0.5 * sum_i;
                            let ar = -s3 * dif_i;
                            let ai = s3 * dif_r;
                            dst_re[d_base + k] = u0r + sum_r;
                            dst_im[d_base + k] = u0i + sum_i;
                            dst_re[d_base + m + k] = tr + ar;
                            dst_im[d_base + m + k] = ti + ai;
                            dst_re[d_base + 2 * m + k] = tr - ar;
                            dst_im[d_base + 2 * m + k] = ti - ai;
                        }
                    }
                }
                4 => {
                    for j in 0..ns {
                        let d_base = j * l;
                        let s0 = j * m;
                        let s1 = (ns + j) * m;
                        let s2 = (2 * ns + j) * m;
                        let s3 = (3 * ns + j) * m;
                        for k in 0..m {
                            let u0r = src_re[s0 + k];
                            let u0i = src_im[s0 + k];
                            let t1 = tw_base + k;
                            let t2 = tw_base + m + k;
                            let t3 = tw_base + 2 * m + k;
                            let (u1r, u1i) = Self::cmul(
                                src_re[s1 + k],
                                src_im[s1 + k],
                                self.tw_re[t1],
                                sign * self.tw_im[t1],
                            );
                            let (u2r, u2i) = Self::cmul(
                                src_re[s2 + k],
                                src_im[s2 + k],
                                self.tw_re[t2],
                                sign * self.tw_im[t2],
                            );
                            let (u3r, u3i) = Self::cmul(
                                src_re[s3 + k],
                                src_im[s3 + k],
                                self.tw_re[t3],
                                sign * self.tw_im[t3],
                            );
                            let a0r = u0r + u2r;
                            let a0i = u0i + u2i;
                            let a1r = u0r - u2r;
                            let a1i = u0i - u2i;
                            let b0r = u1r + u3r;
                            let b0i = u1i + u3i;
                            let b1r = u1r - u3r;
                            let b1i = u1i - u3i;
                            let cr = sign * b1i;
                            let ci = -sign * b1r;
                            dst_re[d_base + k] = a0r + b0r;
                            dst_im[d_base + k] = a0i + b0i;
                            dst_re[d_base + m + k] = a1r + cr;
                            dst_im[d_base + m + k] = a1i + ci;
                            dst_re[d_base + 2 * m + k] = a0r - b0r;
                            dst_im[d_base + 2 * m + k] = a0i - b0i;
                            dst_re[d_base + 3 * m + k] = a1r - cr;
                            dst_im[d_base + 3 * m + k] = a1i - ci;
                        }
                    }
                }
                5 => {
                    let s1v = -sign * S5_1_F32;
                    let s2v = -sign * S5_2_F32;
                    for j in 0..ns {
                        let d_base = j * l;
                        let p0 = j * m;
                        let p1 = (ns + j) * m;
                        let p2 = (2 * ns + j) * m;
                        let p3 = (3 * ns + j) * m;
                        let p4 = (4 * ns + j) * m;
                        for k in 0..m {
                            let u0r = src_re[p0 + k];
                            let u0i = src_im[p0 + k];
                            let t1 = tw_base + k;
                            let t2 = tw_base + m + k;
                            let t3 = tw_base + 2 * m + k;
                            let t4 = tw_base + 3 * m + k;
                            let (u1r, u1i) = Self::cmul(
                                src_re[p1 + k],
                                src_im[p1 + k],
                                self.tw_re[t1],
                                sign * self.tw_im[t1],
                            );
                            let (u2r, u2i) = Self::cmul(
                                src_re[p2 + k],
                                src_im[p2 + k],
                                self.tw_re[t2],
                                sign * self.tw_im[t2],
                            );
                            let (u3r, u3i) = Self::cmul(
                                src_re[p3 + k],
                                src_im[p3 + k],
                                self.tw_re[t3],
                                sign * self.tw_im[t3],
                            );
                            let (u4r, u4i) = Self::cmul(
                                src_re[p4 + k],
                                src_im[p4 + k],
                                self.tw_re[t4],
                                sign * self.tw_im[t4],
                            );
                            let a1r = u1r + u4r;
                            let a1i = u1i + u4i;
                            let b1r = u1r - u4r;
                            let b1i = u1i - u4i;
                            let a2r = u2r + u3r;
                            let a2i = u2i + u3i;
                            let b2r = u2r - u3r;
                            let b2i = u2i - u3i;

                            let r1r = u0r + C5_1_F32 * a1r + C5_2_F32 * a2r;
                            let r1i = u0i + C5_1_F32 * a1i + C5_2_F32 * a2i;
                            let r2r = u0r + C5_2_F32 * a1r + C5_1_F32 * a2r;
                            let r2i = u0i + C5_2_F32 * a1i + C5_1_F32 * a2i;

                            let i1r = s1v * b1r + s2v * b2r;
                            let i1i = s1v * b1i + s2v * b2i;
                            let i2r = s2v * b1r - s1v * b2r;
                            let i2i = s2v * b1i - s1v * b2i;

                            dst_re[d_base + k] = u0r + a1r + a2r;
                            dst_im[d_base + k] = u0i + a1i + a2i;
                            dst_re[d_base + m + k] = r1r - i1i;
                            dst_im[d_base + m + k] = r1i + i1r;
                            dst_re[d_base + 2 * m + k] = r2r - i2i;
                            dst_im[d_base + 2 * m + k] = r2i + i2r;
                            dst_re[d_base + 3 * m + k] = r2r + i2i;
                            dst_im[d_base + 3 * m + k] = r2i - i2r;
                            dst_re[d_base + 4 * m + k] = r1r + i1i;
                            dst_im[d_base + 4 * m + k] = r1i - i1r;
                        }
                    }
                }
                _ => {}
            }

            m = l;
            src_is_a = !src_is_a;
        }

        if !src_is_a {
            self.buf_a_re = self.buf_b_re;
            self.buf_a_im = self.buf_b_im;
        }
    }

    pub fn rfft(
        &mut self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; FREQ_BINS],
        out_im: &mut [f32; FREQ_BINS],
    ) {
        for k in 0..HALF_N {
            self.buf_a_re[k] = input[2 * k];
            self.buf_a_im[k] = input[2 * k + 1];
        }
        self.cfft480(false);

        let z0r = self.buf_a_re[0];
        let z0i = self.buf_a_im[0];
        out_re[0] = z0r + z0i;
        out_im[0] = 0.0;
        out_re[HALF_N] = z0r - z0i;
        out_im[HALF_N] = 0.0;

        for k in 1..QUARTER_N {
            let m = HALF_N - k;
            let zkr = self.buf_a_re[k];
            let zki = self.buf_a_im[k];
            let zmr = self.buf_a_re[m];
            let zmi = self.buf_a_im[m];

            let ar = 0.5 * (zkr + zmr);
            let ai = 0.5 * (zki - zmi);
            let br = 0.5 * (zki + zmi);
            let bi = 0.5 * (zmr - zkr);

            let wr = self.rfft_tw_re[k];
            let wi = self.rfft_tw_im[k];
            let wbr = wr * br - wi * bi;
            let wbi = wr * bi + wi * br;

            out_re[k] = ar + wbr;
            out_im[k] = ai + wbi;
            out_re[m] = ar - wbr;
            out_im[m] = wbi - ai;
        }

        out_re[QUARTER_N] = self.buf_a_re[QUARTER_N];
        out_im[QUARTER_N] = -self.buf_a_im[QUARTER_N];
    }

    pub fn irfft_unscaled(
        &mut self,
        in_re: &[f32; FREQ_BINS],
        in_im: &[f32; FREQ_BINS],
        out: &mut [f32; N_FFT],
    ) {
        let x0 = in_re[0];
        let xn = in_re[HALF_N];
        self.buf_a_re[0] = x0 + xn;
        self.buf_a_im[0] = x0 - xn;

        for k in 1..QUARTER_N {
            let m = HALF_N - k;
            let xkr = in_re[k];
            let xki = in_im[k];
            let xmr = in_re[m];
            let xmi = in_im[m];

            let er = xkr + xmr;
            let ei = xki - xmi;
            let dr = xkr - xmr;
            let di = xki + xmi;

            let wr = self.rfft_tw_re[k];
            let wi = -self.rfft_tw_im[k];
            let or = wr * dr - wi * di;
            let oi = wr * di + wi * dr;

            self.buf_a_re[k] = er - oi;
            self.buf_a_im[k] = ei + or;
            self.buf_a_re[m] = er + oi;
            self.buf_a_im[m] = or - ei;
        }

        self.buf_a_re[QUARTER_N] = 2.0 * in_re[QUARTER_N];
        self.buf_a_im[QUARTER_N] = -2.0 * in_im[QUARTER_N];

        self.cfft480(true);

        for k in 0..HALF_N {
            out[2 * k] = self.buf_a_re[k];
            out[2 * k + 1] = self.buf_a_im[k];
        }
    }

    pub fn irfft(
        &mut self,
        in_re: &[f32; FREQ_BINS],
        in_im: &[f32; FREQ_BINS],
        out: &mut [f32; N_FFT],
    ) {
        self.irfft_unscaled(in_re, in_im, out);
        let inv = 1.0f32 / (N_FFT as f32);
        for v in out.iter_mut() {
            *v *= inv;
        }
    }
}
