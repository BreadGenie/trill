use alloc::vec;
use alloc::vec::Vec;

pub const HEADER_SIZE: usize = 64;
pub const MAGIC_WEIGHTS: [u8; 4] = *b"SFLT";
pub const FORMAT_VERSION: u32 = 5;
pub const FORMAT_VERSION_V6: u32 = 6;
pub const FLAG_ERB_BOOST: u32 = 1 << 0;
pub const FLAG_SIGNED_EQ: u32 = 1 << 1;
pub const FLAG_SPEAKER_FILM: u32 = 1 << 2;
pub const FLAG_BWE_DECLIP: u32 = 1 << 3;
pub const FLAG_AEC: u32 = 1 << 4;
pub const KNOWN_V6_FLAGS: u32 =
    FLAG_ERB_BOOST | FLAG_SIGNED_EQ | FLAG_SPEAKER_FILM | FLAG_BWE_DECLIP | FLAG_AEC;
pub const SPK_EMB_DIM: usize = 128;
pub const FILM_TOTAL_DIM: usize = 1856;
pub const DTYPE_FP32: u32 = 0;
pub const DTYPE_FP16: u32 = 1;
pub const DTYPE_INT8: u32 = 2;
const ALIGN_BYTES: usize = 16;

pub const EXPECTED_SR: usize = 48000;
pub const EXPECTED_FFT: usize = 960;
pub const EXPECTED_HOP: usize = 480;
pub const EXPECTED_NB_ERB: usize = 32;
pub const EXPECTED_NB_DF: usize = 96;
pub const EXPECTED_DF_ORDER: usize = 5;
pub const EXPECTED_CONV_CH: usize = 64;
pub const EXPECTED_EMB_HIDDEN: usize = 256;
pub const EXPECTED_DF_HIDDEN: usize = 256;
pub const EXPECTED_CORR_HIDDEN: usize = 64;
pub const EXPECTED_NUM_TENSORS: usize = 75;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub version: u32,
    pub flags: u32,
    pub sample_rate: usize,
    pub fft_size: usize,
    pub hop_len: usize,
    pub nb_erb: usize,
    pub nb_df: usize,
    pub df_order: usize,
    pub conv_ch: usize,
    pub emb_hidden: usize,
    pub df_hidden: usize,
    pub corr_hidden: usize,
    pub norm_alpha: f32,
}

pub struct GruWeights {
    pub w_ih: Vec<f32>,
    pub w_hh: Vec<f32>,
    pub b_ih: Vec<f32>,
    pub b_hh: Vec<f32>,
}

pub struct LinearWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct SepConvWeights {
    pub dw: Vec<f32>,
    pub pw: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct SpeakerFilmWeights {
    pub fc1: LinearWeights,
    pub fc2: LinearWeights,
}

pub struct DeclipBlockWeights {
    pub dw_w: Vec<f32>,
    pub dw_b: Vec<f32>,
    pub pw_w: Vec<f32>,
    pub pw_b: Vec<f32>,
}

pub struct BweDeclipWeights {
    pub declip_in_w: Vec<f32>,
    pub declip_in_b: Vec<f32>,
    pub declip_blocks: [DeclipBlockWeights; 5],
    pub declip_out_w: Vec<f32>,
    pub declip_out_b: Vec<f32>,
    pub bwe_in: LinearWeights,
    pub bwe_gru: GruWeights,
    pub bwe_out: LinearWeights,
}

pub struct AecResWeights {
    pub aec_in: LinearWeights,
    pub aec_gru: GruWeights,
    pub aec_out: LinearWeights,
}

pub struct Weights {
    pub cfg: ModelConfig,
    pub erb_widths: Vec<u32>,
    pub enc_erb_conv0_w: Vec<f32>,
    pub enc_erb_conv0_b: Vec<f32>,
    pub enc_erb_conv1: SepConvWeights,
    pub enc_erb_conv2: SepConvWeights,
    pub enc_erb_conv3: SepConvWeights,
    pub enc_df_conv0: SepConvWeights,
    pub enc_df_conv1: SepConvWeights,
    pub enc_df_fc_emb_w: Vec<f32>,
    pub enc_emb_gru_in_w: Vec<f32>,
    pub enc_emb_gru: GruWeights,
    pub enc_emb_gru_out_w: Vec<f32>,
    pub erb_dec_gru_in_w: Vec<f32>,
    pub erb_dec_gru0: GruWeights,
    pub erb_dec_gru1: GruWeights,
    pub erb_dec_gru_out_w: Vec<f32>,
    pub erb_dec_conv3p_w: Vec<f32>,
    pub erb_dec_conv3p_b: Vec<f32>,
    pub erb_dec_convt3: SepConvWeights,
    pub erb_dec_conv2p_w: Vec<f32>,
    pub erb_dec_conv2p_b: Vec<f32>,
    pub erb_dec_convt2: SepConvWeights,
    pub erb_dec_conv1p_w: Vec<f32>,
    pub erb_dec_conv1p_b: Vec<f32>,
    pub erb_dec_convt1: SepConvWeights,
    pub erb_dec_conv0p_w: Vec<f32>,
    pub erb_dec_conv0p_b: Vec<f32>,
    pub erb_dec_conv0_out_w: Vec<f32>,
    pub erb_dec_conv0_out_b: Vec<f32>,
    pub df_dec_convp: SepConvWeights,
    pub df_dec_gru_in_w: Vec<f32>,
    pub df_dec_gru0: GruWeights,
    pub df_dec_gru1: GruWeights,
    pub df_dec_skip_w: Vec<f32>,
    pub df_dec_out_w: Vec<f32>,
    pub corr_in: LinearWeights,
    pub corr_gru: GruWeights,
    pub corr_out: LinearWeights,
    pub spk_film: Option<SpeakerFilmWeights>,
    pub bwe_declip: Option<BweDeclipWeights>,
    pub aec_res: Option<AecResWeights>,
}

#[inline]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_exp = 0xffu32 << 23;
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | f_exp | f_mant);
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn read_u32_le(data: &[u8], off: usize) -> Option<u32> {
    let s = data.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u16_le(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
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

struct Cursor<'a> {
    payload: &'a [u8],
    pos: usize,
    tensor_count: usize,
}

impl<'a> Cursor<'a> {
    fn new(payload: &'a [u8]) -> Self {
        Self {
            payload,
            pos: 0,
            tensor_count: 0,
        }
    }

    fn align(&mut self) {
        let rem = self.pos % ALIGN_BYTES;
        if rem != 0 {
            self.pos += ALIGN_BYTES - rem;
        }
    }

    fn take(&mut self, nbytes: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(nbytes)?;
        let slice = self.payload.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn read_u32_array(&mut self, count: usize) -> Option<Vec<u32>> {
        self.align();
        let raw = self.take(count.checked_mul(4)?)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(u32::from_le_bytes([
                raw[i * 4],
                raw[i * 4 + 1],
                raw[i * 4 + 2],
                raw[i * 4 + 3],
            ]));
        }
        Some(out)
    }

    fn read_tensor(&mut self, exp_dtype: u32, exp_rows: usize, exp_cols: usize) -> Option<Vec<f32>> {
        self.align();
        let hdr = self.take(16)?;
        let dtype = read_u32_le(hdr, 0)?;
        let rows = read_u32_le(hdr, 4)? as usize;
        let cols = read_u32_le(hdr, 8)? as usize;
        if dtype != exp_dtype || rows != exp_rows || cols != exp_cols {
            return None;
        }
        let count = rows.checked_mul(cols)?;
        let out = match dtype {
            DTYPE_FP32 => {
                self.align();
                let raw = self.take(count.checked_mul(4)?)?;
                let mut v = Vec::with_capacity(count);
                for i in 0..count {
                    v.push(read_f32_le(raw, i * 4));
                }
                v
            }
            DTYPE_FP16 => {
                self.align();
                let raw = self.take(count.checked_mul(2)?)?;
                let mut v = Vec::with_capacity(count);
                for i in 0..count {
                    v.push(fp16_to_f32(read_u16_le(raw, i * 2)));
                }
                v
            }
            DTYPE_INT8 => {
                self.align();
                let q_raw = self.take(count)?;
                self.align();
                let s_raw = self.take(rows.checked_mul(4)?)?;
                let mut v = vec![0.0f32; count];
                for r in 0..rows {
                    let scale = read_f32_le(s_raw, r * 4);
                    let row_off = r * cols;
                    for c in 0..cols {
                        v[row_off + c] = (q_raw[row_off + c] as i8 as f32) * scale;
                    }
                }
                v
            }
            _ => return None,
        };
        if out.iter().any(|v| !v.is_finite()) {
            return None;
        }
        self.tensor_count += 1;
        Some(out)
    }

    fn read_sep_conv(
        &mut self,
        dw_rows: usize,
        dw_cols: usize,
        pw_out: usize,
        pw_in: usize,
    ) -> Option<SepConvWeights> {
        let dw = self.read_tensor(DTYPE_FP16, dw_rows, dw_cols)?;
        let pw = self.read_tensor(DTYPE_FP16, pw_out, pw_in)?;
        let bias = self.read_tensor(DTYPE_FP32, pw_out, 1)?;
        Some(SepConvWeights { dw, pw, bias })
    }

    fn read_gru(
        &mut self,
        w_dtype: u32,
        in_dim: usize,
        hid_dim: usize,
    ) -> Option<GruWeights> {
        let gates = 3 * hid_dim;
        let w_ih = self.read_tensor(w_dtype, gates, in_dim)?;
        let w_hh = self.read_tensor(w_dtype, gates, hid_dim)?;
        let b_ih = self.read_tensor(DTYPE_FP32, gates, 1)?;
        let b_hh = self.read_tensor(DTYPE_FP32, gates, 1)?;
        Some(GruWeights {
            w_ih,
            w_hh,
            b_ih,
            b_hh,
        })
    }

    fn read_linear(&mut self, out_dim: usize, in_dim: usize) -> Option<LinearWeights> {
        let weight = self.read_tensor(DTYPE_FP16, out_dim, in_dim)?;
        let bias = self.read_tensor(DTYPE_FP32, out_dim, 1)?;
        Some(LinearWeights { weight, bias })
    }
}

impl Weights {
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < HEADER_SIZE {
            return None;
        }
        if data[0..4] != MAGIC_WEIGHTS {
            return None;
        }
        let version = read_u32_le(data, 4)?;
        if version != FORMAT_VERSION && version != FORMAT_VERSION_V6 {
            return None;
        }
        let sample_rate = read_u32_le(data, 8)? as usize;
        let fft_size = read_u32_le(data, 12)? as usize;
        let hop_len = read_u32_le(data, 16)? as usize;
        let nb_erb = read_u32_le(data, 20)? as usize;
        let nb_df = read_u32_le(data, 24)? as usize;
        let df_order = read_u32_le(data, 28)? as usize;
        let conv_ch = read_u32_le(data, 32)? as usize;
        let emb_hidden = read_u32_le(data, 36)? as usize;
        let df_hidden = read_u32_le(data, 40)? as usize;
        let corr_hidden = read_u32_le(data, 44)? as usize;
        let num_tensors = read_u32_le(data, 48)? as usize;
        let norm_alpha = read_f32_le(data, 52);
        let flags = if version == FORMAT_VERSION {
            0
        } else {
            read_u32_le(data, 56)?
        };
        if (flags & !KNOWN_V6_FLAGS) != 0 {
            return None;
        }

        let has_speaker_film = (flags & FLAG_SPEAKER_FILM) != 0;
        let has_bwe_declip = (flags & FLAG_BWE_DECLIP) != 0;
        let has_aec = (flags & FLAG_AEC) != 0;
        let expected_num_tensors = EXPECTED_NUM_TENSORS
            + if has_speaker_film { 4 } else { 0 }
            + if has_bwe_declip { 32 } else { 0 }
            + if has_aec { 8 } else { 0 };
        if sample_rate != EXPECTED_SR
            || fft_size != EXPECTED_FFT
            || hop_len != EXPECTED_HOP
            || nb_erb != EXPECTED_NB_ERB
            || nb_df != EXPECTED_NB_DF
            || df_order != EXPECTED_DF_ORDER
            || conv_ch != EXPECTED_CONV_CH
            || emb_hidden != EXPECTED_EMB_HIDDEN
            || df_hidden != EXPECTED_DF_HIDDEN
            || corr_hidden != EXPECTED_CORR_HIDDEN
            || num_tensors != expected_num_tensors
        {
            return None;
        }
        if !(0.0 < norm_alpha && norm_alpha < 1.0) {
            return None;
        }

        let cfg = ModelConfig {
            version,
            flags,
            sample_rate,
            fft_size,
            hop_len,
            nb_erb,
            nb_df,
            df_order,
            conv_ch,
            emb_hidden,
            df_hidden,
            corr_hidden,
            norm_alpha,
        };

        let mut cur = Cursor::new(&data[HEADER_SIZE..]);
        let erb_widths = cur.read_u32_array(nb_erb)?;
        let width_sum: usize = erb_widths.iter().map(|&w| w as usize).sum();
        if width_sum != fft_size / 2 + 1 {
            return None;
        }

        let enc_erb_conv0_w = cur.read_tensor(DTYPE_FP16, 64, 9)?;
        let enc_erb_conv0_b = cur.read_tensor(DTYPE_FP32, 64, 1)?;
        let enc_erb_conv1 = cur.read_sep_conv(64, 3, 64, 64)?;
        let enc_erb_conv2 = cur.read_sep_conv(64, 3, 64, 64)?;
        let enc_erb_conv3 = cur.read_sep_conv(64, 3, 64, 64)?;
        let enc_df_conv0 = cur.read_sep_conv(64, 9, 64, 64)?;
        let enc_df_conv1 = cur.read_sep_conv(64, 3, 64, 64)?;
        let enc_df_fc_emb_w = cur.read_tensor(DTYPE_INT8, 512, 96)?;
        let enc_emb_gru_in_w = cur.read_tensor(DTYPE_FP16, 256, 32)?;
        let enc_emb_gru = cur.read_gru(DTYPE_INT8, 256, 256)?;
        let enc_emb_gru_out_w = cur.read_tensor(DTYPE_FP16, 512, 16)?;

        let erb_dec_gru_in_w = cur.read_tensor(DTYPE_FP16, 256, 32)?;
        let erb_dec_gru0 = cur.read_gru(DTYPE_INT8, 256, 256)?;
        let erb_dec_gru1 = cur.read_gru(DTYPE_INT8, 256, 256)?;
        let erb_dec_gru_out_w = cur.read_tensor(DTYPE_FP16, 512, 16)?;
        let erb_dec_conv3p_w = cur.read_tensor(DTYPE_FP16, 64, 1)?;
        let erb_dec_conv3p_b = cur.read_tensor(DTYPE_FP32, 64, 1)?;
        let erb_dec_convt3 = cur.read_sep_conv(64, 3, 64, 64)?;
        let erb_dec_conv2p_w = cur.read_tensor(DTYPE_FP16, 64, 1)?;
        let erb_dec_conv2p_b = cur.read_tensor(DTYPE_FP32, 64, 1)?;
        let erb_dec_convt2 = cur.read_sep_conv(64, 3, 64, 64)?;
        let erb_dec_conv1p_w = cur.read_tensor(DTYPE_FP16, 64, 1)?;
        let erb_dec_conv1p_b = cur.read_tensor(DTYPE_FP32, 64, 1)?;
        let erb_dec_convt1 = cur.read_sep_conv(64, 3, 64, 64)?;
        let erb_dec_conv0p_w = cur.read_tensor(DTYPE_FP16, 64, 1)?;
        let erb_dec_conv0p_b = cur.read_tensor(DTYPE_FP32, 64, 1)?;
        let erb_dec_conv0_out_w = cur.read_tensor(DTYPE_FP16, 1, 192)?;
        let erb_dec_conv0_out_b = cur.read_tensor(DTYPE_FP32, 1, 1)?;

        let df_dec_convp = cur.read_sep_conv(10, 160, 10, 10)?;
        let df_dec_gru_in_w = cur.read_tensor(DTYPE_FP16, 256, 64)?;
        let df_dec_gru0 = cur.read_gru(DTYPE_FP16, 256, 256)?;
        let df_dec_gru1 = cur.read_gru(DTYPE_FP16, 256, 256)?;
        let df_dec_skip_w = cur.read_tensor(DTYPE_FP16, 256, 32)?;
        let df_dec_out_w = cur.read_tensor(DTYPE_FP16, 960, 16)?;

        let has_signed_eq = (flags & FLAG_SIGNED_EQ) != 0;
        let has_extra_erb_gate = (flags & (FLAG_ERB_BOOST | FLAG_SIGNED_EQ)) != 0;
        let corr_in_dim = if has_signed_eq {
            512 + 4 * nb_erb
        } else {
            512 + 3 * nb_erb
        };
        let corr_out_dim = if has_extra_erb_gate {
            3 * nb_erb + 2 * nb_df
        } else {
            2 * nb_erb + 2 * nb_df
        };
        let corr_in = cur.read_linear(64, corr_in_dim)?;
        let corr_gru = cur.read_gru(DTYPE_FP16, 64, 64)?;
        let corr_out = cur.read_linear(corr_out_dim, 64)?;

        let spk_film = if has_speaker_film {
            let fc1 = cur.read_linear(128, SPK_EMB_DIM)?;
            let fc2_w = cur.read_tensor(DTYPE_INT8, 2 * FILM_TOTAL_DIM, 128)?;
            let fc2_b = cur.read_tensor(DTYPE_FP32, 2 * FILM_TOTAL_DIM, 1)?;
            Some(SpeakerFilmWeights {
                fc1,
                fc2: LinearWeights {
                    weight: fc2_w,
                    bias: fc2_b,
                },
            })
        } else {
            None
        };

        let bwe_declip = if has_bwe_declip {
            let declip_in_w = cur.read_tensor(DTYPE_FP16, 64, 5)?;
            let declip_in_b = cur.read_tensor(DTYPE_FP32, 16, 1)?;
            let mut blks: Vec<DeclipBlockWeights> = Vec::with_capacity(5);
            for _ in 0..5 {
                let dw_w = cur.read_tensor(DTYPE_FP16, 16, 5)?;
                let dw_b = cur.read_tensor(DTYPE_FP32, 16, 1)?;
                let pw_w = cur.read_tensor(DTYPE_FP16, 256, 1)?;
                let pw_b = cur.read_tensor(DTYPE_FP32, 16, 1)?;
                blks.push(DeclipBlockWeights { dw_w, dw_b, pw_w, pw_b });
            }
            let declip_blocks: [DeclipBlockWeights; 5] = blks.try_into().ok()?;
            let declip_out_w = cur.read_tensor(DTYPE_FP16, 32, 1)?;
            let declip_out_b = cur.read_tensor(DTYPE_FP32, 2, 1)?;
            let bwe_in = cur.read_linear(64, 4 * nb_erb)?;
            let bwe_gru = cur.read_gru(DTYPE_FP16, 64, 64)?;
            let bwe_out = cur.read_linear(3 + 3 * nb_erb, 64)?;
            Some(BweDeclipWeights {
                declip_in_w,
                declip_in_b,
                declip_blocks,
                declip_out_w,
                declip_out_b,
                bwe_in,
                bwe_gru,
                bwe_out,
            })
        } else {
            None
        };

        let aec_res = if has_aec {
            let aec_in = cur.read_linear(64, 6 * nb_erb + 1)?;
            let aec_gru = cur.read_gru(DTYPE_FP16, 64, 64)?;
            let aec_out = cur.read_linear(nb_erb, 64)?;
            Some(AecResWeights {
                aec_in,
                aec_gru,
                aec_out,
            })
        } else {
            None
        };

        if cur.tensor_count != num_tensors || cur.pos != data.len() - HEADER_SIZE {
            return None;
        }

        Some(Self {
            cfg,
            erb_widths,
            enc_erb_conv0_w,
            enc_erb_conv0_b,
            enc_erb_conv1,
            enc_erb_conv2,
            enc_erb_conv3,
            enc_df_conv0,
            enc_df_conv1,
            enc_df_fc_emb_w,
            enc_emb_gru_in_w,
            enc_emb_gru,
            enc_emb_gru_out_w,
            erb_dec_gru_in_w,
            erb_dec_gru0,
            erb_dec_gru1,
            erb_dec_gru_out_w,
            erb_dec_conv3p_w,
            erb_dec_conv3p_b,
            erb_dec_convt3,
            erb_dec_conv2p_w,
            erb_dec_conv2p_b,
            erb_dec_convt2,
            erb_dec_conv1p_w,
            erb_dec_conv1p_b,
            erb_dec_convt1,
            erb_dec_conv0p_w,
            erb_dec_conv0p_b,
            erb_dec_conv0_out_w,
            erb_dec_conv0_out_b,
            df_dec_convp,
            df_dec_gru_in_w,
            df_dec_gru0,
            df_dec_gru1,
            df_dec_skip_w,
            df_dec_out_w,
            corr_in,
            corr_gru,
            corr_out,
            spk_film,
            bwe_declip,
            aec_res,
        })
    }
}
