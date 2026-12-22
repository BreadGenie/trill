pub const PI_F64: f64 = 3.14159265358979323846;
const FRAC_PI_2_F64: f64 = 1.57079632679489661923;
const LN2_F64: f64 = 0.69314718055994530942;
const SQRT2_F64: f64 = 1.41421356237309504880;

const INV_LN2_F32: f32 = 1.4426950408889634;
const LN2_HI_F32: f32 = 0.693145751953125;
const LN2_LO_F32: f32 = 1.428606765330187e-6;

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn copysign_f32(mag: f32, sign: f32) -> f32 {
    f32::from_bits((mag.to_bits() & 0x7fff_ffff) | (sign.to_bits() & 0x8000_0000))
}

#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return if x < 0.0 { f32::NAN } else { 0.0 };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        return f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)));
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (norm, scale) = if x < 1.17549435e-38 {
            (x * 16_777_216.0, 1.0 / 4096.0)
        } else {
            (x, 1.0)
        };
        let half_bits = (norm.to_bits() >> 1) + 0x1fc0_0000;
        let mut y = f32::from_bits(half_bits);
        y = 0.5 * (y + norm / y);
        y = 0.5 * (y + norm / y);
        y = 0.5 * (y + norm / y);
        y = 0.5 * (y + norm / y);
        y * scale
    }
}

#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x <= -87.33654 {
        return 0.0;
    }
    if x >= 88.72284 {
        return f32::INFINITY;
    }
    let kf = x * INV_LN2_F32;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let kd = k as f32;
    let r = (x - kd * LN2_HI_F32) - kd * LN2_LO_F32;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.16666667
                    + r * (0.041666668
                        + r * (0.008333334
                            + r * (0.0013888889 + r * 0.0001984127))))));
    if k >= -126 {
        let pow2 = f32::from_bits(((k + 127) as u32) << 23);
        p * pow2
    } else {
        let k1 = -126;
        let k2 = k - k1;
        let p1 = f32::from_bits(((k1 + 127) as u32) << 23);
        let p2 = f32::from_bits(((k2 + 127) as u32) << 23);
        (p * p1) * p2
    }
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-x))
}

#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    let a = abs_f32(x);
    if a >= 9.5 {
        return copysign_f32(1.0, x);
    }
    let e = exp_f32(-2.0 * a);
    let t = (1.0 - e) / (1.0 + e);
    copysign_f32(t, x)
}

pub fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let mut bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    if e == -1023 {
        let scaled = x * (1u64 << 52) as f64;
        bits = scaled.to_bits();
        e = ((bits >> 52) & 0x7ff) as i64 - 1023 - 52;
    }
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT2_F64 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0
        + t2 * (1.0 / 3.0
            + t2 * (1.0 / 5.0
                + t2 * (1.0 / 7.0
                    + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0))))));
    2.0 * t * poly + (e as f64) * LN2_F64
}

#[inline]
pub fn ln_f32(x: f32) -> f32 {
    ln_f64(x as f64) as f32
}

#[inline]
pub fn pow_f32(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        return 0.0;
    }
    let val = (exp as f64) * ln_f64(base as f64);
    exp_f32(val as f32)
}

pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    let q_f = x / FRAC_PI_2_F64;
    let q = if q_f >= 0.0 {
        (q_f + 0.5) as i64
    } else {
        (q_f - 0.5) as i64
    };
    let r = x - (q as f64) * FRAC_PI_2_F64;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362880.0
                            + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0)))))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40320.0
                        + r2 * (-1.0 / 3628800.0
                            + r2 * (1.0 / 479001600.0 - r2 / 87178291200.0))))));
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[inline]
pub fn sin_f64(x: f64) -> f64 {
    sin_cos_f64(x).0
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn exp_f32x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let min_x = f32x4_splat(-87.33654);
    let max_x = f32x4_splat(88.0);
    let xc = f32x4_pmin(f32x4_pmax(x, min_x), max_x);
    let kd = f32x4_nearest(f32x4_mul(xc, f32x4_splat(INV_LN2_F32)));
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(kd, f32x4_splat(LN2_HI_F32))),
        f32x4_mul(kd, f32x4_splat(LN2_LO_F32)),
    );
    let mut p = f32x4_splat(0.0001984127);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.0013888889));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.008333334));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.041666668));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.16666667));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.5));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));

    let k = i32x4_trunc_sat_f32x4(kd);
    let exp_bits = i32x4_shl(i32x4_add(k, i32x4_splat(127)), 23);
    let pow2 = exp_bits;
    let res = f32x4_mul(p, pow2);
    let valid = i32x4_ge(k, i32x4_splat(-126));
    v128_and(res, valid)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn sigmoid_f32x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let one = f32x4_splat(1.0);
    let e = exp_f32x4(f32x4_neg(x));
    f32x4_div(one, f32x4_add(one, e))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn tanh_f32x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let one = f32x4_splat(1.0);
    let a = f32x4_abs(x);
    let e = exp_f32x4(f32x4_mul(f32x4_splat(-2.0), a));
    let t = f32x4_div(f32x4_sub(one, e), f32x4_add(one, e));
    let sign_mask = i32x4_splat(0x8000_0000u32 as i32);
    v128_or(t, v128_and(x, sign_mask))
}
