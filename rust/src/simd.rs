use crate::math::{sigmoid_f32, tanh_f32};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::math::{sigmoid_f32x4, tanh_f32x4};

#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        let mut acc3 = f32x4_splat(0.0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 16 <= n {
            acc0 = f32x4_add(
                acc0,
                f32x4_mul(
                    v128_load(ap.add(i) as *const v128),
                    v128_load(bp.add(i) as *const v128),
                ),
            );
            acc1 = f32x4_add(
                acc1,
                f32x4_mul(
                    v128_load(ap.add(i + 4) as *const v128),
                    v128_load(bp.add(i + 4) as *const v128),
                ),
            );
            acc2 = f32x4_add(
                acc2,
                f32x4_mul(
                    v128_load(ap.add(i + 8) as *const v128),
                    v128_load(bp.add(i + 8) as *const v128),
                ),
            );
            acc3 = f32x4_add(
                acc3,
                f32x4_mul(
                    v128_load(ap.add(i + 12) as *const v128),
                    v128_load(bp.add(i + 12) as *const v128),
                ),
            );
            i += 16;
        }
        while i + 4 <= n {
            acc0 = f32x4_add(
                acc0,
                f32x4_mul(
                    v128_load(ap.add(i) as *const v128),
                    v128_load(bp.add(i) as *const v128),
                ),
            );
            i += 4;
        }
        let acc = f32x4_add(f32x4_add(acc0, acc1), f32x4_add(acc2, acc3));
        let mut sum = (f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<1>(acc))
            + (f32x4_extract_lane::<2>(acc) + f32x4_extract_lane::<3>(acc));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        let mut sum3 = 0.0f32;
        let n = a.len();
        let mut i = 0usize;
        while i + 4 <= n {
            sum0 += a[i] * b[i];
            sum1 += a[i + 1] * b[i + 1];
            sum2 += a[i + 2] * b[i + 2];
            sum3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        let mut sum = (sum0 + sum1) + (sum2 + sum3);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn hsum4(v: core::arch::wasm32::v128) -> f32 {
    use core::arch::wasm32::*;
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

#[inline]
pub fn matvec_bias_opt(
    out: &mut [f32],
    weight: &[f32],
    x: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
) {
    debug_assert_eq!(out.len(), out_dim);
    debug_assert_eq!(weight.len(), out_dim * in_dim);
    debug_assert_eq!(x.len(), in_dim);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let wp = weight.as_ptr();
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        let mut o = 0usize;
        while o + 4 <= out_dim {
            let r0 = wp.add(o * in_dim);
            let r1 = wp.add((o + 1) * in_dim);
            let r2 = wp.add((o + 2) * in_dim);
            let r3 = wp.add((o + 3) * in_dim);
            let mut acc0a = f32x4_splat(0.0);
            let mut acc1a = f32x4_splat(0.0);
            let mut acc2a = f32x4_splat(0.0);
            let mut acc3a = f32x4_splat(0.0);
            let mut acc0b = f32x4_splat(0.0);
            let mut acc1b = f32x4_splat(0.0);
            let mut acc2b = f32x4_splat(0.0);
            let mut acc3b = f32x4_splat(0.0);
            let mut i = 0usize;
            while i + 8 <= in_dim {
                let xv0 = v128_load(xp.add(i) as *const v128);
                let xv1 = v128_load(xp.add(i + 4) as *const v128);
                acc0a = f32x4_add(acc0a, f32x4_mul(v128_load(r0.add(i) as *const v128), xv0));
                acc1a = f32x4_add(acc1a, f32x4_mul(v128_load(r1.add(i) as *const v128), xv0));
                acc2a = f32x4_add(acc2a, f32x4_mul(v128_load(r2.add(i) as *const v128), xv0));
                acc3a = f32x4_add(acc3a, f32x4_mul(v128_load(r3.add(i) as *const v128), xv0));
                acc0b = f32x4_add(acc0b, f32x4_mul(v128_load(r0.add(i + 4) as *const v128), xv1));
                acc1b = f32x4_add(acc1b, f32x4_mul(v128_load(r1.add(i + 4) as *const v128), xv1));
                acc2b = f32x4_add(acc2b, f32x4_mul(v128_load(r2.add(i + 4) as *const v128), xv1));
                acc3b = f32x4_add(acc3b, f32x4_mul(v128_load(r3.add(i + 4) as *const v128), xv1));
                i += 8;
            }
            let mut acc0 = f32x4_add(acc0a, acc0b);
            let mut acc1 = f32x4_add(acc1a, acc1b);
            let mut acc2 = f32x4_add(acc2a, acc2b);
            let mut acc3 = f32x4_add(acc3a, acc3b);
            while i + 4 <= in_dim {
                let xv = v128_load(xp.add(i) as *const v128);
                acc0 = f32x4_add(acc0, f32x4_mul(v128_load(r0.add(i) as *const v128), xv));
                acc1 = f32x4_add(acc1, f32x4_mul(v128_load(r1.add(i) as *const v128), xv));
                acc2 = f32x4_add(acc2, f32x4_mul(v128_load(r2.add(i) as *const v128), xv));
                acc3 = f32x4_add(acc3, f32x4_mul(v128_load(r3.add(i) as *const v128), xv));
                i += 4;
            }
            let mut s0 = hsum4(acc0);
            let mut s1 = hsum4(acc1);
            let mut s2 = hsum4(acc2);
            let mut s3 = hsum4(acc3);
            while i < in_dim {
                let xv = *xp.add(i);
                s0 += *r0.add(i) * xv;
                s1 += *r1.add(i) * xv;
                s2 += *r2.add(i) * xv;
                s3 += *r3.add(i) * xv;
                i += 1;
            }
            if let Some(b) = bias {
                let bp = b.as_ptr();
                *op.add(o) = *bp.add(o) + s0;
                *op.add(o + 1) = *bp.add(o + 1) + s1;
                *op.add(o + 2) = *bp.add(o + 2) + s2;
                *op.add(o + 3) = *bp.add(o + 3) + s3;
            } else {
                *op.add(o) = s0;
                *op.add(o + 1) = s1;
                *op.add(o + 2) = s2;
                *op.add(o + 3) = s3;
            }
            o += 4;
        }
        while o < out_dim {
            let row = &weight[o * in_dim..(o + 1) * in_dim];
            let s = dot(row, x);
            *op.add(o) = match bias {
                Some(b) => b[o] + s,
                None => s,
            };
            o += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for o in 0..out_dim {
            let row = &weight[o * in_dim..(o + 1) * in_dim];
            let s = dot(row, x);
            out[o] = match bias {
                Some(b) => b[o] + s,
                None => s,
            };
        }
    }
}

#[inline(always)]
pub fn matvec_bias(
    out: &mut [f32],
    weight: &[f32],
    x: &[f32],
    bias: &[f32],
    out_dim: usize,
    in_dim: usize,
) {
    matvec_bias_opt(out, weight, x, Some(bias), out_dim, in_dim);
}

#[inline]
pub fn grouped_linear(
    out: &mut [f32],
    weight: &[f32],
    x: &[f32],
    groups: usize,
    in_per_group: usize,
    out_per_group: usize,
    relu: bool,
) {
    let w_stride = out_per_group * in_per_group;
    for g in 0..groups {
        let xg = &x[g * in_per_group..(g + 1) * in_per_group];
        let wg = &weight[g * w_stride..(g + 1) * w_stride];
        let og = &mut out[g * out_per_group..(g + 1) * out_per_group];
        matvec_bias_opt(og, wg, xg, None, out_per_group, in_per_group);
    }
    if relu {
        relu_inplace(out);
    }
}

#[inline(always)]
pub fn relu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = x.len();
        let zero = f32x4_splat(0.0);
        let p = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let v = v128_load(p.add(i) as *const v128);
            v128_store(p.add(i) as *mut v128, f32x4_pmax(v, zero));
            i += 4;
        }
        while i < n {
            let v = *p.add(i);
            *p.add(i) = if v > 0.0 { v } else { 0.0 };
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
}

#[inline(always)]
pub fn sigmoid_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = x.len();
        let mut i = 0usize;
        let p = x.as_mut_ptr();
        while i + 4 <= n {
            let v = v128_load(p.add(i) as *const v128);
            v128_store(p.add(i) as *mut v128, sigmoid_f32x4(v));
            i += 4;
        }
        while i < n {
            *p.add(i) = sigmoid_f32(*p.add(i));
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = sigmoid_f32(*v);
        }
    }
}

#[inline(always)]
pub fn tanh_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = x.len();
        let mut i = 0usize;
        let p = x.as_mut_ptr();
        while i + 4 <= n {
            let v = v128_load(p.add(i) as *const v128);
            v128_store(p.add(i) as *mut v128, tanh_f32x4(v));
            i += 4;
        }
        while i < n {
            *p.add(i) = tanh_f32(*p.add(i));
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = tanh_f32(*v);
        }
    }
}

#[inline(always)]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = x.len();
        let mut i = 0usize;
        let p = x.as_mut_ptr();
        while i + 4 <= n {
            let v = v128_load(p.add(i) as *const v128);
            v128_store(p.add(i) as *mut v128, f32x4_mul(v, sigmoid_f32x4(v)));
            i += 4;
        }
        while i < n {
            let v = *p.add(i);
            *p.add(i) = v * sigmoid_f32(v);
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            let val = *v;
            *v = val * sigmoid_f32(val);
        }
    }
}

#[inline]
pub fn gru_step(
    x: &[f32],
    h_in: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    b_ih: &[f32],
    b_hh: &[f32],
    in_dim: usize,
    hid_dim: usize,
    gi: &mut [f32],
    gh: &mut [f32],
    h_out: &mut [f32],
) {
    let gate_dim = 3 * hid_dim;
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(h_in.len(), hid_dim);
    debug_assert_eq!(h_out.len(), hid_dim);
    debug_assert_eq!(gi.len(), gate_dim);
    debug_assert_eq!(gh.len(), gate_dim);

    matvec_bias(gi, w_ih, x, b_ih, gate_dim, in_dim);
    matvec_bias(gh, w_hh, h_in, b_hh, gate_dim, hid_dim);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let mut i = 0usize;
        let one = f32x4_splat(1.0);
        let gip = gi.as_ptr();
        let ghp = gh.as_ptr();
        let hip = h_in.as_ptr();
        let hop = h_out.as_mut_ptr();
        while i + 4 <= hid_dim {
            let r_pre = f32x4_add(
                v128_load(gip.add(i) as *const v128),
                v128_load(ghp.add(i) as *const v128),
            );
            let z_pre = f32x4_add(
                v128_load(gip.add(hid_dim + i) as *const v128),
                v128_load(ghp.add(hid_dim + i) as *const v128),
            );
            let r = sigmoid_f32x4(r_pre);
            let z = sigmoid_f32x4(z_pre);
            let n_pre = f32x4_add(
                v128_load(gip.add(2 * hid_dim + i) as *const v128),
                f32x4_mul(r, v128_load(ghp.add(2 * hid_dim + i) as *const v128)),
            );
            let n = tanh_f32x4(n_pre);
            let hv = v128_load(hip.add(i) as *const v128);
            let nh = f32x4_add(f32x4_mul(f32x4_sub(one, z), n), f32x4_mul(z, hv));
            v128_store(hop.add(i) as *mut v128, nh);
            i += 4;
        }
        while i < hid_dim {
            let r = sigmoid_f32(gi[i] + gh[i]);
            let z = sigmoid_f32(gi[hid_dim + i] + gh[hid_dim + i]);
            let n = tanh_f32(gi[2 * hid_dim + i] + r * gh[2 * hid_dim + i]);
            h_out[i] = (1.0 - z) * n + z * h_in[i];
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..hid_dim {
            let r = sigmoid_f32(gi[i] + gh[i]);
            let z = sigmoid_f32(gi[hid_dim + i] + gh[hid_dim + i]);
            let n = tanh_f32(gi[2 * hid_dim + i] + r * gh[2 * hid_dim + i]);
            h_out[i] = (1.0 - z) * n + z * h_in[i];
        }
    }
}

#[inline]
pub fn pw_conv_relu(
    out: &mut [f32],
    inp: &[f32],
    pw: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch: usize,
    freq: usize,
) {
    debug_assert_eq!(out.len(), out_ch * freq);
    debug_assert_eq!(inp.len(), in_ch * freq);
    debug_assert_eq!(pw.len(), out_ch * in_ch);
    debug_assert_eq!(bias.len(), out_ch);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let zero = f32x4_splat(0.0);
        let ip = inp.as_ptr();
        let wp = pw.as_ptr();
        let bp = bias.as_ptr();
        let op = out.as_mut_ptr();
        let mut oc = 0usize;
        while oc + 4 <= out_ch {
            let w0 = wp.add(oc * in_ch);
            let w1 = wp.add((oc + 1) * in_ch);
            let w2 = wp.add((oc + 2) * in_ch);
            let w3 = wp.add((oc + 3) * in_ch);
            let b0 = f32x4_splat(*bp.add(oc));
            let b1 = f32x4_splat(*bp.add(oc + 1));
            let b2 = f32x4_splat(*bp.add(oc + 2));
            let b3 = f32x4_splat(*bp.add(oc + 3));
            let mut f = 0usize;
            while f + 8 <= freq {
                let mut a00 = b0;
                let mut a01 = b0;
                let mut a10 = b1;
                let mut a11 = b1;
                let mut a20 = b2;
                let mut a21 = b2;
                let mut a30 = b3;
                let mut a31 = b3;
                for ic in 0..in_ch {
                    let row = ip.add(ic * freq + f);
                    let xv0 = v128_load(row as *const v128);
                    let xv1 = v128_load(row.add(4) as *const v128);
                    let s0 = f32x4_splat(*w0.add(ic));
                    let s1 = f32x4_splat(*w1.add(ic));
                    let s2 = f32x4_splat(*w2.add(ic));
                    let s3 = f32x4_splat(*w3.add(ic));
                    a00 = f32x4_add(a00, f32x4_mul(s0, xv0));
                    a01 = f32x4_add(a01, f32x4_mul(s0, xv1));
                    a10 = f32x4_add(a10, f32x4_mul(s1, xv0));
                    a11 = f32x4_add(a11, f32x4_mul(s1, xv1));
                    a20 = f32x4_add(a20, f32x4_mul(s2, xv0));
                    a21 = f32x4_add(a21, f32x4_mul(s2, xv1));
                    a30 = f32x4_add(a30, f32x4_mul(s3, xv0));
                    a31 = f32x4_add(a31, f32x4_mul(s3, xv1));
                }
                v128_store(op.add(oc * freq + f) as *mut v128, f32x4_pmax(a00, zero));
                v128_store(op.add(oc * freq + f + 4) as *mut v128, f32x4_pmax(a01, zero));
                v128_store(op.add((oc + 1) * freq + f) as *mut v128, f32x4_pmax(a10, zero));
                v128_store(op.add((oc + 1) * freq + f + 4) as *mut v128, f32x4_pmax(a11, zero));
                v128_store(op.add((oc + 2) * freq + f) as *mut v128, f32x4_pmax(a20, zero));
                v128_store(op.add((oc + 2) * freq + f + 4) as *mut v128, f32x4_pmax(a21, zero));
                v128_store(op.add((oc + 3) * freq + f) as *mut v128, f32x4_pmax(a30, zero));
                v128_store(op.add((oc + 3) * freq + f + 4) as *mut v128, f32x4_pmax(a31, zero));
                f += 8;
            }
            while f + 4 <= freq {
                let mut a0 = b0;
                let mut a1 = b1;
                let mut a2 = b2;
                let mut a3 = b3;
                for ic in 0..in_ch {
                    let xv = v128_load(ip.add(ic * freq + f) as *const v128);
                    a0 = f32x4_add(a0, f32x4_mul(f32x4_splat(*w0.add(ic)), xv));
                    a1 = f32x4_add(a1, f32x4_mul(f32x4_splat(*w1.add(ic)), xv));
                    a2 = f32x4_add(a2, f32x4_mul(f32x4_splat(*w2.add(ic)), xv));
                    a3 = f32x4_add(a3, f32x4_mul(f32x4_splat(*w3.add(ic)), xv));
                }
                v128_store(op.add(oc * freq + f) as *mut v128, f32x4_pmax(a0, zero));
                v128_store(op.add((oc + 1) * freq + f) as *mut v128, f32x4_pmax(a1, zero));
                v128_store(op.add((oc + 2) * freq + f) as *mut v128, f32x4_pmax(a2, zero));
                v128_store(op.add((oc + 3) * freq + f) as *mut v128, f32x4_pmax(a3, zero));
                f += 4;
            }
            while f < freq {
                let mut s0 = *bp.add(oc);
                let mut s1 = *bp.add(oc + 1);
                let mut s2 = *bp.add(oc + 2);
                let mut s3 = *bp.add(oc + 3);
                for ic in 0..in_ch {
                    let xv = *ip.add(ic * freq + f);
                    s0 += *w0.add(ic) * xv;
                    s1 += *w1.add(ic) * xv;
                    s2 += *w2.add(ic) * xv;
                    s3 += *w3.add(ic) * xv;
                }
                *op.add(oc * freq + f) = if s0 > 0.0 { s0 } else { 0.0 };
                *op.add((oc + 1) * freq + f) = if s1 > 0.0 { s1 } else { 0.0 };
                *op.add((oc + 2) * freq + f) = if s2 > 0.0 { s2 } else { 0.0 };
                *op.add((oc + 3) * freq + f) = if s3 > 0.0 { s3 } else { 0.0 };
                f += 1;
            }
            oc += 4;
        }
        while oc < out_ch {
            let w0 = wp.add(oc * in_ch);
            let b0 = *bp.add(oc);
            let mut f = 0usize;
            while f + 4 <= freq {
                let mut acc = f32x4_splat(b0);
                for ic in 0..in_ch {
                    let xv = v128_load(ip.add(ic * freq + f) as *const v128);
                    acc = f32x4_add(acc, f32x4_mul(f32x4_splat(*w0.add(ic)), xv));
                }
                v128_store(op.add(oc * freq + f) as *mut v128, f32x4_pmax(acc, zero));
                f += 4;
            }
            while f < freq {
                let mut s = b0;
                for ic in 0..in_ch {
                    s += *w0.add(ic) * *ip.add(ic * freq + f);
                }
                *op.add(oc * freq + f) = if s > 0.0 { s } else { 0.0 };
                f += 1;
            }
            oc += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for oc in 0..out_ch {
            let w_row = &pw[oc * in_ch..(oc + 1) * in_ch];
            let b = bias[oc];
            let o_row = &mut out[oc * freq..(oc + 1) * freq];
            for f in 0..freq {
                let mut s = b;
                for ic in 0..in_ch {
                    s += w_row[ic] * inp[ic * freq + f];
                }
                o_row[f] = if s > 0.0 { s } else { 0.0 };
            }
        }
    }
}

#[inline]
pub fn conv3x3_fpad1(
    out: &mut [f32],
    buf: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    t_slots: [usize; 3],
    out_ch: usize,
    in_ch: usize,
    freq: usize,
    relu: bool,
) {
    let ch_per_in = out_ch / in_ch;
    for oc in 0..out_ch {
        let ic = oc / ch_per_in;
        let ch_off = ic * 3 * freq;
        let wk = &weight[oc * 9..(oc + 1) * 9];
        let b0 = match bias {
            Some(b) => b[oc],
            None => 0.0,
        };
        let o_row = &mut out[oc * freq..(oc + 1) * freq];
        let r0 = &buf[ch_off + t_slots[0] * freq..ch_off + (t_slots[0] + 1) * freq];
        let r1 = &buf[ch_off + t_slots[1] * freq..ch_off + (t_slots[1] + 1) * freq];
        let r2 = &buf[ch_off + t_slots[2] * freq..ch_off + (t_slots[2] + 1) * freq];

        if freq >= 2 {
            let mut s0 = b0 + wk[1] * r0[0] + wk[2] * r0[1] + wk[4] * r1[0] + wk[5] * r1[1] + wk[7] * r2[0] + wk[8] * r2[1];
            if relu && s0 < 0.0 {
                s0 = 0.0;
            }
            o_row[0] = s0;

            let mut f = 1usize;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            unsafe {
                use core::arch::wasm32::*;
                let zero = f32x4_splat(0.0);
                let bv = f32x4_splat(b0);
                let w0 = f32x4_splat(wk[0]);
                let w1 = f32x4_splat(wk[1]);
                let w2 = f32x4_splat(wk[2]);
                let w3 = f32x4_splat(wk[3]);
                let w4 = f32x4_splat(wk[4]);
                let w5 = f32x4_splat(wk[5]);
                let w6 = f32x4_splat(wk[6]);
                let w7 = f32x4_splat(wk[7]);
                let w8 = f32x4_splat(wk[8]);
                let p0 = r0.as_ptr();
                let p1 = r1.as_ptr();
                let p2 = r2.as_ptr();
                let op = o_row.as_mut_ptr();
                while f + 4 < freq {
                    let mut a = f32x4_add(bv, f32x4_mul(w0, v128_load(p0.add(f - 1) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w1, v128_load(p0.add(f) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w2, v128_load(p0.add(f + 1) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w3, v128_load(p1.add(f - 1) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w4, v128_load(p1.add(f) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w5, v128_load(p1.add(f + 1) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w6, v128_load(p2.add(f - 1) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w7, v128_load(p2.add(f) as *const v128)));
                    a = f32x4_add(a, f32x4_mul(w8, v128_load(p2.add(f + 1) as *const v128)));
                    if relu {
                        a = f32x4_pmax(a, zero);
                    }
                    v128_store(op.add(f) as *mut v128, a);
                    f += 4;
                }
            }
            while f + 1 < freq {
                let mut s = b0
                    + wk[0] * r0[f - 1]
                    + wk[1] * r0[f]
                    + wk[2] * r0[f + 1]
                    + wk[3] * r1[f - 1]
                    + wk[4] * r1[f]
                    + wk[5] * r1[f + 1]
                    + wk[6] * r2[f - 1]
                    + wk[7] * r2[f]
                    + wk[8] * r2[f + 1];
                if relu && s < 0.0 {
                    s = 0.0;
                }
                o_row[f] = s;
                f += 1;
            }
            let last = freq - 1;
            let mut sl = b0
                + wk[0] * r0[last - 1]
                + wk[1] * r0[last]
                + wk[3] * r1[last - 1]
                + wk[4] * r1[last]
                + wk[6] * r2[last - 1]
                + wk[7] * r2[last];
            if relu && sl < 0.0 {
                sl = 0.0;
            }
            o_row[last] = sl;
        }
    }
}

#[inline]
pub fn df_convp_dw(
    out: &mut [f32],
    buf: &[f32],
    dw: &[f32],
    t_slots: [usize; 5],
    conv_ch: usize,
    freq: usize,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let bp = buf.as_ptr();
        let wp = dw.as_ptr();
        let op = out.as_mut_ptr();
        let t_offs = [
            t_slots[0] * conv_ch * freq,
            t_slots[1] * conv_ch * freq,
            t_slots[2] * conv_ch * freq,
            t_slots[3] * conv_ch * freq,
            t_slots[4] * conv_ch * freq,
        ];
        for g in 0..2 {
            let ic_base = g * 32;
            let oc_base = g * 5;
            let mut f = 0usize;
            while f + 4 <= freq {
                let mut a0 = f32x4_splat(0.0);
                let mut a1 = f32x4_splat(0.0);
                let mut a2 = f32x4_splat(0.0);
                let mut a3 = f32x4_splat(0.0);
                let mut a4 = f32x4_splat(0.0);
                for lic in 0..32 {
                    let ic_f = (ic_base + lic) * freq + f;
                    let w_off = lic * 5;
                    for kt in 0..5 {
                        let xv = v128_load(bp.add(t_offs[kt] + ic_f) as *const v128);
                        a0 = f32x4_add(a0, f32x4_mul(f32x4_splat(*wp.add(oc_base * 160 + w_off + kt)), xv));
                        a1 = f32x4_add(a1, f32x4_mul(f32x4_splat(*wp.add((oc_base + 1) * 160 + w_off + kt)), xv));
                        a2 = f32x4_add(a2, f32x4_mul(f32x4_splat(*wp.add((oc_base + 2) * 160 + w_off + kt)), xv));
                        a3 = f32x4_add(a3, f32x4_mul(f32x4_splat(*wp.add((oc_base + 3) * 160 + w_off + kt)), xv));
                        a4 = f32x4_add(a4, f32x4_mul(f32x4_splat(*wp.add((oc_base + 4) * 160 + w_off + kt)), xv));
                    }
                }
                v128_store(op.add(oc_base * freq + f) as *mut v128, a0);
                v128_store(op.add((oc_base + 1) * freq + f) as *mut v128, a1);
                v128_store(op.add((oc_base + 2) * freq + f) as *mut v128, a2);
                v128_store(op.add((oc_base + 3) * freq + f) as *mut v128, a3);
                v128_store(op.add((oc_base + 4) * freq + f) as *mut v128, a4);
                f += 4;
            }
            while f < freq {
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                let mut s4 = 0.0f32;
                for lic in 0..32 {
                    let ic_f = (ic_base + lic) * freq + f;
                    let w_off = lic * 5;
                    for kt in 0..5 {
                        let xv = *bp.add(t_offs[kt] + ic_f);
                        s0 += *wp.add(oc_base * 160 + w_off + kt) * xv;
                        s1 += *wp.add((oc_base + 1) * 160 + w_off + kt) * xv;
                        s2 += *wp.add((oc_base + 2) * 160 + w_off + kt) * xv;
                        s3 += *wp.add((oc_base + 3) * 160 + w_off + kt) * xv;
                        s4 += *wp.add((oc_base + 4) * 160 + w_off + kt) * xv;
                    }
                }
                *op.add(oc_base * freq + f) = s0;
                *op.add((oc_base + 1) * freq + f) = s1;
                *op.add((oc_base + 2) * freq + f) = s2;
                *op.add((oc_base + 3) * freq + f) = s3;
                *op.add((oc_base + 4) * freq + f) = s4;
                f += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for oc in 0..10 {
            let ic_base = if oc < 5 { 0 } else { 32 };
            let dw_row = &dw[oc * 160..(oc + 1) * 160];
            let o_row = &mut out[oc * freq..(oc + 1) * freq];
            o_row.fill(0.0);
            for lic in 0..32 {
                let ic = ic_base + lic;
                let w_lic = &dw_row[lic * 5..(lic + 1) * 5];
                for kt in 0..5 {
                    let wt = w_lic[kt];
                    let src_off = (t_slots[kt] * conv_ch + ic) * freq;
                    let src_row = &buf[src_off..src_off + freq];
                    for f in 0..freq {
                        o_row[f] += wt * src_row[f];
                    }
                }
            }
        }
    }
}

#[inline]
pub fn dw_conv1x3(
    out: &mut [f32],
    inp: &[f32],
    dw: &[f32],
    channels: usize,
    in_freq: usize,
    fstride: usize,
) {
    let out_freq = if fstride == 2 {
        (in_freq + 1) / 2
    } else {
        in_freq
    };
    for c in 0..channels {
        let xr = &inp[c * in_freq..(c + 1) * in_freq];
        let yr = &mut out[c * out_freq..(c + 1) * out_freq];
        let w0 = dw[c * 3];
        let w1 = dw[c * 3 + 1];
        let w2 = dw[c * 3 + 2];
        for fo in 0..out_freq {
            let fi = fo * fstride;
            let mut s = w1 * xr[fi];
            if fi > 0 {
                s += w0 * xr[fi - 1];
            }
            if fi + 1 < in_freq {
                s += w2 * xr[fi + 1];
            }
            yr[fo] = s;
        }
    }
}

#[inline]
pub fn dw_convt1x3_s2(
    out: &mut [f32],
    inp: &[f32],
    dw: &[f32],
    channels: usize,
    in_freq: usize,
) {
    let out_freq = in_freq * 2;
    for c in 0..channels {
        let xr = &inp[c * in_freq..(c + 1) * in_freq];
        let yr = &mut out[c * out_freq..(c + 1) * out_freq];
        let w0 = dw[c * 3];
        let w1 = dw[c * 3 + 1];
        let w2 = dw[c * 3 + 2];
        for fi in 0..in_freq {
            let x_cur = xr[fi];
            yr[fi * 2] = x_cur * w1;
            let mut odd = x_cur * w2;
            if fi + 1 < in_freq {
                odd += xr[fi + 1] * w0;
            }
            yr[fi * 2 + 1] = odd;
        }
    }
}
