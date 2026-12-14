//! Distance kernels. Every kernel has a scalar twin, and the tests compare the two.

pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(x, y)| *x as i32 * *y as i32).sum()
}
pub fn hamming_scalar(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut s = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for (k, acc) in s.iter_mut().enumerate() {
                *acc = vfmaq_f32(*acc, vld1q_f32(pa.add(i + 4 * k)), vld1q_f32(pb.add(i + 4 * k)));
            }
            i += 16;
        }
        let mut t = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
        while i < n {
            t += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        t
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_f32_scalar(a, b)
}

/// Signed 8-bit dot product. Uses the ARMv8.2 `sdot` instruction (16 multiply-adds each).
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    unsafe {
        use std::arch::aarch64::*;
        use std::arch::asm;
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
        let mut i = 0;
        macro_rules! sdot { ($s:ident, $o:expr) => {{
            let (x, y) = (vld1q_s8(pa.add(i + $o)), vld1q_s8(pb.add(i + $o)));
            asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) $s, in(vreg) x, in(vreg) y, options(pure, nomem, nostack));
        }}}
        while i + 64 <= n {
            sdot!(s0, 0);
            sdot!(s1, 16);
            sdot!(s2, 32);
            sdot!(s3, 48);
            i += 64;
        }
        while i + 16 <= n {
            sdot!(s0, 0);
            i += 16;
        }
        let mut t = vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
        while i < n {
            t += *pa.add(i) as i32 * *pb.add(i) as i32;
            i += 1;
        }
        t
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    dot_i8_scalar(a, b)
}

#[inline]
pub fn hamming(a: &[u64], b: &[u64]) -> u32 {
    hamming_scalar(a, b)
} // LLVM emits NEON `cnt` for this loop

/// Scale a unit vector to int8 with one global scale, so dot products stay comparable.
pub fn quantize_i8(v: &[f32], scale: f32, out: &mut [i8]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o = (x * scale).round().clamp(-127.0, 127.0) as i8;
    }
}
pub fn binarize(v: &[f32]) -> Vec<u64> {
    let mut o = vec![0u64; v.len().div_ceil(64)];
    for (i, x) in v.iter().enumerate() {
        if *x > 0.0 {
            o[i / 64] |= 1 << (i % 64);
        }
    }
    o
}
pub fn normalize(v: &mut [f32]) {
    let n = dot_f32(v, v).sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    #[test]
    fn kernels_match_scalar() {
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        for n in [0, 1, 7, 15, 16, 17, 63, 64, 65, 127, 384, 385, 768] {
            let a: Vec<f32> = (0..n).map(|_| r.random::<f32>() - 0.5).collect();
            let b: Vec<f32> = (0..n).map(|_| r.random::<f32>() - 0.5).collect();
            assert!((dot_f32(&a, &b) - dot_f32_scalar(&a, &b)).abs() < 1e-4);
            let x: Vec<i8> = (0..n).map(|_| r.random()).collect();
            let y: Vec<i8> = (0..n).map(|_| r.random()).collect();
            assert_eq!(dot_i8(&x, &y), dot_i8_scalar(&x, &y));
        }
        assert_eq!(dot_i8(&[-128; 384], &[-128; 384]), 384 * 16384);
    }
}
