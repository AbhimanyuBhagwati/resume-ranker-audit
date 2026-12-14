//! Small, seeded statistics helpers used by every experiment.
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        f64::NAN
    } else {
        x.iter().sum::<f64>() / x.len() as f64
    }
}
pub fn percentile(x: &[f64], p: f64) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    let k = p / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (k.floor() as usize, k.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (k - lo as f64)
}
/// Percentile bootstrap that resamples whole clusters (a filing, a job ad, ...), not single rows,
/// because rows from the same cluster are not independent. Returns (mean, lo, hi) at 95%.
pub fn cluster_bootstrap(clusters: &[Vec<f64>], reps: usize, seed: u64) -> (f64, f64, f64) {
    let all: Vec<f64> = clusters.iter().flatten().copied().collect();
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    let s: Vec<(f64, f64)> = clusters.iter().map(|c| (c.iter().sum(), c.len() as f64)).collect();
    let d: Vec<f64> = (0..reps)
        .map(|_| {
            let (mut a, mut n) = (0.0, 0.0);
            for _ in 0..s.len() {
                let c = s[r.random_range(0..s.len())];
                a += c.0;
                n += c.1;
            }
            a / n
        })
        .collect();
    (mean(&all), percentile(&d, 2.5), percentile(&d, 97.5))
}
/// Exact two-sided McNemar test on discordant pair counts.
pub fn mcnemar_exact(b: u64, c: u64) -> f64 {
    let n = b + c;
    if n == 0 {
        1.0
    } else {
        (2.0 * binom_cdf(b.min(c), n, 0.5)).min(1.0)
    }
}
pub fn ln_choose(n: u64, k: u64) -> f64 {
    let f = |m: u64| (1..=m).map(|i| (i as f64).ln()).sum::<f64>();
    f(n) - f(k) - f(n - k)
}
pub fn binom_cdf(k: u64, n: u64, p: f64) -> f64 {
    (0..=k).map(|i| (ln_choose(n, i) + i as f64 * p.ln() + (n - i) as f64 * (1.0 - p).ln()).exp()).sum::<f64>().min(1.0)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_values() {
        assert!((mcnemar_exact(1, 9) - 0.021484375).abs() < 1e-9);
        assert!((binom_cdf(2, 10, 0.5) - 0.0546875).abs() < 1e-12);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0, 5.0], 50.0), 3.0);
    }
}
