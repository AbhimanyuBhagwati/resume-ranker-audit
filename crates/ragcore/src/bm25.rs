//! Plain BM25 (Robertson/Sparck Jones idf with +1, k1=1.2, b=0.75) over an inverted index.
use rustc_hash::FxHashMap;

/// Lower-case alphanumeric terms with a light plural stemmer.
pub fn terms(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric()).filter(|t| !t.is_empty()).map(|t| {
        let mut s = t.to_lowercase();
        if s.len() > 4 && s.ends_with("ies") {
            s.truncate(s.len() - 3);
            s.push('y');
        } else if s.len() > 3 && s.ends_with('s') && !s.ends_with("ss") {
            s.pop();
        }
        s
    })
}
pub struct Bm25 {
    post: FxHashMap<String, Vec<(u32, u32)>>,
    len: Vec<u32>,
    avg: f64,
}
impl Bm25 {
    pub fn build<S: AsRef<str>>(docs: &[S]) -> Self {
        let mut post: FxHashMap<String, Vec<(u32, u32)>> = FxHashMap::default();
        let mut len = Vec::with_capacity(docs.len());
        for (i, d) in docs.iter().enumerate() {
            let mut tf: FxHashMap<String, u32> = FxHashMap::default();
            let mut n = 0;
            for t in terms(d.as_ref()) {
                *tf.entry(t).or_default() += 1;
                n += 1;
            }
            for (t, c) in tf {
                post.entry(t).or_default().push((i as u32, c));
            }
            len.push(n);
        }
        let avg = len.iter().map(|x| *x as f64).sum::<f64>() / len.len().max(1) as f64;
        Self { post, len, avg }
    }
    pub fn scores(&self, query: &str) -> Vec<f32> {
        let mut s = vec![0f32; self.len.len()];
        let n = self.len.len() as f64;
        let mut q: Vec<String> = terms(query).collect();
        q.sort();
        q.dedup();
        for t in q {
            if let Some(p) = self.post.get(&t) {
                let idf = (1.0 + (n - p.len() as f64 + 0.5) / (p.len() as f64 + 0.5)).ln();
                for &(d, tf) in p {
                    let (tf, l) = (tf as f64, self.len[d as usize] as f64);
                    s[d as usize] += (idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * l / self.avg))) as f32;
                }
            }
        }
        s
    }
}
/// Indices sorted by score, best first; ties break on index so runs are repeatable.
pub fn rank(s: &[f32]) -> Vec<usize> {
    let mut i: Vec<usize> = (0..s.len()).collect();
    i.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    i
}
/// Reciprocal rank fusion with the usual constant 60.
pub fn rrf(rankings: &[Vec<usize>], n: usize) -> Vec<usize> {
    let mut s = vec![0f32; n];
    for r in rankings {
        for (p, &d) in r.iter().enumerate() {
            s[d] += 1.0 / (61.0 + p as f32);
        }
    }
    rank(&s)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finds_rare_term() {
        let b = Bm25::build(&["flood damage to walls", "walls and roof", "policy walls"]);
        assert_eq!(rank(&b.scores("flood wall"))[0], 0);
    }
}
