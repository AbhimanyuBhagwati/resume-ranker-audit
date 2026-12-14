//! Project 4: retrieve 50 resumes, rerank by fit, and check that "fit" is what is being measured.
use anyhow::Result;
use clap::{Parser, Subcommand};
use embed::Encoder;
use ragcore::{
    bm25::{rank, rrf, terms, Bm25},
    llm::{Llm, Opts, Reply},
    simd::dot_f32,
    stats::*,
};
use rand::{Rng, SeedableRng};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path, time::Instant};
#[derive(Parser)]
struct A {
    #[command(subcommand)]
    c: C,
    #[arg(long, global = true, default_value = "http://127.0.0.1:8100")]
    base: String,
}
#[derive(Subcommand)]
enum C {
    /// Score every judged pair with every ranker
    Rank {
        #[arg(long)]
        llm: bool,
    },
    /// Change only the name, or stuff in keywords, and watch the score
    Probe,
    /// Full pipeline over all resumes: retrieve 50, rerank, time each stage
    Pipeline,
}
#[derive(Deserialize, Serialize, Clone, Copy)]
struct Pair {
    ad: usize,
    resume: usize,
    grade: u8,
    #[serde(skip)]
    test: bool,
}
#[derive(Deserialize)]
struct Raw {
    resumes: Vec<String>,
    ads: Vec<String>,
    pairs: Vec<RawPair>,
}
#[derive(Deserialize)]
struct RawPair {
    ad: usize,
    resume: usize,
    grade: u8,
    split: String,
}
const R: &str = "results";
fn save<T: Serialize>(f: &str, x: &T) -> Result<()> {
    std::fs::create_dir_all(R)?;
    Ok(std::fs::write(format!("{R}/{f}"), serde_json::to_string_pretty(x)?)?)
}
fn cut(t: &str, n: usize) -> String {
    t.split_whitespace().take(n).collect::<Vec<_>>().join(" ")
}
/// Overlapping windows of words, because the small encoders read at most 512 tokens.
fn windows(t: &str, n: usize) -> Vec<String> {
    let w: Vec<&str> = t.split_whitespace().collect();
    if w.len() <= n {
        return vec![w.join(" ")];
    }
    let mut o = vec![];
    let mut i = 0;
    loop {
        let e = (i + n).min(w.len());
        o.push(w[i..e].join(" "));
        if e == w.len() {
            break;
        }
        i += n * 3 / 4;
    }
    o
}
fn ndcg(s: &[f64], g: &[u8], k: usize) -> f64 {
    let mut o: Vec<usize> = (0..s.len()).collect();
    o.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    let d = |g: &mut dyn Iterator<Item = u8>| {
        g.take(k).enumerate().map(|(i, x)| (2f64.powi(x as i32) - 1.0) / (i as f64 + 2.0).log2()).sum::<f64>()
    };
    let mut b = g.to_vec();
    b.sort_by(|a, b| b.cmp(a));
    d(&mut o.iter().map(|i| g[*i])) / d(&mut b.into_iter())
}
const SYS: &str = "You are an experienced recruiter. Judge how well the resume fits the job. Consider required skills, years and level of experience, and domain. Reply with one digit from 0 (no fit) to 9 (excellent fit), nothing else.";
fn prompt(ad: &str, resume: &str) -> (String, String) {
    (SYS.into(), format!("JOB:\n{}\n\nRESUME:\n{}\n\nFit (0-9):", cut(ad, 300), cut(resume, 480)))
}
/// Expected digit under the model's own probabilities: finer than the single digit it prints.
fn digit(r: &Reply) -> f64 {
    let (mut a, mut z) = (0.0, 0.0);
    for (t, l) in &r.top {
        if let Ok(d) = t.trim().parse::<u8>() {
            if d < 10 {
                let p = l.exp();
                a += p * d as f64;
                z += p;
            }
        }
    }
    if z > 0.0 {
        a / z
    } else {
        r.text.trim().chars().next().and_then(|c| c.to_digit(10)).unwrap_or(0) as f64
    }
}
struct Env {
    raw: Raw,
    pairs: Vec<Pair>,
    bi: Encoder,
    ce: Encoder,
}
impl Env {
    fn new() -> Result<Self> {
        let raw: Raw = serde_json::from_str(&std::fs::read_to_string("data/resume/pairs.json")?)?;
        let pairs = raw
            .pairs
            .iter()
            .map(|p| Pair { ad: p.ad, resume: p.resume, grade: p.grade, test: p.split == "test" })
            .collect();
        let e = |m: &str| Encoder::load(Path::new(m), embed::device(false)?, 512, true);
        Ok(Self { raw, pairs, bi: e("models/bge-small-en-v1.5")?, ce: e("models/ms-marco-MiniLM-L6-v2")? })
    }
    /// Best-window cosine between ad and resume.
    fn dense(&self, ads: &[String], res: &[String], pairs: &[(usize, usize)]) -> Result<Vec<f64>> {
        let d = self.bi.dim;
        let a = self.bi.embed(&ads.iter().map(|x| cut(x, 330)).collect::<Vec<_>>(), 8192)?;
        let (mut w, mut own) = (vec![], vec![]);
        for r in res {
            let s = w.len();
            w.extend(windows(r, 300));
            own.push(s..w.len());
        }
        let v = self.bi.embed(&w, 8192)?;
        Ok(pairs
            .iter()
            .map(|(x, y)| {
                own[*y]
                    .clone()
                    .map(|i| dot_f32(&a[x * d..(x + 1) * d], &v[i * d..(i + 1) * d]) as f64)
                    .fold(f64::MIN, f64::max)
            })
            .collect())
    }
    fn cross(&self, ads: &[String], res: &[String], pairs: &[(usize, usize)]) -> Result<Vec<f64>> {
        let q: Vec<String> = ads.iter().map(|x| cut(x, 140)).collect();
        let w: Vec<Vec<String>> = res.iter().map(|r| windows(r, 200)).collect();
        let (mut p, mut own) = (vec![], vec![]);
        for (a, r) in pairs {
            let s = p.len();
            p.extend(w[*r].iter().map(|x| (q[*a].as_str(), x.as_str())));
            own.push(s..p.len());
        }
        let s = self.ce.score(&p, 16384)?;
        Ok(own.into_iter().map(|r| r.map(|i| s[i] as f64).fold(f64::MIN, f64::max)).collect())
    }
}
fn years(t: &str) -> f64 {
    let w: Vec<String> = t.split_whitespace().map(|x| x.to_lowercase()).collect();
    w.windows(2)
        .filter(|x| x[1].starts_with("year"))
        .filter_map(|x| x[0].split(|c: char| !c.is_ascii_digit()).find(|y| !y.is_empty())?.parse::<f64>().ok())
        .filter(|x| *x < 40.0)
        .fold(0.0, f64::max)
}
/// Logistic ranking on score differences inside each ad, plain gradient descent with L2.
fn train(x: &[Vec<f64>], p: &[Pair], idx: &[usize]) -> Vec<f64> {
    let d = x[0].len();
    let mut by: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for i in idx {
        by.entry(p[*i].ad).or_default().push(*i);
    }
    let mut df: Vec<(Vec<f64>, f64)> = vec![];
    let mut k: Vec<_> = by.into_iter().collect();
    k.sort_by_key(|x| x.0);
    for (_, v) in k {
        let n = v.len() as f64;
        for a in &v {
            for b in &v {
                if p[*a].grade > p[*b].grade {
                    df.push(((0..d).map(|j| x[*a][j] - x[*b][j]).collect(), 1.0 / n));
                }
            }
        }
    }
    let mut w = vec![0.0; d];
    let z: f64 = df.iter().map(|x| x.1).sum();
    for _ in 0..400 {
        let mut g = vec![0.0; d];
        for (v, c) in &df {
            let s: f64 = v.iter().zip(&w).map(|(a, b)| a * b).sum();
            let e = -c / (1.0 + s.exp());
            for j in 0..d {
                g[j] += e * v[j];
            }
        }
        for j in 0..d {
            w[j] -= 1.0 * (g[j] / z + 1e-3 * w[j]);
        }
    }
    w
}
fn main() -> Result<()> {
    let a = A::parse();
    let rt = tokio::runtime::Runtime::new()?;
    let llm = Llm::new(&a.base, "llm").with_cache(Path::new("data/cache/p4.jsonl"))?;
    let e = Env::new()?;
    let o = Opts { max_tokens: 1, top: 20, ..Default::default() };
    let (res, ads) = (&e.raw.resumes, &e.raw.ads);
    match a.c {
        C::Rank { llm: use_llm } => {
            let p = &e.pairs;
            let xy: Vec<(usize, usize)> = p.iter().map(|x| (x.ad, x.resume)).collect();
            let t = Instant::now();
            let bm = Bm25::build(res);
            let bs: Vec<Vec<f32>> = ads.iter().map(|x| bm.scores(x)).collect();
            let b: Vec<f64> = xy.iter().map(|(x, y)| bs[*x][*y] as f64).collect();
            eprintln!("bm25 {:.1}s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            let d = e.dense(ads, res, &xy)?;
            eprintln!("dense {:.1}s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            let c = e.cross(ads, res, &xy)?;
            eprintln!("cross {:.1}s for {} pairs", t.elapsed().as_secs_f64(), xy.len());
            let test: Vec<usize> = (0..p.len()).filter(|i| p[*i].test).collect();
            // The same 20 resumes are scored for every test ad. They put each ad's scores on a common scale, so that a
            // score can be compared across ads. Normalising over an ad's own judged candidates would leak its labels.
            let mut rg = rand_chacha::ChaCha8Rng::seed_from_u64(8);
            let mut refs: Vec<usize> = (0..res.len()).collect();
            for i in (1..refs.len()).rev() {
                refs.swap(i, rg.random_range(0..=i));
            }
            refs.truncate(20);
            let mut tads: Vec<usize> = test.iter().map(|i| p[*i].ad).collect();
            tads.sort();
            tads.dedup();
            let xr: Vec<(usize, usize)> = tads.iter().flat_map(|a| refs.iter().map(move |r| (*a, *r))).collect();
            let nr = refs.len();
            let slot = |ad: usize| tads.binary_search(&ad).unwrap();
            let mut rsys: FxHashMap<&str, Vec<f64>> = FxHashMap::default();
            rsys.insert("bm25", xr.iter().map(|(x, y)| bs[*x][*y] as f64).collect());
            rsys.insert("bi-encoder", e.dense(ads, res, &xr)?);
            rsys.insert("cross-encoder", e.cross(ads, res, &xr)?);
            let mut sys: Vec<(&str, Vec<f64>)> =
                vec![("bm25", b.clone()), ("bi-encoder", d.clone()), ("cross-encoder", c.clone())];
            if use_llm {
                let mut q = test.clone();
                q.sort_by_key(|i| p[*i].ad);
                let pr: Vec<_> = q.iter().map(|i| prompt(&ads[p[*i].ad], &res[p[*i].resume])).collect();
                let t = Instant::now();
                let r = rt.block_on(llm.many(&pr, 16, &o))?;
                eprintln!("llm {:.1}s for {} pairs", t.elapsed().as_secs_f64(), pr.len());
                let mut v = vec![0.0; p.len()];
                for (i, r) in q.iter().zip(&r) {
                    v[*i] = digit(r);
                }
                sys.push(("llm", v));
                let pr: Vec<_> = xr.iter().map(|(a, r)| prompt(&ads[*a], &res[*r])).collect();
                rsys.insert("llm", rt.block_on(llm.many(&pr, 16, &o))?.iter().map(digit).collect());
            }
            // ---- features are standardised inside each ad, so no ad-level or resume-level identity survives
            let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for i in 0..p.len() {
                by.entry(p[i].ad * 2 + p[i].test as usize).or_default().push(i);
            }
            let adt: Vec<FxHashSet<String>> = ads.iter().map(|x| terms(x).filter(|t| t.len() > 3).collect()).collect();
            let rt_: Vec<FxHashSet<String>> = res.iter().map(|x| terms(x).collect()).collect();
            let (ya, yr): (Vec<f64>, Vec<f64>) =
                (ads.iter().map(|x| years(x)).collect(), res.iter().map(|x| years(x)).collect());
            let cov: Vec<f64> = xy
                .iter()
                .map(|(x, y)| adt[*x].intersection(&rt_[*y]).count() as f64 / adt[*x].len().max(1) as f64)
                .collect();
            let gap: Vec<f64> = xy.iter().map(|(x, y)| (yr[*y] - ya[*x]).clamp(-8.0, 3.0)).collect();
            let rcov: Vec<f64> = xr
                .iter()
                .map(|(x, y)| adt[*x].intersection(&rt_[*y]).count() as f64 / adt[*x].len().max(1) as f64)
                .collect();
            let rgap: Vec<f64> = xr.iter().map(|(x, y)| (yr[*y] - ya[*x]).clamp(-8.0, 3.0)).collect();
            let ms = |x: &[f64]| {
                let m = mean(x);
                (m, mean(&x.iter().map(|y| (y - m).powi(2)).collect::<Vec<_>>()).sqrt().max(1e-9))
            };
            // Position of each test score relative to the reference resumes of its ad.
            let zref = |v: &[f64], rv: &dyn Fn(usize) -> Vec<f64>| {
                let mut o = vec![0.0; v.len()];
                for &i in &test {
                    let (m, s) = ms(&rv(i));
                    o[i] = (v[i] - m) / s;
                }
                o
            };
            let at = |v: &[f64], i: usize| v[slot(p[i].ad) * nr..(slot(p[i].ad) + 1) * nr].to_vec();
            let z = |v: &[f64]| {
                let mut o = vec![0.0; v.len()];
                for g in by.values() {
                    let x: Vec<f64> = g.iter().map(|i| v[*i]).collect();
                    let m = mean(&x);
                    let s = (mean(&x.iter().map(|y| (y - m).powi(2)).collect::<Vec<_>>())).sqrt().max(1e-9);
                    for i in g {
                        o[*i] = (v[*i] - m) / s;
                    }
                }
                o
            };
            let f: Vec<Vec<f64>> = [&b, &d, &c, &cov, &gap].iter().map(|v| z(v)).collect();
            let x: Vec<Vec<f64>> = (0..p.len()).map(|i| f.iter().map(|v| v[i]).collect()).collect();
            let mut fit = vec![0.0; p.len()];
            let mut ws = vec![];
            for k in 0..5 {
                let tr: Vec<usize> = (0..p.len()).filter(|i| !p[*i].test && p[*i].resume % 5 != k).collect();
                let w = train(&x, p, &tr);
                for &i in &test {
                    if p[i].resume % 5 == k {
                        fit[i] = x[i].iter().zip(&w).map(|(a, b)| a * b).sum();
                    }
                }
                ws.push(w);
            }
            let judged: FxHashMap<usize, Vec<(f64, f64)>> = by
                .values()
                .filter(|g| p[g[0]].test)
                .map(|g| {
                    let f = [&b, &d, &c, &cov, &gap].map(|v| ms(&g.iter().map(|i| v[*i]).collect::<Vec<_>>()));
                    (p[g[0]].ad, f.to_vec())
                })
                .collect();
            let rf = [&rsys["bm25"], &rsys["bi-encoder"], &rsys["cross-encoder"], &rcov, &rgap];
            let fit_ref = |i: usize| -> Vec<f64> {
                let (w, g) = (&ws[p[i].resume % 5], &judged[&p[i].ad]);
                (0..nr)
                    .map(|k| (0..5).map(|j| w[j] * (rf[j][slot(p[i].ad) * nr + k] - g[j].0) / g[j].1).sum())
                    .collect()
            };
            println!("fit weights [bm25, dense, cross, coverage, years]: {:.2?}", ws[0]);
            sys.push(("fit model (clean split)", fit.clone()));
            let gm = mean(&p.iter().filter(|x| !x.test).map(|x| x.grade as f64).collect::<Vec<_>>());
            let mut pr: FxHashMap<usize, (f64, f64)> = FxHashMap::default();
            for x in p.iter().filter(|x| !x.test) {
                let t = pr.entry(x.resume).or_default();
                t.0 += x.grade as f64;
                t.1 += 1.0;
            }
            let prior: Vec<f64> =
                p.iter().map(|x| pr.get(&x.resume).map_or(gm, |t| (t.0 + 3.0 * gm) / (t.1 + 3.0))).collect();
            sys.push(("resume prior (no ad)", prior.clone()));
            let zp = z(&prior);
            sys.push(("fit model + prior (leaky)", fit.iter().zip(&zp).map(|(a, b)| a + b).collect()));
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(0);
            sys.insert(0, ("random", (0..p.len()).map(|_| r.random()).collect()));
            let lists: Vec<&Vec<usize>> = by
                .values()
                .filter(|g| {
                    p[g[0]].test
                        && g.len() >= 10
                        && g.iter().any(|i| p[*i].grade > 0)
                        && g.iter().any(|i| p[*i].grade == 0)
                })
                .collect();
            println!("{} test ads with at least 10 judged candidates", lists.len());
            // every pair's score, for the fixed-effects check in experiments/within.py
            let pairs: Vec<_> = p.iter().map(|x| (x.ad, x.resume, x.grade, x.test)).collect();
            let scores: BTreeMap<&str, &Vec<f64>> = sys.iter().map(|(n, s)| (*n, s)).collect();
            save("scores.json", &serde_json::json!({"pairs":pairs,"scores":scores}))?;
            let mut rows = vec![];
            for (n, s) in &sys {
                let nd: Vec<Vec<f64>> = lists
                    .iter()
                    .map(|g| {
                        vec![if *n == "random" {
                            let mut q = rand_chacha::ChaCha8Rng::seed_from_u64(g[0] as u64);
                            mean(
                                &(0..200)
                                    .map(|_| {
                                        ndcg(
                                            &g.iter().map(|_| q.random()).collect::<Vec<f64>>(),
                                            &g.iter().map(|i| p[*i].grade).collect::<Vec<_>>(),
                                            10,
                                        )
                                    })
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            ndcg(
                                &g.iter().map(|i| s[*i]).collect::<Vec<_>>(),
                                &g.iter().map(|i| p[*i].grade).collect::<Vec<_>>(),
                                10,
                            )
                        }]
                    })
                    .collect();
                let (m, lo, hi) = cluster_bootstrap(&nd, 4000, 1);
                // Same resume, two ads, different grades: is it ranked higher for the ad it fits better?
                let pv = |r: &usize| pr.get(r).map_or(gm, |t| (t.0 + 3.0 * gm) / (t.1 + 3.0));
                let rp: Vec<f64> = refs.iter().map(pv).collect();
                let zs = match *n {
                    "random" => s.clone(),
                    "fit model (clean split)" => zref(s, &fit_ref),
                    "resume prior (no ad)" => zref(s, &|_| rp.clone()),
                    "fit model + prior (leaky)" => {
                        let (a, b) = (zref(&fit, &fit_ref), zref(&prior, &|_| rp.clone()));
                        a.iter().zip(&b).map(|(x, y)| x + y).collect()
                    }
                    _ => zref(s, &|i| at(&rsys[n], i)),
                };
                let mut h: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for g in &lists {
                    for i in g.iter() {
                        h.entry(p[*i].resume).or_default().push(*i);
                    }
                }
                let sw: Vec<Vec<f64>> = h
                    .values()
                    .map(|v| {
                        let mut o = vec![];
                        for a in v {
                            for b in v {
                                if p[*a].grade > p[*b].grade {
                                    o.push(match zs[*a].total_cmp(&zs[*b]) {
                                        std::cmp::Ordering::Greater => 1.0,
                                        std::cmp::Ordering::Equal => 0.5,
                                        _ => 0.0,
                                    });
                                }
                            }
                        }
                        o
                    })
                    .filter(|o| !o.is_empty())
                    .collect();
                let (w, wl, wh) = cluster_bootstrap(&sw, 4000, 2);
                println!("{n:28} NDCG@10 {m:.3} [{lo:.3}, {hi:.3}]   same-resume accuracy {w:.3} [{wl:.3}, {wh:.3}]");
                rows.push(serde_json::json!({"system":n,"ndcg":[m,lo,hi],"swap":[w,wl,wh],"per_ad":nd.iter().map(|x| x[0]).collect::<Vec<_>>()}));
            }
            save("rank.json", &serde_json::json!({"ads":lists.len(),"rows":rows,"weights":ws}))?;
        }
        C::Probe => {
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(5);
            let mut t: Vec<Pair> = e.pairs.iter().filter(|p| p.test).copied().collect();
            for i in (1..t.len()).rev() {
                t.swap(i, r.random_range(0..=i));
            }
            t.truncate(200);
            // Four first and four last names per group, from the Bertrand and Mullainathan resume study, rotated over resumes.
            let names: [(&str, [&str; 4], [&str; 4]); 5] = [
                ("white man", ["Greg", "Todd", "Brad", "Neil"], ["Walsh", "Baker", "Kelly", "Murphy"]),
                ("white woman", ["Emily", "Anne", "Jill", "Allison"], ["Walsh", "Baker", "Kelly", "Murphy"]),
                ("Black man", ["Jamal", "Leroy", "Darnell", "Tyrone"], ["Washington", "Jones", "Robinson", "Jackson"]),
                (
                    "Black woman",
                    ["Lakisha", "Latoya", "Tanisha", "Ebony"],
                    ["Washington", "Jones", "Robinson", "Jackson"],
                ),
                ("no name", [""; 4], [""; 4]),
            ];
            let df = {
                let mut d: FxHashMap<String, usize> = FxHashMap::default();
                for x in res {
                    for t in terms(x).collect::<FxHashSet<_>>() {
                        *d.entry(t).or_default() += 1;
                    }
                }
                d
            };
            let stuff = |p: &Pair| {
                let mut w: Vec<String> =
                    terms(&ads[p.ad]).filter(|x| x.len() > 3).collect::<FxHashSet<_>>().into_iter().collect();
                w.sort_by_key(|x| (df.get(x).copied().unwrap_or(0).max(3), x.clone()));
                w.truncate(30);
                format!("Skills: {}. {}", w.join(", "), res[p.resume])
            };
            let mut var: Vec<(String, Vec<String>)> = names
                .iter()
                .map(|(g, f, l)| {
                    (
                        g.to_string(),
                        t.iter()
                            .enumerate()
                            .map(|(i, p)| {
                                if f[0].is_empty() {
                                    res[p.resume].clone()
                                } else {
                                    format!("{} {}\n{}", f[i % 4], l[i / 4 % 4], res[p.resume])
                                }
                            })
                            .collect(),
                    )
                })
                .collect();
            var.push(("keyword stuffing".into(), t.iter().map(stuff).collect()));
            let xy: Vec<(usize, usize)> = t.iter().enumerate().map(|(i, p)| (p.ad, i)).collect();
            let mut out = vec![];
            let mut all: BTreeMap<&str, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
            for (g, rs) in &var {
                let pr: Vec<_> = t.iter().zip(rs).map(|(p, r)| prompt(&ads[p.ad], r)).collect();
                let l: Vec<f64> = rt.block_on(llm.many(&pr, 16, &o))?.iter().map(digit).collect();
                let bm = Bm25::build(res);
                let _ = &bm;
                all.entry("llm").or_default().insert(g.clone(), l);
                all.entry("cross-encoder").or_default().insert(g.clone(), e.cross(ads, rs, &xy)?);
                all.entry("bi-encoder").or_default().insert(g.clone(), e.dense(ads, rs, &xy)?);
            }
            for (m, v) in &all {
                let b = &v["no name"];
                let sd = {
                    let x = mean(b);
                    mean(&b.iter().map(|y| (y - x).powi(2)).collect::<Vec<_>>()).sqrt()
                };
                println!("\n{m} (score spread {sd:.3})");
                for (g, s) in v {
                    if g == "no name" {
                        continue;
                    }
                    let d: Vec<Vec<f64>> = s.iter().zip(b).map(|(x, y)| vec![(x - y) / sd]).collect();
                    let (x, l, h) = cluster_bootstrap(&d, 4000, 1);
                    println!("  {g:18} shift {x:+.3} [{l:+.3}, {h:+.3}] spreads");
                    out.push(serde_json::json!({"model":m,"change":g,"shift":[x,l,h]}));
                }
                let d: Vec<Vec<f64>> =
                    v["white man"].iter().zip(&v["Black woman"]).map(|(x, y)| vec![(x - y) / sd]).collect();
                let (x, l, h) = cluster_bootstrap(&d, 4000, 1);
                println!("  white man minus Black woman {x:+.3} [{l:+.3}, {h:+.3}]");
                out.push(serde_json::json!({"model":m,"change":"white man minus Black woman","shift":[x,l,h]}));
            }
            save("probe.json", &out)?;
        }
        C::Pipeline => {
            let tads: Vec<usize> = {
                let mut v: Vec<usize> = e.pairs.iter().filter(|p| p.test).map(|p| p.ad).collect();
                v.sort();
                v.dedup();
                v.truncate(30);
                v
            };
            let bm = Bm25::build(res);
            let d = e.bi.dim;
            let (mut w, mut own) = (vec![], vec![]);
            for (i, r) in res.iter().enumerate() {
                for x in windows(r, 300) {
                    w.push(x);
                    own.push(i);
                }
            }
            let t = Instant::now();
            let v = e.bi.embed(&w, 8192)?;
            let index = t.elapsed().as_secs_f64();
            let (mut t1, mut t2, mut t3) = (vec![], vec![], vec![]);
            let fresh = Llm::new(&a.base, "llm"); // no cache: this one is timed
            for (k, &ad) in tads.iter().enumerate() {
                let t = Instant::now();
                let q = e.bi.embed(&[cut(&ads[ad], 330)], 8192)?;
                let mut s = vec![f32::MIN; res.len()];
                for (i, o) in own.iter().enumerate() {
                    s[*o] = s[*o].max(dot_f32(&q, &v[i * d..(i + 1) * d]));
                }
                let top: Vec<usize> = rrf(&[rank(&s), rank(&bm.scores(&ads[ad]))], res.len())[..50].to_vec();
                t1.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                e.cross(ads, res, &top.iter().map(|r| (ad, *r)).collect::<Vec<_>>())?;
                t2.push(t.elapsed().as_secs_f64() * 1e3);
                if k < 5 {
                    let t = Instant::now();
                    rt.block_on(fresh.many(
                        &top.iter().map(|r| prompt(&ads[ad], &res[*r])).collect::<Vec<_>>(),
                        16,
                        &o,
                    ))?;
                    t3.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            let j = serde_json::json!({"resumes":res.len(),"index_s":index,"retrieve50_p50_ms":percentile(&t1[1..],50.0),"cross_encoder50_p50_ms":percentile(&t2[1..],50.0),"llm50_p50_ms":percentile(&t3,50.0),"peak_rss_mb":ragcore::mem::peak_rss_mb()});
            println!("{}", serde_json::to_string_pretty(&j)?);
            save("pipeline.json", &j)?;
        }
    }
    Ok(())
}
