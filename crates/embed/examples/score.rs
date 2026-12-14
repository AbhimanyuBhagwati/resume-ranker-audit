//! Compare cross-encoder scores with the Python reference: score <model> <file with {"p": pairs, "s": scores}>
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[2])?)?;
    let p: Vec<(String, String)> = serde_json::from_value(v["p"].clone())?;
    let want: Vec<f64> = serde_json::from_value(v["s"].clone())?;
    let e = embed::Encoder::load(std::path::Path::new(&a[1]), embed::device(false)?, 512, true)?;
    let q: Vec<(&str, &str)> = p.iter().map(|x| (x.0.as_str(), x.1.as_str())).collect();
    let got = e.score(&q, 16384)?;
    let d = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
    println!(
        "{} pairs, largest difference {d:.4}, score range {:.2} to {:.2}",
        got.len(),
        want.iter().copied().fold(f64::MAX, f64::min),
        want.iter().copied().fold(f64::MIN, f64::max)
    );
    Ok(())
}
