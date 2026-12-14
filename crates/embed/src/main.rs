//! Embed a file of texts (one JSON string per line) to a vector file, reporting speed and peak memory.
use clap::Parser;
use std::{io::BufRead, path::PathBuf, time::Instant};
#[derive(Parser)]
struct A {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "")]
    prefix: String,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    f32: bool,
    #[arg(long, default_value_t = 512)]
    max_len: usize,
    #[arg(long, default_value_t = 16384)]
    batch_tokens: usize,
}
fn main() -> anyhow::Result<()> {
    let a = A::parse();
    let t0 = Instant::now();
    let e = embed::Encoder::load(&a.model, embed::device(a.cpu)?, a.max_len, !a.f32 && !a.cpu)?;
    let texts: Vec<String> = std::io::BufReader::new(std::fs::File::open(&a.input)?)
        .lines()
        .map(|l| Ok::<_, anyhow::Error>(format!("{}{}", a.prefix, serde_json::from_str::<String>(&l?)?)))
        .collect::<Result<_, _>>()?;
    e.embed(&texts[..texts.len().min(8)], a.batch_tokens)?;
    let load = t0.elapsed().as_secs_f64();
    let t = Instant::now();
    let v = e.embed(&texts, a.batch_tokens)?;
    let s = t.elapsed().as_secs_f64();
    ragcore::vecfile::write(&a.out, e.dim, &v)?;
    println!(
        "{}",
        serde_json::json!({"engine":"rust-candle","device":if a.cpu {"cpu"} else {"metal"},"dtype":if a.f32 || a.cpu {"f32"} else {"f16"},"texts":texts.len(),"startup_s":load,"embed_s":s,"texts_per_s":texts.len() as f64 / s,"peak_rss_mb":ragcore::mem::peak_rss_mb()})
    );
    Ok(())
}
