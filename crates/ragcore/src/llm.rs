//! Async client for any OpenAI-compatible server (vLLM here), with bounded concurrency.
use anyhow::{Context, Result};
use futures::stream::{self, StreamExt};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::Write,
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Clone)]
pub struct Llm {
    pub base: String,
    pub model: String,
    pub http: reqwest::Client,
    cache: Option<Arc<Cache>>,
}
/// Append-only JSONL reply cache, so an interrupted experiment resumes where it stopped.
struct Cache {
    map: Mutex<FxHashMap<String, Reply>>,
    file: Mutex<File>,
}
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Reply {
    pub text: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub ms: f64,
    /// Top alternatives for the first output token, with log-probabilities (only when asked for).
    #[serde(default)]
    pub top: Vec<(String, f64)>,
}
#[derive(Clone)]
pub struct Opts {
    pub max_tokens: u32,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub schema: Option<Value>,
    pub top: u32,
}
impl Default for Opts {
    fn default() -> Self {
        Self { max_tokens: 128, temperature: 0.0, seed: Some(0), schema: None, top: 0 }
    }
}

fn hash(s: &str, seed: u64) -> u64 {
    // FNV-1a, stable across builds
    s.bytes().fold(0xcbf29ce484222325 ^ seed.wrapping_mul(0x9E3779B97F4A7C15), |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

impl Llm {
    pub fn new(base: &str, model: &str) -> Self {
        let http = reqwest::Client::builder()
            .pool_max_idle_per_host(256)
            .timeout(std::time::Duration::from_secs(900))
            .build()
            .unwrap();
        Self { base: base.trim_end_matches('/').into(), model: model.into(), http, cache: None }
    }
    /// Reuse identical requests from `path`. Do not enable this when measuring speed or run-to-run noise.
    /// Set LLM_CACHE_TAG when another model is being served, so that models never share cached replies.
    pub fn with_cache(mut self, path: &Path) -> Result<Self> {
        let tagged = std::env::var("LLM_CACHE_TAG").ok().map(|t| path.with_extension(format!("{t}.jsonl")));
        let path = tagged.as_deref().unwrap_or(path);
        let mut map = FxHashMap::default();
        if path.exists() {
            for l in std::fs::read_to_string(path)?.lines() {
                if let Ok((k, r)) = serde_json::from_str::<(String, Reply)>(l) {
                    map.insert(k, r);
                }
            }
        }
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let file = File::options().create(true).append(true).open(path)?;
        self.cache = Some(Arc::new(Cache { map: Mutex::new(map), file: Mutex::new(file) }));
        Ok(self)
    }
    pub async fn chat(&self, system: &str, user: &str, o: &Opts) -> Result<Reply> {
        let Some(c) = &self.cache else { return self.send(system, user, o).await };
        let key = serde_json::to_string(&(&self.model, system, user, o.max_tokens, o.temperature, o.seed, &o.schema))?;
        let key = if o.top > 0 { format!("{key}|top{}", o.top) } else { key };
        let key = format!("{:016x}{:016x}", hash(&key, 0), hash(&key, 1));
        if let Some(r) = c.map.lock().unwrap().get(&key) {
            return Ok(r.clone());
        }
        let r = self.send(system, user, o).await?;
        writeln!(c.file.lock().unwrap(), "{}", serde_json::to_string(&(&key, &r))?)?;
        c.map.lock().unwrap().insert(key, r.clone());
        Ok(r)
    }
    async fn send(&self, system: &str, user: &str, o: &Opts) -> Result<Reply> {
        let mut msgs = vec![];
        if !system.is_empty() {
            msgs.push(json!({"role":"system","content":system}));
        }
        msgs.push(json!({"role":"user","content":user}));
        let mut body =
            json!({"model":self.model,"messages":msgs,"max_tokens":o.max_tokens,"temperature":o.temperature});
        if let Some(s) = o.seed {
            body["seed"] = json!(s);
        }
        if let Some(s) = &o.schema {
            body["response_format"] = json!({"type":"json_schema","json_schema":{"name":"out","schema":s}});
        }
        if o.top > 0 {
            body["logprobs"] = json!(true);
            body["top_logprobs"] = json!(o.top);
        }
        let t = Instant::now();
        let r = self.http.post(format!("{}/v1/chat/completions", self.base)).json(&body).send().await?;
        let st = r.status();
        let txt = r.text().await?;
        anyhow::ensure!(st.is_success(), "server said {st}: {}", &txt[..txt.len().min(300)]);
        let v: Value = serde_json::from_str(&txt)?;
        Ok(Reply {
            text: v["choices"][0]["message"]["content"].as_str().context("no content")?.to_string(),
            prompt_tokens: v["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            completion_tokens: v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            top: v["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                .as_array()
                .map(|a| {
                    a.iter().filter_map(|x| Some((x["token"].as_str()?.to_string(), x["logprob"].as_f64()?))).collect()
                })
                .unwrap_or_default(),
            ms: t.elapsed().as_secs_f64() * 1e3,
        })
    }
    /// Run every (system, user) prompt with at most `conc` in flight. Output order matches input order.
    /// A failed request fails the whole run: silently dropping it would bias the experiment.
    pub async fn many(&self, prompts: &[(String, String)], conc: usize, o: &Opts) -> Result<Vec<Reply>> {
        let done = std::sync::atomic::AtomicUsize::new(0);
        let mut out: Vec<(usize, Reply)> = stream::iter(prompts.iter().enumerate())
            .map(|(i, (s, u))| {
                let done = &done;
                async move {
                    let r = self.chat(s, u, o).await.with_context(|| format!("prompt {i}"))?;
                    let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if d % 200 == 0 {
                        eprintln!("  {d}/{} llm calls", prompts.len());
                    }
                    Ok::<_, anyhow::Error>((i, r))
                }
            })
            .buffer_unordered(conc)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_>>()?;
        out.sort_by_key(|x| x.0);
        Ok(out.into_iter().map(|x| x.1).collect())
    }
    /// `n` independent samples for one prompt in a single request: the server reads the prompt once.
    pub async fn sample(
        &self,
        system: &str,
        user: &str,
        n: u32,
        max_tokens: u32,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<String>> {
        let body = json!({"model":self.model,"messages":[{"role":"system","content":system},{"role":"user","content":user}],"n":n,"max_tokens":max_tokens,"temperature":temperature,"seed":seed});
        let key = format!("{:016x}{:016x}", hash(&body.to_string(), 0), hash(&body.to_string(), 1));
        if let Some(c) = &self.cache {
            if let Some(r) = c.map.lock().unwrap().get(&key) {
                return Ok(serde_json::from_str(&r.text)?);
            }
        }
        let t = Instant::now();
        let r = self
            .http
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&body)
            .send()
            .await?
            .error_for_status()?;
        let v: Value = r.json().await?;
        let o: Vec<String> = v["choices"]
            .as_array()
            .context("no choices")?
            .iter()
            .map(|c| c["message"]["content"].as_str().unwrap_or("").to_string())
            .collect();
        if let Some(c) = &self.cache {
            let r =
                Reply { text: serde_json::to_string(&o)?, ms: t.elapsed().as_secs_f64() * 1e3, ..Default::default() };
            writeln!(c.file.lock().unwrap(), "{}", serde_json::to_string(&(&key, &r))?)?;
            c.map.lock().unwrap().insert(key, r);
        }
        Ok(o)
    }
    pub async fn many_n(
        &self,
        p: &[(String, String)],
        conc: usize,
        n: u32,
        max_tokens: u32,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<Vec<String>>> {
        stream::iter(p.iter().enumerate())
            .map(|(i, (s, u))| self.sample(s, u, n, max_tokens, temperature, seed + i as u64 * n as u64))
            .buffered(conc)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect()
    }
}
