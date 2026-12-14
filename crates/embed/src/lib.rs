//! BERT-family bi-encoder and cross-encoder inference in Rust (candle) on Metal or CPU.
use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};
pub mod bert;
use bert::{Bert, Config};
use std::path::Path;
use tokenizers::{Tokenizer, TruncationParams};

pub struct Encoder {
    model: Bert,
    tok: Tokenizer,
    dev: Device,
    cls: bool,
    pub dim: usize,
    head: Option<(Linear, Linear)>,
    half: bool,
}
pub fn device(cpu: bool) -> Result<Device> {
    Ok(if cpu { Device::Cpu } else { Device::new_metal(0)? })
}

impl Encoder {
    /// `half` runs the weights in f16: half the memory, and the cosine check in `tests` shows no loss.
    pub fn load(dir: &Path, dev: Device, max_len: usize, half: bool) -> Result<Self> {
        let cfg: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        tok.with_truncation(Some(TruncationParams { max_length: max_len, ..Default::default() }))
            .map_err(anyhow::Error::msg)?;
        tok.with_padding(None);
        let dt = if half { DType::F16 } else { DType::F32 };
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], dt, &dev)? };
        let cls = std::fs::read_to_string(dir.join("1_Pooling/config.json"))
            .is_ok_and(|s| s.contains("\"pooling_mode_cls_token\": true"));
        let h = cfg.hidden_size;
        let head = if vb.contains_tensor("classifier.weight") {
            Some((candle_nn::linear(h, h, vb.pp("bert.pooler.dense"))?, candle_nn::linear(h, 1, vb.pp("classifier"))?))
        } else {
            None
        };
        Ok(Self { model: Bert::load(vb, &cfg)?, tok, dev, cls, dim: h, head, half })
    }
    /// Run token batches grouped by length, so short texts are never padded up to long ones.
    fn run(
        &self,
        enc: Vec<tokenizers::Encoding>,
        batch_tokens: usize,
        width: usize,
        f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Vec<f32>> {
        let mut ord: Vec<usize> = (0..enc.len()).collect();
        ord.sort_by_key(|i| std::cmp::Reverse(enc[*i].len()));
        let mut out = vec![0f32; enc.len() * width];
        let mut i = 0;
        while i < ord.len() {
            let l = enc[ord[i]].len().max(1);
            let n = (batch_tokens / l).clamp(1, 256).min(ord.len() - i);
            let ids = &ord[i..i + n];
            let (mut a, mut t, mut m) = (vec![0u32; n * l], vec![0u32; n * l], vec![0u32; n * l]);
            for (r, &j) in ids.iter().enumerate() {
                let e = &enc[j];
                let k = e.len();
                a[r * l..r * l + k].copy_from_slice(e.get_ids());
                t[r * l..r * l + k].copy_from_slice(e.get_type_ids());
                m[r * l..r * l + k].fill(1);
            }
            let mk = |v: Vec<u32>| Tensor::from_vec(v, (n, l), &self.dev);
            let mask = mk(m)?;
            let h = {
                let pad = ids.iter().any(|j| enc[*j].len() != l);
                self.model.forward(&mk(a)?, &mk(t)?, pad.then_some(&mask))?
            };
            let v = f(&h, &mask)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (r, &j) in ids.iter().enumerate() {
                out[j * width..(j + 1) * width].copy_from_slice(&v[r * width..(r + 1) * width]);
            }
            i += n;
        }
        Ok(out)
    }
    /// Unit-length embeddings, row-major.
    pub fn embed<S: AsRef<str> + Sync>(&self, texts: &[S], batch_tokens: usize) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(texts.len() * self.dim);
        for part in texts.chunks(8192) {
            let enc = self
                .tok
                .encode_batch(part.iter().map(|t| t.as_ref()).collect::<Vec<&str>>(), true)
                .map_err(anyhow::Error::msg)?;
            let mut v = self.run(enc, batch_tokens, self.dim, |h, m| {
                if self.cls {
                    return Ok(h.i((.., 0))?);
                }
                let m = m.to_dtype(if self.half { DType::F16 } else { DType::F32 })?.unsqueeze(2)?;
                Ok(h.broadcast_mul(&m)?
                    .sum(1)?
                    .to_dtype(DType::F32)?
                    .broadcast_div(&m.to_dtype(DType::F32)?.sum(1)?)?)
            })?;
            for r in v.chunks_mut(self.dim) {
                ragcore::simd::normalize(r);
            }
            out.extend(v);
        }
        Ok(out)
    }
    /// Cross-encoder relevance logits for (query, passage) pairs.
    pub fn score(&self, pairs: &[(&str, &str)], batch_tokens: usize) -> Result<Vec<f32>> {
        let (p, c) = self.head.as_ref().context("model has no classification head")?;
        let mut out = vec![];
        for part in pairs.chunks(8192) {
            let enc = self.tok.encode_batch(part.to_vec(), true).map_err(anyhow::Error::msg)?;
            out.extend(self.run(enc, batch_tokens, 1, |h, _| {
                Ok(c.forward(&p.forward(&h.i((.., 0))?.contiguous()?)?.tanh()?)?.squeeze(D::Minus1)?)
            })?);
        }
        Ok(out)
    }
    pub fn count_tokens(&self, t: &str) -> usize {
        self.tok.encode(t, false).map_or(0, |e| e.len())
    }
}
