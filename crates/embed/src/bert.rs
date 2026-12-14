//! Minimal BERT encoder. On Metal it uses candle's fused attention kernel instead of separate
//! matmul, softmax and copies, and a mask value that stays finite in half precision.
//! (candle-transformers casts f32::MIN to f16, which is -inf, and 0 * -inf turns every output into NaN.)
use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{embedding, layer_norm, linear, Embedding, LayerNorm, Linear, VarBuilder};
#[derive(serde::Deserialize, Clone)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f64,
}
struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    n1: LayerNorm,
    up: Linear,
    down: Linear,
    n2: LayerNorm,
    heads: usize,
    dim: usize,
}
impl Layer {
    fn load(vb: VarBuilder, c: &Config) -> Result<Self> {
        let (h, a) = (c.hidden_size, vb.pp("attention"));
        Ok(Self {
            q: linear(h, h, a.pp("self.query"))?,
            k: linear(h, h, a.pp("self.key"))?,
            v: linear(h, h, a.pp("self.value"))?,
            o: linear(h, h, a.pp("output.dense"))?,
            n1: layer_norm(h, c.layer_norm_eps, a.pp("output.LayerNorm"))?,
            up: linear(h, c.intermediate_size, vb.pp("intermediate.dense"))?,
            down: linear(c.intermediate_size, h, vb.pp("output.dense"))?,
            n2: layer_norm(h, c.layer_norm_eps, vb.pp("output.LayerNorm"))?,
            heads: c.num_attention_heads,
            dim: h / c.num_attention_heads,
        })
    }
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, l, h) = x.dims3()?;
        let s = |t: Tensor| t.reshape((b, l, self.heads, self.dim))?.transpose(1, 2);
        let (q, k, v) = (s(self.q.forward(x)?)?, s(self.k.forward(x)?)?, s(self.v.forward(x)?)?);
        let scale = 1.0 / (self.dim as f64).sqrt();
        let a = if x.device().is_metal() {
            candle_nn::ops::sdpa(&q, &k, &v, mask, false, scale as f32, 1.0)?
        } else {
            let w = (q.contiguous()?.matmul(&k.contiguous()?.t()?)? * scale)?;
            let w = match mask {
                Some(m) => w.broadcast_add(m)?,
                None => w,
            };
            candle_nn::ops::softmax_last_dim(&w)?.matmul(&v.contiguous()?)?
        };
        let x = self.n1.forward(&(self.o.forward(&a.transpose(1, 2)?.reshape((b, l, h))?)? + x)?)?;
        self.n2.forward(&(self.down.forward(&self.up.forward(&x)?.gelu_erf()?)? + &x)?)
    }
}
pub struct Bert {
    word: Embedding,
    pos: Embedding,
    typ: Embedding,
    norm: LayerNorm,
    layers: Vec<Layer>,
}
impl Bert {
    pub fn load(vb: VarBuilder, c: &Config) -> Result<Self> {
        let vb = if vb.contains_tensor("bert.embeddings.word_embeddings.weight") { vb.pp("bert") } else { vb };
        let e = vb.pp("embeddings");
        Ok(Self {
            word: embedding(c.vocab_size, c.hidden_size, e.pp("word_embeddings"))?,
            pos: embedding(c.max_position_embeddings, c.hidden_size, e.pp("position_embeddings"))?,
            typ: embedding(c.type_vocab_size, c.hidden_size, e.pp("token_type_embeddings"))?,
            norm: layer_norm(c.hidden_size, c.layer_norm_eps, e.pp("LayerNorm"))?,
            layers: (0..c.num_hidden_layers)
                .map(|i| Layer::load(vb.pp(format!("encoder.layer.{i}")), c))
                .collect::<Result<_>>()?,
        })
    }
    /// `mask` holds 1 for real tokens and 0 for padding. Pass `None` when nothing is padded.
    pub fn forward(&self, ids: &Tensor, types: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, l) = ids.dims2()?;
        let dt = self.word.embeddings().dtype();
        let pos = self.pos.forward(&Tensor::arange(0u32, l as u32, ids.device())?)?;
        let mut x = self.norm.forward(&(self.word.forward(ids)? + self.typ.forward(types)?)?.broadcast_add(&pos)?)?;
        let m = mask
            .map(|m| -> Result<Tensor> {
                ((m.to_dtype(DType::F32)? - 1.0)? * 1e4)?
                    .to_dtype(dt)?
                    .reshape((b, 1, 1, l))?
                    .broadcast_as((b, self.layers[0].heads, l, l))?
                    .contiguous()
            })
            .transpose()?;
        for y in &self.layers {
            x = y.forward(&x, m.as_ref())?;
        }
        Ok(x)
    }
}
