//! Arquitectura `qwen4exp`: hyper-connections en lugar de normas residuales, capas lineales
//! (gated delta net) alternadas con atención dispersa (QSA), PLE por n-gramas y MoE.

use anyhow::{anyhow, bail, Result};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

use super::{
    gguf::{Gguf, Value},
    model::{rms_norm, silu, Model},
    simd,
    tensor::{dot_f32, Tensor},
};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
}

/// Normaliza por separado cada uno de los flujos de `dim` valores y los escala con `weight`,
/// que tiene los pesos de todos los flujos seguidos.
fn stream_norm(x: &mut [f32], weight: &[f32], dim: usize, eps: f32) {
    for row in x.chunks_mut(weight.len()) {
        for (part, w) in row.chunks_mut(dim).zip(weight.chunks(dim)) {
            rms_norm(part, w, eps);
        }
    }
}

/// Matriz que el convertidor puede guardar unida (`[a; b]`) o en dos tensores.
enum Pair {
    Merged(Tensor),
    Split(Tensor, Tensor),
}

impl Pair {
    fn load(g: &Gguf, merged: &str, a: &str, b: &str) -> Result<Self> {
        Ok(if g.has(merged) {
            Self::Merged(g.tensor(merged)?)
        } else {
            Self::Split(g.tensor(a)?, g.tensor(b)?)
        })
    }

    /// Las dos salidas, cada una con `n` filas; la segunda tiene `second` columnas.
    fn matmul(&self, x: &[f32], n: usize, second: usize) -> (Vec<f32>, Vec<f32>) {
        match self {
            Self::Split(a, b) => (a.matmul(x, n), b.matmul(x, n)),
            Self::Merged(m) => {
                let all = m.matmul(x, n);
                let first = m.rows - second;
                let (mut a, mut b) = (Vec::with_capacity(n * first), Vec::with_capacity(n * second));
                for row in all.chunks(m.rows) {
                    a.extend_from_slice(&row[..first]);
                    b.extend_from_slice(&row[first..]);
                }
                (a, b)
            }
        }
    }

    fn tensors(&self) -> Vec<&Tensor> {
        match self {
            Self::Merged(m) => vec![m],
            Self::Split(a, b) => vec![a, b],
        }
    }
}

/// Mezclador de una hyper-connection: reduce los flujos a uno y, salvo en la salida, calcula
/// cuánto se suma después a cada flujo.
struct Mixer {
    norm: Vec<f32>,
    down: Tensor,
    inject: Option<Tensor>,
    up: Tensor,
}

struct Recurrent {
    qkv_gate: Pair,
    conv: Vec<f32>,
    beta_alpha: Pair,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: Tensor,
}

struct Indexer {
    q: Tensor,
    k: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct Attention {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// Sin indexador la capa atiende a todas las posiciones.
    indexer: Option<Indexer>,
}

enum TokenMixer {
    Linear(Recurrent),
    Attention(Attention),
}

struct Ple {
    key: Tensor,
    value: Tensor,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

/// Pesos gate y up de los expertos, unidos (`[gate; up]` por experto) o separados.
enum GateUp {
    Merged(Tensor),
    Split(Tensor, Tensor),
}

struct Experts {
    router: Tensor,
    gate_up: GateUp,
    down: Tensor,
}

struct Ffn {
    /// Sin expertos es una FFN normal y `shared` es toda la capa.
    experts: Option<Experts>,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    shared_gate: Option<Tensor>,
}

struct Block {
    attn_mix: Mixer,
    mixer: TokenMixer,
    ple: Option<Ple>,
    ffn_mix: Mixer,
    ffn: Ffn,
}

struct PleHash {
    table: Tensor,
    ngram: usize,
    per_gram: usize,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
    eos: u32,
}

pub struct Qwen4 {
    blocks: Vec<Block>,
    head: Mixer,
    streams: usize,
    ssm_dim: usize,
    k_heads: usize,
    v_heads: usize,
    conv_len: usize,
    idx_heads: usize,
    idx_dim: usize,
    top_k: usize,
    pool: usize,
    experts: usize,
    experts_used: usize,
    ple: Option<PleHash>,
    ple_kernel: usize,
}

enum LayerState {
    Linear {
        /// Últimas `conv_len - 1` entradas de la convolución, por canal.
        conv: Vec<f32>,
        /// Una matriz `ssm_dim x ssm_dim` por cabeza de valores.
        state: Vec<f32>,
    },
    Attention {
        k: Vec<Vec<f16>>,
        v: Vec<Vec<f16>>,
        /// Claves del indexador por posición y claves agrupadas por bloque completo.
        raw: Vec<f32>,
        pooled: Vec<f32>,
    },
}

pub struct State {
    layers: Vec<LayerState>,
    tokens: Vec<u32>,
    /// Historial de la convolución del PLE.
    ple: Vec<f32>,
}

fn numbers(g: &Gguf, key: &str) -> Vec<u64> {
    g.array(key).map_or_else(Vec::new, |a| {
        a.iter()
            .filter_map(|v| match v {
                Value::U64(v) => Some(*v),
                Value::I64(v) => u64::try_from(*v).ok(),
                Value::Bool(b) => Some(*b as u64),
                _ => None,
            })
            .collect()
    })
}

impl Qwen4 {
    pub fn load(g: &Gguf) -> Result<Self> {
        let get = |k: &str| {
            let key = format!("qwen4exp.{k}");
            g.uint(&key).map(|v| v as usize).filter(|&v| v > 0).ok_or_else(|| anyhow!("falta {key}"))
        };
        let vec = |name: &str| g.tensor(name).map(|t| t.to_vec());
        // Las últimas capas son el borrador MTP (decodificación especulativa): no son del modelo.
        let nextn = g.uint("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let layers = get("block_count")?.saturating_sub(nextn);
        let streams = get("hyper_connection.count")?;
        let idx_dim = get("attention.indexer.key_length")?;
        let ratios = numbers(g, "qwen4exp.attention.compress_ratios");
        let pool = ratios.iter().copied().find(|&r| r > 0).unwrap_or(1) as usize;
        let interval = g.uint("qwen4exp.full_attention_interval").unwrap_or(4).max(1) as usize;
        let recurrent = numbers(g, "qwen4exp.attention.recurrent_layers");
        let ple_layers = numbers(g, "qwen4exp.ple.layers");

        let mixer = |prefix: &str| -> Result<Mixer> {
            let t = |s: &str| format!("{prefix}_{s}.weight");
            let merged = t("down_inject");
            let (down, inject) = if g.has(&merged) {
                (g.tensor(&merged)?, None)
            } else {
                let inject = t("inject");
                (g.tensor(&t("down"))?, g.has(&inject).then(|| g.tensor(&inject)).transpose()?)
            };
            Ok(Mixer { norm: vec(&t("norm"))?, down, inject, up: g.tensor(&t("up"))? })
        };

        let blocks = (0..layers)
            .map(|i| {
                let p = |s: &str| format!("blk.{i}.{s}");
                let t = |s: &str| g.tensor(&p(s));
                let v = |s: &str| vec(&p(s));
                let is_linear = recurrent.get(i).map_or((i + 1) % interval != 0, |&r| r != 0);
                let token_mixer = if is_linear {
                    TokenMixer::Linear(Recurrent {
                        qkv_gate: Pair::load(
                            g,
                            &p("attn_qkv_gate.weight"),
                            &p("attn_qkv.weight"),
                            &p("attn_gate.weight"),
                        )?,
                        conv: v("ssm_conv1d.weight")?,
                        beta_alpha: Pair::load(
                            g,
                            &p("ssm_beta_alpha.weight"),
                            &p("ssm_beta.weight"),
                            &p("ssm_alpha.weight"),
                        )?,
                        dt: v("ssm_dt.bias")?,
                        a: v("ssm_a")?,
                        norm: v("ssm_norm.weight")?,
                        out: t("ssm_out.weight")?,
                    })
                } else {
                    let indexer = (ratios.get(i).is_some_and(|&r| r > 0))
                        .then(|| -> Result<Indexer> {
                            Ok(Indexer {
                                q: t("indexer.q_proj.weight")?,
                                k: t("indexer.k_proj.weight")?,
                                q_norm: v("indexer.q_norm.weight")?,
                                k_norm: v("indexer.k_norm.weight")?,
                            })
                        })
                        .transpose()?;
                    TokenMixer::Attention(Attention {
                        q: t("attn_q.weight")?,
                        k: t("attn_k.weight")?,
                        v: t("attn_v.weight")?,
                        out: t("attn_output.weight")?,
                        q_norm: v("attn_q_norm.weight")?,
                        k_norm: v("attn_k_norm.weight")?,
                        indexer,
                    })
                };
                let ple = ple_layers
                    .contains(&(i as u64))
                    .then(|| -> Result<Ple> {
                        Ok(Ple {
                            key: t("ple_key.weight")?,
                            value: t("ple_value.weight")?,
                            norm_key: v("ple_norm_key.weight")?,
                            norm_query: v("ple_norm_query.weight")?,
                            norm_conv: v("ple_norm_conv.weight")?,
                            conv: v("ple_conv1d.weight")?,
                        })
                    })
                    .transpose()?;
                let ffn = if g.has(&p("ffn_gate_inp.weight")) {
                    let merged = p("ffn_gate_up_exps.weight");
                    let gate_up = if g.has(&merged) {
                        GateUp::Merged(g.tensor(&merged)?)
                    } else {
                        GateUp::Split(t("ffn_gate_exps.weight")?, t("ffn_up_exps.weight")?)
                    };
                    let shared_gate = p("ffn_gate_inp_shexp.weight");
                    Ffn {
                        experts: Some(Experts {
                            router: t("ffn_gate_inp.weight")?,
                            gate_up,
                            down: t("ffn_down_exps.weight")?,
                        }),
                        gate: t("ffn_gate_shexp.weight")?,
                        up: t("ffn_up_shexp.weight")?,
                        down: t("ffn_down_shexp.weight")?,
                        shared_gate: g.has(&shared_gate).then(|| g.tensor(&shared_gate)).transpose()?,
                    }
                } else {
                    Ffn {
                        experts: None,
                        gate: t("ffn_gate.weight")?,
                        up: t("ffn_up.weight")?,
                        down: t("ffn_down.weight")?,
                        shared_gate: None,
                    }
                };
                Ok(Block {
                    attn_mix: mixer(&p("hc_attn"))?,
                    mixer: token_mixer,
                    ple,
                    ffn_mix: mixer(&p("hc_ffn"))?,
                    ffn,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (mut ple, mut ple_kernel) = (None, 1);
        if !ple_layers.is_empty() {
            let ngram = get("ple.ngram_size")?;
            let per_gram = get("ple.heads_per_ngram")?;
            ple_kernel = get("ple.conv_kernel")?;
            let hash = PleHash {
                table: g.tensor("per_layer_token_embd.weight")?,
                ngram,
                per_gram,
                multipliers: numbers(g, "qwen4exp.ple.layer_multipliers"),
                offsets: numbers(g, "qwen4exp.ple.head_offsets"),
                sizes: numbers(g, "qwen4exp.ple.head_vocab_sizes"),
                eos: get("ple.eos_token_id")? as u32,
            };
            let heads = ngram.saturating_sub(1) * per_gram;
            let fits = |(o, s): (&u64, &u64)| *s > 0 && o + s <= hash.table.rows as u64;
            if hash.multipliers.len() < ngram
                || hash.offsets.len() < heads
                || hash.sizes.len() < heads
                || !hash.offsets.iter().zip(&hash.sizes).all(fits)
            {
                bail!("metadatos PLE inválidos");
            }
            ple = Some(hash);
        }

        let experts = g.uint("qwen4exp.expert_count").unwrap_or(0) as usize;
        Ok(Self {
            blocks,
            head: mixer("output_hc")?,
            streams,
            ssm_dim: get("ssm.state_size")?,
            k_heads: get("ssm.group_count")?,
            v_heads: get("ssm.time_step_rank")?,
            conv_len: get("ssm.conv_kernel")?,
            idx_heads: get("attention.indexer.head_count")?,
            idx_dim,
            top_k: get("attention.indexer.top_k")?,
            pool,
            experts,
            experts_used: g.uint("qwen4exp.expert_used_count").unwrap_or(0) as usize,
            ple,
            ple_kernel,
        })
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// Los tensores grandes, los que pueden quedarse en disco.
    pub fn weights(&self) -> Vec<&Tensor> {
        let mut all: Vec<&Tensor> = Vec::new();
        fn mixer<'a>(all: &mut Vec<&'a Tensor>, m: &'a Mixer) {
            all.extend([&m.down, &m.up]);
            all.extend(&m.inject);
        }
        for b in &self.blocks {
            mixer(&mut all, &b.attn_mix);
            match &b.mixer {
                TokenMixer::Linear(r) => {
                    all.extend(r.qkv_gate.tensors());
                    all.extend(r.beta_alpha.tensors());
                    all.push(&r.out);
                }
                TokenMixer::Attention(a) => {
                    all.extend([&a.q, &a.k, &a.v, &a.out]);
                    if let Some(i) = &a.indexer {
                        all.extend([&i.q, &i.k]);
                    }
                }
            }
            if let Some(p) = &b.ple {
                all.extend([&p.key, &p.value]);
            }
            mixer(&mut all, &b.ffn_mix);
            all.extend([&b.ffn.gate, &b.ffn.up, &b.ffn.down]);
            all.extend(&b.ffn.shared_gate);
            if let Some(e) = &b.ffn.experts {
                all.extend([&e.router, &e.down]);
                match &e.gate_up {
                    GateUp::Merged(m) => all.push(m),
                    GateUp::Split(g, u) => all.extend([g, u]),
                }
            }
        }
        mixer(&mut all, &self.head);
        all.extend(self.ple.iter().map(|p| &p.table));
        all
    }

    pub fn new_state(&self, kv_heads: usize) -> State {
        let layers = self
            .blocks
            .iter()
            .map(|b| match &b.mixer {
                TokenMixer::Linear(r) => LayerState::Linear {
                    conv: vec![0.0; r.conv.len() / self.conv_len * (self.conv_len - 1)],
                    state: vec![0.0; self.v_heads * self.ssm_dim * self.ssm_dim],
                },
                TokenMixer::Attention(_) => LayerState::Attention {
                    k: vec![Vec::new(); kv_heads],
                    v: vec![Vec::new(); kv_heads],
                    raw: Vec::new(),
                    pooled: Vec::new(),
                },
            })
            .collect();
        State { layers, tokens: Vec::new(), ple: Vec::new() }
    }

    /// Devuelve el flujo mezclado (`n x dim`) y los pesos de reparto (`n x flujos`).
    fn mix(&self, m: &Model, mixer: &Mixer, residual: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let (dim, streams) = (m.dim, self.streams);
        let mut x = residual.to_vec();
        simd::vectorized(|| stream_norm(&mut x, &mixer.norm, dim, m.eps));
        let scale = 1.0 / streams as f32;
        let low = mixer.down.matmul(&x, n);
        let rank = mixer.up.cols;
        let mut lo = Vec::with_capacity(n * rank);
        let mut inject = Vec::new();
        for row in low.chunks(mixer.down.rows) {
            lo.extend(row[..rank].iter().map(|v| silu(v * scale)));
            inject.extend(row[rank..].iter().map(|v| v * scale));
        }
        if let Some(w) = &mixer.inject {
            inject = w.matmul(&x, n);
            inject.iter_mut().for_each(|v| *v *= scale);
        }
        let gate = mixer.up.matmul(&lo, n);
        let mut mixed = vec![0.0; n * dim];
        for (t, out) in mixed.chunks_mut(dim).enumerate() {
            let at = t * streams * dim;
            let pairs = x[at..at + streams * dim].chunks(dim).zip(gate[at..].chunks(dim));
            for (x, g) in pairs {
                for ((o, x), g) in out.iter_mut().zip(x).zip(g) {
                    *o += x * sigmoid(*g) * scale;
                }
            }
        }
        (mixed, inject)
    }

    /// Suma la salida del bloque a todos los flujos, cada uno con su peso.
    fn combine(&self, residual: &mut [f32], out: &[f32], inject: &[f32], dim: usize) {
        for ((res, out), w) in residual
            .chunks_mut(self.streams * dim)
            .zip(out.chunks(dim))
            .zip(inject.chunks(self.streams))
        {
            for (res, w) in res.chunks_mut(dim).zip(w) {
                let w = 2.0 * sigmoid(*w);
                res.iter_mut().zip(out).for_each(|(r, o)| *r += w * o);
            }
        }
    }

    /// Gated delta net: una memoria lineal que se actualiza token a token.
    fn linear(
        &self,
        m: &Model,
        r: &Recurrent,
        conv: &mut [f32],
        state: &mut [f32],
        x: &[f32],
        n: usize,
    ) -> Vec<f32> {
        let (s, hk, hv) = (self.ssm_dim, self.k_heads, self.v_heads);
        let channels = s * (2 * hk + hv);
        let (mut qkv, z) = r.qkv_gate.matmul(x, n, s * hv);
        let (beta, alpha) = r.beta_alpha.matmul(x, n, hv);

        // Convolución causal por canal, con el historial de las llamadas anteriores.
        let len = self.conv_len;
        let past = len - 1;
        let mut seq = vec![0.0; past + n];
        for c in 0..channels {
            seq[..past].copy_from_slice(&conv[c * past..(c + 1) * past]);
            for t in 0..n {
                seq[past + t] = qkv[t * channels + c];
            }
            conv[c * past..(c + 1) * past].copy_from_slice(&seq[n..]);
            let w = &r.conv[c * len..(c + 1) * len];
            for t in 0..n {
                qkv[t * channels + c] = silu(dot_f32(w, &seq[t..t + len]));
            }
        }
        // Normalización L2 de cada cabeza de consultas y claves.
        for token in qkv.chunks_mut(channels) {
            for head in token[..2 * s * hk].chunks_mut(s) {
                let scale = 1.0 / (dot_f32(head, head) + m.eps).sqrt();
                head.iter_mut().for_each(|v| *v *= scale);
            }
        }

        let out_scale = 1.0 / (s as f32).sqrt();
        let heads: Vec<Vec<f32>> = state
            .par_chunks_mut(s * s)
            .enumerate()
            .map(|(h, state)| {
                let mut out = vec![0.0; n * s];
                let mut delta = vec![0.0; s];
                for t in 0..n {
                    let token = &qkv[t * channels..(t + 1) * channels];
                    let q = &token[(h % hk) * s..][..s];
                    let k = &token[s * hk + (h % hk) * s..][..s];
                    let v = &token[2 * s * hk + h * s..][..s];
                    let softplus = (alpha[t * hv + h] + r.dt[h]).exp().ln_1p();
                    let decay = (softplus * r.a[h]).exp();
                    let beta = sigmoid(beta[t * hv + h]);
                    state.iter_mut().for_each(|v| *v *= decay);
                    for (j, row) in state.chunks(s).enumerate() {
                        delta[j] = (v[j] - dot_f32(row, k)) * beta;
                    }
                    for (j, row) in state.chunks_mut(s).enumerate() {
                        row.iter_mut().zip(k).for_each(|(m, k)| *m += delta[j] * k);
                        out[t * s + j] = dot_f32(row, q) * out_scale;
                    }
                }
                out
            })
            .collect();

        let mut joined = vec![0.0; n * s * hv];
        for (h, out) in heads.iter().enumerate() {
            for (t, row) in out.chunks(s).enumerate() {
                let at = t * s * hv + h * s;
                let dst = &mut joined[at..at + s];
                dst.copy_from_slice(row);
                rms_norm(dst, &r.norm, m.eps);
                dst.iter_mut().zip(&z[at..at + s]).for_each(|(v, z)| *v *= sigmoid(*z));
            }
        }
        r.out.matmul(&joined, n)
    }

    /// Claves agrupadas de los bloques que se completan con estas posiciones.
    fn pool_keys(&self, m: &Model, index: &Indexer, raw: &[f32], pooled: &mut Vec<f32>) {
        let (dim, pool) = (self.idx_dim, self.pool);
        for block in pooled.len() / dim..raw.len() / (dim * pool) {
            let mut key = vec![0.0; dim];
            for row in raw[block * pool * dim..(block + 1) * pool * dim].chunks(dim) {
                add(&mut key, row);
            }
            key.iter_mut().for_each(|v| *v /= pool as f32);
            rms_norm(&mut key, &index.k_norm, m.eps);
            m.rope(&mut key, 1, dim, block * pool);
            pooled.extend(key);
        }
    }

    /// Posiciones a las que atiende el token en la posición `pos`.
    fn select(&self, query: &[f32], pooled: &[f32], pos: usize) -> Vec<usize> {
        let dim = self.idx_dim;
        let complete = (pos + 1) / self.pool;
        let mut scores: Vec<(f32, usize)> = pooled
            .chunks(dim)
            .take(complete)
            .enumerate()
            .map(|(b, key)| {
                let score = query.chunks(dim).map(|q| dot_f32(q, key).max(0.0)).sum::<f32>();
                (score, b)
            })
            .collect();
        let keep = (self.top_k / self.pool).min(scores.len());
        if keep < scores.len() {
            scores.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
            scores.truncate(keep);
        }
        let mut cells: Vec<usize> =
            scores.iter().flat_map(|&(_, b)| b * self.pool..(b + 1) * self.pool).collect();
        // El bloque aún incompleto se ve siempre.
        cells.extend(complete * self.pool..=pos);
        cells
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        m: &Model,
        a: &Attention,
        keys: &mut [Vec<f16>],
        values: &mut [Vec<f16>],
        raw: &mut Vec<f32>,
        pooled: &mut Vec<f32>,
        x: &[f32],
        n: usize,
        past: usize,
    ) -> Vec<f32> {
        let hd = m.head_dim;
        let index = a.indexer.as_ref().map(|i| {
            raw.extend(i.k.matmul(x, n));
            self.pool_keys(m, i, raw, pooled);
            let mut q = i.q.matmul(x, n);
            rms_norm(&mut q, &i.q_norm, m.eps);
            m.rope(&mut q, self.idx_heads, self.idx_dim, past);
            q
        });

        // Por cabeza, la proyección de consulta trae `hd` valores de consulta y `hd` de puerta.
        let full = a.q.matmul(x, n);
        let (mut q, mut gate) = (Vec::new(), Vec::new());
        for head in full.chunks(2 * hd) {
            q.extend_from_slice(&head[..hd]);
            gate.extend_from_slice(&head[hd..]);
        }
        let mut k = a.k.matmul(x, n);
        let v = a.v.matmul(x, n);
        rms_norm(&mut q, &a.q_norm, m.eps);
        rms_norm(&mut k, &a.k_norm, m.eps);
        m.rope(&mut q, m.heads, hd, past);
        m.rope(&mut k, m.kv_heads, hd, past);
        for t in 0..n {
            for h in 0..m.kv_heads {
                let at = (t * m.kv_heads + h) * hd;
                for (dst, src) in [(&mut keys[h], &k), (&mut values[h], &v)] {
                    let old = dst.len();
                    dst.resize(old + hd, f16::ZERO);
                    dst[old..].convert_from_f32_slice(&src[at..at + hd]);
                }
            }
        }

        let cells: Vec<Vec<usize>> = (0..n)
            .map(|t| match &index {
                Some(q) => {
                    let width = self.idx_heads * self.idx_dim;
                    self.select(&q[t * width..(t + 1) * width], pooled, past + t)
                }
                None => (0..=past + t).collect(),
            })
            .collect();
        let group = m.heads / m.kv_heads;
        let norm = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; n * m.heads * hd];
        out.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
            simd::vectorized(|| {
                let (t, h) = (i / m.heads, i % m.heads);
                let query = &q[i * hd..(i + 1) * hd];
                let (keys, values) = (&keys[h / group], &values[h / group]);
                let mut buf = vec![0.0f32; hd];
                let mut scores: Vec<f32> = cells[t]
                    .iter()
                    .map(|&c| {
                        keys[c * hd..(c + 1) * hd].convert_to_f32_slice(&mut buf);
                        dot_f32(query, &buf) * norm
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::MIN, f32::max);
                scores.iter_mut().for_each(|s| *s = (*s - max).exp());
                let total: f32 = scores.iter().sum();
                for (&c, score) in cells[t].iter().zip(&scores) {
                    values[c * hd..(c + 1) * hd].convert_to_f32_slice(&mut buf);
                    let w = score / total;
                    out.iter_mut().zip(&buf).for_each(|(o, v)| *o += w * v);
                }
                out.iter_mut().zip(&gate[i * hd..(i + 1) * hd]).for_each(|(o, g)| *o *= sigmoid(*g));
            })
        });
        a.out.matmul(&out, n)
    }

    /// Filas de la tabla PLE de cada token, elegidas por hash de sus n-gramas.
    fn ple_embedding(&self, hash: &PleHash, tokens: &[u32], past: usize) -> Vec<f32> {
        let dim = hash.table.cols;
        let heads = (hash.ngram - 1) * hash.per_gram;
        let mut out = vec![0.0; (tokens.len() - past) * heads * dim];
        for (t, row) in out.chunks_mut(heads * dim).enumerate() {
            let at = past + t;
            let mut context = vec![tokens[at]];
            let mut cut = false;
            for back in 1..hash.ngram {
                let previous = at.checked_sub(back).map(|i| tokens[i]);
                cut = cut || previous.is_none_or(|p| p == hash.eos);
                context.push(if cut { hash.eos } else { previous.unwrap_or(hash.eos) });
            }
            for (h, part) in row.chunks_mut(dim).enumerate() {
                let n = h / hash.per_gram + 2;
                let mixed = (0..n).fold(0u64, |acc, j| {
                    acc ^ (context[j] as u64).wrapping_mul(hash.multipliers[j])
                });
                hash.table.row((mixed % hash.sizes[h] + hash.offsets[h]) as usize, part);
            }
        }
        out
    }

    fn apply_ple(&self, m: &Model, ple: &Ple, embedding: &[f32], history: &mut Vec<f32>, residual: &mut [f32], n: usize) {
        let (dim, streams) = (m.dim, self.streams);
        let wide = streams * dim;
        let mut key = ple.key.matmul(embedding, n);
        let value = ple.value.matmul(embedding, n);
        let mut query = residual.to_vec();
        stream_norm(&mut key, &ple.norm_key, dim, m.eps);
        stream_norm(&mut query, &ple.norm_query, dim, m.eps);
        let mut gated = vec![0.0; n * wide];
        for (i, part) in gated.chunks_mut(dim).enumerate() {
            let at = i * dim..(i + 1) * dim;
            let s = dot_f32(&key[at.clone()], &query[at]) / (dim as f32).sqrt();
            let gate = sigmoid(s.signum() * s.abs().max(1e-6).sqrt());
            let value = &value[i / streams * dim..][..dim];
            part.iter_mut().zip(value).for_each(|(o, v)| *o = v * gate);
        }
        let mut normed = gated.clone();
        stream_norm(&mut normed, &ple.norm_conv, dim, m.eps);

        // Convolución causal por canal, dilatada según el tamaño del n-grama.
        let kernel = self.ple_kernel;
        let dilation = self.ple.as_ref().map_or(1, |p| p.ngram);
        let past = (kernel - 1) * dilation;
        history.resize(past * wide, 0.0);
        history.extend_from_slice(&normed);
        for t in 0..n {
            for c in 0..wide {
                let conv: f32 = (0..kernel)
                    .map(|k| {
                        let row = t + past - (kernel - 1 - k) * dilation;
                        ple.conv[c * kernel + k] * history[row * wide + c]
                    })
                    .sum();
                residual[t * wide + c] += gated[t * wide + c] + silu(conv);
            }
        }
        history.drain(..n * wide);
    }

    fn feed_forward(&self, m: &Model, f: &Ffn, x: &[f32], n: usize) -> Vec<f32> {
        let mut inner = f.gate.matmul(x, n);
        let up = f.up.matmul(x, n);
        inner.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
        let mut out = f.down.matmul(&inner, n);
        if let Some(gate) = &f.shared_gate {
            let g = gate.matmul(x, n);
            for (row, g) in out.chunks_mut(m.dim).zip(g) {
                let g = sigmoid(g);
                row.iter_mut().for_each(|v| *v *= g);
            }
        }
        let Some(experts) = &f.experts else { return out };

        // El router elige unos pocos expertos por token; cada experto procesa junto su grupo.
        let count = self.experts;
        let logits = experts.router.matmul(x, n);
        let mut assigned: Vec<Vec<(usize, f32)>> = vec![Vec::new(); count];
        for (t, row) in logits.chunks(count).enumerate() {
            let max = row.iter().copied().fold(f32::MIN, f32::max);
            let mut probs: Vec<(usize, f32)> =
                row.iter().map(|v| (v - max).exp()).enumerate().collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            probs.truncate(self.experts_used);
            let total: f32 = probs.iter().map(|p| p.1).sum();
            for (e, p) in probs {
                assigned[e].push((t, p / total));
            }
        }
        let size = experts.down.cols;
        for (e, tokens) in assigned.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
            let count = tokens.len();
            let mut batch = Vec::with_capacity(count * m.dim);
            for &(t, _) in tokens {
                batch.extend_from_slice(&x[t * m.dim..(t + 1) * m.dim]);
            }
            let (mut gate, up) = match &experts.gate_up {
                GateUp::Split(g, u) => (
                    g.matmul_rows(e * size, size, &batch, count),
                    u.matmul_rows(e * size, size, &batch, count),
                ),
                GateUp::Merged(w) => (
                    w.matmul_rows(2 * e * size, size, &batch, count),
                    w.matmul_rows((2 * e + 1) * size, size, &batch, count),
                ),
            };
            gate.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
            let result = experts.down.matmul_rows(e * m.dim, m.dim, &gate, count);
            for (&(t, p), row) in tokens.iter().zip(result.chunks(m.dim)) {
                out[t * m.dim..(t + 1) * m.dim].iter_mut().zip(row).for_each(|(o, v)| *o += p * v);
            }
        }
        out
    }

    /// Procesa `tokens` y devuelve los logits del último.
    pub fn forward(&self, m: &Model, tokens: &[u32], state: &mut State) -> Vec<f32> {
        let (n, dim, wide) = (tokens.len(), m.dim, m.dim * self.streams);
        let past = state.tokens.len();
        state.tokens.extend_from_slice(tokens);
        // Todos los flujos empiezan como copias del embedding.
        let mut residual = vec![0.0; n * wide];
        let mut row = vec![0.0; dim];
        for (out, &token) in residual.chunks_mut(wide).zip(tokens) {
            m.token_embd.row((token as usize).min(m.token_embd.rows - 1), &mut row);
            out.chunks_mut(dim).for_each(|o| o.copy_from_slice(&row));
        }
        let embedding = self.ple.as_ref().map(|p| self.ple_embedding(p, &state.tokens, past));

        for (block, layer) in self.blocks.iter().zip(&mut state.layers) {
            if let (Some(ple), Some(e)) = (&block.ple, &embedding) {
                self.apply_ple(m, ple, e, &mut state.ple, &mut residual, n);
            }
            let (x, inject) = self.mix(m, &block.attn_mix, &residual, n);
            let out = match (&block.mixer, layer) {
                (TokenMixer::Linear(r), LayerState::Linear { conv, state }) => {
                    self.linear(m, r, conv, state, &x, n)
                }
                (TokenMixer::Attention(a), LayerState::Attention { k, v, raw, pooled }) => {
                    self.attention(m, a, k, v, raw, pooled, &x, n, past)
                }
                _ => unreachable!("el estado se crea a partir de las capas"),
            };
            self.combine(&mut residual, &out, &inject, dim);
            let (x, inject) = self.mix(m, &block.ffn_mix, &residual, n);
            let out = self.feed_forward(m, &block.ffn, &x, n);
            self.combine(&mut residual, &out, &inject, dim);
        }
        // El mezclador final hace de norma de salida.
        let (last, _) = self.mix(m, &self.head, &residual[(n - 1) * wide..], 1);
        m.output.as_ref().unwrap_or(&m.token_embd).matmul(&last, 1)
    }
}
