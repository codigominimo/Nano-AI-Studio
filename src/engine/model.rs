//! Transformer decodificador (familias LLaMA, Mistral, Qwen2 y Qwen3) con KV cache.

use anyhow::{anyhow, bail, Result};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

use super::{
    gguf::{Gguf, Value},
    qwen4::{self, Qwen4},
    simd::{self, fastest, Isa},
    tensor::{dot_f32, DType, Tensor},
    tokenizer::Tokenizer,
};

/// Cuánto de los pesos se mantiene en la memoria del proceso.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Saved", into = "Saved")]
pub enum Memory {
    /// Según la RAM libre y la carga del equipo, cambiando sobre la marcha.
    Auto,
    /// Porcentaje fijo en memoria; el resto se lee del disco.
    Percent(u8),
}

/// Forma en la que se guarda en `config.json`.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Saved {
    Percent(u8),
    Name(String),
}

impl From<Saved> for Memory {
    fn from(saved: Saved) -> Self {
        match saved {
            Saved::Percent(p) => Self::Percent(p.min(100)),
            // Los tres últimos son los nombres que usaban versiones anteriores.
            Saved::Name(name) => match name.as_str() {
                "Auto" => Self::Auto,
                "Half" => Self::Percent(50),
                "Minimal" => Self::Percent(0),
                _ => Self::Percent(100),
            },
        }
    }
}

impl From<Memory> for Saved {
    fn from(memory: Memory) -> Self {
        match memory {
            Memory::Auto => Self::Name("Auto".into()),
            Memory::Percent(p) => Self::Percent(p),
        }
    }
}

impl Default for Memory {
    fn default() -> Self {
        Self::Percent(100)
    }
}

impl Memory {
    /// Automática y de 100 % a 0 % de 10 en 10.
    pub fn options() -> Vec<(Memory, String)> {
        std::iter::once(Self::Auto)
            .chain((0..=10).rev().map(|i| Self::Percent(i * 10)))
            .map(|m| (m, m.label()))
            .collect()
    }

    pub fn label(self) -> String {
        match self {
            Self::Auto => "Automática: según lo que necesite el PC".into(),
            Self::Percent(100) => "100 % en memoria (más rápido)".into(),
            Self::Percent(0) => "0 % en memoria: todo desde disco (más lento)".into(),
            Self::Percent(p) => format!("{p} % en memoria · {} % en disco", 100 - p),
        }
    }
}

struct Linear {
    weight: Tensor,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn load(g: &Gguf, name: &str) -> Result<Self> {
        let weight = g.tensor(&format!("{name}.weight"))?;
        let bias_name = format!("{name}.bias");
        let bias = g.has(&bias_name).then(|| g.tensor(&bias_name)).transpose()?.map(|t| t.to_vec());
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = self.weight.matmul(x, n);
        if let Some(bias) = &self.bias {
            for row in y.chunks_mut(bias.len()) {
                row.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
            }
        }
        y
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    out: Linear,
}

/// Convolución corta con puerta, que en LFM2 sustituye a la atención en la mayoría de capas.
struct ShortConv {
    input: Linear,
    /// Un filtro causal por canal, de `kernel.len() / dim` posiciones.
    kernel: Vec<f32>,
    output: Linear,
}

enum Mixer {
    Attention(Attention),
    Conv(ShortConv),
}

struct Block {
    attn_norm: Vec<f32>,
    mixer: Mixer,
    ffn_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Block {
    fn weights(&self) -> Vec<&Tensor> {
        let mut all = vec![&self.gate.weight, &self.up.weight, &self.down.weight];
        match &self.mixer {
            Mixer::Attention(a) => all.extend([&a.q, &a.k, &a.v, &a.out].map(|l| &l.weight)),
            Mixer::Conv(c) => all.extend([&c.input.weight, &c.output.weight]),
        }
        all
    }
}

/// Claves y valores de un layer: un vector por cabeza KV, en f16 para ocupar la mitad.
struct LayerCache {
    k: Vec<Vec<f16>>,
    v: Vec<Vec<f16>>,
    /// Últimas entradas de la convolución corta, por canal.
    conv: Vec<f32>,
}
impl LayerCache {
    fn clear(&mut self) {
        self.k.iter_mut().chain(&mut self.v).for_each(Vec::clear);
        self.conv.clear();
    }
}


pub struct Cache {
    qwen4: Option<qwen4::State>,
    layers: Vec<LayerCache>,
    len: usize,
    pub(super) head_dim: usize,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.len
    }

    /// Escribe las claves y valores de las primeras `len` posiciones. Solo para modelos de
    /// atención, sin estado recurrente.
    pub fn write_to(&self, len: usize, out: &mut impl std::io::Write) -> std::io::Result<()> {
        if self.qwen4.is_some() || self.layers.iter().any(|l| !l.conv.is_empty()) {
            return Err(std::io::ErrorKind::Unsupported.into());
        }
        for head in self.layers.iter().flat_map(|l| l.k.iter().chain(&l.v)) {
            let bytes: Vec<u8> = head[..len * self.head_dim].iter().flat_map(|v| v.to_le_bytes()).collect();
            out.write_all(&bytes)?;
        }
        Ok(())
    }

    /// Lo contrario de `write_to`; exige que no sobre ni falte nada.
    pub fn read_from(&mut self, len: usize, input: &mut impl std::io::Read) -> std::io::Result<()> {
        let mut bytes = vec![0; len * self.head_dim * 2];
        // Primero se lee todo: un archivo dañado no deja la cache a medias.
        let count: usize = self.layers.iter().map(|l| l.k.len() + l.v.len()).sum();
        let mut heads = Vec::with_capacity(count);
        for _ in 0..count {
            input.read_exact(&mut bytes)?;
            heads.push(bytes.as_chunks::<2>().0.iter().map(|&b| f16::from_le_bytes(b)).collect::<Vec<_>>());
        }
        if input.read(&mut [0])? != 0 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let mut heads = heads.into_iter();
        for head in self.layers.iter_mut().flat_map(|l| l.k.iter_mut().chain(&mut l.v)) {
            *head = heads.next().unwrap_or_default();
        }
        self.len = len;
        Ok(())
    }
    /// Recorta a `len` posiciones como mucho y devuelve las que quedan. El estado recurrente no
    /// se puede rebobinar: en ese caso se empieza de cero.
    pub fn truncate(&mut self, len: usize) -> usize {
        if len >= self.len {
            return self.len;
        }
        // La convolución corta también guarda un estado que no se puede rebobinar.
        if self.qwen4.is_some() || self.layers.iter().any(|l| !l.conv.is_empty()) {
            self.layers.iter_mut().for_each(LayerCache::clear);
            self.len = 0;
            return 0;
        }
        self.len = len;
        let size = len * self.head_dim;
        for layer in &mut self.layers {
            for head in layer.k.iter_mut().chain(layer.v.iter_mut()) {
                head.truncate(size);
                head.shrink_to_fit();
            }
        }
        len
    }
}

pub struct Model {
    pub name: String,
    pub arch: String,
    pub tokenizer: Tokenizer,
    /// Contexto máximo con el que se entrenó el modelo.
    pub context_length: usize,
    pub chat_template: String,
    memory: Memory,
    /// Tiempo de cada nivel de instrucciones en la calibración.
    timings: Vec<(Isa, f64)>,
    pub(super) token_embd: Tensor,
    blocks: Vec<Block>,
    /// Presente en `qwen4exp`, cuyas capas no encajan en `Block`.
    qwen4: Option<Box<Qwen4>>,
    output_norm: Vec<f32>,
    pub(super) output: Option<Tensor>,
    pub(super) dim: usize,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    rope_dim: usize,
    inv_freq: Vec<f32>,
    /// `true`: rota la primera mitad contra la segunda (Qwen); `false`: pares contiguos (LLaMA).
    rope_split: bool,
    pub(super) eps: f32,
}

pub(super) fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    for row in x.chunks_mut(weight.len()) {
        let mean = dot_f32(row, row) / row.len() as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        row.iter_mut().zip(weight).for_each(|(v, w)| *v *= scale * w);
    }
}

pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Model {
    pub fn load(path: &Path, memory: Memory) -> Result<Self> {
        let g = Gguf::open(path)?;
        let arch = g.str("general.architecture").unwrap_or_default().to_string();
        if !["llama", "qwen2", "qwen3", "mistral", "lfm2", "qwen4exp"].contains(&arch.as_str()) {
            bail!("arquitectura «{arch}» no soportada (soportadas: llama, mistral, qwen2, qwen3, lfm2, qwen4exp)");
        }
        let key = |k: &str| format!("{arch}.{k}");
        let need = |k: &str| g.uint(&key(k)).map(|v| v as usize).ok_or_else(|| anyhow!("falta {}", key(k)));
        let dim = need("embedding_length")?;
        let layers = need("block_count")?;
        let heads = need("attention.head_count")?;
        // LFM2 da un valor por capa, con 0 en las que usan convolución.
        let kv_heads = match g.array(&key("attention.head_count_kv")) {
            Some(per_layer) => per_layer
                .iter()
                .filter_map(|v| match v {
                    Value::U64(v) => Some(*v as usize),
                    Value::I64(v) => Some(*v as usize),
                    _ => None,
                })
                .max()
                .unwrap_or(heads),
            None => g.uint(&key("attention.head_count_kv")).map_or(heads, |v| v as usize),
        };
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            bail!("número de cabezas inválido ({heads}/{kv_heads})");
        }
        let head_dim = g.uint(&key("attention.key_length")).map_or(dim / heads, |v| v as usize);
        let rope_dim = g.uint(&key("rope.dimension_count")).map_or(head_dim, |v| v as usize);
        if rope_dim > head_dim || rope_dim % 2 != 0 {
            bail!("dimensión RoPE inválida ({rope_dim})");
        }
        let base = g.float(&key("rope.freq_base")).unwrap_or(10000.0);
        let mut inv_freq: Vec<f32> = (0..rope_dim / 2)
            .map(|i| base.powf(-2.0 * i as f32 / rope_dim as f32))
            .collect();
        // Llama 3.x añade un factor por frecuencia (RoPE escalado) como tensor.
        if g.has("rope_freqs.weight") {
            let factors = g.tensor("rope_freqs.weight")?.to_vec();
            inv_freq.iter_mut().zip(factors).for_each(|(f, k)| *f *= k);
        }

        // IMRoPE: con texto, las tres primeras coordenadas son la posición y la cuarta es 0; las
        // secciones deciden qué frecuencia usa cada una, y las que caen en la cuarta no rotan.
        if let Some(sections) = g.array(&key("rope.dimension_sections")) {
            let size = |i: usize| match sections.get(i) {
                Some(Value::U64(v)) => *v as usize,
                Some(Value::I64(v)) => *v as usize,
                _ => 0,
            };
            for (i, f) in inv_freq.iter_mut().enumerate() {
                if i >= 3 * size(i % 3) {
                    *f = 0.0;
                }
            }
        }

        // Normas y sesgos son diminutos: siempre en memoria.
        let vec = |name: String| g.tensor(&name).map(|t| t.to_vec());
        let qwen4 = (arch == "qwen4exp").then(|| Qwen4::load(&g).map(Box::new)).transpose()?;
        let dense = if qwen4.is_some() { 0 } else { layers };
        let blocks = (0..dense)
            .map(|i| {
                let p = |s: &str| format!("blk.{i}.{s}");
                let opt = |s: &str| {
                    let name = p(s);
                    g.has(&name).then(|| vec(name)).transpose()
                };
                let mixer = if g.has(&p("shortconv.conv.weight")) {
                    Mixer::Conv(ShortConv {
                        input: Linear::load(&g, &p("shortconv.in_proj"))?,
                        kernel: vec(p("shortconv.conv.weight"))?,
                        output: Linear::load(&g, &p("shortconv.out_proj"))?,
                    })
                } else {
                    Mixer::Attention(Attention {
                        q: Linear::load(&g, &p("attn_q"))?,
                        k: Linear::load(&g, &p("attn_k"))?,
                        v: Linear::load(&g, &p("attn_v"))?,
                        q_norm: opt("attn_q_norm.weight")?,
                        k_norm: opt("attn_k_norm.weight")?,
                        out: Linear::load(&g, &p("attn_output"))?,
                    })
                };
                Ok(Block {
                    attn_norm: vec(p("attn_norm.weight"))?,
                    mixer,
                    ffn_norm: vec(p("ffn_norm.weight"))?,
                    gate: Linear::load(&g, &p("ffn_gate"))?,
                    up: Linear::load(&g, &p("ffn_up"))?,
                    down: Linear::load(&g, &p("ffn_down"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let rope_split = arch.starts_with("qwen") || arch == "lfm2";
        let tokenizer = Tokenizer::load(&g)?;
        let mut model = Self {
            name: g.str("general.name").unwrap_or("modelo").to_string(),
            context_length: g.uint(&key("context_length")).unwrap_or(4096) as usize,
            chat_template: g.str("tokenizer.chat_template").unwrap_or_default().to_string(),
            tokenizer,
            token_embd: g.tensor("token_embd.weight")?,
            memory,
            timings: Vec::new(),
            output_norm: if qwen4.is_some() { Vec::new() } else { vec(if arch == "lfm2" { "token_embd_norm.weight" } else { "output_norm.weight" }.into())? },
            output: g
                .has("output.weight")
                .then(|| g.tensor("output.weight"))
                .transpose()?,
            blocks,
            qwen4,
            dim,
            heads,
            kv_heads,
            head_dim,
            rope_dim,
            inv_freq,
            rope_split,
            eps: g.float(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5),
            arch,
        };
        model.calibrate();
        // La automática empieza en disco hasta su primera medida.
        model.set_share(match memory {
            Memory::Auto => 0,
            Memory::Percent(p) => p,
        });
        Ok(model)
    }

    /// Si el modelo usa el formato de herramientas de Qwen.
    pub fn supports_tools(&self) -> bool {
        matches!(self.arch.as_str(), "qwen2" | "qwen3")
            && self.chat_template.contains("<|im_start|>")
            && self.chat_template.contains("<tool_call>")
    }

    pub fn new_cache(&self) -> Cache {
        let layers = (0..self.blocks.len())
            .map(|_| LayerCache {
                k: vec![Vec::new(); self.kv_heads],
                v: vec![Vec::new(); self.kv_heads],
                conv: Vec::new(),
            })
            .collect();
        let qwen4 = self.qwen4.as_ref().map(|q| q.new_state(self.kv_heads));
        Cache { layers, len: 0, head_dim: self.head_dim, qwen4 }
    }

    /// `x` contiene, por token, `heads` cabezas de `head_dim` valores.
    pub(super) fn rope(&self, x: &mut [f32], heads: usize, head_dim: usize, start: usize) {
        let half = self.rope_dim / 2;
        for (t, token) in x.chunks_mut(heads * head_dim).enumerate() {
            let pos = (start + t) as f32;
            let table: Vec<(f32, f32)> =
                self.inv_freq.iter().take(half).map(|f| (pos * f).sin_cos()).collect();
            for head in token.chunks_mut(head_dim) {
                for (i, &(sin, cos)) in table.iter().enumerate() {
                    let (a, b) = if self.rope_split { (i, i + half) } else { (2 * i, 2 * i + 1) };
                    let (u, v) = (head[a], head[b]);
                    head[a] = u * cos - v * sin;
                    head[b] = u * sin + v * cos;
                }
            }
        }
    }

    fn head_norm(&self, x: &mut [f32], weight: &Option<Vec<f32>>) {
        if let Some(w) = weight {
            rms_norm(x, w, self.eps);
        }
    }

    fn attention(&self, block: &Attention, cache: &mut LayerCache, x: &[f32], n: usize, past: usize) -> Vec<f32> {
        let hd = self.head_dim;
        let mut q = block.q.forward(x, n);
        let mut k = block.k.forward(x, n);
        let v = block.v.forward(x, n);
        self.head_norm(&mut q, &block.q_norm);
        self.head_norm(&mut k, &block.k_norm);
        self.rope(&mut q, self.heads, hd, past);
        self.rope(&mut k, self.kv_heads, hd, past);

        for t in 0..n {
            for h in 0..self.kv_heads {
                let at = (t * self.kv_heads + h) * hd;
                for (dst, src) in [(&mut cache.k[h], &k), (&mut cache.v[h], &v)] {
                    let old = dst.len();
                    dst.resize(old + hd, f16::ZERO);
                    dst[old..].convert_from_f32_slice(&src[at..at + hd]);
                }
            }
        }

        let group = self.heads / self.kv_heads;
        let norm = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; n * self.heads * hd];
        out.par_chunks_mut(hd).enumerate().for_each(|(i, out)| simd::vectorized(|| {
            let (t, h) = (i / self.heads, i % self.heads);
            let query = &q[i * hd..(i + 1) * hd];
            let (keys, values) = (&cache.k[h / group], &cache.v[h / group]);
            let mut buf = vec![0.0f32; hd];
            // Cada posición ve solo las anteriores y ella misma (máscara causal).
            let mut scores: Vec<f32> = keys
                .chunks_exact(hd)
                .take(past + t + 1)
                .map(|key| {
                    key.convert_to_f32_slice(&mut buf);
                    dot_f32(query, &buf) * norm
                })
                .collect();
            let max = scores.iter().copied().fold(f32::MIN, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - max).exp());
            let total: f32 = scores.iter().sum();
            for (value, score) in values.chunks_exact(hd).zip(&scores) {
                value.convert_to_f32_slice(&mut buf);
                let w = score / total;
                out.iter_mut().zip(&buf).for_each(|(o, v)| *o += w * v);
            }
        }));
        block.out.forward(&out, n)
    }

    fn short_conv(&self, c: &ShortConv, history: &mut Vec<f32>, x: &[f32], n: usize) -> Vec<f32> {
        let dim = self.dim;
        let len = c.kernel.len() / dim;
        let past = len - 1;
        // La entrada proyectada trae tres partes por token: b, puerta y x.
        let projected = c.input.forward(x, n);
        history.resize(past * dim, 0.0);
        let mut y = vec![0.0; n * dim];
        let mut seq = vec![0.0; past + n];
        for channel in 0..dim {
            seq[..past].copy_from_slice(&history[channel * past..(channel + 1) * past]);
            for t in 0..n {
                let row = &projected[t * 3 * dim..(t + 1) * 3 * dim];
                seq[past + t] = row[channel] * row[2 * dim + channel];
            }
            history[channel * past..(channel + 1) * past].copy_from_slice(&seq[n..]);
            let weights = &c.kernel[channel * len..(channel + 1) * len];
            for t in 0..n {
                let conv = dot_f32(weights, &seq[t..t + len]);
                y[t * dim + channel] = projected[t * 3 * dim + dim + channel] * conv;
            }
        }
        c.output.forward(&y, n)
    }

    /// Procesa `tokens` a continuación de lo que ya hay en la cache y devuelve los logits
    /// del último.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Vec<f32> {
        if let (Some(net), Some(state)) = (&self.qwen4, &mut cache.qwen4) {
            cache.len += tokens.len();
            return net.forward(self, tokens, state);
        }
        let n = tokens.len();
        let dim = self.dim;
        let mut h = vec![0.0; n * dim];
        for (row, &token) in h.chunks_mut(dim).zip(tokens) {
            self.token_embd.row((token as usize).min(self.token_embd.rows - 1), row);
        }
        for (block, layer) in self.blocks.iter().zip(&mut cache.layers) {
            let mut x = h.clone();
            simd::vectorized(|| rms_norm(&mut x, &block.attn_norm, self.eps));
            let a = match &block.mixer {
                Mixer::Attention(a) => self.attention(a, layer, &x, n, cache.len),
                Mixer::Conv(c) => self.short_conv(c, &mut layer.conv, &x, n),
            };
            h.iter_mut().zip(&a).for_each(|(h, a)| *h += a);

            let mut x = h.clone();
            simd::vectorized(|| rms_norm(&mut x, &block.ffn_norm, self.eps));
            let mut gate = block.gate.forward(&x, n);
            let up = block.up.forward(&x, n);
            gate.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
            let f = block.down.forward(&gate, n);
            h.iter_mut().zip(&f).for_each(|(h, f)| *h += f);
        }
        cache.len += n;
        let mut last = h.split_off((n - 1) * dim);
        simd::vectorized(|| rms_norm(&mut last, &self.output_norm, self.eps));
        self.output.as_ref().unwrap_or(&self.token_embd).matmul(&last, 1)
    }

    /// Mide cada nivel de instrucciones con un tensor del propio modelo (así cuenta también su
    /// cuantización) y deja en uso el más rápido.
    fn calibrate(&mut self) {
        let levels = Isa::supported();
        // La primera matriz grande de las capas sirve de muestra.
        let sample = self.weights().into_iter().find(|t| t.cols >= 64 && t.rows >= 64);
        let Some(tensor) = sample else { return };
        // Un solo hilo propio: mide el kernel sin el ruido del reparto y no arranca el grupo global.
        let Ok(single) = rayon::ThreadPoolBuilder::new().num_threads(1).build() else { return };
        tensor.set_share(100);
        let x: Vec<f32> = (0..tensor.cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let time = |isa| {
            let start = Instant::now();
            single.install(|| std::hint::black_box(tensor.matmul_with(isa, &x, 1)));
            start.elapsed().as_secs_f64()
        };
        // Una pasada de calentamiento trae las páginas del disco; luego se toma la mejor de varias,
        // alternando niveles para que una interrupción no perjudique siempre al mismo.
        levels.iter().for_each(|&isa| _ = time(isa));
        let mut timings: Vec<(Isa, f64)> = levels.iter().map(|&isa| (isa, f64::MAX)).collect();
        for _ in 0..7 {
            for t in &mut timings {
                t.1 = t.1.min(time(t.0));
            }
        }
        if let Some(isa) = fastest(&timings) {
            Isa::choose(isa);
        }
        self.timings = timings;
    }

    /// Tokens por segundo al procesar `prompt` tokens de una vez y al generar `generated` de uno
    /// en uno (mejor de tres).
    pub fn bench(&self, prompt: usize, generated: usize) -> String {
        let tokens: Vec<u32> = (0..prompt as u32).map(|i| 100 + i * 7).collect();
        let (mut read, mut write) = (0.0f64, 0.0f64);
        for _ in 0..3 {
            let mut cache = self.new_cache();
            let start = Instant::now();
            for chunk in tokens.chunks(super::BATCH) {
                self.forward(chunk, &mut cache);
            }
            read = read.max(prompt as f64 / start.elapsed().as_secs_f64());
            let start = Instant::now();
            for i in 0..generated {
                self.forward(&tokens[i..i + 1], &mut cache);
            }
            write = write.max(generated as f64 / start.elapsed().as_secs_f64());
        }
        let mut types: Vec<String> = self.weights().iter().map(|t| format!("{:?}", t.dtype)).collect();
        types.sort();
        types.dedup();
        let output = self.output.as_ref().unwrap_or(&self.token_embd).dtype;
        format!("prompt {read:.1} t/s · generación {write:.1} t/s · capas {} · salida {output:?}", types.join("+"))
    }

    /// Nivel elegido y velocidad relativa de cada uno de los disponibles.
    pub fn cpu_report(&self) -> String {
        let chosen = Isa::current();
        let reference = self.timings.iter().find(|t| t.0 == chosen).map_or(0.0, |t| t.1);
        let others: Vec<String> = self
            .timings
            .iter()
            .map(|(isa, secs)| format!("{} {:.0} %", isa.label(), reference / secs * 100.0))
            .collect();
        format!("{} (medido: {})", chosen.label(), others.join(", "))
    }

    /// Los tensores grandes, que son los que pueden repartirse entre memoria y disco.
    fn weights(&self) -> Vec<&Tensor> {
        let mut all: Vec<&Tensor> = self
            .blocks
            .iter()
            .flat_map(Block::weights)
            .collect();
        all.extend(self.qwen4.iter().flat_map(|q| q.weights()));
        all.push(&self.token_embd);
        all.extend(&self.output);
        all
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weights().iter().map(|t| t.byte_len() as u64).sum()
    }

    pub fn memory(&self) -> Memory {
        self.memory
    }

    /// Deja en memoria ese porcentaje de cada tensor.
    pub fn set_share(&self, percent: u8) {
        self.weights().iter().for_each(|t| t.set_share(percent));
    }

    /// Formato que ocupa la mayoría de los pesos (un GGUF suele mezclar varios).
    fn main_dtype(&self) -> String {
        let mut weights: Vec<(DType, usize)> = Vec::new();
        for t in self.weights() {
            let (ty, n) = (t.dtype, t.rows * t.cols);
            match weights.iter_mut().find(|w| w.0 == ty) {
                Some(w) => w.1 += n,
                None => weights.push((ty, n)),
            }
        }
        weights.iter().max_by_key(|w| w.1).map_or_else(String::new, |w| format!("{:?}", w.0))
    }

    /// Resumen para la interfaz.
    pub fn info(&self) -> Vec<(&'static str, String)> {
        vec![
            ("Nombre", self.name.clone()),
            ("Arquitectura", self.arch.clone()),
            ("Capas", self.qwen4.as_ref().map_or(self.blocks.len(), |q| q.layers()).to_string()),
            ("Contexto máximo", self.context_length.to_string()),
            ("Vocabulario", self.tokenizer.len().to_string()),
            ("Cuantización", self.main_dtype()),
            ("Memoria", self.memory.label()),
            ("Instrucciones de CPU", self.cpu_report()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_cache_se_guarda_y_se_recupera() {
        let layer = |len: usize| {
            let head: Vec<f16> = (0..len * 4).map(|i| f16::from_f32(i as f32)).collect();
            LayerCache { k: vec![head.clone()], v: vec![head], conv: Vec::new() }
        };
        let full = Cache { qwen4: None, layers: vec![layer(5), layer(5)], len: 5, head_dim: 4 };
        let mut bytes = Vec::new();
        full.write_to(3, &mut bytes).unwrap();
        let mut copy = Cache { qwen4: None, layers: vec![layer(0), layer(0)], len: 0, head_dim: 4 };
        copy.read_from(3, &mut bytes.as_slice()).unwrap();
        assert_eq!(copy.len, 3);
        assert_eq!(copy.layers[1].v[0], full.layers[1].v[0][..12]);
        assert!(copy.read_from(2, &mut bytes.as_slice()).is_err(), "sobran datos");
        assert!(copy.read_from(4, &mut bytes.as_slice()).is_err(), "faltan datos");
    }
}