//! Motor de inferencia GGUF.

mod auto;
pub mod chat;
pub mod gguf;
pub mod model;
mod qwen4;
pub mod sampler;
pub mod simd;
mod system;
pub mod tensor;
pub mod tokenizer;

use anyhow::{bail, Result};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub use chat::Message;
use model::{Cache, Model};

use crate::store::Settings;

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prompt_secs: f32,
    pub generated: usize,
    pub gen_secs: f32,
    /// Mensajes antiguos descartados para que la conversación quepa en el contexto.
    pub dropped: usize,
}

/// Modelo cargado junto con la KV cache de la última conversación.
pub struct Session {
    pub model: Model,
    cache: Cache,
    history: Vec<u32>,
    balancer: auto::Balancer,
    /// Recibe la descripción del reparto de memoria cada vez que se mide.
    listener: Option<Box<dyn FnMut(String) + Send>>,
}

impl Session {
    pub fn new(model: Model) -> Self {
        let cache = model.new_cache();
        let balancer = auto::Balancer::default();
        Self { model, cache, history: Vec::new(), balancer, listener: None }
    }

    pub fn on_memory(&mut self, listener: impl FnMut(String) + Send + 'static) {
        self.listener = Some(Box::new(listener));
    }

    /// En modo automático, reajusta la memoria según el estado del equipo (como mucho una vez
    /// por segundo).
    pub fn balance(&mut self) {
        if self.model.memory() != model::Memory::Auto {
            return;
        }
        let total = self.model.weight_bytes();
        // Diez escalones iguales: cada uno es un 10 % de los pesos.
        let Some((tenths, load)) = self.balancer.poll(&[total / 10; 10]) else { return };
        let percent = tenths as u8 * 10;
        self.model.set_share(percent);
        if let Some(listener) = &mut self.listener {
            listener(format!(
                "Automática: {percent} % en memoria ({:.0} de {:.0} MB) · RAM libre {:.1} GB · otros programas usan {:.0} % de CPU",
                total as f64 * percent as f64 / 1e8,
                total as f64 / 1e6,
                load.available as f64 / 1e9,
                load.other_cpu * 100.0,
            ));
        }
    }

    /// Construye el prompt descartando los turnos más antiguos hasta que quepa.
    fn prompt(&self, messages: &[Message], s: &Settings, limit: usize) -> Result<(Vec<u32>, usize)> {
        let mut skip = 0;
        loop {
            let tokens = chat::encode(&self.model, &s.system_prompt, &messages[skip..], s.thinking);
            if tokens.len() <= limit {
                return Ok((tokens, skip));
            }
            if skip + 1 >= messages.len() {
                bail!(
                    "el mensaje ocupa {} tokens y solo caben {limit}: sube el contexto",
                    tokens.len()
                );
            }
            skip += 1;
        }
    }

    pub fn generate(
        &mut self,
        messages: &[Message],
        s: &Settings,
        cancel: &AtomicBool,
        mut on_text: impl FnMut(&str),
    ) -> Result<Stats> {
        let n_ctx = s.n_ctx.clamp(16, self.model.context_length);
        // Se reserva sitio para la respuesta, sin que ocupe más de la mitad del contexto.
        let limit = n_ctx - s.max_tokens.min(n_ctx / 2).max(1);
        let (prompt, dropped) = self.prompt(messages, s, limit)?;

        let mut reuse = self.history.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
        // Hay que evaluar al menos un token para obtener logits.
        reuse = reuse.min(prompt.len() - 1).min(self.cache.len());
        reuse = self.cache.truncate(reuse);
        self.history.truncate(reuse);

        let mut stats = Stats {
            prompt_tokens: prompt.len(),
            reused_tokens: reuse,
            dropped,
            ..Stats::default()
        };
        let start = Instant::now();
        let mut logits = Vec::new();
        for chunk in prompt[reuse..].chunks(32) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(stats);
            }
            self.balance();
            logits = self.model.forward(chunk, &mut self.cache);
            self.history.extend_from_slice(chunk);
        }
        stats.prompt_secs = start.elapsed().as_secs_f32();

        let params = sampler::Params {
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            repeat_penalty: s.repeat_penalty,
        };
        let seed = if s.seed < 0 {
            std::time::UNIX_EPOCH.elapsed().map_or(1, |d| d.as_nanos() as u64)
        } else {
            s.seed as u64
        };
        let mut rng = sampler::Rng::new(seed);
        let mut pending = Vec::new();
        let start = Instant::now();
        while stats.generated < s.max_tokens && self.history.len() < n_ctx {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let recent = &self.history[self.history.len().saturating_sub(64)..];
            let token = sampler::sample(logits, recent, &params, &mut rng);
            if self.model.tokenizer.is_stop(token) {
                break;
            }
            stats.generated += 1;
            pending.extend(self.model.tokenizer.decode(token));
            emit_utf8(&mut pending, &mut on_text);
            self.balance();
            logits = self.model.forward(&[token], &mut self.cache);
            self.history.push(token);
        }
        if !pending.is_empty() {
            on_text(&String::from_utf8_lossy(&pending));
        }
        stats.gen_secs = start.elapsed().as_secs_f32();
        Ok(stats)
    }
}

/// Emite el texto UTF-8 completo y deja en `pending` un posible carácter a medias.
fn emit_utf8(pending: &mut Vec<u8>, on_text: &mut impl FnMut(&str)) {
    let valid = match std::str::from_utf8(pending) {
        Ok(s) => s.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(_) => pending.len(),
    };
    if valid > 0 {
        on_text(&String::from_utf8_lossy(&pending[..valid]));
        pending.drain(..valid);
    }
}
