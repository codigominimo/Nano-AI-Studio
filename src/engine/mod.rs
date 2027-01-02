//! Motor de inferencia GGUF.

mod agent;
mod auto;
#[cfg(target_arch = "x86_64")]
mod kquant;
mod mcp;
mod prefix;
mod web;
pub mod chat;
pub mod gguf;
pub mod model;
mod qwen4;
pub mod recommend;
pub mod sampler;
pub mod simd;
mod system;
pub mod tensor;
pub mod tokenizer;
pub mod tools;

use anyhow::{bail, Result};
use std::{
    path::PathBuf,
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

/// Lo que va produciendo una respuesta.
pub enum Output<'a> {
    Text(&'a str),
    /// Una herramienta usada; el texto emitido hasta ahora pasa a formar parte del paso.
    Tool(tools::Step),
}

/// Tokens del prompt que se procesan a la vez.
pub const BATCH: usize = 32;

/// Máximo de rondas de herramientas en una respuesta.
const MAX_TOOL_ROUNDS: usize = 5;
const MAX_AGENT_ROUNDS: usize = 20;

/// Modelo cargado junto con la KV cache de la última conversación.
pub struct Session {
    pub model: Model,
    cache: Cache,
    history: Vec<u32>,
    balancer: auto::Balancer,
    /// Recibe la descripción del reparto de memoria cada vez que se mide.
    listener: Option<Box<dyn FnMut(String) + Send>>,
    /// Archivo con los conectores MCP; arrancan al usar por primera vez un proyecto.
    pub mcp_config: Option<PathBuf>,
    mcp: Option<mcp::Hub>,
    /// Instrucciones ya procesadas, guardadas en disco.
    prefix: Option<prefix::PrefixCache>,
}

impl Session {
    pub fn new(model: Model) -> Self {
        let cache = model.new_cache();
        let balancer = auto::Balancer::default();
        Self { model, cache, history: Vec::new(), balancer, listener: None, mcp_config: None, mcp: None, prefix: None }
    }

    /// Guarda en `dir` las instrucciones procesadas con el modelo del archivo `model`.
    pub fn cache_instructions(&mut self, dir: PathBuf, model: &std::path::Path) {
        self.prefix = prefix::PrefixCache::new(dir, model);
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
    fn prompt(&self, messages: &[Message], s: &Settings, limit: usize) -> Result<(Vec<u32>, usize, usize)> {
        let use_tools = s.tools && self.model.supports_tools();
        // El último mensaje del usuario y lo que le sigue no se pueden descartar.
        let last_user = messages.iter().rposition(|m| m.user).unwrap_or(0);
        let folder = s.workspace.as_deref().filter(|_| use_tools);
        // La fecha va en el prompt: los modelos pequeños no la piden como herramienta.
        let system = s.system_prompt.clone();
        let mut context = String::new();
        if let Some(now) = tools::now().filter(|_| use_tools) {
            context = format!("\n\nFecha y hora actuales: {now}.");
        }
        if let Some(folder) = folder {
            // Con la lista delante, el modelo no tiene que inventarse qué hay.
            let files = agent::overview(folder).unwrap_or_default();
            context = format!(
                "{context}\n\nEstás trabajando en la carpeta del proyecto del usuario. Contiene:\n{files}\n\n\
                 Para leer o cambiar archivos llama a las herramientas con rutas relativas; no pidas \
                 la ruta de la carpeta ni inventes contenidos."
            );
            let skills = agent::skills(folder);
            if !skills.is_empty() {
                context = format!(
                    "{context}\n\nHabilidades disponibles (si una encaja, léela con read_file y síguela):\n{skills}"
                );
            }
        }
        let mut tool_prompt = use_tools
            .then(|| if folder.is_some() { tools::AGENT_PROMPT } else { tools::PROMPT }.to_string());
        if let (Some(prompt), Some(mcp), Some(_)) = (&mut tool_prompt, &self.mcp, folder) {
            if let Some(end) = prompt.find("\n</tools>") {
                prompt.insert_str(end, &mcp.prompt);
            }
            if !mcp.errors.is_empty() {
                context = format!("{context}\n\nConectores que no han arrancado: {}.", mcp.errors.join("; "));
            }
        }
        let mut skip = 0;
        loop {
            let tokens = chat::encode(&self.model, &system, &messages[skip..], s.thinking, tool_prompt.as_deref(), &context);
            if tokens.len() <= limit {
                // Lo que no cambia entre chats: hasta donde empieza el contexto del momento.
                let fixed = tool_prompt.as_deref().map_or(0, |tools| {
                    let alone = chat::encode(&self.model, &system, &[], s.thinking, Some(tools), "");
                    tokens.iter().zip(&alone).take_while(|(a, b)| a == b).count()
                });
                return Ok((tokens, skip, fixed));
            }
            if skip >= last_user {
                bail!(
                    "el mensaje ocupa {} tokens y solo caben {limit}: sube el contexto",
                    tokens.len()
                );
            }
            skip += 1;
        }
    }

    /// Responde a `messages`, ejecutando las herramientas que pida el modelo.
    pub fn reply(
        &mut self,
        messages: &[Message],
        s: &Settings,
        cancel: &AtomicBool,
        mut on_output: impl FnMut(Output),
        mut approve: impl FnMut(&str) -> bool,
    ) -> Result<Stats> {
        self.converse(messages, s, cancel, &mut on_output, &mut approve, false)
    }

    /// `helper` marca la respuesta de una subtarea, que no puede delegar ni preguntar.
    fn converse(
        &mut self,
        messages: &[Message],
        s: &Settings,
        cancel: &AtomicBool,
        on_output: &mut dyn FnMut(Output),
        approve: &mut dyn FnMut(&str) -> bool,
        helper: bool,
    ) -> Result<Stats> {
        let use_tools = s.tools && self.model.supports_tools();
        let folder = s.workspace.as_deref().filter(|_| use_tools);
        // Trabajar con archivos necesita más contexto y respuestas más largas.
        let mut settings = s.clone();
        if folder.is_some() {
            settings.n_ctx = s.n_ctx.max(8192);
            settings.max_tokens = s.max_tokens.max(2048);
        }
        if folder.is_some() && self.mcp.is_none() {
            self.mcp = self.mcp_config.as_deref().map(mcp::Hub::load);
        }
        let max_rounds = if folder.is_some() { MAX_AGENT_ROUNDS } else { MAX_TOOL_ROUNDS };
        let mut messages = messages.to_vec();
        messages.push(Message::new(false, ""));
        let mut total = Stats::default();
        let asked = messages.iter().rev().find(|m| m.user);
        let search = folder.is_some() && !helper && asked.is_some_and(|m| tools::asks_web(&m.text));
        let mut force = search.then_some(tools::FORCE_SEARCH);
        let mut forced = search;
        for round in 0.. {
            let pending = messages.last().is_some_and(|m| !m.steps.is_empty());
            let sent_messages = &messages[..messages.len() - usize::from(!pending)];
            let prefill = force.take().unwrap_or_default();
            let (mut text, mut sent) = (prefill.to_string(), 0);
            let stats = self.generate(sent_messages, &settings, prefill, cancel, |chunk| {
                text.push_str(chunk);
                let end = if use_tools { tools::visible(&text) } else { text.len() };
                if end > sent {
                    on_output(Output::Text(&text[sent..end]));
                    sent = end;
                }
            })?;
            total.prompt_tokens += stats.prompt_tokens;
            total.reused_tokens += stats.reused_tokens;
            total.prompt_secs += stats.prompt_secs;
            total.generated += stats.generated;
            total.gen_secs += stats.gen_secs;
            total.dropped = stats.dropped;

            let calls = tools::parse(&text).filter(|_| use_tools && !cancel.load(Ordering::Relaxed));
            let Some((before, calls)) = calls else {
                // Un solo reintento: al ejecutarse la llamada, la explicación desaparece.
                let cancelled = cancel.load(Ordering::Relaxed);
                if folder.is_some() && !forced && !cancelled && tools::only_mentions(&text) {
                    (force, forced) = (Some(tools::FORCE), true);
                    continue;
                }
                // Una llamada forzada que ha salido mal es texto interno: no se muestra.
                if !prefill.is_empty() {
                    if search && round == 0 {
                        on_output(Output::Text("No se pudo preparar la búsqueda."));
                    }
                } else if sent < text.len() {
                    on_output(Output::Text(&text[sent..]));
                }
                break;
            };
            if round == max_rounds {
                on_output(Output::Text("\n(Se alcanzó el límite de herramientas.)"));
                break;
            }
            // Los modelos pequeños pueden quedarse pidiendo lo mismo una y otra vez.
            let repeated = messages
                .last()
                .is_some_and(|m| m.steps.iter().any(|step| calls.contains(&step.call.as_str())));
            if repeated {
                on_output(Output::Text("\n(El modelo repetía la misma acción y se ha detenido.)"));
                break;
            }
            for (i, call) in calls.into_iter().enumerate() {
                let (name, args) = tools::call_parts(call);
                // Preguntar termina la respuesta: la contestación llega como otro mensaje.
                if name == "ask_user" && folder.is_some() && !helper {
                    let question = args["question"].as_str().unwrap_or_default();
                    on_output(Output::Text(&format!("{before}\n{question}").trim().to_string()));
                    return Ok(total);
                }
                let result = if name == "task" && folder.is_some() {
                    self.delegate(&args, s, cancel, approve, helper)?
                } else {
                    let mut none = mcp::Hub::default();
                    let mcp = self.mcp.as_mut().unwrap_or(&mut none);
                    tools::run(call, mcp, folder, cancel, approve)
                };
                let step = tools::Step {
                    before: if i == 0 { before.to_string() } else { String::new() },
                    call: call.to_string(),
                    result,
                };
                if let Some(answer) = messages.last_mut() {
                    answer.steps.push(step.clone());
                }
                on_output(Output::Tool(step));
            }
        }
        Ok(total)
    }

    /// Resuelve una subtarea en una conversación aparte y devuelve lo que hizo y contestó.
    fn delegate(
        &mut self,
        args: &serde_json::Value,
        s: &Settings,
        cancel: &AtomicBool,
        approve: &mut dyn FnMut(&str) -> bool,
        helper: bool,
    ) -> Result<String> {
        let Some(prompt) = args["prompt"].as_str().filter(|_| !helper) else {
            return Ok("error: no se puede delegar esta subtarea".into());
        };
        let (mut actions, mut answer) = (String::new(), String::new());
        let mut collect = |output: Output| match output {
            Output::Text(text) => answer.push_str(text),
            Output::Tool(step) => {
                actions.push_str(&format!("• {}\n", tools::summary(&step)));
                answer.clear();
            }
        };
        self.converse(&[Message::new(true, prompt)], s, cancel, &mut collect, approve, true)?;
        Ok(agent::truncate(format!("{actions}{answer}")))
    }

    fn generate(
        &mut self,
        messages: &[Message],
        s: &Settings,
        prefill: &str,
        cancel: &AtomicBool,
        mut on_text: impl FnMut(&str),
    ) -> Result<Stats> {
        let n_ctx = s.n_ctx.clamp(16, self.model.context_length);
        // Se reserva sitio para la respuesta, sin que ocupe más de la mitad del contexto.
        let limit = n_ctx - s.max_tokens.min(n_ctx / 2).max(1);
        let (mut prompt, dropped, fixed) = self.prompt(messages, s, limit)?;
        if !prefill.is_empty() {
            self.model.tokenizer.encode_special(prefill, &mut prompt);
        }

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
        // En un chat nuevo las instrucciones pueden estar ya procesadas en disco.
        if reuse < fixed && fixed < prompt.len() {
            if let Some(saved) = &self.prefix {
                if saved.load(&prompt[..fixed], &mut self.cache) {
                    self.history = prompt[..fixed].to_vec();
                    (reuse, stats.reused_tokens) = (fixed, fixed);
                }
            }
        }
        let start = Instant::now();
        let mut logits = Vec::new();
        for chunk in prompt[reuse..].chunks(BATCH) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(stats);
            }
            self.balance();
            logits = self.model.forward(chunk, &mut self.cache);
            self.history.extend_from_slice(chunk);
        }
        stats.prompt_secs = start.elapsed().as_secs_f32();
        if let Some(saved) = self.prefix.as_ref().filter(|_| fixed > 0) {
            saved.save(&prompt[..fixed], &self.cache);
        }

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
