//! Plantillas de conversación más comunes, detectadas a partir de la plantilla del GGUF.

use serde::{Deserialize, Serialize};

use super::{model::Model, tools};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// `true` si lo escribió el usuario; `false` si es respuesta del modelo.
    pub user: bool,
    pub text: String,
    /// Herramientas usadas antes de `text`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<tools::Step>,
}

impl Message {
    pub fn new(user: bool, text: impl Into<String>) -> Self {
        Self { user, text: text.into(), steps: Vec::new() }
    }
}

/// Fragmentos del prompt: de plantilla (con tokens especiales) o texto del usuario.
enum Part<'a> {
    Tpl(&'a str),
    Text(&'a str),
}

/// `tools` presenta las herramientas (solo en plantillas ChatML). Un último mensaje del asistente
/// con pasos se continúa en lugar de cerrarse.
pub fn encode(
    model: &Model,
    system: &str,
    messages: &[Message],
    thinking: bool,
    tools: Option<&str>,
    context: &str,
) -> Vec<u32> {
    use Part::{Text, Tpl};
    let t = &model.chat_template;
    let system = system.trim();
    let mut parts = Vec::new();

    if t.contains("<|im_start|>") {
        if !system.is_empty() || tools.is_some() {
            parts.extend([Tpl("<|im_start|>system\n"), Text(system)]);
            if let Some(prompt) = tools {
                parts.extend([Tpl("\n\n"), Tpl(prompt)]);
                // Lo que cambia (hora, archivos) va al final: lo anterior se queda en caché.
                parts.push(Text(context));
            }
            parts.push(Tpl("<|im_end|>\n"));
        }
        for (i, m) in messages.iter().enumerate() {
            if m.user {
                parts.extend([Tpl("<|im_start|>user\n"), Text(&m.text), Tpl("<|im_end|>\n")]);
                continue;
            }
            for step in &m.steps {
                parts.extend([
                    Tpl("<|im_start|>assistant\n"),
                    Text(&step.before),
                    Tpl("\n<tool_call>\n"),
                    Text(&step.call),
                    Tpl("\n</tool_call><|im_end|>\n"),
                    Tpl("<|im_start|>user\n<tool_response>\n"),
                    Text(&step.result),
                    Tpl("\n</tool_response><|im_end|>\n"),
                ]);
            }
            // El último mensaje con pasos es la respuesta que se está generando.
            if i + 1 < messages.len() || m.steps.is_empty() {
                parts.extend([Tpl("<|im_start|>assistant\n"), Text(&m.text), Tpl("<|im_end|>\n")]);
            }
        }
        parts.push(Tpl("<|im_start|>assistant\n"));
        if !thinking && t.contains("enable_thinking") {
            parts.push(Tpl("<think>\n\n</think>\n\n"));
        }
    } else if t.contains("<|start_header_id|>") {
        if !system.is_empty() {
            parts.extend([
                Tpl("<|start_header_id|>system<|end_header_id|>\n\n"),
                Text(system),
                Tpl("<|eot_id|>"),
            ]);
        }
        for m in messages {
            let head = if m.user {
                "<|start_header_id|>user<|end_header_id|>\n\n"
            } else {
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            };
            parts.extend([Tpl(head), Text(&m.text), Tpl("<|eot_id|>")]);
        }
        parts.push(Tpl("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    } else if t.contains("[INST]") {
        let llama2 = t.contains("<<SYS>>");
        let mut first = true;
        for m in messages {
            if m.user {
                // Sin espacios finales: SentencePiece antepone uno a cada fragmento.
                parts.push(Tpl("[INST]"));
                if first && !system.is_empty() {
                    if llama2 {
                        parts.extend([Tpl("<<SYS>>\n"), Text(system), Tpl("\n<</SYS>>\n\n")]);
                    } else {
                        parts.extend([Text(system), Tpl("\n\n")]);
                    }
                }
                first = false;
                parts.extend([Text(&m.text), Tpl(" [/INST]")]);
            } else {
                parts.extend([Text(&m.text), Tpl("</s>")]);
            }
        }
    } else {
        // Zephyr / TinyLlama.
        if !system.is_empty() {
            parts.extend([Tpl("<|system|>\n"), Text(system), Tpl("</s>\n")]);
        }
        for m in messages {
            let head = if m.user { "<|user|>\n" } else { "<|assistant|>\n" };
            parts.extend([Tpl(head), Text(&m.text), Tpl("</s>\n")]);
        }
        parts.push(Tpl("<|assistant|>\n"));
    }

    let tok = &model.tokenizer;
    let mut out: Vec<u32> = tok.prefix().into_iter().collect();
    if t.contains("<|start_header_id|>") && out.is_empty() {
        tok.encode_special("<|begin_of_text|>", &mut out);
    }
    // El texto del usuario se codifica aparte: nunca debe producir tokens especiales.
    for part in parts {
        match part {
            Tpl(s) => tok.encode_special(s, &mut out),
            Text(s) => tok.encode(s, &mut out),
        }
    }
    out
}
