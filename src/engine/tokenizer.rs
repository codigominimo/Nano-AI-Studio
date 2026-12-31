//! Tokenizadores BPE (tipo GPT-2) y SentencePiece (tipo LLaMA) leídos del GGUF.

use anyhow::{anyhow, bail, Result};
use std::{collections::HashMap, sync::Arc};

use super::gguf::{Gguf, Value};

const NORMAL: u8 = 1;
const CONTROL: u8 = 3;
const USER_DEFINED: u8 = 4;
const BYTE: u8 = 6;

enum Kind {
    /// SentencePiece: fusiona el par adyacente con mayor puntuación.
    Spm { scores: Vec<f32> },
    /// BPE sobre bytes: fusiona según la prioridad de la lista de merges.
    Bpe {
        /// Clave «izquierda derecha», como en el GGUF.
        ranks: HashMap<Box<str>, u32>,
        /// Máximo de dígitos por token que impone el pre-tokenizador.
        digits: usize,
    },
}

pub struct Tokenizer {
    tokens: Vec<Arc<str>>,
    types: Vec<u8>,
    ids: HashMap<Arc<str>, u32>,
    specials: Vec<(Arc<str>, u32)>,
    kind: Kind,
    bos: Option<u32>,
    add_bos: bool,
    stop: Vec<u32>,
    byte_chars: [char; 256],
}

/// Correspondencia byte → carácter imprimible de GPT-2.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let code = if printable {
            b
        } else {
            extra += 1;
            255 + extra
        };
        out[b as usize] = char::from_u32(code).unwrap();
    }
    out
}

/// Divide como los pre-tokenizadores GPT-2/Llama 3/Qwen: contracciones, palabras, números,
/// signos y espacios.
fn pre_split(text: &str, max_digits: usize) -> Vec<&str> {
    let c: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| c.get(i).map(|x| x.1);
    let space = |i: usize| at(i).is_some_and(char::is_whitespace);
    let letter = |i: usize| at(i).is_some_and(char::is_alphabetic);
    let number = |i: usize| at(i).is_some_and(char::is_numeric);
    let other = |i: usize| at(i).is_some() && !space(i) && !letter(i) && !number(i);
    let run = |mut i: usize, f: &dyn Fn(usize) -> bool| {
        while f(i) {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let mut end = 0;
        if at(i) == Some('\'') {
            let next: String = (1..3).filter_map(|k| at(i + k)).collect::<String>().to_lowercase();
            if ["re", "ve", "ll"].iter().any(|s| next.starts_with(s)) {
                end = i + 3;
            } else if next.starts_with(['s', 't', 'm', 'd']) {
                end = i + 2;
            }
        }
        if end == 0 {
            if letter(i) {
                end = run(i, &letter);
            } else if !space(i) && !number(i) && letter(i + 1) {
                end = run(i + 1, &letter);
            } else if at(i) == Some(' ') && letter(i + 1) {
                end = run(i + 1, &letter);
            } else if number(i) {
                end = run(i, &number).min(i.saturating_add(max_digits));
            } else if max_digits == usize::MAX && at(i) == Some(' ') && number(i + 1) {
                end = run(i + 1, &number);
            } else if other(i) {
                end = run(i, &other);
            } else if at(i) == Some(' ') && other(i + 1) {
                end = run(i + 1, &other);
            } else {
                // Espacios: hasta el último salto de línea; si no, se deja uno para la palabra.
                let stop = run(i, &space);
                let newline = (i..stop).rev().find(|&k| matches!(at(k), Some('\n' | '\r')));
                end = match newline {
                    Some(k) => k + 1,
                    None if stop < c.len() && stop - i > 1 => stop - 1,
                    None => stop,
                };
            }
        }
        let end = end.min(c.len());
        let to = c.get(end).map_or(text.len(), |x| x.0);
        out.push(&text[c[i].0..to]);
        i = end;
    }
    out
}

/// Fusiona repetidamente el par adyacente de menor coste.
fn merge(mut parts: Vec<String>, cost: impl Fn(&str, &str) -> Option<f64>) -> Vec<String> {
    loop {
        let best = parts
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| cost(&w[0], &w[1]).map(|c| (i, c)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((i, _)) = best else { return parts };
        let right = parts.remove(i + 1);
        parts[i].push_str(&right);
    }
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Self> {
        let strings = |key: &str| -> Result<Vec<String>> {
            let items = g.array(key).ok_or_else(|| anyhow!("falta {key}"))?;
            Ok(items
                .iter()
                .map(|v| match v {
                    Value::Str(s) => s.clone(),
                    _ => String::new(),
                })
                .collect())
        };
        let tokens: Vec<Arc<str>> =
            strings("tokenizer.ggml.tokens")?.into_iter().map(Arc::from).collect();
        let types: Vec<u8> = match g.array("tokenizer.ggml.token_type") {
            Some(a) => a
                .iter()
                .map(|v| match v {
                    Value::I64(t) => *t as u8,
                    Value::U64(t) => *t as u8,
                    _ => NORMAL,
                })
                .collect(),
            None => vec![NORMAL; tokens.len()],
        };
        if tokens.is_empty() || types.len() != tokens.len() {
            bail!("vocabulario inválido");
        }
        let ids: HashMap<Arc<str>, u32> =
            tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();

        let model = g.str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model {
            "llama" => {
                let scores = g
                    .array("tokenizer.ggml.scores")
                    .ok_or_else(|| anyhow!("faltan las puntuaciones del tokenizador"))?
                    .iter()
                    .map(|v| match v {
                        Value::F64(s) => *s as f32,
                        _ => 0.0,
                    })
                    .collect();
                Kind::Spm { scores }
            }
            "gpt2" => {
                let ranks = strings("tokenizer.ggml.merges")?
                    .into_iter()
                    .zip(0..)
                    .map(|(m, i)| (m.into_boxed_str(), i))
                    .collect();
                let digits = match g.str("tokenizer.ggml.pre").unwrap_or("") {
                    "llama-bpe" | "llama3" | "dbrx" => 3,
                    "lfm2" => 3,
                    "qwen2" | "qwen35" | "qwen4" | "smollm" => 1,
                    _ => usize::MAX,
                };
                Kind::Bpe { ranks, digits }
            }
            other => bail!("tokenizador «{other}» no soportado"),
        };

        let mut specials: Vec<(Arc<str>, u32)> = (0..tokens.len())
            .filter(|&i| matches!(types[i], CONTROL | USER_DEFINED) && !tokens[i].is_empty())
            .map(|i| (tokens[i].clone(), i as u32))
            .collect();
        specials.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));

        let mut stop: Vec<u32> = ["<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>", "</s>", "<|user|>", "<|eom_id|>"]
            .iter()
            .filter_map(|t| ids.get(*t).copied())
            .collect();
        stop.extend(g.uint("tokenizer.ggml.eos_token_id").map(|v| v as u32));
        stop.extend(g.uint("tokenizer.ggml.eot_token_id").map(|v| v as u32));

        let spm = matches!(kind, Kind::Spm { .. });
        Ok(Self {
            bos: g.uint("tokenizer.ggml.bos_token_id").map(|v| v as u32),
            add_bos: g.bool("tokenizer.ggml.add_bos_token").unwrap_or(spm),
            tokens,
            types,
            ids,
            specials,
            kind,
            stop,
            byte_chars: byte_chars(),
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop.contains(&id)
    }

    /// Token BOS que debe encabezar el prompt, si el modelo lo pide.
    pub fn prefix(&self) -> Option<u32> {
        self.bos.filter(|_| self.add_bos)
    }

    /// Codifica texto de plantilla: reconoce los tokens especiales.
    pub fn encode_special(&self, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            let next = self
                .specials
                .iter()
                .filter_map(|(t, id)| rest.find(&**t).map(|p| (p, t.len(), *id)))
                .min_by_key(|&(p, len, _)| (p, std::cmp::Reverse(len)));
            match next {
                Some((pos, len, id)) => {
                    self.encode(&rest[..pos], out);
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode(rest, out);
                    break;
                }
            }
        }
    }

    /// Codifica texto corriente (el del usuario nunca genera tokens especiales).
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match &self.kind {
            Kind::Bpe { ranks, digits } => {
                for word in pre_split(text, *digits) {
                    let parts = word.bytes().map(|b| self.byte_chars[b as usize].to_string()).collect();
                    let parts = merge(parts, |a, b| {
                        ranks.get(format!("{a} {b}").as_str()).map(|&r| r as f64)
                    });
                    out.extend(parts.iter().filter_map(|p| self.ids.get(p.as_str()).copied()));
                }
            }
            Kind::Spm { scores } => {
                let space = if text.starts_with(' ') { "" } else { "▁" };
                let text = format!("{space}{}", text.replace(' ', "▁"));
                // Se trocea al inicio de cada palabra para que la fusión no sea cuadrática
                // sobre todo el prompt.
                let mut start = 0;
                let mut prev = '▁';
                let mut cuts = Vec::new();
                for (i, c) in text.char_indices() {
                    if c == '▁' && prev != '▁' {
                        cuts.push(&text[start..i]);
                        start = i;
                    }
                    prev = c;
                }
                cuts.push(&text[start..]);
                for piece in cuts {
                    let parts = piece.chars().map(String::from).collect();
                    let parts = merge(parts, |a, b| {
                        let id = *self.ids.get(format!("{a}{b}").as_str())? as usize;
                        (self.types[id] == NORMAL).then(|| -scores[id] as f64)
                    });
                    for p in parts {
                        match self.ids.get(p.as_str()) {
                            Some(&id) => out.push(id),
                            None => out.extend(
                                p.bytes()
                                    .filter_map(|b| self.ids.get(format!("<0x{b:02X}>").as_str()).copied()),
                            ),
                        }
                    }
                }
            }
        }
    }

    /// Bytes que representa un token (un carácter UTF-8 puede repartirse entre varios).
    pub fn decode(&self, id: u32) -> Vec<u8> {
        let Some(token) = self.tokens.get(id as usize) else { return Vec::new() };
        let kind = self.types[id as usize];
        if kind == CONTROL {
            return Vec::new();
        }
        if kind == USER_DEFINED {
            return token.as_bytes().to_vec();
        }
        match self.kind {
            Kind::Spm { .. } => {
                if kind == BYTE {
                    let hex = token.trim_start_matches("<0x").trim_end_matches('>');
                    return u8::from_str_radix(hex, 16).into_iter().collect();
                }
                token.replace('▁', " ").into_bytes()
            }
            Kind::Bpe { .. } => token
                .chars()
                .filter_map(|c| self.byte_chars.iter().position(|&x| x == c).map(|b| b as u8))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_split_separa_palabras_numeros_y_saltos() {
        assert_eq!(pre_split("I'm here:  12345\n\nok", 3), ["I", "'m", " here", ":", " ", " ", "123", "45", "\n\n", "ok"]);
    }
}
