//! Herramientas que el modelo puede pedir (formato `<tool_call>` de Qwen). Todas son inofensivas:
//! no leen ni escriben archivos, no usan la red y no ejecutan programas.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// Texto que se añade al prompt de sistema para presentar las herramientas.
pub const PROMPT: &str = r#"# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "calculadora", "description": "Evaluates an arithmetic expression. Supports + - * / % ^, parentheses and sqrt().", "parameters": {"type": "object", "properties": {"expresion": {"type": "string", "description": "For example: (12.5 + 3) * 4"}}, "required": ["expresion"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"#;

/// Una llamada ya ejecutada dentro de una respuesta del asistente.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step {
    /// Texto que el modelo escribió antes de la llamada.
    pub before: String,
    /// JSON de la llamada, tal como lo escribió el modelo.
    pub call: String,
    pub result: String,
}

/// Bytes de `text` que se pueden mostrar: lo anterior a una llamada, o a lo que pueda ser el
/// comienzo de una.
pub fn visible(text: &str) -> usize {
    if let Some(pos) = text.find(OPEN) {
        return pos;
    }
    let partial = (1..OPEN.len()).rev().find(|&n| text.ends_with(&OPEN[..n]));
    text.len() - partial.unwrap_or(0)
}

/// Texto previo y JSON de cada llamada de una respuesta; `None` si no hay ninguna.
pub fn parse(text: &str) -> Option<(&str, Vec<&str>)> {
    let (before, mut rest) = text.split_once(OPEN)?;
    let mut calls = Vec::new();
    loop {
        let (call, next) = match rest.split_once(CLOSE) {
            Some((call, next)) => (call, Some(next)),
            // Sin cierre solo vale si el JSON está completo.
            None if serde_json::from_str::<Value>(rest.trim()).is_ok() => (rest, None),
            None => break,
        };
        calls.push(call.trim());
        match next.and_then(|n| n.split_once(OPEN)) {
            Some((_, more)) => rest = more,
            None => break,
        }
    }
    (!calls.is_empty()).then(|| (before.trim(), calls))
}

/// Ejecuta una llamada. Los errores se devuelven como texto para que el modelo pueda corregirse.
pub fn run(call: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(call) else {
        return "error: la llamada no es un JSON válido".into();
    };
    let result = match value["name"].as_str() {
        Some("calculadora") => match value["arguments"]["expresion"].as_str() {
            Some(expression) => calculate(expression).map(|n| n.to_string()),
            None => Err("falta el argumento «expresion»"),
        },
        _ => Err("herramienta desconocida"),
    };
    result.unwrap_or_else(|e| format!("error: {e}"))
}

fn calculate(expression: &str) -> Result<f64, &'static str> {
    // El límite de longitud acota también la recursión.
    if expression.len() > 200 {
        return Err("expresión demasiado larga");
    }
    let chars: Vec<char> = expression.chars().filter(|c| !c.is_whitespace()).collect();
    let mut parser = Parser { chars: &chars, pos: 0 };
    let value = parser.sum()?;
    if parser.pos != chars.len() {
        return Err("expresión no válida");
    }
    if !value.is_finite() {
        return Err("el resultado no es un número finito");
    }
    // 12 cifras significativas: evita mostrar 0.30000000000000004.
    Ok(format!("{value:.11e}").parse().unwrap_or(value))
}

struct Parser<'a> {
    chars: &'a [char],
    pos: usize,
}

impl Parser<'_> {
    fn eat(&mut self, c: char) -> bool {
        let found = self.chars.get(self.pos) == Some(&c);
        self.pos += usize::from(found);
        found
    }

    fn sum(&mut self) -> Result<f64, &'static str> {
        let mut value = self.product()?;
        loop {
            if self.eat('+') {
                value += self.product()?;
            } else if self.eat('-') {
                value -= self.product()?;
            } else {
                return Ok(value);
            }
        }
    }

    fn product(&mut self) -> Result<f64, &'static str> {
        let mut value = self.signed()?;
        loop {
            if self.eat('*') {
                value *= self.signed()?;
            } else if self.eat('/') {
                value /= self.signed()?;
            } else if self.eat('%') {
                value %= self.signed()?;
            } else {
                return Ok(value);
            }
        }
    }

    fn signed(&mut self) -> Result<f64, &'static str> {
        if self.eat('-') {
            return Ok(-self.signed()?);
        }
        let base = self.atom()?;
        Ok(if self.eat('^') { base.powf(self.signed()?) } else { base })
    }

    fn atom(&mut self) -> Result<f64, &'static str> {
        let root = self.chars[self.pos..].starts_with(&['s', 'q', 'r', 't']);
        self.pos += if root { 4 } else { 0 };
        if self.eat('(') {
            let value = self.sum()?;
            if !self.eat(')') {
                return Err("falta un paréntesis");
            }
            return Ok(if root { value.sqrt() } else { value });
        }
        let start = self.pos;
        while self.chars.get(self.pos).is_some_and(|c| c.is_ascii_digit() || *c == '.') {
            self.pos += 1;
        }
        let number: String = self.chars[start..self.pos].iter().collect();
        if root {
            return Err("sqrt necesita paréntesis");
        }
        number.parse().map_err(|_| "expresión no válida")
    }
}

#[cfg(windows)]
pub fn now() -> Option<String> {
    #[repr(C)]
    #[derive(Default)]
    struct SystemTime {
        year: u16,
        month: u16,
        weekday: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        millis: u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLocalTime(time: *mut SystemTime);
    }
    let mut t = SystemTime::default();
    // SAFETY: el puntero apunta a una estructura local con el formato que espera Windows.
    unsafe { GetLocalTime(&mut t) };
    let days = ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"];
    let day = days.get(usize::from(t.weekday)).copied().unwrap_or_default();
    Some(format!("{day} {}-{:02}-{:02} {:02}:{:02} (hora local)", t.year, t.month, t.day, t.hour, t.minute))
}

#[cfg(not(windows))]
pub fn now() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calcula_con_prioridad_y_rechaza_lo_invalido() {
        assert_eq!(calculate("2 + 3 * 4"), Ok(14.0));
        assert_eq!(calculate("-2^2 + sqrt(16)"), Ok(0.0));
        assert_eq!(calculate("0.1 + 0.2"), Ok(0.3));
        for bad in ["", "1/0", "2+", "(1", "sqrt 4", "abc", &"(".repeat(500)] {
            assert!(calculate(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reconoce_las_llamadas_y_oculta_su_texto() {
        let call = r#"{"name": "calculadora", "arguments": {"expresion": "6*7"}}"#;
        let text = format!("Un momento.\n<tool_call>\n{call}\n</tool_call>\n<tool_call>{call}</tool_call>");
        assert_eq!(parse(&text), Some(("Un momento.", vec![call, call])));
        assert_eq!(run(call), "42");
        assert_eq!(parse("sin llamadas"), None);
        assert_eq!(parse("<tool_call>\n{\"name\":"), None);
        assert_eq!(visible("Hola <tool_"), 5);
        assert_eq!(visible("a < b"), 5);
        assert!(run("no es json").starts_with("error"));
    }
}
