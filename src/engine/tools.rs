//! Herramientas que el modelo puede pedir (formato `<tool_call>` de Qwen). Sin carpeta de trabajo
//! solo hay calculadora; con ella se suman las de [`agent`](super::agent).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{path::Path, sync::atomic::AtomicBool};

use super::{agent, mcp};

pub const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

macro_rules! prompt {
    ($($more:literal),*) => {
        concat!(
            r#"# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "calculadora", "description": "Evaluates an arithmetic expression. Supports + - * / % ^, parentheses and sqrt().", "parameters": {"type": "object", "properties": {"expresion": {"type": "string", "description": "For example: (12.5 + 3) * 4"}}, "required": ["expresion"]}}}"#,
            $($more,)*
            r#"
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"#
        )
    };
}

/// Texto que se añade al prompt de sistema para presentar las herramientas.
pub const PROMPT: &str = prompt!();

/// Igual que [`PROMPT`], con las herramientas sobre la carpeta de trabajo.
pub const AGENT_PROMPT: &str = prompt!(
    r#"
{"type": "function", "function": {"name": "list_files", "description": "Lists a folder of the project.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Relative path, . for the project root"}}}}}
{"type": "function", "function": {"name": "read_file", "description": "Reads a text file of the project.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer", "description": "First line to read"}}, "required": ["path"]}}}
{"type": "function", "function": {"name": "search", "description": "Finds the lines that contain a text in the project files.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "path": {"type": "string"}}, "required": ["text"]}}}
{"type": "function", "function": {"name": "write_file", "description": "Creates or overwrites a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
{"type": "function", "function": {"name": "edit_file", "description": "Replaces old_text, which must appear exactly once, with new_text. Read the file first.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}}}
{"type": "function", "function": {"name": "run_command", "description": "Runs a Windows PowerShell command in the project folder and returns its output.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
{"type": "function", "function": {"name": "find_files", "description": "Finds files and folders by name in the project. Accepts *.", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
{"type": "function", "function": {"name": "move_file", "description": "Moves or renames a file or folder.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "new_path": {"type": "string"}}, "required": ["path", "new_path"]}}}
{"type": "function", "function": {"name": "delete_file", "description": "Sends a file or folder to the recycle bin.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
{"type": "function", "function": {"name": "web_search", "description": "Searches the web.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
{"type": "function", "function": {"name": "fetch_url", "description": "Reads the text of a web page.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}}
{"type": "function", "function": {"name": "update_plan", "description": "Writes down the task list for work with several steps.", "parameters": {"type": "object", "properties": {"tasks": {"type": "array", "items": {"type": "string"}}}, "required": ["tasks"]}}}
{"type": "function", "function": {"name": "ask_user", "description": "Asks the user a question and waits for the answer.", "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}}
{"type": "function", "function": {"name": "task", "description": "Hands a self-contained subtask to a helper that starts with an empty conversation and returns its answer.", "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}}}"#
);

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

/// Comienzo de respuesta que obliga al modelo a hacer una llamada.
pub const FORCE: &str = "<tool_call>\n{\"name\": \"";

/// Comienzo de respuesta que obliga a buscar en internet.
pub const FORCE_SEARCH: &str = "<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"";

/// Si el usuario pide expresamente buscar en internet. Los modelos pequeños suelen contestar de
/// memoria y decir que han buscado.
pub fn asks_web(message: &str) -> bool {
    let text = message.to_lowercase();
    let search = ["busca", "b\u{fa}sca", "search"].iter().any(|word| text.contains(word));
    search && ["internet", "la web", "the web"].iter().any(|word| text.contains(word))
}

/// Si el usuario pide una acción o la respuesta da a entender que la ha hecho. Ante la duda es
/// mejor que sí: sirve para avisar de que no se ejecutó nada.
pub fn involves_action(request: &str, reply: &str) -> bool {
    // Comienzos de palabra de órdenes y de las cosas sobre las que actúan.
    const ASKS: &[&str] = &[
        "abr", "add", "añad", "arch", "arregl", "borr", "busc", "búsc", "cambi", "carpeta", "command", "comando", "commit", "compil", "copi",
        "corr", "corrig", "crea", "creá", "create", "delet", "descarg", "director", "download", "edit", "ejecu", "elimin", "escrib", "execut",
        "fich", "file", "find", "fix", "folder", "gener", "guard", "haz", "hazlo", "instal", "lanz", "lee", "leé", "léeme", "list", "make",
        "modific", "move", "mueve", "muév", "open", "pon", "read", "remov", "renam", "renombr", "replace", "run", "save", "search",
        "sustitu", "test", "updat", "write", "actualiz", "adelante", "proced",
    ];
    // Formas con las que se afirma haber hecho algo.
    const CLAIMS: &[&str] = &[
        "he ", "hemos ", "se ha ", "ha sido ", "ya está", "listo", "hecho", "i have ", "i've ", "has been ", "done", "created", "saved",
        "deleted", "updated",
    ];
    let words = |text: &str| -> Vec<String> {
        text.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '.' && c != '\'').map(|w| w.trim_matches('.').to_string()).collect()
    };
    // Un nombre con extensión, como `notas.txt`, también delata una petición sobre archivos.
    let asks = words(request).iter().any(|w| w.contains('.') || ASKS.iter().any(|a| if a.len() < 3 { w == a } else { w.starts_with(a) }));
    let reply = format!(" {} ", words(reply).join(" "));
    asks || CLAIMS.iter().any(|c| reply.contains(&format!(" {c}")))
}

/// Si el modelo, en vez de usar las herramientas, las nombra o pide la ruta que la aplicación ya
/// conoce.
pub fn only_mentions(text: &str) -> bool {
    let asks_path = text.contains("ruta") && (text.contains("proporcion") || text.contains("indica"));
    asks_path
        || ["list_files", "read_file", "write_file", "edit_file", "run_command", "find_files", "move_file", "delete_file", "web_search", "fetch_url"]
            .iter()
            .any(|name| text.contains(name))
}
/// Descripción de un paso para el usuario, sin JSON ni salida interna.
pub fn summary(step: &Step) -> String {
    let value: Value = serde_json::from_str(&step.call).unwrap_or_default();
    let arg = |key: &str| value["arguments"][key].as_str().unwrap_or_default();
    let text = match value["name"].as_str().unwrap_or_default() {
        "calculadora" => format!("Calculó {}", arg("expresion")),
        "list_files" => "Miró los archivos de la carpeta".into(),
        "read_file" => format!("Leyó {}", arg("path")),
        "search" => format!("Buscó «{}»", arg("text")),
        "write_file" => format!("Escribió {}", arg("path")),
        "edit_file" => format!("Editó {}", arg("path")),
        "run_command" => format!("Ejecutó: {}", arg("command")),
        "find_files" => format!("Buscó archivos llamados «{}»", arg("name")),
        "move_file" => format!("Movió {} a {}", arg("path"), arg("new_path")),
        "delete_file" => format!("Envió {} a la papelera", arg("path")),
        "web_search" => format!("Buscó en internet «{}»", arg("query")),
        "fetch_url" => format!("Leyó la página {}", arg("url")),
        "update_plan" => {
            let tasks = value["arguments"]["tasks"].as_array().into_iter().flatten();
            tasks.filter_map(Value::as_str).fold("Lista de tareas:".into(), |list, t| format!("{list}\n• {t}"))
        }
        "task" => format!("Delegó una subtarea: {}\n{}", arg("prompt"), step.result),
        name if name.starts_with("mcp__") => format!("Usó el conector {}", name[5..].replacen("__", " › ", 1)),
        _ => "Intentó usar una herramienta que no existe".into(),
    };
    match step.result.strip_prefix("error: ") {
        Some(error) => format!("No se completó «{text}»: {error}"),
        None => text,
    }
}

/// Ejecuta una llamada. Las que modifican algo solo se ejecutan si `approve` lo autoriza. Los
/// errores se devuelven como texto para que el modelo pueda corregirse.
pub fn run(
    call: &str,
    mcp: &mut mcp::Hub,
    root: Option<&Path>,
    cancel: &AtomicBool,
    approve: &mut dyn FnMut(&str) -> bool,
) -> String {
    let Ok(value) = serde_json::from_str::<Value>(call) else {
        return "error: la llamada no es un JSON válido".into();
    };
    let args = &value["arguments"];
    let result = match (value["name"].as_str(), root) {
        (Some("calculadora"), _) => match args["expresion"].as_str() {
            Some(expression) => calculate(expression).map(|n| n.to_string()).map_err(String::from),
            None => Err("falta el argumento «expresion»".into()),
        },
        (Some(name), Some(root)) => {
            if agent::needs_approval(name) && !approve(&describe(name, args)) {
                Err("el usuario rechazó la acción; no la repitas".into())
            } else if name.starts_with("mcp__") {
                mcp.call(name, args)
            } else {
                agent::run(name, args, root, cancel)
            }
        }
        _ => Err("herramienta desconocida".into()),
    };
    result.unwrap_or_else(|e| format!("error: {e}"))
}

/// Nombre y argumentos de una llamada.
pub fn call_parts(call: &str) -> (String, Value) {
    let mut value: Value = serde_json::from_str(call).unwrap_or_default();
    (value["name"].as_str().unwrap_or_default().to_string(), value["arguments"].take())
}

/// Lo que se va a hacer, completo, para que el usuario decida.
fn describe(name: &str, args: &Value) -> String {
    let arg = |key: &str| args[key].as_str().unwrap_or_default();
    match name {
        "write_file" => format!("Escribir el archivo {} con este contenido:\n\n{}", arg("path"), arg("content")),
        "edit_file" => format!(
            "Editar el archivo {}.\n\nQuitar:\n{}\n\nPoner:\n{}",
            arg("path"),
            arg("old_text"),
            arg("new_text")
        ),
        "run_command" => format!("Ejecutar este comando de PowerShell:\n\n{}", arg("command")),
        "move_file" => format!("Mover {} a {}", arg("path"), arg("new_path")),
        "delete_file" => format!("Enviar a la papelera: {}", arg("path")),
        "web_search" => format!("Buscar en internet (DuckDuckGo):\n\n{}", arg("query")),
        "fetch_url" => format!("Leer esta página de internet:\n\n{}", arg("url")),
        _ => format!("Usar el conector {name} con estos datos:\n\n{args}"),
    }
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
    fn el_aviso_solo_sale_si_hay_una_accion_de_por_medio() {
        assert!(!involves_action("Say hello in one short sentence. Do not use any tool.", "Hello!"));
        assert!(!involves_action("Hola, ¿qué tal?", "¡Muy bien! ¿En qué puedo ayudarte?"));
        assert!(involves_action("Crea un archivo de notas", "Claro."));
        assert!(involves_action("¿Qué hay en saludo.py?", "Un saludo."));
        assert!(involves_action("sí, hazlo", "Vale."));
        assert!(involves_action("Hola", "He creado la carpeta."));
        assert!(involves_action("Hi", "I've saved it."));
    }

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
        let cancel = AtomicBool::new(false);
        let mut deny = |_: &str| false;
        let mut mcp = mcp::Hub::default();
        assert_eq!(run(call, &mut mcp, None, &cancel, &mut deny), "42");
        let write = r#"{"name": "write_file", "arguments": {"path": "a", "content": "b"}}"#;
        assert!(run(write, &mut mcp, Some(Path::new(".")), &cancel, &mut deny).contains("rechazó"));
        assert_eq!(parse("sin llamadas"), None);
        assert_eq!(parse("<tool_call>\n{\"name\":"), None);
        assert_eq!(visible("Hola <tool_"), 5);
        assert_eq!(visible("a < b"), 5);
        assert!(asks_web("Busca en el internet crates.io") && asks_web("search the web for x"));
        assert!(!asks_web("busca TODO en los archivos"));
        assert!(run("no es json", &mut mcp, None, &cancel, &mut deny).starts_with("error"));
    }
}
