//! Conectores MCP por entrada y salida estándar. Los declara el usuario en `mcp.json`, en la
//! carpeta de datos de la aplicación (nunca el proyecto: arrancan programas en el equipo).

use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{channel, Receiver},
    time::{Duration, Instant},
};

/// Un servidor puede tardar en arrancar la primera vez (descargas de `npx`, por ejemplo).
const TIMEOUT: Duration = Duration::from_secs(60);
/// Cada herramienta ocupa contexto: con más, un modelo pequeño no cabe.
const MAX_TOOLS: usize = 20;

struct Server {
    name: String,
    child: Child,
    input: ChildStdin,
    lines: Receiver<String>,
    id: u64,
}

impl Server {
    fn start(name: &str, config: &Value) -> Result<Self, String> {
        let command = config["command"].as_str().ok_or("falta «command»")?;
        let mut process = Command::new(command);
        process
            .args(config["args"].as_array().into_iter().flatten().filter_map(Value::as_str))
            .env_remove("HF_TOKEN")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (key, value) in config["env"].as_object().into_iter().flatten() {
            process.env(key, value.as_str().unwrap_or_default());
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            process.creation_flags(0x0800_0000);
        }
        let mut child = process.spawn().map_err(|e| e.to_string())?;
        let (input, output) = (child.stdin.take(), child.stdout.take());
        let (Some(input), Some(output)) = (input, output) else { return Err("sin canales".into()) };
        let (send, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let mut server = Self { name: name.into(), child, input, lines, id: 0 };
        server.request(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "nano-ai-studio", "version": env!("CARGO_PKG_VERSION")}}),
        )?;
        server.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        Ok(server)
    }

    fn send(&mut self, message: Value) -> Result<(), String> {
        writeln!(self.input, "{message}").and_then(|_| self.input.flush()).map_err(|e| e.to_string())
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        self.id += 1;
        let id = self.id;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let start = Instant::now();
        loop {
            let left = TIMEOUT.saturating_sub(start.elapsed());
            let line = self.lines.recv_timeout(left).map_err(|_| "el conector no responde")?;
            let Ok(mut reply) = serde_json::from_str::<Value>(&line) else { continue };
            // Se saltan las notificaciones y peticiones del servidor.
            if reply["id"].as_u64() != Some(id) || reply.get("method").is_some() {
                continue;
            }
            return match reply["error"]["message"].as_str() {
                Some(error) => Err(error.into()),
                None => Ok(reply["result"].take()),
            };
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
pub struct Hub {
    servers: Vec<Server>,
    /// Declaraciones para el prompt, una por línea, cada una precedida de un salto.
    pub prompt: String,
    /// Conectores que no han arrancado, para avisar al modelo.
    pub errors: Vec<String>,
}

impl Hub {
    /// Arranca los servidores de `mcp.json`. Sin archivo no hay ninguno.
    pub fn load(path: &Path) -> Self {
        let mut hub = Self::default();
        let Ok(text) = std::fs::read_to_string(path) else { return hub };
        let Ok(config) = serde_json::from_str::<Value>(&text) else {
            hub.errors.push("mcp.json no es un JSON válido".into());
            return hub;
        };
        let mut count = 0;
        for (name, config) in config["mcpServers"].as_object().into_iter().flatten() {
            let listed = Server::start(name, config)
                .and_then(|mut server| Ok((server.request("tools/list", json!({}))?, server)));
            match listed {
                Ok((list, server)) => {
                    for tool in list["tools"].as_array().into_iter().flatten().take(MAX_TOOLS - count) {
                        count += 1;
                        let function = json!({"type": "function", "function": {
                            "name": format!("mcp__{name}__{}", tool["name"].as_str().unwrap_or_default()),
                            "description": tool["description"].as_str().unwrap_or_default(),
                            "parameters": tool["inputSchema"],
                        }});
                        hub.prompt.push('\n');
                        hub.prompt.push_str(&function.to_string());
                    }
                    hub.servers.push(server);
                }
                Err(e) => hub.errors.push(format!("{name}: {e}")),
            }
        }
        hub
    }

    /// Ejecuta `mcp__servidor__herramienta`.
    pub fn call(&mut self, name: &str, args: &Value) -> Result<String, String> {
        let (server, tool) =
            name.strip_prefix("mcp__").and_then(|n| n.split_once("__")).ok_or("herramienta desconocida")?;
        let server = self.servers.iter_mut().find(|s| s.name == server).ok_or("conector desconocido")?;
        let result = server.request("tools/call", json!({"name": tool, "arguments": args}))?;
        let text: Vec<&str> =
            result["content"].as_array().into_iter().flatten().filter_map(|c| c["text"].as_str()).collect();
        let text = super::agent::truncate(text.join("\n"));
        if result["isError"].as_bool() == Some(true) {
            Err(text)
        } else {
            Ok(text)
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn habla_con_un_conector() {
        // Servidor mínimo: contesta en orden a `initialize`, `tools/list` y `tools/call`.
        const SERVER: &str = r#"
function reply($r) { [Console]::Out.WriteLine('{"jsonrpc":"2.0",' + $r + '}') }
$null = [Console]::In.ReadLine(); reply '"id":1,"result":{}'
$null = [Console]::In.ReadLine(); $null = [Console]::In.ReadLine()
reply '"id":2,"result":{"tools":[{"name":"eco","inputSchema":{"type":"object"}}]}'
$null = [Console]::In.ReadLine(); reply '"id":3,"result":{"content":[{"type":"text","text":"hola"}]}'
"#;
        let path = std::env::temp_dir().join(format!("nano-ai-studio-mcp-{}.json", std::process::id()));
        let config = json!({"mcpServers": {"prueba": {"command": "powershell", "args": ["-NoProfile", "-Command", SERVER]}}});
        std::fs::write(&path, config.to_string()).unwrap();
        let mut hub = Hub::load(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(hub.errors.is_empty(), "{:?}", hub.errors);
        assert!(hub.prompt.contains("mcp__prueba__eco"));
        assert_eq!(hub.call("mcp__prueba__eco", &json!({})).unwrap(), "hola");
    }
}