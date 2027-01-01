//! Herramientas de agente sobre una carpeta de trabajo. Las de archivos no salen de ella; los
//! comandos no están aislados, por eso escribir y ejecutar requieren la aprobación del usuario.

use super::web;
use serde_json::Value;
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// Máximo de texto que se devuelve al modelo, para no llenar el contexto.
const MAX_OUTPUT: usize = 6000;
const MAX_FILE: u64 = 1_000_000;
const TIMEOUT: Duration = Duration::from_secs(120);

/// Si la llamada modifica algo y debe aprobarla el usuario.
pub fn needs_approval(name: &str) -> bool {
    matches!(name, "write_file" | "edit_file" | "run_command" | "move_file" | "delete_file" | "fetch_url" | "web_search")
        || name.starts_with("mcp__")
}

pub fn run(name: &str, args: &Value, root: &Path, cancel: &AtomicBool) -> Result<String, String> {
    let arg = |key: &str| args[key].as_str().ok_or_else(|| format!("falta el argumento «{key}»"));
    let optional = |key: &str| args[key].as_str().filter(|s| !s.is_empty()).unwrap_or(".");
    match name {
        // Los modelos pequeños se inventan rutas: si no es una carpeta, se lista la del proyecto.
        "list_files" => match resolve(root, optional("path")) {
            Ok(dir) if dir.is_dir() => list(&dir),
            _ => Ok(format!(
                "(esa carpeta no existe; este es el contenido de la del proyecto)\n{}",
                list(&resolve(root, ".")?)?
            )),
        },
        "read_file" => {
            let path = resolve(root, arg("path")?)?;
            // Pedir «leer» una carpeta, o una ruta inventada hacia ella, equivale a listarla.
            if path.is_dir() || path.file_name() == root.file_name() && !path.exists() {
                return run("list_files", args, root, cancel);
            }
            let text = read(&path)?;
            let first = args["line"].as_u64().unwrap_or(1).max(1) as usize;
            let rest: Vec<&str> = text.lines().skip(first - 1).collect();
            Ok(truncate(rest.join("\n")))
        }
        "search" => search(root, &resolve(root, optional("path"))?, arg("text")?, cancel),
        "write_file" => {
            let (path, content) = (resolve(root, arg("path")?)?, arg("content")?);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(&path, content).map_err(|e| e.to_string())?;
            Ok(format!("escritos {} bytes", content.len()))
        }
        "edit_file" => {
            let path = resolve(root, arg("path")?)?;
            let text = read(&path)?;
            let (mut old, mut new) = (arg("old_text")?.to_string(), arg("new_text")?.to_string());
            // El modelo escribe saltos `\n`; se respetan los del archivo.
            if text.contains("\r\n") && !old.contains("\r\n") {
                (old, new) = (old.replace('\n', "\r\n"), new.replace('\n', "\r\n"));
            }
            match text.matches(&old).count() {
                _ if old.is_empty() => Err("old_text está vacío".into()),
                0 => Err("old_text no aparece en el archivo".into()),
                1 => {
                    fs::write(&path, text.replacen(&old, &new, 1)).map_err(|e| e.to_string())?;
                    Ok("archivo editado".into())
                }
                n => Err(format!("old_text aparece {n} veces: incluye más contexto")),
            }
        }
        "run_command" => command(root, arg("command")?, cancel),
        "find_files" => find(&resolve(root, ".")?, arg("name")?, cancel),
        "move_file" => {
            let (from, to) = (resolve(root, arg("path")?)?, resolve(root, arg("new_path")?)?);
            if from == resolve(root, ".")? {
                return Err("no se puede mover la carpeta del proyecto".into());
            }
            if to.symlink_metadata().is_ok() {
                return Err("el destino ya existe".into());
            }
            if let Some(parent) = to.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::rename(from, to).map_err(|e| e.to_string())?;
            Ok("movido".into())
        }
        "delete_file" => {
            let path = resolve(root, arg("path")?)?;
            if path == resolve(root, ".")? {
                return Err("no se puede borrar la carpeta del proyecto".into());
            }
            if path.symlink_metadata().is_err() {
                return Err("no existe".into());
            }
            recycle(&path)?;
            Ok("enviado a la papelera".into())
        }
        "fetch_url" => web::fetch(arg("url")?).map(truncate),
        "web_search" => web::search(arg("query")?),
        // La lista queda en el historial del chat: el modelo la vuelve a ver en cada ronda.
        "update_plan" => Ok("lista anotada; sigue con la primera tarea pendiente".into()),
        _ => Err("herramienta desconocida".into()),
    }
}

/// Contenido de la raíz de la carpeta, para incluirlo en el prompt.
pub fn overview(root: &Path) -> Option<String> {
    let mut text = list(root).ok()?;
    if let Some((end, _)) = text.char_indices().nth(1500) {
        text.truncate(end);
        text.push_str("\n…");
    }
    Some(text)
}

/// Habilidades del proyecto: archivos `.skills/*.md`, descritos por su primera línea.
pub fn skills(root: &Path) -> String {
    let Ok(dir) = resolve(root, ".skills") else { return String::new() };
    let mut lines: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "md"))
        .filter_map(|e| {
            let text = read(&e.path()).ok()?;
            let about = text.lines().next().unwrap_or_default().trim_start_matches('#').trim();
            let about: String = about.chars().take(120).collect();
            Some(format!(".skills/{}: {about}", e.file_name().to_string_lossy()))
        })
        .collect();
    lines.sort();
    lines.truncate(10);
    lines.join("\n")
}

/// Ruta dentro de `root`. Rechaza rutas absolutas, `..` y enlaces que lleven fuera.
fn resolve(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let outside = || format!("ruta no permitida (debe estar dentro de la carpeta): {relative}");
    // Los modelos a veces dan la ruta completa: vale si empieza por la carpeta.
    let relative = Path::new(relative).strip_prefix(root).ok().and_then(Path::to_str).unwrap_or(relative);
    // "/saludo.py" se entiende desde la raíz de la carpeta.
    let relative = relative.trim_start_matches(['/', '\\']);
    let mut path = root.canonicalize().map_err(|e| format!("carpeta de trabajo: {e}"))?;
    let root = path.clone();
    for part in Path::new(relative).components() {
        match part {
            // `:` abriría un flujo alternativo de NTFS.
            Component::Normal(name) if !name.to_string_lossy().contains(':') => path.push(name),
            Component::CurDir => {}
            _ => return Err(outside()),
        }
    }
    // La parte que ya existe, con los enlaces resueltos, debe seguir dentro.
    let mut existing = path.as_path();
    while existing.symlink_metadata().is_err() {
        existing = existing.parent().ok_or_else(outside)?;
    }
    match existing.canonicalize() {
        Ok(real) if real.starts_with(&root) => Ok(path),
        _ => Err(outside()),
    }
}

fn read(path: &Path) -> Result<String, String> {
    let size = fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_FILE {
        return Err(format!("el archivo es demasiado grande ({size} bytes)"));
    }
    fs::read_to_string(path).map_err(|e| e.to_string())
}

pub fn truncate(mut text: String) -> String {
    if text.len() > MAX_OUTPUT {
        let mut end = MAX_OUTPUT;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push_str("\n[… salida recortada]");
    }
    text
}

fn list(dir: &Path) -> Result<String, String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok())
        .map(|e| {
            let slash = if e.file_type().is_ok_and(|t| t.is_dir()) { "/" } else { "" };
            format!("{}{slash}", e.file_name().to_string_lossy())
        })
        .collect();
    names.sort();
    Ok(if names.is_empty() { "(carpeta vacía)".into() } else { truncate(names.join("\n")) })
}

/// Archivos y carpetas cuyo nombre contiene `pattern`; admite `*`.
fn find(root: &Path, pattern: &str, cancel: &AtomicBool) -> Result<String, String> {
    let pattern = pattern.to_lowercase();
    let pieces: Vec<&str> = pattern.split('*').filter(|p| !p.is_empty()).collect();
    let (mut pending, mut found) = (vec![root.to_path_buf()], Vec::new());
    while let Some(dir) = pending.pop() {
        if cancel.load(Ordering::Relaxed) || found.len() >= 100 {
            break;
        }
        for entry in fs::read_dir(&dir).into_iter().flatten().filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().to_lowercase();
            let mut rest = name.as_str();
            let matches = pieces.iter().all(|piece| {
                rest.split_once(piece).map(|(_, after)| rest = after).is_some()
            });
            let path = entry.path();
            if matches && found.len() < 100 {
                found.push(path.strip_prefix(root).unwrap_or(&path).display().to_string());
            }
            // `file_type` no sigue enlaces.
            if entry.file_type().is_ok_and(|t| t.is_dir()) && ![".git", "target", "node_modules"].contains(&name.as_str()) {
                pending.push(path);
            }
        }
    }
    found.sort();
    Ok(if found.is_empty() { "sin coincidencias".into() } else { truncate(found.join("\n")) })
}

/// Envía a la papelera de Windows.
#[cfg(windows)]
fn recycle(path: &Path) -> Result<(), String> {
    #[repr(C)]
    struct FileOp {
        window: usize,
        func: u32,
        from: *const u16,
        to: *const u16,
        flags: u16,
        aborted: i32,
        mappings: usize,
        title: *const u16,
    }
    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHFileOperationW(op: *mut FileOp) -> i32;
    }
    // La API no admite el prefijo `\\?\` y pide la lista terminada en dos ceros.
    let text = path.display().to_string();
    let from: Vec<u16> = text.strip_prefix(r"\\?\").unwrap_or(&text).encode_utf16().chain([0, 0]).collect();
    const DELETE: u32 = 3;
    // Deshacer, sin confirmación ni ventanas; si no cabe en la papelera, Windows pregunta.
    const FLAGS: u16 = 0x40 | 0x10 | 0x4 | 0x400 | 0x4000;
    let mut op = FileOp {
        window: 0,
        func: DELETE,
        from: from.as_ptr(),
        to: std::ptr::null(),
        flags: FLAGS,
        aborted: 0,
        mappings: 0,
        title: std::ptr::null(),
    };
    // SAFETY: la estructura sigue el formato de Windows x64 y `from` vive durante la llamada.
    let code = unsafe { SHFileOperationW(&mut op) };
    if code == 0 && op.aborted == 0 { Ok(()) } else { Err(format!("no se pudo borrar (código {code})")) }
}

#[cfg(not(windows))]
fn recycle(_: &Path) -> Result<(), String> {
    Err("borrar solo está disponible en Windows".into())
}

/// Líneas que contienen `text`, sin distinguir mayúsculas. No sigue enlaces.
fn search(root: &Path, start: &Path, text: &str, cancel: &AtomicBool) -> Result<String, String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let needle = text.to_lowercase();
    let (mut pending, mut found) = (vec![start.to_path_buf()], Vec::new());
    while let Some(path) = pending.pop() {
        if cancel.load(Ordering::Relaxed) || found.len() >= 50 {
            break;
        }
        let Ok(meta) = path.symlink_metadata() else { continue };
        if meta.is_dir() {
            let skip = path.file_name().is_some_and(|n| n == ".git" || n == "target" || n == "node_modules");
            if !skip || path == start {
                pending.extend(fs::read_dir(&path).into_iter().flatten().filter_map(|e| e.ok().map(|e| e.path())));
            }
        } else if meta.is_file() && meta.len() <= MAX_FILE {
            let Ok(content) = fs::read_to_string(&path) else { continue };
            let name = path.strip_prefix(&root).unwrap_or(&path).display();
            for (i, line) in content.lines().enumerate() {
                if line.to_lowercase().contains(&needle) && found.len() < 50 {
                    found.push(format!("{name}:{}: {}", i + 1, line.trim()));
                }
            }
        }
    }
    Ok(if found.is_empty() { "sin coincidencias".into() } else { truncate(found.join("\n")) })
}

/// Ejecuta un comando de PowerShell en la carpeta de trabajo, con límite de tiempo.
fn command(root: &Path, line: &str, cancel: &AtomicBool) -> Result<String, String> {
    let id = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
    // La salida va a un archivo: así un proceso hijo que siga vivo no bloquea la lectura.
    let log = std::env::temp_dir().join(format!("nano-ai-studio-cmd-{}-{id}.log", std::process::id()));
    let out = fs::File::create(&log).map_err(|e| e.to_string())?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    let mut process = Command::new("powershell");
    process
        .args(["-NoProfile", "-NonInteractive", "-Command"])
        .arg(format!("[Console]::OutputEncoding = [Text.Encoding]::UTF8; {line}"))
        .current_dir(root)
        .env_remove("HF_TOKEN")
        .stdin(Stdio::null())
        .stdout(out)
        .stderr(err);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        process.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = process.spawn().map_err(|e| e.to_string())?;
    let start = Instant::now();
    let end = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break format!("código de salida {}", status.code().unwrap_or(-1));
        }
        let cancelled = cancel.load(Ordering::Relaxed);
        if cancelled || start.elapsed() > TIMEOUT {
            kill_tree(&mut child);
            break if cancelled { "cancelado".into() } else { "detenido por superar el tiempo".into() };
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut bytes = Vec::new();
    if let Ok(file) = fs::File::open(&log) {
        let _ = file.take(64 * 1024).read_to_end(&mut bytes);
    }
    let _ = fs::remove_file(&log);
    Ok(format!("{}\n[{end}]", truncate(String::from_utf8_lossy(&bytes).trim().to_string())))
}

/// Termina el comando y los procesos que haya lanzado.
fn kill_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &child.id().to_string()])
            .creation_flags(0x0800_0000)
            .output();
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trabaja_dentro_de_la_carpeta_y_no_sale_de_ella() {
        let root = std::env::temp_dir().join(format!("nano-ai-studio-agent-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let cancel = AtomicBool::new(false);
        let call = |name: &str, args: Value| run(name, &args, &root, &cancel);
        call("write_file", json!({"path": "sub/a.txt", "content": "uno\r\ndos\r\n"})).unwrap();
        call("edit_file", json!({"path": "sub/a.txt", "old_text": "uno\ndos", "new_text": "Tres\ncuatro"})).unwrap();
        assert_eq!(call("read_file", json!({"path": "sub/a.txt", "line": 2})).unwrap(), "cuatro");
        assert_eq!(call("list_files", json!({})).unwrap(), "sub/");
        assert!(call("search", json!({"text": "tres"})).unwrap().ends_with("a.txt:1: Tres"));
        for (name, path) in [("list_files", "/Users/x/proyecto"), ("read_file", "sub")] {
            assert!(call(name, json!({"path": path})).is_ok(), "{name} {path}");
        }
        assert!(call("list_files", json!({"path": "C:\\Windows"})).unwrap().ends_with("sub/"));
        for path in ["../fuera.txt", "sub/../../fuera.txt", "C:\\Windows\\win.ini", "a.txt:x"] {
            assert!(call("write_file", json!({"path": path, "content": "x"})).is_err(), "{path}");
        }
        assert_eq!(call("read_file", json!({"path": "/sub/a.txt", "line": 2})).unwrap(), "cuatro");
        if cfg!(windows) {
            let out = call("run_command", json!({"command": "Write-Output hola"})).unwrap();
            assert!(out.starts_with("hola") && out.ends_with("[código de salida 0]"), "{out}");
        }
        assert_eq!(call("find_files", json!({"name": "*.TXT"})).unwrap().replace('\\', "/"), "sub/a.txt");
        call("move_file", json!({"path": "sub/a.txt", "new_path": "b.txt"})).unwrap();
        assert!(call("delete_file", json!({"path": "."})).is_err());
        assert!(call("delete_file", json!({"path": "../x"})).is_err());
        if cfg!(windows) {
            call("delete_file", json!({"path": "b.txt"})).unwrap();
            assert!(!root.join("b.txt").exists());
        }
        fs::remove_dir_all(root).unwrap();
    }
}
