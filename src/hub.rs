//! Búsqueda y descarga de modelos GGUF en Hugging Face.

use crate::engine::gguf::split_names;
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

const HOST: &str = "https://huggingface.co";

#[derive(Debug, Clone, Deserialize)]
pub struct Repo {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RepoFile {
    pub path: String,
    #[serde(default)]
    pub size: u64,
    #[serde(rename = "type", default)]
    kind: String,
}

fn agent() -> Result<ureq::Agent> {
    let tls = native_tls::TlsConnector::new()?;
    Ok(ureq::AgentBuilder::new()
        .tls_connector(Arc::new(tls))
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(60))
        .user_agent("nano-ai-studio")
        .build())
}

/// Petición GET; usa `HF_TOKEN` si está definido (para repositorios con acceso restringido).
fn get(url: &str) -> Result<ureq::Request> {
    let mut request = agent()?.get(url);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    Ok(request)
}

fn check_repo(repo: &str) -> Result<()> {
    let ok = repo.split('/').count() <= 2
        && repo
            .split('/')
            .all(|p| !p.is_empty() && p != ".." && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)));
    if !ok {
        bail!("repositorio no válido: {repo}");
    }
    Ok(())
}

pub fn search(query: &str) -> Result<Vec<Repo>> {
    let response = get(&format!("{HOST}/api/models"))?
        .query("search", query)
        .query("filter", "gguf")
        .query("sort", "downloads")
        .query("limit", "30")
        .call()
        .context("no se pudo consultar Hugging Face")?;
    Ok(response.into_json()?)
}

/// Archivos `.gguf` de un repositorio, sin proyectores. Los modelos partidos salen una vez, con
/// el nombre de su primera parte y el tamaño de todas.
pub fn files(repo: &str) -> Result<Vec<RepoFile>> {
    check_repo(repo)?;
    let response = get(&format!("{HOST}/api/models/{repo}/tree/main?recursive=true"))?
        .call()
        .context("no se pudo listar el repositorio")?;
    let mut files: Vec<RepoFile> = response.into_json()?;
    files.retain(|f| {
        let name = f.path.to_lowercase();
        f.kind == "file"
            && name.ends_with(".gguf")
            && !name.contains("mmproj")
    });
    let sizes: Vec<(String, u64)> = files.iter().map(|f| (f.path.clone(), f.size)).collect();
    files.retain_mut(|f| {
        let Some(parts) = split_names(&f.path) else { return true };
        f.size = sizes.iter().filter(|s| parts.contains(&s.0)).map(|s| s.1).sum();
        f.path == parts[0]
    });
    files.sort_by_key(|f| f.size);
    Ok(files)
}

/// Ruta local de un archivo remoto; solo se conserva el nombre para no salir de `dir`.
pub fn local_path(dir: &Path, remote: &str) -> Result<PathBuf> {
    let name = remote.rsplit(['/', '\\']).next().unwrap_or_default();
    if name.is_empty() || name.starts_with('.') || name.contains(':') {
        bail!("nombre de archivo no válido: {remote}");
    }
    Ok(dir.join(name))
}

/// Descarga con reanudación; de un modelo partido baja todas las partes y devuelve la primera.
/// `progress(bytes, total)` se llama unas cuantas veces por segundo, por cada parte.
pub fn download(
    repo: &str,
    file: &str,
    dir: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf> {
    let parts = split_names(file).unwrap_or_else(|| vec![file.to_string()]);
    let mut first = None;
    for part in &parts {
        let path = download_file(repo, part, dir, cancel, &mut progress)?;
        first.get_or_insert(path);
    }
    first.context("sin archivos que descargar")
}

fn download_file(
    repo: &str,
    file: &str,
    dir: &Path,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(u64, Option<u64>),
) -> Result<PathBuf> {
    check_repo(repo)?;
    let target = local_path(dir, file)?;
    if target.exists() {
        return Ok(target);
    }
    let part = target.with_extension("gguf.part");
    let have = fs::metadata(&part).map_or(0, |m| m.len());

    let encoded: String = file
        .bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'/' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect();
    let mut request = get(&format!("{HOST}/{repo}/resolve/main/{encoded}"))?;
    if have > 0 {
        request = request.set("Range", &format!("bytes={have}-"));
    }
    let response = request.call().map_err(|e| match e {
        ureq::Error::Status(401 | 403, _) => {
            anyhow!("acceso restringido: define la variable HF_TOKEN con un token con permiso")
        }
        e => e.into(),
    })?;
    // 206 = el servidor respeta el rango; 200 = hay que empezar de cero.
    let resumed = response.status() == 206;
    let start = if resumed { have } else { 0 };
    let total = response
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .map(|n| n + start);

    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)?;
    let mut reader = response.into_reader();
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = start;
    let mut last = Instant::now();
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("descarga cancelada (se puede reanudar)");
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if last.elapsed() > Duration::from_millis(150) {
            progress(done, total);
            last = Instant::now();
        }
    }
    if total.is_some_and(|t| t != done) {
        bail!("descarga incompleta ({done} bytes): vuelve a intentarlo para reanudar");
    }
    drop(out);
    fs::rename(&part, &target)?;
    Ok(target)
}
