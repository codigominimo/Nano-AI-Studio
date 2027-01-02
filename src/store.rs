//! Ajustes, chats y modelos guardados en `%LOCALAPPDATA%\nano-ai-studio`.

use crate::engine::gguf::split_names;
use anyhow::{bail, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::engine::{model::Memory, Message};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub n_ctx: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    /// -1 = semilla aleatoria.
    pub seed: i64,
    pub threads: usize,
    pub thinking: bool,
    /// Ofrecer herramientas al modelo, si las admite.
    pub tools: bool,
    /// Carpeta sobre la que actúan las herramientas de archivos y comandos.
    pub workspace: Option<PathBuf>,
    pub system_prompt: String,
}

impl Default for Settings {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        Self {
            n_ctx: 4096,
            max_tokens: 512,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.1,
            seed: -1,
            threads: cpus,
            thinking: false,
            tools: false,
            workspace: None,
            system_prompt: "Eres un asistente útil. Responde en el idioma del usuario.".into(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Chat {
    pub id: u64,
    pub title: String,
    pub messages: Vec<Message>,
    pub settings: Settings,
    /// Si ya se eligió entre conversar y trabajar en un proyecto.
    pub chosen: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Ajustes con los que nacen los chats nuevos.
    pub defaults: Settings,
    /// Cuánto del modelo se mantiene en memoria al cargarlo.
    pub memory: Memory,
    /// Último modelo cargado.
    pub last_model: Option<PathBuf>,
    /// Modelos abiertos desde fuera de la carpeta de modelos.
    pub external: Vec<PathBuf>,
}

pub struct Store {
    root: PathBuf,
}

fn read<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Escritura atómica: un cierre a mitad no deja el JSON truncado.
fn write<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec(value)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}

impl Store {
    pub fn open() -> Result<Self> {
        let base = std::env::var_os("NANO_AI_STUDIO_HOME").map(PathBuf::from).unwrap_or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .or_else(|| std::env::var_os("HOME"))
                .map(PathBuf::from)
                .unwrap_or_else(|| ".".into())
                .join("nano-ai-studio")
        });
        let store = Self { root: base };
        fs::create_dir_all(store.models_dir())?;
        fs::create_dir_all(store.root.join("chats"))?;
        Ok(store)
    }

    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    /// Conectores MCP declarados por el usuario.
    pub fn mcp_config(&self) -> PathBuf {
        self.root.join("mcp.json")
    }

    pub fn config(&self) -> Config {
        read(&self.root.join("config.json")).unwrap_or_default()
    }

    pub fn save_config(&self, config: &Config) -> Result<()> {
        write(&self.root.join("config.json"), config)
    }

    fn chat_path(&self, id: u64) -> PathBuf {
        self.root.join("chats").join(format!("{id}.json"))
    }

    /// Chats guardados, del más reciente al más antiguo.
    pub fn chats(&self) -> Vec<Chat> {
        let mut chats: Vec<Chat> = fs::read_dir(self.root.join("chats"))
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| read(&e.path()))
            .collect();
        chats.sort_by_key(|c| std::cmp::Reverse(c.id));
        chats
    }

    pub fn save_chat(&self, chat: &Chat) -> Result<()> {
        write(&self.chat_path(chat.id), chat)
    }

    pub fn delete_chat(&self, id: u64) -> Result<()> {
        fs::remove_file(self.chat_path(id))?;
        Ok(())
    }

    /// Archivos `.gguf` descargados y descargas a medias (`.part`), que también ocupan disco.
    pub fn local_models(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = fs::read_dir(self.models_dir())
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("gguf") || x == "part")
            })
            .collect();
        out.sort();
        // Un modelo partido se lista una sola vez, por su primera parte.
        let all = out.clone();
        out.retain(|p| {
            let parts = p.file_name().and_then(|n| n.to_str()).and_then(split_names);
            parts.is_none_or(|parts| {
                let first = p.with_file_name(&parts[0]);
                *p == first || !all.contains(&first)
            })
        });
        out
    }

    /// Borra un archivo de la carpeta de modelos; nunca toca archivos de fuera de ella.
    pub fn delete_model(&self, path: &Path) -> Result<()> {
        if path.parent() != Some(&self.models_dir()) {
            bail!("{} no está en la carpeta de modelos", path.display());
        }
        fs::remove_file(path).with_context(|| format!("no se pudo eliminar {}", path.display()))?;
        // De un modelo partido se borran también las demás partes, completas o a medias.
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        for part in split_names(name).unwrap_or_default() {
            let part = path.with_file_name(part);
            for file in [part.with_extension("gguf.part"), part] {
                if file.exists() {
                    fs::remove_file(&file).with_context(|| format!("no se pudo eliminar {}", file.display()))?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_elimina_dentro_de_la_carpeta_de_modelos() {
        let root = std::env::temp_dir().join(format!("nano-ai-studio-test-{}", std::process::id()));
        let store = Store { root: root.clone() };
        fs::create_dir_all(store.models_dir()).unwrap();
        let inside = store.models_dir().join("a.gguf");
        let outside = root.join("b.gguf");
        fs::write(&inside, "x").unwrap();
        fs::write(&outside, "x").unwrap();
        assert!(store.delete_model(&outside).is_err());
        assert!(store.delete_model(&store.models_dir().join("..").join("b.gguf")).is_err());
        store.delete_model(&inside).unwrap();
        assert!(!inside.exists() && outside.exists());
        // Un modelo partido: se lista una vez y se borra entero, sin tocar otros.
        let part = |i: u32| store.models_dir().join(format!("m-{i:05}-of-00002.gguf"));
        let other = store.models_dir().join("otro.gguf");
        for file in [part(1), part(2), other.clone()] {
            fs::write(file, b"x").unwrap();
        }
        assert_eq!(store.local_models(), [part(1), other.clone()]);
        store.delete_model(&part(1)).unwrap();
        assert!(!part(1).exists() && !part(2).exists() && other.exists());
        fs::remove_dir_all(root).unwrap();
    }
}
