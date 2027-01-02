//! Caché en disco de las instrucciones que se repiten al empezar cada chat (sistema y
//! herramientas): procesarlas puede tardar más de un minuto y leerlas, un instante.

use std::{
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

use super::model::Cache;

/// Archivos que se conservan: cada uno ocupa decenas de MB.
const KEEP: usize = 4;

pub struct PrefixCache {
    dir: PathBuf,
    /// Identifica el archivo del modelo: si cambia, las cachés anteriores no valen.
    model: String,
}

impl PrefixCache {
    pub fn new(dir: PathBuf, model: &Path) -> Option<Self> {
        let meta = fs::metadata(model).ok()?;
        let model = format!("{}|{}|{:?}", model.display(), meta.len(), meta.modified().ok()?);
        Some(Self { dir, model })
    }

    /// Lo que debe coincidir byte a byte para reutilizar un archivo.
    fn header(&self, tokens: &[u32]) -> Vec<u8> {
        let mut header = b"NKV1".to_vec();
        header.extend((self.model.len() as u32).to_le_bytes());
        header.extend(self.model.bytes());
        header.extend((tokens.len() as u32).to_le_bytes());
        header.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
        header
    }

    fn path(&self, header: &[u8]) -> PathBuf {
        let mut hasher = DefaultHasher::new();
        header.hash(&mut hasher);
        self.dir.join(format!("{:016x}.kv", hasher.finish()))
    }

    /// Deja en `cache` las posiciones de `tokens`, si estaban guardadas. Si falla, `cache` no
    /// cambia.
    pub fn load(&self, tokens: &[u32], cache: &mut Cache) -> bool {
        let header = self.header(tokens);
        let Ok(file) = fs::File::open(self.path(&header)) else { return false };
        let mut input = BufReader::new(file);
        let mut found = vec![0; header.len()];
        if input.read_exact(&mut found).is_err() || found != header {
            return false;
        }
        cache.read_from(tokens.len(), &mut input).is_ok()
    }

    /// Guarda las primeras `tokens.len()` posiciones de `cache`, si no lo estaban ya. Un fallo
    /// solo significa que la próxima vez habrá que calcularlas.
    pub fn save(&self, tokens: &[u32], cache: &Cache) {
        let header = self.header(tokens);
        let path = self.path(&header);
        if path.exists() || cache.len() < tokens.len() || fs::create_dir_all(&self.dir).is_err() {
            return;
        }
        let tmp = path.with_extension("tmp");
        let write = || -> std::io::Result<()> {
            let mut out = BufWriter::new(fs::File::create(&tmp)?);
            out.write_all(&header)?;
            cache.write_to(tokens.len(), &mut out)?;
            out.flush()
        };
        if write().and_then(|()| fs::rename(&tmp, &path)).is_err() {
            let _ = fs::remove_file(&tmp);
        }
        self.trim();
    }

    /// Borra las cachés más antiguas.
    fn trim(&self) {
        let mut files: Vec<_> = fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "kv"))
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
            .collect();
        files.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, path) in files.into_iter().skip(KEEP) {
            let _ = fs::remove_file(path);
        }
    }
}
