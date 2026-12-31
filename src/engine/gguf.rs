//! Lector del formato GGUF (versiones 2 y 3). Los tensores se leen directamente del mmap.

use anyhow::{anyhow, bail, Context, Result};
use std::{collections::HashMap, path::Path, sync::Arc};

use super::tensor::{DType, Tensor, Weights};

#[derive(Debug, Clone)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

/// Nombres de todas las partes de un GGUF partido, a partir del nombre de cualquiera de ellas
/// (`modelo-00001-of-00002.gguf`). `None` si el nombre no sigue ese patrón.
pub fn split_names(name: &str) -> Option<Vec<String>> {
    let stem = name.strip_suffix(".gguf")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(index) || !digits(total) {
        return None;
    }
    let count: u32 = total.parse().ok().filter(|&c| (1..=999).contains(&c))?;
    Some((1..=count).map(|i| format!("{prefix}-{i:05}-of-{total}.gguf")).collect())
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    tensors: HashMap<String, TensorInfo>,
}

struct TensorInfo {
    /// Archivo (o parte) en el que están sus datos.
    weights: Arc<Weights>,
    dims: Vec<usize>,
    dtype: DType,
    offset: usize,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let end = end.ok_or_else(|| anyhow!("archivo GGUF truncado"))?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.bytes(N)?.try_into()?)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U64(self.array::<1>()?[0] as u64),
            1 => Value::I64(self.array::<1>()?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.array()?) as u64),
            3 => Value::I64(i16::from_le_bytes(self.array()?) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(i32::from_le_bytes(self.array()?) as i64),
            6 => Value::F64(f32::from_le_bytes(self.array()?) as f64),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    bail!("arrays GGUF demasiado anidados");
                }
                let inner = self.u32()?;
                let n = self.u64()? as usize;
                // Cada elemento ocupa al menos un byte: acota la reserva ante archivos corruptos.
                let mut items = Vec::with_capacity(n.min(self.data.len() - self.pos));
                for _ in 0..n {
                    items.push(self.value(inner, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            other => bail!("tipo de metadato GGUF desconocido: {other}"),
        })
    }
}

impl Gguf {
    /// Abre el modelo; si está partido (`…-00001-of-0000N.gguf`), también el resto de partes.
    pub fn open(path: &Path) -> Result<Self> {
        let mut model = Self::open_one(path)?;
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if model.uint("split.count").unwrap_or(1) > 1 {
            let Some(parts) = split_names(name).filter(|p| p[0] == name) else {
                bail!("abre la primera parte del modelo (…-00001-of-0000N.gguf)");
            };
            for part in &parts[1..] {
                let more = Self::open_one(&path.with_file_name(part))
                    .with_context(|| format!("falta o está dañada la parte {part}"))?;
                model.tensors.extend(more.tensors);
            }
        }
        Ok(model)
    }

    fn open_one(path: &Path) -> Result<Self> {
        let weights = Weights::open(path).with_context(|| format!("no se pudo abrir {}", path.display()))?;
        let weights = Arc::new(weights);
        let mut r = Reader { data: &weights.map, pos: 0 };
        if r.bytes(4)? != b"GGUF" {
            bail!("no es un archivo GGUF");
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("versión GGUF {version} no soportada");
        }
        let n_tensors = r.u64()?;
        let n_meta = r.u64()?;
        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = r.string()?;
            let ty = r.u32()?;
            meta.insert(key, r.value(ty, 0)?);
        }
        let mut infos = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                bail!("tensor {name} con {n_dims} dimensiones");
            }
            let dims = (0..n_dims)
                .map(|_| r.u64().map(|d| d as usize))
                .collect::<Result<Vec<_>>>()?;
            let ty = r.u32()?;
            let offset = r.u64()? as usize;
            infos.push((name, dims, ty, offset));
        }
        let align = match meta.get("general.alignment") {
            Some(Value::U64(a)) if *a > 0 => *a as usize,
            _ => 32,
        };
        let data_start = r.pos.div_ceil(align) * align;
        let tensors = infos
            .into_iter()
            .map(|(name, dims, ty, offset)| {
                let dtype = DType::from_ggml(ty)
                    .ok_or_else(|| anyhow!("cuantización no soportada (tipo ggml {ty}) en {name}"))?;
                let info = TensorInfo { weights: weights.clone(), dims, dtype, offset: data_start + offset };
                Ok((name, info))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        Ok(Self { meta, tensors })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Tensor como matriz `rows x cols` (en GGUF `dims[0]` es el número de columnas). Empieza
    /// en disco: `Tensor::set_share` decide cuánto pasa a memoria.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("falta el tensor {name}"))?;
        let cols = *info.dims.first().unwrap_or(&1);
        let rows: usize = info.dims.iter().skip(1).product();
        Tensor::new(info.weights.clone(), info.offset, rows, cols, info.dtype)
            .with_context(|| format!("tensor {name}"))
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        match self.meta.get(key) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub fn uint(&self, key: &str) -> Option<u64> {
        match self.meta.get(key)? {
            Value::U64(v) => Some(*v),
            Value::I64(v) => u64::try_from(*v).ok(),
            Value::Array(a) => match a.first()? {
                Value::U64(v) => Some(*v),
                Value::I64(v) => u64::try_from(*v).ok(),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn float(&self, key: &str) -> Option<f32> {
        match self.meta.get(key)? {
            Value::F64(v) => Some(*v as f32),
            Value::U64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.meta.get(key) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    pub fn array(&self, key: &str) -> Option<&[Value]> {
        match self.meta.get(key) {
            Some(Value::Array(a)) => Some(a),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_names;

    #[test]
    fn reconoce_las_partes_de_un_modelo_partido() {
        let parts = split_names("a/b-Q4-00002-of-00002.gguf").unwrap();
        assert_eq!(parts, ["a/b-Q4-00001-of-00002.gguf", "a/b-Q4-00002-of-00002.gguf"]);
        assert!(split_names("modelo-Q4_K_M.gguf").is_none());
        assert!(split_names("x-1-of-2.gguf").is_none());
    }
}
