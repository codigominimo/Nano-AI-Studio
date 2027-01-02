//! Matrices (cuantizadas o no) y producto matriz-vector.
//!
//! Los formatos cuantizados se decodifican bloque a bloque a enteros de 8 bits y el producto
//! escalar se hace contra la activación cuantizada a Q8, igual que hace ggml.

use anyhow::{bail, Result};
use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use std::{
    borrow::Cow,
    cell::Cell,
    fs::File,
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

#[cfg(target_arch = "x86_64")]
use super::kquant;
use super::{
    simd::{self, Dot, Isa},
    system,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
}

impl DType {
    pub fn from_ggml(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            30 => Self::BF16,
            _ => return None,
        })
    }

    /// (elementos por bloque, bytes por bloque)
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 | Self::IQ4NL => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }
}

/// Producto escalar en f32 con acumuladores independientes para que el compilador lo vectorice.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[inline]
fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32()
}

#[inline]
fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

/// Vector de entrada cuantizado en bloques de 32 valores con una escala por bloque.
pub struct Q8 {
    pub(super) data: Vec<i8>,
    pub(super) scale: Vec<f32>,
    pub(super) sum: Vec<i32>,
}

impl Q8 {
    /// `shared`: valores que comparten escala (32 en los formatos simples, 256 en los K, como
    /// en ggml: así su producto se acumula en enteros durante todo el superbloque). Las escalas
    /// y sumas se guardan siempre por cada 32.
    pub fn new(x: &[f32], shared: usize) -> Self {
        let blocks = x.len().div_ceil(32);
        let mut q = Q8 { data: vec![0; blocks * 32], scale: vec![0.0; blocks], sum: vec![0; blocks] };
        for (g, group) in x.chunks(shared).enumerate() {
            let max = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if max == 0.0 {
                continue;
            }
            let inv = 127.0 / max;
            for (b, chunk) in group.chunks(32).enumerate() {
                let b = g * shared / 32 + b;
                q.scale[b] = max / 127.0;
                for (i, v) in chunk.iter().enumerate() {
                    let n = (v * inv).round() as i8;
                    q.data[b * 32 + i] = n;
                    q.sum[b] += n as i32;
                }
            }
        }
        q
    }
}

/// `N` valores a partir de `at` como array.
#[inline(always)]
fn chunk<const N: usize>(v: &[i8], at: usize) -> &[i8; N] {
    v[at..].first_chunk().expect("bloque incompleto")
}

/// Bloque de 32 como enteros, con su escala y su mínimo: valor = d·entero + min.
#[inline(always)]
fn ints(ty: DType, w: &[u8]) -> ([i8; 32], f32, f32) {
    let mut v = [0i8; 32];
    let (mut d, mut min) = (f16_at(w, 0), 0.0);
    // `high` aporta el quinto bit en los formatos Q5.
    let mut nibbles = |at: usize, high: u32, f: fn(u8) -> i8| {
        for i in 0..16 {
            v[i] = f((w[at + i] & 0x0F) | ((((high >> i) & 1) as u8) << 4));
            v[16 + i] = f((w[at + i] >> 4) | ((((high >> (i + 16)) & 1) as u8) << 4));
        }
    };
    let word = |at: usize| u32::from_le_bytes([w[at], w[at + 1], w[at + 2], w[at + 3]]);
    match ty {
        DType::Q4_0 => nibbles(2, 0, |x| x as i8 - 8),
        DType::IQ4NL => nibbles(2, 0, |x| IQ4[x as usize]),
        DType::Q4_1 => {
            min = f16_at(w, 1);
            nibbles(4, 0, |x| x as i8);
        }
        DType::Q5_0 => nibbles(6, word(2), |x| x as i8 - 16),
        DType::Q5_1 => {
            min = f16_at(w, 1);
            nibbles(8, word(4), |x| x as i8);
        }
        DType::Q8_0 => {
            d = f16_at(w, 0);
            for i in 0..32 {
                v[i] = w[2 + i] as i8;
            }
        }
        _ => unreachable!("no es un formato de bloques simples"),
    }
    (v, d, min)
}

/// Superbloque K (256 valores) decodificado: valores cuantizados y, por cada subbloque,
/// su escala entera y su mínimo ya multiplicado.
struct KBlock {
    values: [i8; 256],
    scales: [i32; 16],
    mins: [i32; 16],
    d: f32,
    dmin: f32,
    /// Elementos por subbloque: 16 (Q2K, Q3K, Q4K) o 32 en formatos con 8 escalas.
    sub: usize,
}

impl KBlock {
    #[inline(always)]
    fn empty(sub: usize) -> Self {
        Self { values: [0; 256], scales: [0; 16], mins: [0; 16], d: 0.0, dmin: 0.0, sub }
    }

    #[inline(always)]
    fn decode(ty: DType, w: &[u8]) -> Self {
        match ty {
            DType::Q4K => {
                let mut k = Self::empty(32);
                k.d = f16_at(w, 0);
                k.dmin = f16_at(w, 1);
                let s = &w[4..16];
                for j in 0..4 {
                    k.scales[j] = (s[j] & 63) as i32;
                    k.mins[j] = (s[j + 4] & 63) as i32;
                    k.scales[j + 4] = ((s[j + 8] & 0x0F) | ((s[j] >> 6) << 4)) as i32;
                    k.mins[j + 4] = ((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4)) as i32;
                }
                let q = &w[16..144];
                for g in 0..4 {
                    for l in 0..32 {
                        let byte = q[g * 32 + l];
                        k.values[g * 64 + l] = (byte & 0x0F) as i8;
                        k.values[g * 64 + 32 + l] = (byte >> 4) as i8;
                    }
                }
                k
            }
            DType::Q5K => {
                let mut k = Self::empty(32);
                k.d = f16_at(w, 0);
                k.dmin = f16_at(w, 1);
                let s = &w[4..16];
                for j in 0..4 {
                    k.scales[j] = (s[j] & 63) as i32;
                    k.mins[j] = (s[j + 4] & 63) as i32;
                    k.scales[j + 4] = ((s[j + 8] & 0x0F) | ((s[j] >> 6) << 4)) as i32;
                    k.mins[j + 4] = ((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4)) as i32;
                }
                let high = &w[16..48];
                let low = &w[48..176];
                for g in 0..4 {
                    for l in 0..32 {
                        let byte = low[g * 32 + l];
                        let h0 = (high[l] >> (2 * g)) & 1;
                        let h1 = (high[l] >> (2 * g + 1)) & 1;
                        k.values[g * 64 + l] = ((byte & 0x0F) + (h0 << 4)) as i8;
                        k.values[g * 64 + 32 + l] = ((byte >> 4) + (h1 << 4)) as i8;
                    }
                }
                k
            }
            DType::Q6K => {
                let mut k = Self::empty(16);
                let low = &w[0..128];
                let high = &w[128..192];
                for j in 0..16 {
                    k.scales[j] = w[192 + j] as i8 as i32;
                }
                k.d = f16_at(&w[208..210], 0);
                for g in 0..2 {
                    for l in 0..32 {
                        let h = high[g * 32 + l];
                        let base = g * 128 + l;
                        k.values[base] = ((low[g * 64 + l] & 0x0F) | ((h & 3) << 4)) as i8 - 32;
                        k.values[base + 32] =
                            ((low[g * 64 + 32 + l] & 0x0F) | (((h >> 2) & 3) << 4)) as i8 - 32;
                        k.values[base + 64] =
                            ((low[g * 64 + l] >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
                        k.values[base + 96] =
                            ((low[g * 64 + 32 + l] >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
                    }
                }
                k
            }
            DType::Q3K => {
                let mut k = Self::empty(16);
                let word = |i: usize| u32::from_le_bytes(w[96 + 4 * i..100 + 4 * i].try_into().unwrap());
                let (a, b, c) = (word(0), word(1), word(2));
                let t = [
                    (a & 0x0F0F_0F0F) | ((c & 0x0303_0303) << 4),
                    (b & 0x0F0F_0F0F) | ((c & 0x0C0C_0C0C) << 2),
                    ((a >> 4) & 0x0F0F_0F0F) | (c & 0x3030_3030),
                    ((b >> 4) & 0x0F0F_0F0F) | ((c & 0xC0C0_C0C0) >> 2),
                ];
                let mut packed = [0u8; 16];
                for i in 0..4 {
                    packed[4 * i..4 * i + 4].copy_from_slice(&t[i].to_le_bytes());
                }
                for j in 0..16 {
                    k.scales[j] = packed[j] as i8 as i32 - 32;
                }
                k.d = f16_at(&w[108..110], 0);
                let high = &w[0..32];
                let low = &w[32..96];
                let mut mask = 1u8;
                for g in 0..2 {
                    for (n, shift) in [0, 2, 4, 6].into_iter().enumerate() {
                        for l in 0..32 {
                            let sub = if high[l] & mask != 0 { 0 } else { 4 };
                            k.values[g * 128 + n * 32 + l] =
                                ((low[g * 32 + l] >> shift) & 3) as i8 - sub;
                        }
                        mask = mask.rotate_left(1);
                    }
                }
                k
            }
            DType::Q2K => {
                let mut k = Self::empty(16);
                k.d = f16_at(&w[80..84], 0);
                k.dmin = f16_at(&w[80..84], 1);
                for j in 0..16 {
                    k.scales[j] = (w[j] & 0x0F) as i32;
                    k.mins[j] = (w[j] >> 4) as i32;
                }
                let q = &w[16..80];
                for g in 0..2 {
                    for (n, shift) in [0, 2, 4, 6].into_iter().enumerate() {
                        for l in 0..32 {
                            k.values[g * 128 + n * 32 + l] = ((q[g * 32 + l] >> shift) & 3) as i8;
                        }
                    }
                }
                k
            }
            _ => unreachable!("no es un formato K"),
        }
    }

    /// Producto contra 256 valores de entrada (8 bloques Q8).
    #[inline(always)]
    fn dot<D: Dot>(&self, q: &[i8], qsum: &[i32], qscale: &[f32]) -> f32 {
        let mut out = 0.0;
        for b in 0..8 {
            let mut main = 0i32;
            let mut min = 0i32;
            let base = b * 32;
            if self.sub == 32 {
                main = D::dot32(chunk(&self.values, base), chunk(q, base)) * self.scales[b];
                min = self.mins[b] * qsum[b];
            } else {
                for half in 0..2 {
                    let o = base + half * 16;
                    let s = b * 2 + half;
                    main += D::dot16(chunk(&self.values, o), chunk(q, o)) * self.scales[s];
                    if self.mins[s] != 0 {
                        let sum: i32 = q[o..o + 16].iter().map(|&v| v as i32).sum();
                        min += self.mins[s] * sum;
                    }
                }
            }
            out += qscale[b] * (self.d * main as f32 - self.dmin * min as f32);
        }
        out
    }

    fn dequantize(&self, out: &mut [f32]) {
        for (i, v) in out.iter_mut().enumerate() {
            let s = i / self.sub;
            *v = self.d * self.scales[s] as f32 * self.values[i] as f32
                - self.dmin * self.mins[s] as f32;
        }
    }
}

/// Niveles no lineales de IQ4_NL.
const IQ4: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// El archivo del modelo, accesible mapeado en memoria o leyendo del disco.
pub struct Weights {
    pub map: Mmap,
    file: File,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: el archivo se abre solo para lectura; no se modifica mientras el modelo está cargado.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Self { map, file })
    }
}

/// Lee `buf.len()` bytes a partir de `offset` sin mover un cursor compartido entre hilos.
fn read_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Bytes que se leen de una vez de un tensor que está en disco.
const DISK_BLOCK: usize = 4 << 20;

thread_local! {
    /// Búfer de lectura reutilizado: reservar uno nuevo en cada bloque cuesta más que leerlo.
    static DISK_BUFFER: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

pub struct Tensor {
    weights: Arc<Weights>,
    offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    row_bytes: usize,
    /// Las primeras filas se usan desde memoria; las demás se leen del disco cada vez.
    resident: AtomicUsize,
}

impl Tensor {
    pub fn new(
        weights: Arc<Weights>,
        offset: usize,
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Result<Self> {
        let (n, bytes) = dtype.block();
        if cols % n != 0 {
            bail!("columnas ({cols}) no múltiplo del bloque {n}");
        }
        let row_bytes = cols / n * bytes;
        let end = rows.checked_mul(row_bytes).and_then(|s| s.checked_add(offset));
        if end.is_none_or(|e| e > weights.map.len()) {
            bail!("datos fuera del archivo (¿descarga incompleta?)");
        }
        let resident = AtomicUsize::new(0);
        Ok(Self { weights, offset, rows, cols, dtype, row_bytes, resident })
    }

    pub fn byte_len(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// Deja en memoria ese porcentaje de filas y devuelve al sistema las páginas del resto.
    pub fn set_share(&self, percent: u8) {
        let keep = (self.rows * percent.min(100) as usize).div_ceil(100);
        self.resident.store(keep, Ordering::Relaxed);
        if keep < self.rows {
            let start = self.offset + keep * self.row_bytes;
            system::release_pages(&self.weights.map[start..self.offset + self.byte_len()]);
        }
    }

    fn mapped(&self, first: usize, count: usize) -> &[u8] {
        let start = self.offset + first * self.row_bytes;
        &self.weights.map[start..start + count * self.row_bytes]
    }

    fn read(&self, first: usize, buf: &mut [u8]) {
        let start = self.offset + first * self.row_bytes;
        // El tamaño se comprobó al cargar: solo falla si el disco falla o el archivo cambia.
        read_at(&self.weights.file, buf, start as u64).expect("no se pudo leer el modelo del disco");
    }

    /// Bytes de la fila `i`.
    fn row_data(&self, i: usize) -> Cow<'_, [u8]> {
        if i < self.resident.load(Ordering::Relaxed) {
            Cow::Borrowed(self.mapped(i, 1))
        } else {
            let mut buf = vec![0; self.row_bytes];
            self.read(i, &mut buf);
            Cow::Owned(buf)
        }
    }

    /// Decodifica la fila `i` a f32.
    pub fn row(&self, i: usize, out: &mut [f32]) {
        self.decode_row(&self.row_data(i), out);
    }

    fn decode_row(&self, data: &[u8], out: &mut [f32]) {
        let (n, bytes) = self.dtype.block();
        match self.dtype {
            DType::F32 => out.iter_mut().enumerate().for_each(|(j, v)| *v = f32_at(data, j)),
            DType::F16 => out.iter_mut().enumerate().for_each(|(j, v)| *v = f16_at(data, j)),
            DType::BF16 => out.iter_mut().enumerate().for_each(|(j, v)| {
                *v = half::bf16::from_le_bytes([data[2 * j], data[2 * j + 1]]).to_f32()
            }),
            DType::Q2K | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K => {
                for (w, o) in data.chunks_exact(bytes).zip(out.chunks_mut(n)) {
                    KBlock::decode(self.dtype, w).dequantize(o);
                }
            }
            _ => {
                for (w, o) in data.chunks_exact(bytes).zip(out.chunks_mut(n)) {
                    let (v, d, min) = ints(self.dtype, w);
                    o.iter_mut().zip(v).for_each(|(o, v)| *o = d * v as f32 + min);
                }
            }
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        for (i, chunk) in out.chunks_mut(self.cols).enumerate() {
            self.row(i, chunk);
        }
        out
    }

    #[inline(always)]
    fn dot_small<D: Dot>(
        &self,
        data: &[u8],
        q: &[Q8],
        out: &mut [f32],
        decode: impl Fn(&[u8]) -> ([i8; 32], f32, f32),
    ) {
        for (b, w) in data.chunks_exact(self.dtype.block().1).enumerate() {
            let (v, d, min) = decode(w);
            for (o, q) in out.iter_mut().zip(q) {
                let dot = D::dot32(&v, chunk(&q.data, b * 32));
                *o += q.scale[b] * (d * dot as f32 + min * q.sum[b] as f32);
            }
        }
    }

    /// Producto de una fila contra cada vector del lote; `out[t]` corresponde al vector `t`.
    #[inline(always)]
    fn dot_row<D: Dot>(&self, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32]) {
        let bytes = self.dtype.block().1;
        out.fill(0.0);
        match self.dtype {
            DType::Q4_0 => self.dot_small::<D>(data, q, out, |w| ints(DType::Q4_0, w)),
            DType::Q4_1 => self.dot_small::<D>(data, q, out, |w| ints(DType::Q4_1, w)),
            DType::Q5_0 => self.dot_small::<D>(data, q, out, |w| ints(DType::Q5_0, w)),
            DType::Q5_1 => self.dot_small::<D>(data, q, out, |w| ints(DType::Q5_1, w)),
            DType::Q8_0 => self.dot_small::<D>(data, q, out, |w| ints(DType::Q8_0, w)),
            DType::IQ4NL => self.dot_small::<D>(data, q, out, |w| ints(DType::IQ4NL, w)),
            DType::Q2K | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K => {
                for (b, w) in data.chunks_exact(bytes).enumerate() {
                    let k = KBlock::decode(self.dtype, w);
                    for (o, q) in out.iter_mut().zip(q) {
                        *o += k.dot::<D>(
                            &q.data[b * 256..(b + 1) * 256],
                            &q.sum[b * 8..(b + 1) * 8],
                            &q.scale[b * 8..(b + 1) * 8],
                        );
                    }
                }
            }
            _ => {
                let mut row = vec![0.0; self.cols];
                self.decode_row(data, &mut row);
                for (o, x) in out.iter_mut().zip(x.chunks_exact(self.cols)) {
                    *o = dot_f32(&row, x);
                }
            }
        }
    }

    /// Filas contiguas de `data` contra el lote, con el kernel `D`.
    #[inline(always)]
    fn rows_with<D: Dot>(&self, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        for (row, out) in data.chunks_exact(self.row_bytes).zip(out.chunks_mut(n)) {
            self.dot_row::<D>(row, x, q, out);
        }
    }

    /// Kernel AVX2 de los formatos K más usados; `false` si este tensor no lo tiene.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn rows_k(&self, data: &[u8], q: &[Q8], out: &mut [f32], n: usize) -> bool {
        if kquant::block_bytes(self.dtype).is_none() {
            return false;
        }
        for (row, out) in data.chunks_exact(self.row_bytes).zip(out.chunks_mut(n)) {
            kquant::dot_row(self.dtype, row, q, out);
        }
        true
    }

    // Cada nivel necesita su propia función: así todo lo que se inserta en ella, incluida la
    // decodificación de bloques, se compila con esas instrucciones.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn rows_avx2(&self, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        self.rows_with::<simd::Avx2>(data, x, q, out, n);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    unsafe fn rows_vnni(&self, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        self.rows_with::<simd::Vnni>(data, x, q, out, n);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn rows_ssse3(&self, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        self.rows_with::<simd::Ssse3>(data, x, q, out, n);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avx512vl,avx512vnni")]
    unsafe fn rows_avx512(&self, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        self.rows_with::<simd::Avx512>(data, x, q, out, n);
    }

    fn dot_rows(&self, isa: Isa, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        match isa {
            // SAFETY: `isa` procede de `Isa::supported` o `Isa::current`.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni if unsafe { self.rows_k(data, q, out, n) } => {}
            // SAFETY: como arriba.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { self.rows_avx2(data, x, q, out, n) },
            #[cfg(target_arch = "x86_64")]
            Isa::Ssse3 => unsafe { self.rows_ssse3(data, x, q, out, n) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512Vnni => unsafe { self.rows_avx512(data, x, q, out, n) },
            #[cfg(target_arch = "x86_64")]
            Isa::AvxVnni => unsafe { self.rows_vnni(data, x, q, out, n) },
            _ => self.rows_with::<simd::Scalar>(data, x, q, out, n),
        }
    }

    /// Reparte entre hilos las filas contiguas de `data`.
    fn dot_block(&self, isa: Isa, data: &[u8], x: &[f32], q: &[Q8], out: &mut [f32], n: usize) {
        // Trozos grandes para que el coste de reparto entre hilos sea despreciable.
        let chunk = (out.len() / n / (rayon::current_num_threads() * 4)).max(8);
        out.par_chunks_mut(chunk * n)
            .zip(data.par_chunks(chunk * self.row_bytes))
            .for_each(|(out, data)| self.dot_rows(isa, data, x, q, out, n));
    }

    /// `salida[t] = M · x[t]` para un lote de `n` vectores contiguos.
    pub fn matmul(&self, x: &[f32], n: usize) -> Vec<f32> {
        self.matmul_with(Isa::current(), x, n)
    }

    pub(super) fn matmul_with(&self, isa: Isa, x: &[f32], n: usize) -> Vec<f32> {
        self.product(isa, 0, self.rows, x, n)
    }

    /// Como `matmul`, pero solo con las `count` filas a partir de `first`.
    pub fn matmul_rows(&self, first: usize, count: usize, x: &[f32], n: usize) -> Vec<f32> {
        assert!(first + count <= self.rows, "filas fuera del tensor");
        self.product(Isa::current(), first, count, x, n)
    }

    fn product(&self, isa: Isa, first: usize, rows: usize, x: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.cols * n, "dimensiones incompatibles");
        let integer = !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16);
        let q: Vec<Q8> = if integer {
            let shared = if self.dtype.block().0 == 256 { 256 } else { 32 };
            x.chunks_exact(self.cols).map(|x| Q8::new(x, shared)).collect()
        } else {
            Vec::new()
        };
        let mut by_row = vec![0.0; rows * n];
        let resident = self.resident.load(Ordering::Relaxed).saturating_sub(first).min(rows);
        let (held, on_disk) = by_row.split_at_mut(resident * n);
        if resident > 0 {
            self.dot_block(isa, self.mapped(first, resident), x, &q, held, n);
        }
        // El resto se lee del disco por bloques grandes, con una sola lectura cada vez (muchas
        // lecturas pequeñas en paralelo se estorban entre sí), y se calcula en paralelo.
        let block = (DISK_BLOCK / self.row_bytes).max(1);
        let mut buffer = DISK_BUFFER.take();
        for (b, part) in on_disk.chunks_mut(block * n).enumerate() {
            buffer.resize(part.len() / n * self.row_bytes, 0);
            self.read(first + resident + b * block, &mut buffer);
            self.dot_block(isa, &buffer, x, &q, part, n);
        }
        DISK_BUFFER.set(buffer);
        if n == 1 {
            return by_row;
        }
        let mut out = vec![0.0; rows * n];
        for r in 0..rows {
            for t in 0..n {
                out[t * rows + r] = by_row[r * n + t];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// El producto cuantizado debe coincidir con descuantizar la fila y multiplicar en f32.
    #[test]
    fn matmul_coincide_con_descuantizar() {
        use DType::*;
        let cols = 512;
        for ty in [F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K, IQ4NL] {
            let (n, bytes) = ty.block();
            let mut map = vec![0u8; 3 * cols / n * bytes];
            // Bytes pseudoaleatorios con las escalas f16 pequeñas y finitas.
            let mut s = 7u32;
            for b in map.iter_mut() {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = (s >> 24) as u8;
            }
            for w in map.chunks_exact_mut(bytes) {
                let offsets: &[usize] = match ty {
                    F32 => {
                        w.copy_from_slice(&0.5f32.to_le_bytes());
                        &[]
                    }
                    F16 | Q4_0 | Q5_0 | Q8_0 | IQ4NL => &[0],
                    Q4_1 | Q5_1 | Q4K | Q5K => &[0, 2],
                    Q2K => &[80, 82],
                    Q3K => &[108],
                    Q6K => &[208],
                    BF16 => &[],
                };
                for &at in offsets {
                    w[at..at + 2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                }
            }
            let path = std::env::temp_dir().join(format!("nano-ai-studio-{ty:?}-{}", std::process::id()));
            std::fs::write(&path, &map).unwrap();
            let t = Tensor::new(Arc::new(Weights::open(&path).unwrap()), 0, 3, cols, ty).unwrap();
            let x: Vec<f32> = (0..cols * 2).map(|i| (i as f32 * 0.37).sin()).collect();
            // Todo en disco, parte en cada sitio y todo en memoria deben dar lo mismo.
            let got = t.matmul(&x, 2);
            for percent in [0, 50, 100] {
                t.set_share(percent);
                for isa in Isa::supported() {
                    // Los kernels K suman en otro orden: se admite el redondeo de f32.
                    let other = t.matmul_with(isa, &x, 2);
                    let close = got.iter().zip(&other).all(|(a, b)| (a - b).abs() <= 1e-5 * a.abs().max(100.0));
                    assert!(close, "{ty:?} con {isa:?} al {percent} %: {got:?} != {other:?}");
                }
            }
            let mut row = vec![0.0; cols];
            for r in 0..3 {
                t.row(r, &mut row);
                let magnitude: f32 = row.iter().map(|v| v.abs()).sum();
                for v in 0..2 {
                    let want = dot_f32(&row, &x[v * cols..(v + 1) * cols]);
                    let diff = (got[v * 3 + r] - want).abs();
                    assert!(diff <= 0.01 * magnitude + 1e-3, "{ty:?}: {} != {want}", got[v * 3 + r]);
                }
            }
            drop(t);
            std::fs::remove_file(path).unwrap();
        }
    }
}
