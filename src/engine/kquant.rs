//! Producto fila-vector de los formatos Q4_K, Q5_K y Q6_K con AVX2, sin pasar por memoria: los
//! pesos se decodifican a registros, se acumula en coma flotante y solo se suma al final de la fila.
//!
//! Los pesos se tratan como bytes sin signo (0..63), así que se multiplican directamente por la
//! entrada Q8 con `maddubs` sin que llegue a saturar.

use std::arch::x86_64::*;

use super::tensor::{DType, Q8};

/// Bytes de un superbloque de 256 valores, o `None` si el formato no tiene kernel aquí.
pub fn block_bytes(ty: DType) -> Option<usize> {
    match ty {
        DType::Q4K => Some(144),
        DType::Q5K => Some(176),
        DType::Q6K => Some(210),
        _ => None,
    }
}

/// Superbloque listo para multiplicar: 8 registros con 32 pesos cada uno y sus escalas.
struct Block {
    weights: [__m256i; 8],
    /// Escala de cada mitad de 16 valores de cada registro.
    scales: [__m256i; 8],
    mins: [i32; 8],
    d: f32,
    dmin: f32,
    /// Lo que hay que restar a cada peso (solo Q6_K, cuyos valores son con signo).
    offset: i8,
}

#[inline(always)]
fn half(bytes: &[u8]) -> f32 {
    half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline(always)]
unsafe fn load(bytes: &[u8]) -> __m256i {
    let bytes: &[u8; 32] = bytes.first_chunk().expect("bloque incompleto");
    // SAFETY: apunta a 32 bytes válidos.
    unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode(ty: DType, w: &[u8]) -> Block {
    let zero = _mm256_setzero_si256();
    let mut block =
        Block { weights: [zero; 8], scales: [zero; 8], mins: [0; 8], d: 0.0, dmin: 0.0, offset: 0 };
    let nibble = _mm256_set1_epi8(0x0F);
    if ty == DType::Q6K {
        let (low, high) = (&w[..128], &w[128..192]);
        let bits = _mm256_set1_epi8(0x30);
        for g in 0..2 {
            // SAFETY: los tres rangos tienen 32 bytes dentro del superbloque.
            let (a, b, h) = unsafe { (load(&low[g * 64..]), load(&low[g * 64 + 32..]), load(&high[g * 32..])) };
            let join = |low: __m256i, high: __m256i| _mm256_or_si256(low, _mm256_and_si256(high, bits));
            block.weights[4 * g] = join(_mm256_and_si256(a, nibble), _mm256_slli_epi16(h, 4));
            block.weights[4 * g + 1] = join(_mm256_and_si256(b, nibble), _mm256_slli_epi16(h, 2));
            block.weights[4 * g + 2] = join(_mm256_and_si256(_mm256_srli_epi16(a, 4), nibble), h);
            block.weights[4 * g + 3] =
                join(_mm256_and_si256(_mm256_srli_epi16(b, 4), nibble), _mm256_srli_epi16(h, 2));
        }
        for (b, scale) in block.scales.iter_mut().enumerate() {
            let value = |i: usize| _mm_set1_epi16(w[192 + i] as i8 as i16);
            *scale = _mm256_set_m128i(value(2 * b + 1), value(2 * b));
        }
        block.d = half(&w[208..210]);
        block.offset = 32;
        return block;
    }

    // Q4_K y Q5_K: la misma cabecera de 12 bytes con 8 escalas y mínimos de 6 bits.
    block.d = half(&w[0..2]);
    block.dmin = half(&w[2..4]);
    let s = &w[4..16];
    for j in 0..4 {
        block.scales[j] = _mm256_set1_epi16((s[j] & 63) as i16);
        block.mins[j] = (s[j + 4] & 63) as i32;
        block.scales[j + 4] = _mm256_set1_epi16(((s[j + 8] & 0x0F) | ((s[j] >> 6) << 4)) as i16);
        block.mins[j + 4] = ((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4)) as i32;
    }
    let (start, fifth) = if ty == DType::Q5K {
        // SAFETY: 32 bytes dentro del superbloque.
        (48, Some(unsafe { load(&w[16..]) }))
    } else {
        (16, None)
    };
    for g in 0..4 {
        // SAFETY: 32 bytes dentro del superbloque.
        let x = unsafe { load(&w[start + g * 32..]) };
        let mut low = _mm256_and_si256(x, nibble);
        let mut high = _mm256_and_si256(_mm256_srli_epi16(x, 4), nibble);
        if let Some(h) = fifth {
            // El quinto bit de cada peso está repartido en 32 bytes comunes a los cuatro grupos.
            let bit = |shift: usize| {
                let shifted = _mm256_srl_epi16(h, _mm_cvtsi32_si128(shift as i32));
                _mm256_slli_epi16(_mm256_and_si256(shifted, _mm256_set1_epi8(1)), 4)
            };
            low = _mm256_or_si256(low, bit(2 * g));
            high = _mm256_or_si256(high, bit(2 * g + 1));
        }
        block.weights[2 * g] = low;
        block.weights[2 * g + 1] = high;
    }
    block
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn sum(v: __m256) -> f32 {
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)))
}

/// Vectores que se procesan a la vez con cada superbloque decodificado.
const GROUP: usize = 8;

/// Q4_K, el formato de casi todos los pesos: cada peso se decodifica justo antes de usarlo,
/// sin guardar el superbloque en memoria.
#[target_feature(enable = "avx2,fma,f16c")]
fn dot_q4(row: &[u8], q: &Q8) -> f32 {
    let nibble = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut mins_total = 0.0f32;
    for (n, w) in row.chunks_exact(144).enumerate() {
        let s: &[u8; 12] = w[4..16].first_chunk().expect("cabecera incompleta");
        // Las 8 escalas y los 8 mínimos de 6 bits, de una vez.
        let mut header = [0u8; 16];
        header[..12].copy_from_slice(s);
        // SAFETY: 16 bytes válidos.
        let h = unsafe { _mm_loadu_si128(header.as_ptr().cast()) };
        let six = _mm_set1_epi8(63);
        let low4 = _mm_set1_epi8(0x0F);
        // Bytes 0..4: escalas 0..4; 4..8: mínimos 0..4; 8..12: parte baja de las otras.
        let first = _mm_and_si128(h, six);
        let top = _mm_and_si128(_mm_srli_epi16(h, 2), _mm_set1_epi8(0x30));
        let rest = _mm_srli_si128(h, 8);
        let scales_hi = _mm_or_si128(_mm_and_si128(rest, low4), top);
        let mins_hi = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16(rest, 4), low4),
            _mm_srli_si128(top, 4),
        );
        let scales = _mm_cvtepu8_epi16(_mm_unpacklo_epi32(first, scales_hi));
        let mins = _mm256_cvtepu8_epi32(_mm_unpacklo_epi32(_mm_srli_si128(first, 4), mins_hi));
        // Cada escala repetida en los 16 carriles de su bloque.
        let pairs_of = _mm256_set_m128i(scales, scales);

        let input: &[i8] = &q.data[n * 256..(n + 1) * 256];
        let (inputs, _) = input.as_chunks::<32>();
        let packed = &w[16..144];
        let mut total = _mm256_setzero_si256();
        macro_rules! group {
            ($g:literal) => {{
                // SAFETY: rangos de 32 bytes dentro del superbloque y de la entrada.
                let (x, a, b) = unsafe {
                    (
                        load(&packed[$g * 32..]),
                        _mm256_loadu_si256(inputs[2 * $g].as_ptr().cast()),
                        _mm256_loadu_si256(inputs[2 * $g + 1].as_ptr().cast()),
                    )
                };
                let low = _mm256_maddubs_epi16(_mm256_and_si256(x, nibble), a);
                let high = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), nibble), b);
                // Escalas `2g` y `2g + 1`: la palabra correspondiente, repetida.
                let pick = |i: i32| _mm256_shuffle_epi8(pairs_of, _mm256_set1_epi16((0x0100 + 0x0202 * i) as i16));
                total = _mm256_add_epi32(total, _mm256_madd_epi16(low, pick(2 * $g)));
                total = _mm256_add_epi32(total, _mm256_madd_epi16(high, pick(2 * $g + 1)));
            }};
        }
        group!(0);
        group!(1);
        group!(2);
        group!(3);
        let scale = q.scale[n * 8];
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(total), _mm256_set1_ps(scale * half(&w[0..2])), acc);
        // SAFETY: 8 enteros de 32 bits.
        let sums = unsafe { _mm256_loadu_si256(q.sum[n * 8..n * 8 + 8].as_ptr().cast()) };
        let product = _mm256_mullo_epi32(mins, sums);
        let pair = _mm_add_epi32(_mm256_castsi256_si128(product), _mm256_extracti128_si256(product, 1));
        let pair = _mm_add_epi32(pair, _mm_shuffle_epi32(pair, 0b01_00_11_10));
        let pair = _mm_add_epi32(pair, _mm_shuffle_epi32(pair, 0b10_11_00_01));
        mins_total += scale * half(&w[2..4]) * _mm_cvtsi128_si32(pair) as f32;
    }
    sum(acc) - mins_total
}

/// `out[t]` = fila · vector `t`. La fila tiene `block_bytes(ty)` bytes por superbloque.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn dot_row(ty: DType, row: &[u8], q: &[Q8], out: &mut [f32]) {
    let Some(bytes) = block_bytes(ty) else { return };
    // Con un solo vector (al generar) sale a cuenta no guardar el superbloque decodificado.
    if let (DType::Q4K, [q], [out]) = (ty, q, &mut *out) {
        *out = dot_q4(row, q);
        return;
    }
    for (q, out) in q.chunks(GROUP).zip(out.chunks_mut(GROUP)) {
        let mut acc = [_mm256_setzero_ps(); GROUP];
        for (n, w) in row.chunks_exact(bytes).enumerate() {
            // SAFETY: esta función ya exige las mismas instrucciones.
            let block = unsafe { decode(ty, w) };
            let offset = _mm256_set1_epi8(block.offset);
            let d = _mm256_set1_ps(block.d);
            // SAFETY: `mins` son 8 enteros de 32 bits.
            let mins = unsafe { _mm256_loadu_si256(block.mins.as_ptr().cast()) };
            let dmin = _mm256_set1_ps(block.dmin);
            for (t, q) in q.iter().enumerate() {
                let input: &[i8] = &q.data[n * 256..(n + 1) * 256];
                let (inputs, _) = input.as_chunks::<32>();
                let scales: &[f32; 8] = q.scale[n * 8..].first_chunk().expect("escalas incompletas");
                let sums: &[i32; 8] = q.sum[n * 8..].first_chunk().expect("sumas incompletas");
                // Los 256 valores comparten escala: se acumulan en enteros.
                let mut total = _mm256_setzero_si256();
                for (b, input) in inputs.iter().enumerate() {
                    // SAFETY: `input` tiene 32 bytes.
                    let x = unsafe { _mm256_loadu_si256(input.as_ptr().cast()) };
                    let mut pairs = _mm256_maddubs_epi16(block.weights[b], x);
                    if block.offset != 0 {
                        pairs = _mm256_sub_epi16(pairs, _mm256_maddubs_epi16(offset, x));
                    }
                    total = _mm256_add_epi32(total, _mm256_madd_epi16(pairs, block.scales[b]));
                }
                let scale = _mm256_mul_ps(_mm256_broadcast_ss(&scales[0]), d);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(total), scale, acc[t]);
                if block.dmin != 0.0 {
                    // Los mínimos de los 8 bloques, de una vez.
                    // SAFETY: arrays de 8 elementos de 32 bits.
                    let (sums, scales) = unsafe {
                        (_mm256_loadu_si256(sums.as_ptr().cast()), _mm256_loadu_ps(scales.as_ptr()))
                    };
                    let product = _mm256_cvtepi32_ps(_mm256_mullo_epi32(mins, sums));
                    acc[t] = _mm256_fnmadd_ps(_mm256_mul_ps(product, scales), dmin, acc[t]);
                }
            }
        }
        for (t, out) in out.iter_mut().enumerate() {
            *out = sum(acc[t]);
        }
    }
}
