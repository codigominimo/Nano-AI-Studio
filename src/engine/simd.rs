//! Detección de las instrucciones de la CPU y productos escalares de 8 bits para cada nivel.
//!
//! El binario se compila para x86-64 genérico; las rutas AVX2 y AVX-VNNI solo se ejecutan si la
//! CPU donde arranca las admite.

use std::sync::atomic::{AtomicU8, Ordering};

/// Juegos de instrucciones para los que hay kernel, de menor a mayor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    Scalar,
    Ssse3,
    Avx2,
    AvxVnni,
    Avx512Vnni,
}

const ALL: [Isa; 5] = [Isa::Scalar, Isa::Ssse3, Isa::Avx2, Isa::AvxVnni, Isa::Avx512Vnni];

/// Nivel elegido (índice en `ALL`); `UNSET` mientras no se haya calibrado.
static CHOSEN: AtomicU8 = AtomicU8::new(UNSET);
const UNSET: u8 = u8::MAX;

impl Isa {
    /// Si esta CPU (y el sistema operativo) puede ejecutar el nivel.
    fn in_hardware(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            let avx2 = || has!("avx2") && has!("fma") && has!("f16c");
            match self {
                Isa::Scalar => true,
                Isa::Ssse3 => has!("ssse3"),
                Isa::Avx2 => avx2(),
                Isa::AvxVnni => avx2() && has!("avxvnni"),
                Isa::Avx512Vnni => avx2() && has!("avx512vl") && has!("avx512vnni"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self == Isa::Scalar
        }
    }

    fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Ssse3 => "ssse3",
            Isa::Avx2 => "avx2",
            Isa::AvxVnni => "avxvnni",
            Isa::Avx512Vnni => "avx512",
        }
    }

    /// Nivel impuesto con `NANO_AI_STUDIO_CPU=scalar|ssse3|avx2|avxvnni|avx512`, si la CPU lo admite.
    fn forced() -> Option<Isa> {
        let name = std::env::var("NANO_AI_STUDIO_CPU").ok()?;
        ALL.into_iter().find(|i| i.name() == name && i.in_hardware())
    }

    /// Niveles que se pueden usar en esta máquina.
    pub fn supported() -> Vec<Isa> {
        match Isa::forced() {
            Some(isa) if !cfg!(test) => vec![isa],
            _ => ALL.into_iter().filter(|i| i.in_hardware()).collect(),
        }
    }

    /// Nivel en uso: el que ganó la calibración o, antes de ella, el más avanzado.
    pub fn current() -> Isa {
        match ALL.get(CHOSEN.load(Ordering::Relaxed) as usize) {
            Some(&isa) => isa,
            None => Isa::supported().pop().unwrap_or(Isa::Scalar),
        }
    }

    /// Fija el nivel; se ignora si la CPU no lo admite.
    pub fn choose(isa: Isa) {
        if isa.in_hardware() {
            CHOSEN.store(isa as u8, Ordering::Relaxed);
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Isa::Scalar => "genéricas",
            Isa::Ssse3 => "SSSE3",
            Isa::Avx2 => "AVX2",
            Isa::AvxVnni => "AVX2 + AVX-VNNI",
            Isa::Avx512Vnni => "AVX2 + AVX-512 VNNI",
        }
    }
}

/// El más rápido según los tiempos medidos; con menos de un 3 % de diferencia gana el más avanzado.
pub fn fastest(times: &[(Isa, f64)]) -> Option<Isa> {
    let best = times.iter().map(|t| t.1).min_by(f64::total_cmp)?;
    times.iter().filter(|t| t.1 <= best * 1.03).map(|t| t.0).max()
}

/// Ejecuta `f` compilada con AVX2 si la CPU lo admite, para que sus bucles se vectoricen.
pub fn vectorized<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if Isa::current() >= Isa::Avx2 {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        // SAFETY: `current` solo devuelve niveles que la CPU admite.
        return unsafe { avx2(f) };
    }
    f()
}

/// Producto escalar de enteros de 8 bits. Los valores de la entrada están en [-127, 127].
pub trait Dot {
    fn dot32(a: &[i8; 32], b: &[i8; 32]) -> i32;
    fn dot16(a: &[i8; 16], b: &[i8; 16]) -> i32;
}

pub struct Scalar;

impl Dot for Scalar {
    #[inline(always)]
    fn dot32(a: &[i8; 32], b: &[i8; 32]) -> i32 {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }

    #[inline(always)]
    fn dot16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }
}

/// Kernels con intrínsecas. Solo deben usarse desde una función con las mismas
/// `target_feature`, tras comprobar que la CPU admite ese nivel.
///
/// Las instrucciones multiplican un byte sin signo por uno con signo, así que se pasa |a| y se
/// traslada el signo de `a` a `b`.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Dot;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn sum256(v: __m256i) -> i32 {
        unsafe { sum128(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))) }
    }

    #[inline(always)]
    unsafe fn sum128(v: __m128i) -> i32 {
        unsafe {
            let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
            let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01));
            _mm_cvtsi128_si32(v)
        }
    }

    pub struct Avx2;

    impl Dot for Avx2 {
        #[inline(always)]
        fn dot32(a: &[i8; 32], b: &[i8; 32]) -> i32 {
            // SAFETY: punteros a 32 bytes válidos; la CPU se comprobó antes de elegir `Avx2`.
            unsafe {
                let a = _mm256_loadu_si256(a.as_ptr().cast());
                let b = _mm256_loadu_si256(b.as_ptr().cast());
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
                sum256(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
            }
        }

        #[inline(always)]
        fn dot16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
            Self::dot16_128(a, b)
        }
    }

    /// SSSE3 (CPU sin AVX2): las mismas operaciones con registros de 16 bytes.
    pub struct Ssse3;

    impl Dot for Ssse3 {
        #[inline(always)]
        fn dot32(a: &[i8; 32], b: &[i8; 32]) -> i32 {
            let (a, b) = (a.as_chunks::<16>().0, b.as_chunks::<16>().0);
            Self::dot16(&a[0], &b[0]) + Self::dot16(&a[1], &b[1])
        }

        #[inline(always)]
        fn dot16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
            Avx2::dot16_128(a, b)
        }
    }

    impl Avx2 {
        /// La ruta de 128 bits solo necesita SSSE3, así que la comparten ambos niveles.
        #[inline(always)]
        fn dot16_128(a: &[i8; 16], b: &[i8; 16]) -> i32 {
            // SAFETY: punteros a 16 bytes válidos; quien llama comprobó SSSE3 o superior.
            unsafe {
                let a = _mm_loadu_si128(a.as_ptr().cast());
                let b = _mm_loadu_si128(b.as_ptr().cast());
                let pairs = _mm_maddubs_epi16(_mm_abs_epi8(a), _mm_sign_epi8(b, a));
                sum128(_mm_madd_epi16(pairs, _mm_set1_epi16(1)))
            }
        }
    }

    /// AVX-512 VNNI con registros de 32 bytes, para CPU que no tienen la variante AVX-VNNI.
    pub struct Avx512;

    impl Dot for Avx512 {
        #[inline(always)]
        fn dot32(a: &[i8; 32], b: &[i8; 32]) -> i32 {
            // SAFETY: punteros a 32 bytes válidos; la CPU se comprobó antes de elegir `Avx512`.
            unsafe {
                let a = _mm256_loadu_si256(a.as_ptr().cast());
                let b = _mm256_loadu_si256(b.as_ptr().cast());
                let zero = _mm256_setzero_si256();
                sum256(_mm256_dpbusd_epi32(zero, _mm256_abs_epi8(a), _mm256_sign_epi8(b, a)))
            }
        }

        #[inline(always)]
        fn dot16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
            // SAFETY: como en `dot32`, con 16 bytes.
            unsafe {
                let a = _mm_loadu_si128(a.as_ptr().cast());
                let b = _mm_loadu_si128(b.as_ptr().cast());
                let zero = _mm_setzero_si128();
                sum128(_mm_dpbusd_epi32(zero, _mm_abs_epi8(a), _mm_sign_epi8(b, a)))
            }
        }
    }

    /// AVX-VNNI hace en una instrucción la multiplicación y la acumulación en 32 bits.
    pub struct Vnni;

    impl Dot for Vnni {
        #[inline(always)]
        fn dot32(a: &[i8; 32], b: &[i8; 32]) -> i32 {
            // SAFETY: punteros a 32 bytes válidos; la CPU se comprobó antes de elegir `Vnni`.
            unsafe {
                let a = _mm256_loadu_si256(a.as_ptr().cast());
                let b = _mm256_loadu_si256(b.as_ptr().cast());
                let zero = _mm256_setzero_si256();
                sum256(_mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(a), _mm256_sign_epi8(b, a)))
            }
        }

        #[inline(always)]
        fn dot16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
            // SAFETY: como en `dot32`, con 16 bytes.
            unsafe {
                let a = _mm_loadu_si128(a.as_ptr().cast());
                let b = _mm_loadu_si128(b.as_ptr().cast());
                let zero = _mm_setzero_si128();
                sum128(_mm_dpbusd_avx_epi32(zero, _mm_abs_epi8(a), _mm_sign_epi8(b, a)))
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, Avx512, Ssse3, Vnni};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gana_el_mas_rapido_y_en_empate_el_mas_avanzado() {
        assert_eq!(fastest(&[(Isa::Avx2, 1.0), (Isa::AvxVnni, 1.02)]), Some(Isa::AvxVnni));
        assert_eq!(fastest(&[(Isa::Avx2, 1.0), (Isa::AvxVnni, 1.2)]), Some(Isa::Avx2));
        assert_eq!(fastest(&[]), None);
    }

    /// Cada kernel debe dar exactamente lo mismo que el genérico, también en los extremos.
    #[test]
    fn los_kernels_coinciden_con_el_generico() {
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as i8
        };
        for round in 0..2000 {
            // Los pesos pueden llegar a -128; la entrada cuantizada, no.
            let a: [i8; 32] = std::array::from_fn(|_| if round == 0 { -128 } else { next() });
            let b: [i8; 32] = std::array::from_fn(|_| if round == 0 { 127 } else { next().max(-127) });
            let (a16, b16) = (a.first_chunk().unwrap(), b.first_chunk().unwrap());
            let want = (Scalar::dot32(&a, &b), Scalar::dot16(a16, b16));
            for isa in Isa::supported() {
                #[cfg(target_arch = "x86_64")]
                let got = match isa {
                    Isa::Scalar => want,
                    Isa::Ssse3 => (Ssse3::dot32(&a, &b), Ssse3::dot16(a16, b16)),
                    Isa::Avx2 => (Avx2::dot32(&a, &b), Avx2::dot16(a16, b16)),
                    Isa::AvxVnni => (Vnni::dot32(&a, &b), Vnni::dot16(a16, b16)),
                    Isa::Avx512Vnni => (Avx512::dot32(&a, &b), Avx512::dot16(a16, b16)),
                };
                #[cfg(not(target_arch = "x86_64"))]
                let got = want;
                assert_eq!(got, want, "{isa:?}");
            }
        }
    }
}
