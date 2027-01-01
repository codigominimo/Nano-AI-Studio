//! Valora el equipo y dice qué modelos conocidos le convienen. Son estimaciones a partir de la
//! RAM, los núcleos, las instrucciones de la CPU y el disco libre, no una medición.

use std::path::Path;

use super::{simd::Isa, system};

const GB: u64 = 1_000_000_000;
/// RAM que se deja para Windows y otros programas, y la que ocupan contexto y aplicación.
const SYSTEM_RAM: u64 = 3_500_000_000;
const OVERHEAD: u64 = 1_200_000_000;

pub struct Candidate {
    pub name: &'static str,
    pub repo: &'static str,
    /// Archivo Q4_K_M; de un modelo partido, la primera parte.
    pub file: &'static str,
    pub size: u64,
    pub about: &'static str,
}

macro_rules! candidate {
    ($name:literal, $repo:literal, $file:literal, $size:literal, $about:literal) => {
        Candidate { name: $name, repo: $repo, file: $file, size: $size, about: $about }
    };
}

/// De menor a mayor. Tamaños publicados en Hugging Face.
pub const MODELS: &[Candidate] = &[
    candidate!("Qwen2.5 0.5B", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf", 491_400_032, "Para probar; se equivoca mucho."),
    candidate!("Qwen2.5 1.5B", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1_117_320_736, "Conversación sencilla."),
    candidate!("Qwen2.5 3B", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf", 2_104_932_768, "Buen equilibrio para el día a día."),
    candidate!("Qwen3 4B", "Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", 2_497_280_256, "Más reciente; puede razonar."),
    candidate!("Qwen2.5 7B", "Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", 4_683_073_632, "Bastante más capaz."),
    candidate!("Qwen3 8B", "Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", 5_027_783_488, "Más capaz y puede razonar."),
    candidate!("Qwen2.5 14B", "Qwen/Qwen2.5-14B-Instruct-GGUF", "qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf", 8_988_110_976, "El más capaz de la lista."),
];

#[derive(Debug, Clone, Copy)]
pub struct Machine {
    pub ram: u64,
    pub free_ram: u64,
    pub cores: usize,
    pub isa: Isa,
    /// Espacio libre donde se descargan los modelos.
    pub disk: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Speed {
    Fast,
    Fine,
    Slow,
    VerySlow,
    /// No cabe en la memoria.
    TooBig,
}

impl Speed {
    pub fn label(self) -> &'static str {
        match self {
            Speed::Fast => "rápido",
            Speed::Fine => "velocidad aceptable",
            Speed::Slow => "lento",
            Speed::VerySlow => "muy lento",
            Speed::TooBig => "no cabe en tu memoria",
        }
    }
}

impl Machine {
    pub fn detect(models_dir: &Path) -> Option<Self> {
        let (ram, free_ram) = system::memory()?;
        // Los hilos lógicos suelen ser el doble que los núcleos.
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get().div_ceil(2));
        Some(Self { ram, free_ram, cores, isa: Isa::current(), disk: system::disk_free(models_dir) })
    }

    pub fn speed(&self, size: u64) -> Speed {
        if size + OVERHEAD > self.ram.saturating_sub(SYSTEM_RAM) {
            return Speed::TooBig;
        }
        // Referencia: 4 núcleos con AVX2. La memoria limita la ganancia de tener muchos más.
        let mut power = (self.cores as f64 / 4.0).clamp(0.25, 2.0);
        if self.isa < Isa::Avx2 {
            power *= 0.4;
        }
        match size as f64 / power / GB as f64 {
            x if x <= 1.2 => Speed::Fast,
            x if x <= 2.6 => Speed::Fine,
            x if x <= 5.5 => Speed::Slow,
            _ => Speed::VerySlow,
        }
    }

    /// El modelo más grande que todavía responde con soltura.
    pub fn best(&self) -> Option<&'static Candidate> {
        let fits = |m: &&Candidate| self.speed(m.size) <= Speed::Fine;
        MODELS.iter().rev().find(fits).or_else(|| MODELS.first().filter(|m| self.speed(m.size) < Speed::TooBig))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recomienda_segun_el_equipo() {
        let mut machine = Machine { ram: 14 * GB, free_ram: 5 * GB, cores: 4, isa: Isa::Avx2, disk: None };
        assert_eq!(machine.best().unwrap().name, "Qwen3 4B");
        assert_eq!(machine.speed(9 * GB), Speed::VerySlow);
        machine.ram = 8 * GB;
        assert_eq!(machine.speed(5 * GB), Speed::TooBig);
        machine.isa = Isa::Scalar;
        assert_eq!(machine.best().unwrap().name, "Qwen2.5 0.5B");
        machine.ram = 4 * GB;
        assert!(machine.best().is_none());
    }
}
