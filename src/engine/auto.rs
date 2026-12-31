//! Memoria automática: cuántas partes del modelo conviene tener en memoria en cada momento.

use std::time::{Duration, Instant};

use super::system::{Load, Probe};

const GIB: u64 = 1 << 30;
/// Hasta este porcentaje de CPU ajena no se limita la memoria; a partir de ahí, cada
/// `CPU_PER_STEP` puntos de más quitan un escalón (con 10 escalones: 10 %), hasta 0.
const CPU_FREE: usize = 50;
const CPU_PER_STEP: usize = 5;
/// Para recuperar memoria la CPU debe bajar este margen por debajo del escalón.
const MARGIN: f32 = 0.10;
const INTERVAL: Duration = Duration::from_secs(1);
/// Tras liberar se espera antes de volver a ocupar, para no oscilar.
const COOLDOWN: Duration = Duration::from_secs(10);

/// RAM libre por debajo de la cual se libera, y por encima de la cual se puede ocupar.
fn limits(total: u64) -> (u64, u64) {
    ((GIB * 3 / 2).max(total / 100 * 10), (2 * GIB).max(total / 100 * 15))
}

/// Máximo de partes que permite la carga de CPU ajena.
fn ceiling(parts: usize, other_cpu: f32) -> usize {
    let percent = (other_cpu * 100.0).round() as usize;
    parts.saturating_sub(percent.saturating_sub(CPU_FREE).div_ceil(CPU_PER_STEP))
}

/// Cuántas partes (las primeras de `sizes`) dejar en memoria. `cpu` es la carga ajena sostenida:
/// la menor de las dos últimas medidas, para no reaccionar a un pico.
fn target(resident: usize, sizes: &[u64], load: Load, cpu: f32) -> usize {
    let (low, high) = limits(load.total);
    // Se avanza de poco en poco: como mucho un octavo del modelo por medida.
    let step = (sizes.len() / 8).max(1);
    if load.available < low {
        // Falta RAM: se suelta lo justo para cubrir el déficit.
        let (mut keep, mut freed) = (resident, 0);
        while keep > 0 && freed < low - load.available {
            keep -= 1;
            freed += sizes[keep];
        }
        return keep;
    }
    let max = ceiling(sizes.len(), cpu);
    if resident > max {
        return max.max(resident.saturating_sub(step));
    }
    let max = ceiling(sizes.len(), load.other_cpu + MARGIN);
    let mut keep = resident;
    if load.available > high {
        let mut spare = load.available - high;
        while keep < max && keep - resident < step && sizes[keep] <= spare {
            spare -= sizes[keep];
            keep += 1;
        }
    }
    keep
}

/// Cuántas partes caben al cargar, sin ir por pasos.
fn initial(sizes: &[u64], load: Load) -> usize {
    let (_, high) = limits(load.total);
    let mut spare = load.available.saturating_sub(high);
    sizes
        .iter()
        .take_while(|&&size| {
            let fits = size <= spare;
            spare = spare.saturating_sub(size);
            fits
        })
        .count()
}

#[derive(Default)]
pub struct Balancer {
    probe: Probe,
    last_sample: Option<Instant>,
    last_release: Option<Instant>,
    last_cpu: f32,
    resident: Option<usize>,
}

impl Balancer {
    /// Si toca medir, devuelve cuántas partes dejar en memoria y la medida usada.
    pub fn poll(&mut self, sizes: &[u64]) -> Option<(usize, Load)> {
        if self.last_sample.is_some_and(|t| t.elapsed() < INTERVAL) {
            return None;
        }
        self.last_sample = Some(Instant::now());
        // Sin forma de medir, todo se queda en memoria.
        let Some(load) = self.probe.sample() else {
            return Some((sizes.len(), Load { total: 0, available: 0, other_cpu: 0.0 }));
        };
        let sustained = load.other_cpu.min(self.last_cpu);
        self.last_cpu = load.other_cpu;
        let next = match self.resident {
            None => initial(sizes, load),
            Some(now) => {
                let next = target(now, sizes, load, sustained);
                let cooling = self.last_release.is_some_and(|t| t.elapsed() < COOLDOWN);
                if next < now {
                    self.last_release = Some(Instant::now());
                }
                if cooling { next.min(now) } else { next }
            }
        };
        self.resident = Some(next);
        Some((next, load))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(free_gib: u64, other_cpu: f32) -> Load {
        Load { total: 32 * GIB, available: free_gib * GIB, other_cpu }
    }

    #[test]
    fn libera_cuando_el_equipo_lo_necesita_y_ocupa_cuando_sobra() {
        let sizes = [GIB; 8];
        // Con 32 GiB: se libera por debajo de 3,2 y se ocupa por encima de 4,8.
        assert_eq!(initial(&sizes, load(20, 0.0)), 8);
        assert_eq!(initial(&sizes, load(8, 0.0)), 3);
        assert_eq!(initial(&sizes, load(2, 0.0)), 0);
        assert_eq!(target(8, &sizes, load(2, 0.0), 0.0), 6, "falta RAM: solo el déficit");
        assert_eq!(target(2, &sizes, load(20, 0.1), 0.1), 3, "sobra: sube poco a poco");
        assert_eq!(target(4, &sizes, load(4, 0.1), 0.1), 4, "zona intermedia de RAM");
        assert_eq!(target(8, &sizes, load(20, 0.9), 0.3), 8, "un pico aislado no cuenta");
        // Escalones de CPU con 10 partes: 10 % menos por cada 5 puntos sobre el 50 %.
        let ten = [GIB; 10];
        for (cpu, floor) in [(0.5, 10), (0.55, 9), (0.60, 8), (0.75, 5), (0.90, 2), (0.97, 0)] {
            let mut n = 10;
            for _ in 0..20 {
                let next = target(n, &ten, load(20, cpu), cpu);
                assert!(n - next <= 1, "no baja de golpe");
                n = next;
            }
            assert_eq!(n, floor, "CPU {cpu}");
        }
        assert_eq!(target(8, &ten, load(20, 0.55), 0.55), 8, "histéresis");
        assert_eq!(target(8, &ten, load(20, 0.3), 0.3), 9);
    }
}
