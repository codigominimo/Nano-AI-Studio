//! Muestreo del siguiente token.

pub struct Params {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
}

/// Generador xorshift64*: suficiente para muestrear y reproducible con una semilla.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// `recent` son los tokens sobre los que se aplica la penalización por repetición.
pub fn sample(mut logits: Vec<f32>, recent: &[u32], p: &Params, rng: &mut Rng) -> u32 {
    if p.repeat_penalty != 1.0 {
        let mut seen = recent.to_vec();
        seen.sort_unstable();
        seen.dedup();
        for id in seen {
            if let Some(l) = logits.get_mut(id as usize) {
                *l = if *l > 0.0 { *l / p.repeat_penalty } else { *l * p.repeat_penalty };
            }
        }
    }
    let best = |logits: &[f32]| {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)
    };
    if p.temperature <= 0.0 {
        return best(&logits);
    }

    let mut c: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
    let k = if p.top_k == 0 { c.len() } else { p.top_k.min(c.len()) };
    if k < c.len() {
        c.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        c.truncate(k);
    }
    c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max = c[0].1;
    for x in &mut c {
        x.1 = ((x.1 - max) / p.temperature).exp();
    }
    let total: f32 = c.iter().map(|x| x.1).sum();
    // Tras restar el máximo, la probabilidad del mejor token es 1/total.
    let floor = p.min_p / total;
    let mut acc = 0.0;
    let mut keep = 0;
    for x in &mut c {
        x.1 /= total;
        // El primero siempre entra; después se corta por min_p y por masa acumulada (top_p).
        if keep > 0 && (x.1 < floor || acc >= p.top_p) {
            break;
        }
        acc += x.1;
        keep += 1;
    }
    c.truncate(keep);
    let mut r = rng.next() * acc;
    for &(id, prob) in &c {
        r -= prob;
        if r <= 0.0 {
            return id;
        }
    }
    c[c.len() - 1].0
}
