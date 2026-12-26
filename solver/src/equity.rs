use crate::hands::{HandClass, NUM_CLASSES};
use rs_poker::core::{Card, Rank, SevenCardAccum};
use rayon::prelude::*;
use std::path::Path;

pub struct Equity2 {
    pub eq: Vec<f32>,
    pub weight: Vec<f32>,
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

impl Equity2 {
    pub fn load(path: impl AsRef<Path>) -> Equity2 {
        Equity2::from_bytes(&std::fs::read(path).expect("equity file"))
    }
    pub fn from_bytes(b: &[u8]) -> Equity2 {
        let v = f32s(b);
        let n = NUM_CLASSES * NUM_CLASSES;
        Equity2 { eq: v[..n].to_vec(), weight: v[n..].to_vec() }
    }
    pub fn get(&self, a: HandClass, b: HandClass) -> (f32, f32) {
        let i = a.0 as usize * NUM_CLASSES + b.0 as usize;
        (self.eq[i], self.weight[i])
    }
}

pub struct Equity3 {
    /// per sorted triple: [eq0, eq1, eq2, weight]
    pub data: Vec<f32>,
}

fn tri_index(a: usize, b: usize, c: usize) -> usize {
    c * (c + 1) * (c + 2) / 6 + b * (b + 1) / 2 + a
}
const NUM_TRIPLES: usize = NUM_CLASSES * (NUM_CLASSES + 1) * (NUM_CLASSES + 2) / 6;

impl Equity3 {
    pub fn load(path: impl AsRef<Path>) -> Equity3 {
        Equity3::from_bytes(&std::fs::read(path).expect("equity file"))
    }

    pub fn from_bytes(b: &[u8]) -> Equity3 {
        let data = f32s(b);
        assert_eq!(data.len(), NUM_TRIPLES * 4);
        Equity3 { data }
    }

    pub fn get(&self, a: HandClass, b: HandClass, c: HandClass) -> ([f32; 3], f32) {
        let x = [a.0 as usize, b.0 as usize, c.0 as usize];
        let mut perm = [0usize, 1, 2];
        perm.sort_by_key(|&i| x[i]);
        let i = tri_index(x[perm[0]], x[perm[1]], x[perm[2]]) * 4;
        let mut out = [0f32; 3];
        for k in 0..3 {
            out[perm[k]] = self.data[i + k];
        }
        (out, self.data[i + 3])
    }
}

fn combos(c: usize) -> Vec<(u8, u8)> {
    HandClass(c as u8).combos().iter().map(|&(x, y)| (u8::from(x), u8::from(y))).collect()
}

fn mask(h: (u8, u8)) -> u64 {
    1u64 << h.0 | 1u64 << h.1
}

/// Monte Carlo equity for N hand classes: every non-conflicting combo tuple is visited in turn
/// (equal weight), each with a random 5-card board. Returns (equity per hand, #tuples).
fn simulate<const N: usize>(classes: [usize; N], samples: usize, seed: u64) -> ([f32; N], f32) {
    let sets: Vec<Vec<(u8, u8)>> = classes.iter().map(|&c| combos(c)).collect();
    let mut tuples: Vec<[(u8, u8); N]> = Vec::new();
    let mut idx = [0usize; N];
    'outer: loop {
        let t: [(u8, u8); N] = std::array::from_fn(|i| sets[i][idx[i]]);
        let mut used = 0u64;
        let mut ok = true;
        for h in &t {
            if used & mask(*h) != 0 {
                ok = false;
            }
            used |= mask(*h);
        }
        if ok {
            tuples.push(t);
        }
        for i in (0..N).rev() {
            idx[i] += 1;
            if idx[i] < sets[i].len() {
                continue 'outer;
            }
            idx[i] = 0;
        }
        break;
    }
    if tuples.is_empty() {
        return ([0.0; N], 0.0);
    }
    let mut rng = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 32) * 52 >> 32) as u8
    };
    let mut score = [0f64; N];
    for s in 0..samples {
        let t = &tuples[s % tuples.len()];
        let mut used = t.iter().fold(0u64, |u, h| u | mask(*h));
        let mut board = [Card::from(0u8); 5];
        for slot in board.iter_mut() {
            let mut c = next();
            while used >> c & 1 == 1 {
                c = next();
            }
            used |= 1 << c;
            *slot = Card::from(c);
        }
        let ranks: [Rank; N] = std::array::from_fn(|i| {
            let mut a = SevenCardAccum::new();
            a.add(Card::from(t[i].0));
            a.add(Card::from(t[i].1));
            for c in board {
                a.add(c);
            }
            a.rank()
        });
        let best = *ranks.iter().max().unwrap();
        let k = ranks.iter().filter(|&&r| r == best).count() as f64;
        for i in 0..N {
            if ranks[i] == best {
                score[i] += 1.0 / k;
            }
        }
    }
    (std::array::from_fn(|i| (score[i] / samples as f64) as f32), tuples.len() as f32)
}

/// Writes eq (169*169) then weight (169*169), little-endian f32.
pub fn generate_equity2(boards: usize) -> Vec<f32> {
    let n = NUM_CLASSES;
    let cells: Vec<(usize, usize, f32, f32)> = (0..n * n)
        .into_par_iter()
        .filter(|&i| i / n <= i % n)
        .map(|i| {
            let (a, b) = (i / n, i % n);
            let (e, w) = simulate([a, b], boards, i as u64 + 1);
            (a, b, if a == b { 0.5 } else { e[0] }, w)
        })
        .collect();
    let mut eq = vec![0f32; n * n];
    let mut weight = vec![0f32; n * n];
    for (a, b, e, w) in cells {
        eq[a * n + b] = e;
        eq[b * n + a] = 1.0 - e;
        weight[a * n + b] = w;
        weight[b * n + a] = w;
    }
    eq.extend(weight);
    eq
}

pub fn generate_equity3(boards: usize) -> Vec<f32> {
    let n = NUM_CLASSES;
    let mut triples = Vec::with_capacity(NUM_TRIPLES);
    for c in 0..n {
        for b in 0..=c {
            for a in 0..=b {
                triples.push([a, b, c]);
            }
        }
    }
    let rows: Vec<[f32; 4]> = triples
        .par_iter()
        .enumerate()
        .map(|(i, &t)| {
            let (e, w) = simulate(t, boards, i as u64 + 1);
            [e[0], e[1], e[2], w]
        })
        .collect();
    rows.concat()
}

pub fn write_f32(path: impl AsRef<Path>, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_matchups() {
        let e = Equity2::load(concat!(env!("CARGO_MANIFEST_DIR"), "/data/equity2.bin"));
        let g = |a, b| e.get(HandClass::from_str(a).unwrap(), HandClass::from_str(b).unwrap());
        assert!((g("AA", "KK").0 - 0.82).abs() < 0.01);
        assert!((g("AKo", "QQ").0 - 0.43).abs() < 0.01);
        assert!((g("AA", "AA").0 - 0.50).abs() < 0.01);
        assert_eq!(g("AA", "AA").1, 6.0);
        let (x, y) = (g("AKs", "72o"), g("72o", "AKs"));
        assert!((x.0 + y.0 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn three_way() {
        let e = Equity3::load(concat!(env!("CARGO_MANIFEST_DIR"), "/data/equity3.bin"));
        let h = |s| HandClass::from_str(s).unwrap();
        let (v, w) = e.get(h("AA"), h("KK"), h("72o"));
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(v[0] > 0.6 && v[2] < 0.15 && w > 0.0, "{v:?} {w}");
        // permuting inputs permutes outputs
        let (v2, w2) = e.get(h("72o"), h("AA"), h("KK"));
        assert_eq!((v2[0], v2[1], v2[2], w2), (v[2], v[0], v[1], w));
    }

    #[test]
    fn from_bytes_matches_file() {
        let h = |s| HandClass::from_str(s).unwrap();
        let a = Equity2::from_bytes(include_bytes!("../data/equity2.bin"));
        let b = Equity2::load(concat!(env!("CARGO_MANIFEST_DIR"), "/data/equity2.bin"));
        for (x, y) in [("AA", "KK"), ("72o", "AKs")] {
            assert_eq!(a.get(h(x), h(y)), b.get(h(x), h(y)));
        }
        let a = Equity3::from_bytes(include_bytes!("../data/equity3.bin"));
        let b = Equity3::load(concat!(env!("CARGO_MANIFEST_DIR"), "/data/equity3.bin"));
        assert_eq!(a.get(h("AA"), h("KK"), h("QQ")), b.get(h("AA"), h("KK"), h("QQ")));
    }
}
