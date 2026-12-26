use crate::equity::{Equity2, Equity3};
use crate::hands::HandClass;
use crate::tree::TerminalKind;

pub struct Tables {
    pub e2: Equity2,
    pub e3: Equity3,
    pub realize_oop: f32,
}

impl Tables {
    pub fn load() -> Tables {
        // compiled into the binary so it runs on a machine without the source tree
        Tables {
            e2: Equity2::from_bytes(include_bytes!("../data/equity2.bin")),
            e3: Equity3::from_bytes(include_bytes!("../data/equity3.bin")),
            realize_oop: REALIZE_OOP,
        }
    }
}

pub const REALIZE_IP: f32 = 1.0;
pub const REALIZE_OOP: f32 = 0.80;

/// Raw equity shares of the alive players into `out[..hands.len()]` (sum 1); false if the hand combination is impossible (weight 0).
fn shares(hands: &[HandClass], t: &Tables, out: &mut [f32; 10]) -> bool {
    match hands.len() {
        2 => {
            let (e, w) = t.e2.get(hands[0], hands[1]);
            out[0] = e;
            out[1] = 1.0 - e;
            w > 0.0
        }
        3 => {
            let (e, w) = t.e3.get(hands[0], hands[1], hands[2]);
            out[..3].copy_from_slice(&e);
            w > 0.0
        }
        n => {
            // shortcut: product of pairwise equities, not true multiway equity; fine for rare 4+-way pots.
            let p = &mut out[..n];
            p.fill(1.0);
            for i in 0..n {
                for j in 0..n {
                    if i != j {
                        let (e, w) = t.e2.get(hands[i], hands[j]);
                        if w <= 0.0 {
                            return false;
                        }
                        p[i] *= e;
                    }
                }
            }
            let s: f32 = p.iter().sum();
            p.iter_mut().for_each(|x| *x /= s);
            s > 0.0
        }
    }
}

/// Net bb per seat (length = invested.len(), sums to 0). `hands[k]` belongs to seat `alive[k]`.
/// Returns an all-zero vector when the hand combination is impossible (equity weight 0); callers skip it by weight.
pub fn payoff(t: &TerminalKind, invested: &[f32], alive: &[u8], hands: &[HandClass], eq: &Tables) -> Vec<f32> {
    let mut out = [0f32; 10];
    payoff_into(t, invested, alive, hands, eq, &mut out);
    out[..invested.len()].to_vec()
}

/// Allocation-free `payoff`: writes net bb per seat into `out[..invested.len()]`.
pub fn payoff_into(t: &TerminalKind, invested: &[f32], alive: &[u8], hands: &[HandClass], eq: &Tables, out: &mut [f32; 10]) {
    let n = invested.len();
    let pot: f32 = invested.iter().sum();
    let mut share = [0f32; 10];
    match t {
        TerminalKind::Elsewhere => {
            out[..n].fill(0.0);
            return;
        }
        TerminalKind::Uncontested => share[0] = 1.0,
        TerminalKind::AllIn | TerminalKind::SeeFlop => {
            if !shares(hands, eq, &mut share) {
                out[..n].fill(0.0);
                return;
            }
            if *t == TerminalKind::SeeFlop {
                // postflop order: SB, BB, then the rest by seat index; heads-up the SB (button) is last.
                let key = |seat: u8| -> i32 {
                    let s = seat as i32;
                    if n == 2 { if s == 0 { 10 } else { 0 } } else if s == n as i32 - 2 { 0 } else if s == n as i32 - 1 { 1 } else { s + 2 }
                };
                let s = &mut share[..alive.len()];
                let ip = (0..alive.len()).max_by_key(|&k| key(alive[k])).unwrap();
                for (k, x) in s.iter_mut().enumerate() {
                    *x *= if k == ip { REALIZE_IP } else { eq.realize_oop };
                }
                let tot: f32 = s.iter().sum();
                s.iter_mut().for_each(|x| *x /= tot);
            }
        }
    }
    for (o, x) in out.iter_mut().zip(invested) {
        *o = -x;
    }
    for (k, &seat) in alive.iter().enumerate() {
        out[seat as usize] += share[k] * pot;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn h(s: &str) -> HandClass { HandClass::from_str(s).unwrap() }
    fn sum(v: &[f32]) -> f32 { v.iter().sum() }

    #[test]
    fn payoffs_sum_to_zero() {
        let t = Tables::load();
        let v = payoff(&TerminalKind::AllIn, &[100.0, 100.0], &[0, 1], &[h("AA"), h("KK")], &t);
        assert!(sum(&v).abs() < 1e-4);
        let v = payoff(&TerminalKind::SeeFlop, &[3.0, 3.0], &[0, 1], &[h("AKs"), h("77")], &t);
        assert!(sum(&v).abs() < 1e-4);
        let v = payoff(&TerminalKind::SeeFlop, &[3.0, 3.0, 3.0], &[0, 1, 2], &[h("AKs"), h("77"), h("QJs")], &t);
        assert!(sum(&v).abs() < 1e-4);
        let v = payoff(&TerminalKind::Uncontested, &[1.0, 2.0, 0.5], &[1], &[h("72o")], &t);
        assert!(sum(&v).abs() < 1e-4);
        assert!((v[1] - 1.5).abs() < 1e-4);
        let v = payoff(&TerminalKind::AllIn, &[100.0; 4], &[0, 1, 2, 3], &[h("AA"), h("KK"), h("QQ"), h("JJ")], &t);
        assert!(sum(&v).abs() < 1e-3);
    }

    #[test]
    fn allin_uses_raw_equity() {
        let t = Tables::load();
        let v = payoff(&TerminalKind::AllIn, &[100.0, 100.0], &[0, 1], &[h("AA"), h("KK")], &t);
        assert!((v[0] - 64.0).abs() < 2.0, "{}", v[0]);
    }

    #[test]
    fn seeflop_oop_penalized() {
        let t = Tables::load();
        // 6 seats: SB=4, BB=5, BTN=3 is IP vs BB. Same hand => 50% raw equity.
        let inv = [0.0, 0.0, 0.0, 3.0, 0.0, 3.0];
        let v = payoff(&TerminalKind::SeeFlop, &inv, &[3, 5], &[h("TT"), h("TT")], &t);
        assert!(v[3] > v[5]);
    }

    #[test]
    fn payoff_into_matches_payoff() {
        let t = Tables::load();
        let cases: [(TerminalKind, Vec<f32>, Vec<u8>, Vec<HandClass>); 4] = [
            (TerminalKind::AllIn, vec![9.0, 10.0], vec![0, 1], vec![h("AA"), h("KK")]),
            (TerminalKind::SeeFlop, vec![0.0, 3.0, 0.5, 3.0], vec![1, 3], vec![h("AKs"), h("77")]),
            (TerminalKind::SeeFlop, vec![3.0, 3.0, 3.0], vec![0, 1, 2], vec![h("AKs"), h("77"), h("QJs")]),
            (TerminalKind::AllIn, vec![100.0; 4], vec![0, 1, 2, 3], vec![h("AA"), h("KK"), h("QQ"), h("JJ")]),
        ];
        for (k, inv, alive, hs) in &cases {
            let mut out = [7f32; 10];
            payoff_into(k, inv, alive, hs, &t, &mut out);
            assert_eq!(&out[..inv.len()], &payoff(k, inv, alive, hs, &t)[..]);
        }
    }

    #[test]
    fn elsewhere_pays_zero() {
        let t = Tables::load();
        assert_eq!(payoff(&TerminalKind::Elsewhere, &[0.0; 4], &[], &[], &t), vec![0.0; 4]);
    }

    #[test]
    fn heads_up_sb_is_ip() {
        let t = Tables::load();
        let v = payoff(&TerminalKind::SeeFlop, &[2.0, 2.0], &[0, 1], &[h("TT"), h("TT")], &t);
        assert!(v[0] > v[1]);
    }
}
