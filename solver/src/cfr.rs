//! External-sampling Monte Carlo CFR with DCFR discounting, over real dealt cards.
use crate::config::GameConfig;
use crate::hands::{HandClass, NUM_CLASSES};
use crate::terminal::{payoff, payoff_into, Tables};
use crate::tree::{Node, Tree};

const C: usize = NUM_CLASSES;
const MAX_ACTIONS: usize = 16;
const ALPHA: f64 = 1.5;
const GAMMA: i32 = 2;

/// Reads one bf16 entry (the top 16 bits of an f32).
fn get(v: &[u16], i: usize) -> f32 {
    f32::from_bits((v[i] as u32) << 16)
}

fn xorshift(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

/// Adding random low bits before truncating rounds up with probability equal to the dropped
/// fraction, so small increments are not lost on average.
fn to_bf16(x: f32, rng: &mut u64) -> u16 {
    let r = (xorshift(rng) >> 48) as u32;
    (x.to_bits().wrapping_add(r) >> 16) as u16
}

/// Number of (decision node, action, hand class) entries. `entries * 4` bytes covers the two bf16
/// arrays only (regret, ssum), not `visits`, `svisits`, `off`, the tree or the result.
pub fn entries(tree: &Tree) -> u64 {
    tree.nodes.iter().map(|n| if let Node::Decision { actions, .. } = n { (actions.len() * C) as u64 } else { 0 }).sum()
}

pub struct Solution {
    /// `strategy[node][action][class]`: average strategy; empty for terminal nodes; unreached classes are uniform.
    pub strategy: Vec<Vec<[f32; 169]>>,
    /// `reach[node][class]`: total average-strategy weight of that row (the `strategy` row before
    /// normalizing); empty for terminal nodes. 0 = never reached; the site should grey these out.
    pub reach: Vec<Vec<f32>>,
}

struct Cfr<'a> {
    tree: &'a Tree,
    eq: &'a Tables,
    /// Per node: start of its rows in `regret`/`ssum` (row = one class, `n_actions` wide) and in `visits`. usize::MAX for terminals.
    off: Vec<usize>,
    row: Vec<usize>,
    /// bf16 bits.
    regret: Vec<u16>,
    ssum: Vec<u16>,
    /// DCFR clocks per (node, class): how many times that row's regret / strategy sum was updated.
    visits: Vec<u32>,
    svisits: Vec<u32>,
    class_of: Vec<u8>,
    hands: [HandClass; 10],
    rng: u64,
    frozen: Vec<bool>,
}

/// Solver options; `Opts::default()` is what `solve` uses.
#[derive(Clone, Copy)]
pub struct Opts {
    pub seed: u64,
    /// Experiment: at iteration `.0`, freeze every node reached with probability below `.1` at its
    /// current average strategy (rounded to 1/255 steps, as 1-byte storage would). Frozen nodes stop
    /// updating and the traverser samples them instead of exploring every action.
    pub freeze: Option<(u64, f32)>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { seed: 0x9E37_79B9_7F4A_7C15, freeze: None }
    }
}

impl Cfr<'_> {
    fn next(&mut self) -> u64 {
        xorshift(&mut self.rng)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn deal(&mut self, n: usize) {
        let mut used = 0u64;
        for s in 0..n {
            let mut cards = [0u8; 2];
            for c in cards.iter_mut() {
                loop {
                    let x = ((self.next() >> 32) * 52 >> 32) as u8;
                    if used >> x & 1 == 0 {
                        used |= 1 << x;
                        *c = x;
                        break;
                    }
                }
            }
            self.hands[s] = HandClass(self.class_of[cards[0] as usize * 52 + cards[1] as usize]);
        }
    }

    /// Regret matching on the row's positive regrets (uniform if none).
    fn current(&self, base: usize, n: usize, out: &mut [f32; MAX_ACTIONS]) {
        let r: [f32; MAX_ACTIONS] = std::array::from_fn(|a| if a < n { get(&self.regret, base + a).max(0.0) } else { 0.0 });
        let tot: f32 = r[..n].iter().sum();
        for a in 0..n {
            out[a] = if tot > 0.0 { r[a] / tot } else { 1.0 / n as f32 };
        }
    }

    /// Returns the traverser's net bb.
    fn walk(&mut self, node: usize, trav: usize) -> f32 {
        let tree = self.tree;
        match &tree.nodes[node] {
            Node::Terminal { kind, invested, alive } => {
                let mut hs = [HandClass(0); 10];
                for (h, &s) in hs.iter_mut().zip(alive) {
                    *h = self.hands[s as usize];
                }
                let mut out = [0f32; 10];
                payoff_into(kind, invested, alive, &hs[..alive.len()], self.eq, &mut out);
                out[trav]
            }
            Node::Decision { seat, actions, .. } => {
                let n = actions.len();
                let c = self.hands[*seat as usize].0 as usize;
                let base = self.off[node] + c * n;
                let mut sigma = [0f32; MAX_ACTIONS];
                self.current(base, n, &mut sigma);
                let vi = self.row[node] + c;
                let frozen = self.frozen[node];
                if *seat as usize != trav || frozen {
                    // simple averaging (external sampling): opponent rows add their current strategy, linearly discounted
                    if !frozen {
                        self.svisits[vi] += 1;
                        let t = self.svisits[vi] as f64;
                        let keep = ((t - 1.0) / t).powi(GAMMA) as f32;
                        for a in 0..n {
                            let x = get(&self.ssum, base + a) * keep + sigma[a];
                            self.ssum[base + a] = to_bf16(x, &mut self.rng);
                        }
                    }
                    let u = self.uniform();
                    let mut acc = 0.0;
                    let mut pick = n - 1;
                    for a in 0..n {
                        acc += sigma[a];
                        if u < acc {
                            pick = a;
                            break;
                        }
                    }
                    return self.walk(actions[pick].1, trav);
                }
                let mut v = [0f32; MAX_ACTIONS];
                let mut node_v = 0.0;
                for a in 0..n {
                    v[a] = self.walk(actions[a].1, trav);
                    node_v += sigma[a] * v[a];
                }
                self.visits[vi] += 1;
                let t = self.visits[vi] as f64;
                let pos = (t.powf(ALPHA) / (t.powf(ALPHA) + 1.0)) as f32;
                for a in 0..n {
                    // discount the accumulated regret by its sign (beta = 0 -> 0.5), then add this iteration's
                    let r = get(&self.regret, base + a);
                    let x = r * if r > 0.0 { pos } else { 0.5 } + (v[a] - node_v);
                    self.regret[base + a] = to_bf16(x, &mut self.rng);
                }
                node_v
            }
        }
    }
}

/// External-sampling MCCFR with DCFR discounting (alpha 1.5, beta 0, gamma 2).
///
/// Each iteration deals real hole cards (exact card removal) and traverses once for one
/// traverser (rotating by iteration): all of the traverser's actions are explored, every other
/// seat samples one action from its current strategy. Regrets and average-strategy sums live per
/// (node, action, hand class). The DCFR "iteration number" t is each (node, class) row's own
/// update count, so rarely reached rows are not discounted away between visits. The average
/// strategy uses external-sampling simple averaging: each non-traverser row adds its current
/// strategy when visited (sampling already weights by the others' reach), with its own gamma clock.
///
/// Convergence to a Nash equilibrium is guaranteed only for 2 players; with 3+ players the
/// result is an approximation (no equilibrium guarantee).
pub fn solve(tree: &Tree, cfg: &GameConfig, eq: &Tables, iters: u64) -> Solution {
    solve_with(tree, cfg, eq, iters, Opts::default())
}

pub fn solve_with(tree: &Tree, cfg: &GameConfig, eq: &Tables, iters: u64, opts: Opts) -> Solution {
    let players = cfg.players as usize;
    let (mut off, mut row) = (vec![usize::MAX; tree.nodes.len()], vec![usize::MAX; tree.nodes.len()]);
    let (mut total, mut rows) = (0usize, 0usize);
    for (i, nd) in tree.nodes.iter().enumerate() {
        if let Node::Decision { actions, .. } = nd {
            assert!(actions.len() <= MAX_ACTIONS);
            off[i] = total;
            row[i] = rows;
            total += actions.len() * C;
            rows += C;
        }
    }
    let mut class_of = vec![0u8; 52 * 52];
    for k in 0..C {
        for (a, b) in HandClass(k as u8).combos() {
            let (a, b) = (u8::from(a) as usize, u8::from(b) as usize);
            class_of[a * 52 + b] = k as u8;
            class_of[b * 52 + a] = k as u8;
        }
    }
    let mut s = Cfr {
        tree,
        eq,
        off,
        row,
        regret: vec![0; total],
        ssum: vec![0; total],
        visits: vec![0; rows],
        svisits: vec![0; rows],
        class_of,
        hands: [HandClass(0); 10],
        rng: opts.seed | 1,
        frozen: vec![false; tree.nodes.len()],
    };
    for i in 0..iters {
        if opts.freeze.is_some_and(|(at, _)| at == i) {
            s.freeze(players, opts.freeze.unwrap().1);
        }
        s.deal(players);
        s.walk(0, (i % players as u64) as usize);
    }
    // regrets are not needed for the result; free them before building it to lower peak memory
    s.regret = vec![];
    s.extract()
}

impl Cfr<'_> {
    fn extract(&self) -> Solution {
        let (mut strategy, mut reach) = (vec![], vec![]);
        for (i, nd) in self.tree.nodes.iter().enumerate() {
            let Node::Decision { actions, .. } = nd else {
                strategy.push(vec![]);
                reach.push(vec![]);
                continue;
            };
            let n = actions.len();
            let mut out = vec![[0f32; 169]; n];
            let mut tots = [0f32; 169];
            for c in 0..C {
                let base = self.off[i] + c * n;
                let r: [f32; MAX_ACTIONS] = std::array::from_fn(|a| if a < n { get(&self.ssum, base + a) } else { 0.0 });
                let tot: f32 = r[..n].iter().sum();
                tots[c] = tot;
                for a in 0..n {
                    out[a][c] = if tot > 0.0 { r[a] / tot } else { 1.0 / n as f32 };
                }
            }
            strategy.push(out);
            reach.push(tots.to_vec());
        }
        Solution { strategy, reach }
    }

    fn freeze(&mut self, players: usize, threshold: f32) {
        let sol = self.extract();
        let w = reach_probs(self.tree, &sol, players);
        for (i, nd) in self.tree.nodes.iter().enumerate() {
            let Node::Decision { actions, .. } = nd else { continue };
            if w[i].0 >= threshold {
                continue;
            }
            self.frozen[i] = true;
            let n = actions.len();
            for c in 0..C {
                for a in 0..n {
                    let p = (sol.strategy[i][a][c] * 255.0).round() / 255.0;
                    // regret-matching on non-negative "regrets" returns this distribution (to bf16 precision)
                    let v = to_bf16(p, &mut self.rng);
                    self.regret[self.off[i] + c * n + a] = v;
                    self.ssum[self.off[i] + c * n + a] = v;
                }
            }
        }
    }
}

/// Per node: probability the node is reached under `sol`, and each acting class's share of the
/// actor's range there. Classes are combo-weighted and players independent (ignores card removal
/// between players).
pub fn reach_probs(tree: &Tree, sol: &Solution, players: usize) -> Vec<(f32, [f32; C])> {
    let mut out = vec![(0.0, [0.0; C]); tree.nodes.len()];
    let mut r = [[0f32; C]; 10];
    for s in r.iter_mut().take(players) {
        for c in 0..C {
            s[c] = HandClass(c as u8).combos().len() as f32 / 1326.0;
        }
    }
    fn go(t: &Tree, sol: &Solution, n: usize, r: &[[f32; C]; 10], p: usize, out: &mut Vec<(f32, [f32; C])>) {
        let Node::Decision { seat, actions, .. } = &t.nodes[n] else { return };
        let prob: f32 = r.iter().take(p).map(|x| x.iter().sum::<f32>()).product();
        let s = *seat as usize;
        let tot: f32 = r[s].iter().sum();
        out[n] = (prob, std::array::from_fn(|c| if tot > 0.0 { r[s][c] / tot } else { 0.0 }));
        for (k, &(_, child)) in actions.iter().enumerate() {
            let mut nr = *r;
            for c in 0..C {
                nr[s][c] *= sol.strategy[n][k][c];
            }
            go(t, sol, child, &nr, p, out);
        }
    }
    go(tree, sol, 0, &r, players, &mut out);
    out
}

/// Values for player `p`'s classes: sum over opponent classes b of opp_reach[b] * w(a,b) * u_p(a,b),
/// with `p` playing a best response (`best`) or the solution strategy.
fn ev(tree: &Tree, eq: &Tables, sol: &Solution, node: usize, p: usize, opp: &[f32; C], best: bool) -> [f32; C] {
    let mut out = [0f32; C];
    match &tree.nodes[node] {
        Node::Terminal { kind, invested, alive } => {
            for a in 0..C {
                for b in 0..C {
                    let (_, w) = eq.e2.get(HandClass(a as u8), HandClass(b as u8));
                    if w == 0.0 || opp[b] == 0.0 {
                        continue;
                    }
                    let hs: Vec<HandClass> = alive.iter().map(|&s| HandClass(if s as usize == p { a } else { b } as u8)).collect();
                    out[a] += opp[b] * w * payoff(kind, invested, alive, &hs, eq)[p];
                }
            }
        }
        Node::Decision { seat, actions, .. } => {
            let strat = &sol.strategy[node];
            if *seat as usize == p {
                if best {
                    out = [f32::NEG_INFINITY; C];
                }
                for (k, &(_, child)) in actions.iter().enumerate() {
                    let v = ev(tree, eq, sol, child, p, opp, best);
                    for c in 0..C {
                        if best { out[c] = out[c].max(v[c]) } else { out[c] += strat[k][c] * v[c] }
                    }
                }
            } else {
                for (k, &(_, child)) in actions.iter().enumerate() {
                    let o: [f32; C] = std::array::from_fn(|b| opp[b] * strat[k][b]);
                    let v = ev(tree, eq, sol, child, p, &o, best);
                    for c in 0..C {
                        out[c] += v[c];
                    }
                }
            }
        }
    }
    out
}

/// Heads-up only. Exact best response over the 169 classes, opponent hands weighted by
/// Equity2 combo-pair counts (card-removal approximation at class level).
/// Returns bb/100 = 100 * mean over both seats of (best-response value - solution value),
/// values being expected net bb per hand for that seat.
pub fn exploitability_hu(tree: &Tree, cfg: &GameConfig, eq: &Tables, sol: &Solution) -> f32 {
    assert_eq!(cfg.players, 2, "exploitability_hu is heads-up only");
    let w_total: f32 = eq.e2.weight.iter().sum();
    let ones = [1f32; C];
    let gap: f32 = (0..2)
        .map(|p| {
            let br: f32 = ev(tree, eq, sol, 0, p, &ones, true).iter().sum();
            let v: f32 = ev(tree, eq, sol, 0, p, &ones, false).iter().sum();
            (br - v) / w_total
        })
        .sum();
    gap / 2.0 * 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Format, SizeSet};
    use crate::tree::build_tree_with;

    #[test]
    fn bf16_roundtrip_unbiased() {
        // bf16 steps near 8 are 0.0625, so round-to-nearest would drop every 1e-3 increment
        let mut rng = Opts::default().seed;
        let mut v = [to_bf16(1.0, &mut rng)];
        for _ in 0..10_000 {
            v[0] = to_bf16(get(&v, 0) + 1e-3, &mut rng);
        }
        assert!((get(&v, 0) - 11.0).abs() < 1.5, "{}", get(&v, 0));
    }

    #[test]
    fn reach_marks_unvisited_rows() {
        let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: false };
        let sizes = SizeSet { open: vec![], threebet: vec![], fourbet: vec![], limp: false, max_flop: 3 };
        let tree = build_tree_with(&cfg, &sizes, 1000).unwrap();
        let Node::Decision { actions, .. } = &tree.nodes[0] else { panic!() };
        let bb = actions[1].1;
        // one iteration, SB traverses: SB's root row is not averaged, BB's row is for exactly its dealt class
        let sol = solve(&tree, &cfg, &Tables::load(), 1);
        assert!(sol.reach[0].iter().all(|&x| x == 0.0));
        assert_eq!(sol.reach[bb].iter().filter(|&&x| x > 0.0).count(), 1);
        assert!(sol.strategy[0].iter().all(|a| a.iter().all(|&p| p == 0.5)));
        assert!(sol.reach.iter().zip(&tree.nodes).all(|(r, n)| r.is_empty() == matches!(n, Node::Terminal { .. })));
    }
}
