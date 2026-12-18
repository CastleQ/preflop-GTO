//! External-sampling Monte Carlo CFR with DCFR discounting, over real dealt cards.
use crate::config::GameConfig;
use crate::hands::{HandClass, NUM_CLASSES};
use crate::terminal::{payoff, Tables};
use crate::tree::{Node, Tree};

const C: usize = NUM_CLASSES;
const MAX_ACTIONS: usize = 16;
const ALPHA: f64 = 1.5;
const GAMMA: i32 = 2;

pub struct Solution {
    /// `strategy[node][action][class]`: average strategy; empty for terminal nodes; unreached classes are uniform.
    pub strategy: Vec<Vec<[f32; 169]>>,
}

struct Cfr<'a> {
    tree: &'a Tree,
    eq: &'a Tables,
    /// Per node: start of its rows in `regret`/`ssum` (row = one class, `n_actions` wide) and in `visits`. usize::MAX for terminals.
    off: Vec<usize>,
    row: Vec<usize>,
    regret: Vec<f32>,
    ssum: Vec<f32>,
    /// DCFR clock per (node, class): how many times that row was updated.
    visits: Vec<u32>,
    class_of: Vec<u8>,
    hands: [HandClass; 10],
    rng: u64,
}

impl Cfr<'_> {
    fn next(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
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
        let r = &self.regret[base..base + n];
        let tot: f32 = r.iter().map(|x| x.max(0.0)).sum();
        for a in 0..n {
            out[a] = if tot > 0.0 { r[a].max(0.0) / tot } else { 1.0 / n as f32 };
        }
    }

    /// Returns the traverser's net bb; `reach` = traverser's own probability of playing to this node.
    fn walk(&mut self, node: usize, trav: usize, reach: f32) -> f32 {
        let tree = self.tree;
        match &tree.nodes[node] {
            Node::Terminal { kind, invested, alive } => {
                let hs: Vec<HandClass> = alive.iter().map(|&s| self.hands[s as usize]).collect();
                payoff(kind, invested, alive, &hs, self.eq)[trav]
            }
            Node::Decision { seat, actions, .. } => {
                let n = actions.len();
                let c = self.hands[*seat as usize].0 as usize;
                let base = self.off[node] + c * n;
                let mut sigma = [0f32; MAX_ACTIONS];
                self.current(base, n, &mut sigma);
                if *seat as usize != trav {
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
                    return self.walk(actions[pick].1, trav, reach);
                }
                let mut v = [0f32; MAX_ACTIONS];
                let mut node_v = 0.0;
                for a in 0..n {
                    v[a] = self.walk(actions[a].1, trav, reach * sigma[a]);
                    node_v += sigma[a] * v[a];
                }
                let vi = self.row[node] + c;
                self.visits[vi] += 1;
                let t = self.visits[vi] as f64;
                let pos = (t.powf(ALPHA) / (t.powf(ALPHA) + 1.0)) as f32;
                let keep = ((t - 1.0) / t).powi(GAMMA) as f32;
                for a in 0..n {
                    let r = &mut self.regret[base + a];
                    *r += v[a] - node_v;
                    *r *= if *r > 0.0 { pos } else { 0.5 }; // beta = 0
                    let s = &mut self.ssum[base + a];
                    *s = *s * keep + reach * sigma[a];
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
/// strategy is accumulated at the traverser's own nodes, weighted by its own reach.
///
/// Convergence to a Nash equilibrium is guaranteed only for 2 players; with 3+ players the
/// result is an approximation (no equilibrium guarantee).
pub fn solve(tree: &Tree, cfg: &GameConfig, eq: &Tables, iters: u32) -> Solution {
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
        regret: vec![0.0; total],
        ssum: vec![0.0; total],
        visits: vec![0; rows],
        class_of,
        hands: [HandClass(0); 10],
        rng: 0x9E37_79B9_7F4A_7C15,
    };
    for i in 0..iters as usize {
        s.deal(players);
        s.walk(0, i % players, 1.0);
    }
    let strategy = tree
        .nodes
        .iter()
        .enumerate()
        .map(|(i, nd)| match nd {
            Node::Terminal { .. } => vec![],
            Node::Decision { actions, .. } => {
                let n = actions.len();
                let mut out = vec![[0f32; 169]; n];
                for c in 0..C {
                    let r = &s.ssum[s.off[i] + c * n..s.off[i] + (c + 1) * n];
                    let tot: f32 = r.iter().sum();
                    for a in 0..n {
                        out[a][c] = if tot > 0.0 { r[a] / tot } else { 1.0 / n as f32 };
                    }
                }
                out
            }
        })
        .collect();
    Solution { strategy }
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
