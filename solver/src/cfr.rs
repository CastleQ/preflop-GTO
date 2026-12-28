//! External-sampling Monte Carlo CFR with DCFR discounting, over real dealt cards.
use crate::config::GameConfig;
use crate::hands::{HandClass, NUM_CLASSES};
use crate::terminal::{payoff, payoff_into, Tables};
use crate::tree::{Node, TerminalKind, Tree};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const C: usize = NUM_CLASSES;
const MAX_ACTIONS: usize = 16;
const ALPHA: f64 = 1.5;
const GAMMA: i32 = 2;
const MAGIC: &[u8; 5] = b"PFGC1";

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

const F16_NAN: u16 = 0x7E00;
pub(crate) const F16_NEAREST: u32 = 0x1000;

/// A probability as the result file stores it: x 255, rounded.
pub(crate) fn q(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// f32 -> IEEE half bits. Like `to_bf16`, `rand`'s low 13 bits are added below the kept bits
/// before truncating: random `rand` rounds stochastically, `F16_NEAREST` to nearest. Out of range -> infinity.
pub(crate) fn f16_bits(x: f32, rand: u32) -> u16 {
    if x.is_nan() {
        return F16_NAN;
    }
    let sign = (x.to_bits() >> 16) as u16 & 0x8000;
    let a = x.abs();
    let h = if a < 6.103_515_6e-5 {
        // below 2^-14 halves are subnormal: integer steps of 2^-24 (1024 rounds up into the first normal)
        (a * 16_777_216.0 + (rand & 0x1fff) as f32 / 8192.0) as u32
    } else {
        // the kept top 10 mantissa bits; re-bias the exponent from 127 to 15
        ((a.to_bits() + (rand & 0x1fff)) >> 13) - (112 << 10)
    };
    sign | h.min(0x7c00) as u16
}

pub(crate) fn f16_val(b: u16) -> f32 {
    let (e, m) = ((b >> 10 & 0x1f) as u32, (b & 0x3ff) as u32);
    let v = match e {
        0 => m as f32 / 16_777_216.0,
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if b & 0x8000 != 0 { -v } else { v }
}

/// Number of (decision node, action, hand class) entries. `entries * 4` bytes covers the two bf16
/// arrays only (regret, ssum), not `visits`, `svisits`, `off`, the tree or the result.
pub fn entries(tree: &Tree) -> u64 {
    tree.nodes.iter().map(|n| if let Node::Decision { actions, .. } = n { (actions.len() * C) as u64 } else { 0 }).sum()
}

/// Upper bound on the heap a `Run` over `tree` holds, the tree included: every vector `new_cfr`
/// allocates, the node vector and each node's own vectors (by capacity), plus 32 bytes of
/// allocator overhead per allocation. Not counted: the shared `Tables` and the process itself.
pub fn run_bytes(tree: &Tree) -> u64 {
    let (n, e) = (tree.nodes.len() as u64, entries(tree));
    let rows = tree.nodes.iter().filter(|x| matches!(x, Node::Decision { .. })).count() as u64 * C as u64;
    let node_heap: u64 = tree
        .nodes
        .iter()
        .map(|x| match x {
            Node::Decision { actions, .. } => (actions.capacity() * std::mem::size_of::<(crate::tree::Action, usize)>()) as u64 + 32,
            Node::Terminal { invested, alive, .. } => (invested.capacity() * 4 + alive.capacity()) as u64 + 64,
        })
        .sum();
    let tree_bytes = tree.nodes.capacity() as u64 * std::mem::size_of::<Node>() as u64 + node_heap;
    // regret + ssum (bf16), visits + svisits (u32), off + row (usize), frozen (bool), class_of, 7 allocations.
    // The EV pass holds strat (u8) + ev (f32) + visits per entry/row: 5e + 4r, under the 4e + 8r here
    // while e <= 4r (at most 4 actions per decision node on average; the 240 batch trees have at most
    // 2.99). Building strat beside ssum, after regret is freed, holds 3e + 8r.
    tree_bytes + e * 4 + rows * 8 + n * (2 * 8 + 1) + 52 * 52 + 7 * 32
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
    /// EV pass only (both empty while solving): the average strategy per (node, class, action) as
    /// `q` bytes, and the importance-weighted sum of the action's net bb; the row's weight sum is
    /// kept as f32 bits in `visits`.
    strat: Vec<u8>,
    ev: Vec<f32>,
}

/// Normalized `q` bytes of row `base..base + n` (uniform if all 0).
fn strat_row(v: &[u8], base: usize, n: usize, out: &mut [f32; MAX_ACTIONS]) {
    let tot: u32 = v[base..base + n].iter().map(|&x| x as u32).sum();
    for a in 0..n {
        out[a] = if tot > 0 { v[base + a] as f32 / tot as f32 } else { 1.0 / n as f32 };
    }
}

/// Normalized positive part of row `base..base + n` of `v` (uniform if none): regret matching on
/// `regret`, the average strategy on `ssum`.
fn matched(v: &[u16], base: usize, n: usize, out: &mut [f32; MAX_ACTIONS]) {
    let r: [f32; MAX_ACTIONS] = std::array::from_fn(|a| if a < n { get(v, base + a).max(0.0) } else { 0.0 });
    let tot: f32 = r[..n].iter().sum();
    for a in 0..n {
        out[a] = if tot > 0.0 { r[a] / tot } else { 1.0 / n as f32 };
    }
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

    /// Returns the traverser's net bb. `w` is the importance weight from skipped `Elsewhere`
    /// actions above (1.0 when none); it scales every regret and strategy-sum increment.
    fn walk(&mut self, node: usize, trav: usize, w: f32) -> f32 {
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
                matched(&self.regret, base, n, &mut sigma);
                let vi = self.row[node] + c;
                let frozen = self.frozen[node];
                if *seat as usize != trav || frozen {
                    // simple averaging (external sampling): opponent rows add their current strategy, linearly discounted
                    if !frozen {
                        self.svisits[vi] += 1;
                        let t = self.svisits[vi] as f64;
                        let keep = ((t - 1.0) / t).powi(GAMMA) as f32;
                        for a in 0..n {
                            let x = get(&self.ssum, base + a) * keep + w * sigma[a];
                            self.ssum[base + a] = to_bf16(x, &mut self.rng);
                        }
                    }
                    // Elsewhere is only ever the root's Fold child, and Fold is always the first action
                    let cut = node == 0 && *seat as usize != trav && matches!(tree.nodes[actions[0].1], Node::Terminal { kind: TerminalKind::Elsewhere, .. });
                    // sample only the actions solved here; `keep` (= 1 - P(Elsewhere)) corrects for skipping it,
                    // so this player's range below stays the unconditioned one
                    let (first, keep) = if cut { (1, 1.0 - sigma[0]) } else { (0, 1.0) };
                    if keep < 1e-6 {
                        return 0.0;
                    }
                    let u = self.uniform() * keep;
                    let mut acc = 0.0;
                    let mut pick = n - 1;
                    for a in first..n {
                        acc += sigma[a];
                        if u < acc {
                            pick = a;
                            break;
                        }
                    }
                    // keep == 1.0 without a cut, so these products are exact and uncut solves are unchanged
                    return keep * self.walk(actions[pick].1, trav, w * keep);
                }
                let mut v = [0f32; MAX_ACTIONS];
                let mut node_v = 0.0;
                for a in 0..n {
                    v[a] = self.walk(actions[a].1, trav, w);
                    node_v += sigma[a] * v[a];
                }
                self.visits[vi] += 1;
                let t = self.visits[vi] as f64;
                let pos = (t.powf(ALPHA) / (t.powf(ALPHA) + 1.0)) as f32;
                for a in 0..n {
                    // discount the accumulated regret by its sign (beta = 0 -> 0.5), then add this iteration's
                    let r = get(&self.regret, base + a);
                    let x = r * if r > 0.0 { pos } else { 0.5 } + w * (v[a] - node_v);
                    self.regret[base + a] = to_bf16(x, &mut self.rng);
                }
                node_v
            }
        }
    }

    /// EV pass: the traverser's net bb under the fixed average strategy `strat`; every traverser
    /// action is evaluated and added to `ev` with weight `w`. Opponents sample one action; at the
    /// cut root they skip `Elsewhere` and `w` carries 1 - P(Elsewhere), as in `walk`.
    fn ev_walk(&mut self, node: usize, trav: usize, w: f32) -> f32 {
        let tree = self.tree;
        let Node::Decision { seat, actions, .. } = &tree.nodes[node] else { return self.walk(node, trav, 1.0) };
        let n = actions.len();
        let c = self.hands[*seat as usize].0 as usize;
        let base = self.off[node] + c * n;
        let mut sigma = [0f32; MAX_ACTIONS];
        strat_row(&self.strat, base, n, &mut sigma);
        if *seat as usize != trav {
            let cut = node == 0 && matches!(tree.nodes[actions[0].1], Node::Terminal { kind: TerminalKind::Elsewhere, .. });
            let (first, keep) = if cut { (1, 1.0 - sigma[0]) } else { (0, 1.0) };
            if keep < 1e-6 {
                return 0.0;
            }
            let u = self.uniform() * keep;
            let mut acc = 0.0;
            let mut pick = n - 1;
            for a in first..n {
                acc += sigma[a];
                if u < acc {
                    pick = a;
                    break;
                }
            }
            return self.ev_walk(actions[pick].1, trav, w * keep);
        }
        let mut node_v = 0.0;
        for a in 0..n {
            let v = self.ev_walk(actions[a].1, trav, w);
            self.ev[base + a] += w * v;
            node_v += sigma[a] * v;
        }
        let vi = self.row[node] + c;
        self.visits[vi] = (f32::from_bits(self.visits[vi]) + w).to_bits();
        node_v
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
    let mut run = Run::new(tree, cfg, eq, opts);
    run.step(iters);
    run.solution()
}

fn new_cfr<'a>(tree: &'a Tree, eq: &'a Tables, seed: u64) -> Cfr<'a> {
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
    Cfr {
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
        rng: seed | 1,
        frozen: vec![false; tree.nodes.len()],
        strat: vec![],
        ev: vec![],
    }
}

/// A solve that can be stepped, checkpointed and resumed bit-identically.
pub struct Run<'a> {
    cfr: Cfr<'a>,
    done: u64,
    players: usize,
    freeze: Option<(u64, f32)>,
    ev_done: u64,
}

impl<'a> Run<'a> {
    pub fn new(tree: &'a Tree, cfg: &GameConfig, eq: &'a Tables, opts: Opts) -> Run<'a> {
        Run { cfr: new_cfr(tree, eq, opts.seed), done: 0, players: cfg.players as usize, freeze: opts.freeze, ev_done: 0 }
    }

    /// Runs `iters` more iterations, numbered from `done`.
    pub fn step(&mut self, iters: u64) {
        assert!(self.cfr.ev.is_empty(), "step after compute_ev");
        let (s, players) = (&mut self.cfr, self.players);
        for i in self.done..self.done + iters {
            if let Some((_, threshold)) = self.freeze.filter(|&(at, _)| at == i) {
                s.freeze(players, threshold);
            }
            s.deal(players);
            s.walk(0, (i % players as u64) as usize, 1.0);
        }
        self.done += iters;
    }

    /// Runs `iters` more EV-pass iterations (traverser rotating from where the last call stopped)
    /// with the average strategy fixed: per (node, class, action) the mean net bb, as `payoff`.
    /// The first call replaces the solver arrays by the EV arrays (see `run_bytes`); solving is over
    /// after it (no `step`, no `save`), and `node_strategy` then reads the `q`-rounded strategy.
    pub fn compute_ev(&mut self, iters: u64) {
        let s = &mut self.cfr;
        if s.ev.is_empty() {
            assert!(s.ssum.len() <= 4 * s.visits.len(), "EV pass would need more memory than run_bytes reserved");
            // regret goes first so the byte strategy is built beside ssum alone
            s.regret = vec![];
            let mut strat = vec![0u8; s.ssum.len()];
            for (i, nd) in s.tree.nodes.iter().enumerate() {
                let Node::Decision { actions, .. } = nd else { continue };
                let n = actions.len();
                let (out, _) = s.avg(i, n);
                for c in 0..C {
                    for a in 0..n {
                        strat[s.off[i] + c * n + a] = q(out[a][c]);
                    }
                }
            }
            s.strat = strat;
            s.ssum = vec![];
            s.svisits = vec![];
            s.ev = vec![0.0; s.strat.len()];
            s.visits.fill(0); // 0u32 = 0.0f32
        }
        for i in self.ev_done..self.ev_done + iters {
            s.deal(self.players);
            s.ev_walk(0, (i % self.players as u64) as usize, 1.0);
        }
        self.ev_done += iters;
    }

    /// EV `[action][class]` at decision node `i` from `compute_ev`; NaN where no sample (all NaN before it).
    pub(crate) fn node_ev(&self, i: usize, n: usize) -> Vec<[f32; 169]> {
        let s = &self.cfr;
        (0..n)
            .map(|a| {
                std::array::from_fn(|c| {
                    let wt = s.visits.get(s.row[i] + c).map_or(0.0, |&b| f32::from_bits(b));
                    if s.ev.is_empty() || wt <= 0.0 { f32::NAN } else { s.ev[s.off[i] + c * n + a] / wt }
                })
            })
            .collect()
    }

    pub fn done(&self) -> u64 {
        self.done
    }

    pub(crate) fn tree(&self) -> &'a Tree {
        self.cfr.tree
    }

    /// Average strategy `[action][class]` at decision node `i`, read straight from the bf16 sums
    /// (after `compute_ev`, from its `q` bytes, so `q` of it gives back the same bytes).
    pub(crate) fn node_strategy(&self, i: usize, n: usize) -> Vec<[f32; 169]> {
        let s = &self.cfr;
        if s.strat.is_empty() {
            return s.avg(i, n).0;
        }
        (0..n).map(|a| std::array::from_fn(|c| s.strat[s.off[i] + c * n + a] as f32 / 255.0)).collect()
    }

    pub fn solution(mut self) -> Solution {
        // regrets are not needed for the result; free them before building it to lower peak memory
        self.cfr.regret = vec![];
        self.cfr.extract()
    }

    /// Writes `<path>.tmp`, then renames it over `path`, so an interrupted save keeps the old file.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let s = &self.cfr;
        // the regrets are gone after `compute_ev`; saving would overwrite a good checkpoint with a useless one
        assert!(s.ev.is_empty(), "save after compute_ev");
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let mut w = BufWriter::new(std::fs::File::create(&tmp)?);
        w.write_all(MAGIC)?;
        for x in [s.tree.nodes.len() as u64, s.regret.len() as u64, self.done, s.rng] {
            w.write_all(&x.to_le_bytes())?;
        }
        for &x in s.regret.iter().chain(&s.ssum) {
            w.write_all(&x.to_le_bytes())?;
        }
        for &x in s.visits.iter().chain(&s.svisits) {
            w.write_all(&x.to_le_bytes())?;
        }
        for &x in &s.frozen {
            w.write_all(&[x as u8])?;
        }
        w.write_all(&s.file_len().to_le_bytes())?;
        let f = w.into_inner()?;
        // without this a power cut can leave the renamed file empty
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    }

    // shortcut: a freeze still pending at save time is not stored, so it never fires after load;
    // store it in the checkpoint if freeze runs ever need resuming before the trigger.
    pub fn load(tree: &'a Tree, cfg: &GameConfig, eq: &'a Tables, path: &Path) -> Result<Run<'a>, String> {
        let mut run = Run::new(tree, cfg, eq, Opts::default());
        run.read(path).map_err(|e| format!("체크포인트가 이 설정과 맞지 않거나 손상됨: {}: {e}", path.display()))?;
        Ok(run)
    }

    fn read(&mut self, path: &Path) -> io::Result<()> {
        fn take<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
            let mut b = [0; N];
            r.read_exact(&mut b)?;
            Ok(b)
        }
        let bad = |why: &str| io::Error::new(io::ErrorKind::InvalidData, why);
        let s = &mut self.cfr;
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        let r = &mut BufReader::new(file);
        if &take(r)? != MAGIC {
            return Err(bad("not a checkpoint file"));
        }
        for want in [s.tree.nodes.len(), s.regret.len()] {
            if u64::from_le_bytes(take(r)?) != want as u64 {
                return Err(bad("tree shape differs"));
            }
        }
        if len != s.file_len() {
            return Err(bad("wrong file length (truncated?)"));
        }
        self.done = u64::from_le_bytes(take(r)?);
        s.rng = u64::from_le_bytes(take(r)?);
        for x in s.regret.iter_mut().chain(&mut s.ssum) {
            *x = u16::from_le_bytes(take(r)?);
        }
        for x in s.visits.iter_mut().chain(&mut s.svisits) {
            *x = u32::from_le_bytes(take(r)?);
        }
        for x in s.frozen.iter_mut() {
            *x = take::<1>(r)?[0] != 0;
        }
        if u64::from_le_bytes(take(r)?) != len {
            return Err(bad("length trailer differs"));
        }
        Ok(())
    }
}

impl Cfr<'_> {
    /// Checkpoint size: magic, 4 header u64s, arrays, length trailer.
    fn file_len(&self) -> u64 {
        (MAGIC.len() + 4 * 8 + (self.regret.len() + self.ssum.len()) * 2 + (self.visits.len() + self.svisits.len()) * 4 + self.frozen.len() + 8) as u64
    }

    fn extract(&self) -> Solution {
        let (mut strategy, mut reach) = (vec![], vec![]);
        for (i, nd) in self.tree.nodes.iter().enumerate() {
            let Node::Decision { actions, .. } = nd else {
                strategy.push(vec![]);
                reach.push(vec![]);
                continue;
            };
            let (out, tots) = self.avg(i, actions.len());
            strategy.push(out);
            reach.push(tots.to_vec());
        }
        Solution { strategy, reach }
    }

    /// Node `i`'s average strategy `[action][class]` (unreached classes uniform) and each row's total weight.
    fn avg(&self, i: usize, n: usize) -> (Vec<[f32; 169]>, [f32; 169]) {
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
        (out, tots)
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
    fn f16_roundtrip() {
        let mut rng = Opts::default().seed;
        for x in [0.0f32, 0.5, -0.5, 1.0, -1.0, 99.99, -327.5, 1000.0] {
            for r in [0, 0x1fff, (xorshift(&mut rng) >> 32) as u32] {
                let y = f16_val(f16_bits(x, r));
                assert!((y - x).abs() <= x.abs() * 1e-3, "{x} -> {y}");
            }
        }
        assert!(f16_val(f16_bits(f32::NAN, 0)).is_nan());
        // stochastic rounding is unbiased: 0.1 is not representable, its mean over many roundings is
        let mean: f32 = (0..10_000).map(|_| f16_val(f16_bits(0.1, (xorshift(&mut rng) >> 32) as u32))).sum::<f32>() / 1e4;
        assert!((mean - 0.1).abs() < 2e-6, "{mean}");
    }

    fn hu_ev() -> (Tree, Tables, GameConfig) {
        let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: false };
        (crate::tree::build_tree(&cfg, 1_000_000).unwrap(), Tables::load(), cfg)
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn ev_hu_pushfold_exact_folds() {
        let (tree, eq, cfg) = hu_ev();
        let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
        run.step(1_000_000);
        run.compute_ev(100_000);
        let Node::Decision { actions, .. } = &tree.nodes[0] else { panic!() };
        let root = run.node_ev(0, actions.len());
        assert!(root[0].iter().all(|&v| (v + 0.5).abs() < 0.01), "{:?}", root[0]);
        let shove = actions.iter().position(|a| a.0 == crate::tree::Action::AllIn).unwrap();
        let bb = actions[shove].1;
        let Node::Decision { actions: bb_actions, .. } = &tree.nodes[bb] else { panic!() };
        let bb_ev = run.node_ev(bb, bb_actions.len());
        assert!(bb_ev[0].iter().all(|&v| (v + 1.0).abs() < 0.01), "{:?}", bb_ev[0]);
        let (aa, x72) = (HandClass::from_str("AA").unwrap().0 as usize, HandClass::from_str("72o").unwrap().0 as usize);
        assert!(root[shove][aa] > 0.0, "{}", root[shove][aa]);
        assert!(root[shove][x72] < root[shove][aa]);
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn ev_hu_bb_call_aa_matches_equity() {
        let (tree, eq, cfg) = hu_ev();
        let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
        run.step(1_000_000);
        run.compute_ev(2_000_000);
        let Node::Decision { actions, .. } = &tree.nodes[0] else { panic!() };
        let shove = actions.iter().position(|a| a.0 == crate::tree::Action::AllIn).unwrap();
        let (bb, sb) = (actions[shove].1, run.node_strategy(0, actions.len()));
        let Node::Decision { actions: bb_actions, .. } = &tree.nodes[bb] else { panic!() };
        let Node::Terminal { invested, alive, kind } = &tree.nodes[bb_actions[1].1] else { panic!() };
        let aa = HandClass::from_str("AA").unwrap();
        // SB's shove range weighted by combo pairs next to AA (card removal), BB's payoff per SB class
        let (mut num, mut den) = (0.0, 0.0);
        for b in 0..C {
            let (_, w) = eq.e2.get(aa, HandClass(b as u8));
            let p = w * sb[shove][b];
            num += p * payoff(kind, invested, alive, &[HandClass(b as u8), aa], &eq)[1];
            den += p;
        }
        let got = run.node_ev(bb, bb_actions.len())[1][aa.0 as usize];
        assert!((got - num / den).abs() < 0.05, "EV {got}, equity table {}", num / den);
    }

    #[test]
    fn ev_keeps_peak() {
        let cfg = GameConfig { players: 6, stack_bb: 30.0, format: Format::Cash, ante: false };
        let tree = crate::jobs::build(&cfg);
        let eq = Tables::load();
        let before = run_bytes(&tree);
        let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
        run.step(2_000);
        let s = &run.cfr;
        let solver_arrays = (s.regret.capacity() + s.ssum.capacity()) * 2 + (s.visits.capacity() + s.svisits.capacity()) * 4;
        assert_eq!(solver_arrays as u64, entries(&tree) * 4 + s.visits.len() as u64 * 8, "the arrays run_bytes counts");
        run.compute_ev(2_000);
        let s = &run.cfr;
        let ev_arrays = (s.regret.capacity() + s.ssum.capacity()) * 2
            + (s.visits.capacity() + s.svisits.capacity()) * 4
            + s.strat.capacity()
            + s.ev.capacity() * 4;
        assert!(ev_arrays <= solver_arrays, "EV {ev_arrays} > solve {solver_arrays}");
        assert_eq!(run_bytes(&tree), before);
    }

    #[test]
    fn reach_marks_unvisited_rows() {
        let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: false };
        let sizes = SizeSet { open: vec![], threebet: vec![], fourbet: vec![], limp: false, max_flop: 3, cut_first_fold: false };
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

    fn tree3(players: u8) -> (GameConfig, Tree) {
        let cfg = GameConfig { players, stack_bb: 20.0, format: Format::Tournament, ante: false };
        let tree = crate::tree::build_tree(&cfg, 10_000_000).unwrap();
        (cfg, tree)
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("pfgc-{}-{name}", std::process::id()))
    }

    fn bits(s: &Solution) -> Vec<u32> {
        let strat = s.strategy.iter().flatten().flatten();
        strat.chain(s.reach.iter().flatten()).map(|x| x.to_bits()).collect()
    }

    #[test]
    fn resume_matches_straight_run() {
        let (cfg, tree) = tree3(3);
        let eq = Tables::load();
        let path = tmp("resume.ckpt");
        // the second case freezes before the save, so `frozen` must survive the checkpoint
        for freeze in [None, Some((10_000, 0.05))] {
            let opts = Opts { freeze, ..Opts::default() };
            let straight = solve_with(&tree, &cfg, &eq, 40_000, opts);
            let mut run = Run::new(&tree, &cfg, &eq, opts);
            run.step(20_000);
            run.save(&path).unwrap();
            drop(run);
            let mut run = Run::load(&tree, &cfg, &eq, &path).unwrap();
            assert_eq!(run.done(), 20_000);
            run.step(20_000);
            assert_eq!(bits(&run.solution()), bits(&straight));
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn cut_matches_full_open() {
        let cfg = GameConfig { players: 4, stack_bb: 20.0, format: Format::Tournament, ante: false };
        let eq = Tables::load();
        let open = |cut: bool| {
            let sizes = SizeSet { cut_first_fold: cut, ..SizeSet::for_format(cfg.format) };
            let tree = build_tree_with(&cfg, &sizes, 10_000_000).unwrap();
            let sol = solve(&tree, &cfg, &eq, 20_000_000);
            (0..C).map(|c| HandClass(c as u8).combos().len() as f32 / 1326.0 * (1.0 - sol.strategy[0][0][c])).sum::<f32>()
        };
        let (cut, full) = (open(true), open(false));
        assert!((cut - full).abs() < 0.03, "cut {cut} full {full}");
    }

    #[test]
    fn truncated_checkpoint_is_rejected() {
        let (cfg, tree) = tree3(3);
        let eq = Tables::load();
        let path = tmp("truncated.ckpt");
        Run::new(&tree, &cfg, &eq, Opts::default()).save(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(Run::load(&tree, &cfg, &eq, &path).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn checkpoint_for_other_tree_is_rejected() {
        let (cfg3, t3) = tree3(3);
        let (cfg4, t4) = tree3(4);
        let eq = Tables::load();
        let path = tmp("other-tree.ckpt");
        Run::new(&t3, &cfg3, &eq, Opts::default()).save(&path).unwrap();
        assert!(Run::load(&t4, &cfg4, &eq, &path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
