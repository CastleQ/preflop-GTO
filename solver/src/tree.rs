use crate::config::{Format, GameConfig, SizeSet};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Fold,
    Check,
    Call,
    Raise(f32),
    AllIn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalKind {
    Uncontested,
    AllIn,
    SeeFlop,
    /// Solved in another table (the first seat folded: the (N-1)-player game). Pays 0 here.
    Elsewhere,
}

#[derive(Clone, Debug)]
pub enum Node {
    Decision { seat: u8, actions: Vec<(Action, usize)>, pot: f32 },
    Terminal { kind: TerminalKind, invested: Vec<f32>, alive: Vec<u8> },
}

#[derive(Clone, Debug)]
pub struct Tree {
    pub nodes: Vec<Node>,
}

#[derive(Debug)]
pub struct TreeTooBig;

/// A raise this close to the full stack is merged into all-in (near-identical choice); all-in is always offered.
const ALLIN_FRAC: f32 = 0.9;

#[derive(Clone, Copy)]
struct St {
    bet: [f32; 10],
    folded: [bool; 10],
    allin: [bool; 10],
    acted: [bool; 10],
    entered: [bool; 10],
    cur: f32,
    level: u8,
    vol: u8,
}

struct B<'a> {
    n: usize,
    stack: f32,
    ante: f32,
    sizes: &'a SizeSet,
    max: usize,
    nodes: Vec<Node>,
}

impl B<'_> {
    fn bb(&self) -> usize {
        self.n - 1
    }
    fn inv(&self, st: &St, s: usize) -> f32 {
        // BB's ante is dead money out of its stack; betting caps ignore it so ante never changes the tree shape
        (st.bet[s] + if s == self.bb() { self.ante } else { 0.0 }).min(self.stack)
    }
    fn cap(&self, _s: usize) -> f32 {
        self.stack
    }

    fn push(&mut self, node: Node) -> Result<usize, TreeTooBig> {
        if self.nodes.len() >= self.max {
            return Err(TreeTooBig);
        }
        self.nodes.push(node);
        Ok(self.nodes.len() - 1)
    }

    fn next_actor(&self, st: &St, from: usize) -> Option<usize> {
        (1..=self.n)
            .map(|k| (from + k) % self.n)
            .find(|&s| !st.folded[s] && !st.allin[s] && !st.acted[s])
    }

    fn actions(&self, st: &St, s: usize) -> Vec<Action> {
        let owe = st.cur - st.bet[s];
        let cap = self.cap(s);
        let mut a = vec![];
        if owe > 0.0 {
            a.push(Action::Fold);
        } else {
            a.push(Action::Check);
        }
        if owe > 0.0 && (s == self.bb() || st.entered[s] || st.vol + 1 < self.sizes.max_flop) && (st.level > 0 || self.sizes.limp) {
            a.push(Action::Call);
        }
        let others_live = (0..self.n).any(|o| o != s && !st.folded[o] && !st.allin[o]);
        if others_live && cap > st.cur {
            let cands: Vec<f32> = match st.level {
                // over limpers (vol counts them at level 0) every open size grows by 1bb per limper
                0 => self.sizes.open.iter().map(|x| x + st.vol as f32).collect(),
                1 => self.sizes.threebet.iter().map(|m| m * st.cur).collect(),
                2 => self.sizes.fourbet.iter().map(|m| m * st.cur).collect(),
                _ => vec![],
            };
            let mut raises: Vec<f32> = cands
                .into_iter()
                .filter(|&x| x > st.cur && x < ALLIN_FRAC * self.stack && x < cap)
                .collect();
            raises.sort_by(|x, y| x.partial_cmp(y).unwrap());
            raises.dedup_by(|x, y| (*x - *y).abs() < 1e-4);
            a.extend(raises.into_iter().map(Action::Raise));
            a.push(Action::AllIn);
        }
        a
    }

    fn apply(&self, st: &St, s: usize, act: Action) -> St {
        let mut n = *st;
        let cap = self.cap(s);
        match act {
            Action::Fold => n.folded[s] = true,
            Action::Check => {}
            Action::Call => {
                n.bet[s] = st.cur.min(cap);
                n.vol += 1;
                n.entered[s] = true;
            }
            Action::Raise(_) | Action::AllIn => {
                let x = if let Action::Raise(x) = act { x } else { cap };
                n.bet[s] = x;
                n.cur = x;
                n.level += 1;
                n.vol += 1;
                n.entered[s] = true;
                n.acted = [false; 10];
            }
        }
        if n.bet[s] >= cap {
            n.allin[s] = true;
        }
        n.acted[s] = true;
        n
    }

    fn build(&mut self, st: &St, s: usize) -> Result<usize, TreeTooBig> {
        let pot: f32 = (0..self.n).map(|i| self.inv(st, i)).sum();
        let idx = self.push(Node::Decision { seat: s as u8, actions: vec![], pot })?;
        let mut out = vec![];
        for act in self.actions(st, s) {
            let child = if idx == 0 && act == Action::Fold && self.sizes.cut_first_fold && self.n >= 3 {
                self.push(Node::Terminal { kind: TerminalKind::Elsewhere, invested: vec![0.0; self.n], alive: vec![] })?
            } else {
                let ns = self.apply(st, s, act);
                self.after(&ns, s)?
            };
            out.push((act, child));
        }
        if let Node::Decision { actions, .. } = &mut self.nodes[idx] {
            *actions = out;
        }
        Ok(idx)
    }

    fn after(&mut self, st: &St, from: usize) -> Result<usize, TreeTooBig> {
        let alive: Vec<usize> = (0..self.n).filter(|&i| !st.folded[i]).collect();
        let kind = if alive.len() == 1 {
            Some(TerminalKind::Uncontested)
        } else if self.next_actor(st, from).is_none() {
            let live = alive.iter().filter(|&&i| !st.allin[i]).count();
            Some(if live <= 1 { TerminalKind::AllIn } else { TerminalKind::SeeFlop })
        } else {
            None
        };
        match kind {
            None => self.build(st, self.next_actor(st, from).unwrap()),
            Some(kind) => {
                let mut invested: Vec<f32> = (0..self.n).map(|i| self.inv(st, i)).collect();
                if alive.len() > 1 {
                    // refund bets nobody matched. BB's live bet is capped at stack - ante (the ante is dead
                    // money out of its stack), then the ante is added back.
                    // shortcut: in 3+-way all-ins with BB all-in, the others' 1bb above BB's cap is folded
                    // into the main pot instead of a side pot; build real side pots if that ever matters.
                    let live = |j: usize| if j == self.bb() { st.bet[j].min(self.stack - self.ante) } else { st.bet[j] };
                    for &i in &alive {
                        let m = alive.iter().filter(|&&j| j != i).map(|&j| live(j)).fold(0.0, f32::max);
                        let ante = if i == self.bb() { self.ante } else { 0.0 };
                        invested[i] = live(i).min(m) + ante;
                    }
                }
                self.push(Node::Terminal { kind, invested, alive: alive.iter().map(|&i| i as u8).collect() })
            }
        }
    }
}

pub fn build_tree_with(cfg: &GameConfig, sizes: &SizeSet, max_nodes: usize) -> Result<Tree, TreeTooBig> {
    let n = cfg.players as usize;
    assert!((2..=10).contains(&n));
    let mut st = St { bet: [0.0; 10], folded: [false; 10], allin: [false; 10], acted: [false; 10], entered: [false; 10], cur: 1.0, level: 0, vol: 0 };
    st.bet[n - 2] = 0.5;
    st.bet[n - 1] = 1.0;
    let ante = if cfg.format == Format::Tournament && cfg.ante { 1.0 } else { 0.0 };
    let mut b = B { n, stack: cfg.stack_bb, ante, sizes, max: max_nodes, nodes: vec![] };
    b.build(&st, 0)?;
    Ok(Tree { nodes: b.nodes })
}

pub fn build_tree(cfg: &GameConfig, max_nodes: usize) -> Result<Tree, TreeTooBig> {
    build_tree_with(cfg, &SizeSet::for_format(cfg.format), max_nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(players: u8, stack_bb: f32, format: Format, ante: bool) -> GameConfig {
        GameConfig { players, stack_bb, format, ante }
    }
    fn acts(t: &Tree, i: usize) -> Vec<Action> {
        match &t.nodes[i] {
            Node::Decision { actions, .. } => actions.iter().map(|a| a.0).collect(),
            _ => panic!("terminal"),
        }
    }
    fn root_actions(c: GameConfig) -> Vec<Action> {
        acts(&build_tree(&c, 10_000_000).unwrap(), 0)
    }
    fn child(t: &Tree, i: usize, a: Action) -> usize {
        match &t.nodes[i] {
            Node::Decision { actions, .. } => actions.iter().find(|x| x.0 == a).unwrap_or_else(|| panic!("no {:?}", a)).1,
            _ => panic!("terminal"),
        }
    }
    fn walk(t: &Tree, path: &[Action]) -> usize {
        path.iter().fold(0, |i, &a| child(t, i, a))
    }

    #[test]
    fn hu_tourney_sb_options() {
        let a = root_actions(cfg(2, 100.0, Format::Tournament, false));
        assert_eq!(a, vec![Action::Fold, Action::Call, Action::Raise(2.0), Action::Raise(2.5), Action::Raise(3.0), Action::AllIn]);
    }
    #[test]
    fn short_stack_collapses() {
        let a = root_actions(cfg(2, 2.2, Format::Tournament, false));
        assert_eq!(a, vec![Action::Fold, Action::Call, Action::AllIn]);
    }
    #[test]
    fn cash_6max_utg_opens() {
        assert_eq!(root_actions(cfg(6, 100.0, Format::Cash, false)).len(), 8);
    }
    #[test]
    fn fivebet_is_allin_only() {
        let t = build_tree(&cfg(3, 100.0, Format::Tournament, false), 10_000_000).unwrap();
        // BTN open 3, SB 3bet 3x=9, BB fold, BTN 4bet 2.2x=19.8 -> SB faces 4bet
        let r = |i: usize, x: f32| *acts(&t, i).iter().find(|a| matches!(a, Action::Raise(y) if (y - x).abs() < 1e-3)).unwrap();
        let i = walk(&t, &[Action::Raise(3.0), Action::Raise(9.0), Action::Fold]);
        let i = child(&t, i, r(i, 19.8));
        assert_eq!(acts(&t, i), vec![Action::Fold, Action::Call, Action::AllIn]);
    }
    #[test]
    fn walk_to_bb() {
        let t = build_tree(&cfg(6, 100.0, Format::Cash, false), 10_000_000).unwrap();
        let i = walk(&t, &[Action::Fold; 5]);
        match &t.nodes[i] {
            Node::Terminal { kind, alive, invested } => {
                assert_eq!(*kind, TerminalKind::Uncontested);
                assert_eq!(alive, &vec![5]);
                assert_eq!(invested[4], 0.5);
            }
            _ => panic!(),
        }
    }
    #[test]
    fn ante_only_changes_pot() {
        let a = build_tree(&cfg(6, 100.0, Format::Tournament, false), 10_000_000).unwrap();
        let b = build_tree(&cfg(6, 100.0, Format::Tournament, true), 10_000_000).unwrap();
        assert_eq!(a.nodes.len(), b.nodes.len());
        let pot = |t: &Tree| match &t.nodes[0] {
            Node::Decision { pot, .. } => *pot,
            _ => 0.0,
        };
        assert_eq!(pot(&a), 1.5);
        assert_eq!(pot(&b), 2.5);
    }
    #[test]
    fn allin_overcall_refund() {
        for (stack, ante) in [(100.0, true), (20.0, true), (2.5, true), (10.0, false)] {
            let t = build_tree(&cfg(4, stack, Format::Tournament, ante), 10_000_000).unwrap();
            for n in &t.nodes {
                if let Node::Terminal { invested, .. } = n {
                    assert!(invested.iter().all(|&x| x <= stack + 1e-4));
                }
            }
        }
    }
    #[test]
    fn ante_survives_terminal() {
        let t = build_tree(&cfg(3, 100.0, Format::Tournament, true), 1_000_000).unwrap();
        let i = walk(&t, &[Action::Raise(3.0), Action::Fold, Action::Call]);
        match &t.nodes[i] {
            Node::Terminal { invested, .. } => assert_eq!(invested, &vec![3.0, 0.5, 4.0]),
            _ => panic!(),
        }
        // HU: SB limps, BB checks
        let t = build_tree(&cfg(2, 100.0, Format::Tournament, true), 1_000_000).unwrap();
        let i = walk(&t, &[Action::Call, Action::Check]);
        match &t.nodes[i] {
            Node::Terminal { invested, .. } => assert_eq!(invested, &vec![1.0, 2.0]),
            _ => panic!(),
        }
    }
    #[test]
    fn cash_lj_open_threebet_sizes() {
        let t = build_tree(&cfg(6, 100.0, Format::Cash, false), 10_000_000).unwrap();
        let i = walk(&t, &[Action::Raise(2.5)]);
        assert_eq!(acts(&t, i), vec![Action::Fold, Action::Call, Action::Raise(7.5), Action::Raise(10.0), Action::Raise(12.5), Action::AllIn]);
    }
    #[test]
    fn reraise_wraps_to_opener() {
        let t = build_tree(&cfg(6, 100.0, Format::Cash, false), 10_000_000).unwrap();
        let i = walk(&t, &[Action::Raise(2.0), Action::Fold, Action::Fold, Action::Fold, Action::Raise(6.0), Action::Fold]);
        match &t.nodes[i] {
            Node::Decision { seat, .. } => assert_eq!(*seat, 0),
            _ => panic!(),
        }
    }
    #[test]
    fn bb_ante_reduces_bb_stack() {
        // 2.5bb + ante: SB all-in (2.5) -> BB can only match 1.5 live (+1 dead ante); SB gets 1 back
        // 10bb + ante: SB shoves 10, BB calls with 9 live -> SB invests 9, pot 19
        for (stack, want) in [(2.5, [1.5, 2.5]), (10.0, [9.0, 10.0])] {
            let t = build_tree(&cfg(2, stack, Format::Tournament, true), 1_000_000).unwrap();
            let i = walk(&t, &[Action::AllIn, Action::Call]);
            match &t.nodes[i] {
                Node::Terminal { kind, invested, .. } => {
                    assert_eq!(*kind, TerminalKind::AllIn);
                    assert_eq!(invested, &want.to_vec());
                }
                _ => panic!(),
            }
        }
    }
    #[test]
    fn flop_cap_three() {
        let t = build_tree(&cfg(9, 100.0, Format::Cash, false), 50_000_000).unwrap();
        let i = walk(&t, &[Action::Call, Action::Call]);
        assert!(!acts(&t, i).contains(&Action::Call));
        let i = walk(&t, &[Action::Call, Action::Call, Action::Fold, Action::Fold, Action::Fold, Action::Fold, Action::Fold]);
        assert!(!acts(&t, i).contains(&Action::Call)); // SB
        let i = child(&t, i, Action::Fold);
        assert!(acts(&t, i).contains(&Action::Check)); // BB option
        // CO open, BTN call -> SB no call, BB may call
        let i = walk(&t, &[Action::Fold; 5].iter().copied().chain([Action::Raise(2.0), Action::Call]).collect::<Vec<_>>());
        assert!(!acts(&t, i).contains(&Action::Call));
        let i = child(&t, i, Action::Fold);
        assert!(acts(&t, i).contains(&Action::Call));
    }
    #[test]
    fn iso_sizes_grow_per_limper() {
        let t = build_tree(&cfg(6, 100.0, Format::Cash, false), 10_000_000).unwrap();
        let i = walk(&t, &[Action::Call]);
        assert_eq!(acts(&t, i), vec![Action::Fold, Action::Call, Action::Raise(3.0), Action::Raise(3.5), Action::Raise(4.0), Action::Raise(5.0), Action::Raise(6.0), Action::AllIn]);
    }
    #[test]
    fn near_stack_raise_merges() {
        // 4bet 4x of a 12.5 3bet = 50: kept at 100bb, dropped at 55bb (>= 0.9 * 55)
        let t = build_tree(&cfg(6, 100.0, Format::Cash, false), 10_000_000).unwrap();
        let path = [Action::Raise(2.5), Action::Raise(12.5), Action::Fold, Action::Fold, Action::Fold, Action::Fold];
        assert!(acts(&t, walk(&t, &path)).contains(&Action::Raise(50.0)));
        let t = build_tree(&cfg(6, 55.0, Format::Cash, false), 10_000_000).unwrap();
        assert!(!acts(&t, walk(&t, &path)).contains(&Action::Raise(50.0)));
    }
    #[test]
    fn flop_cap_four() {
        let mut s = SizeSet::for_format(Format::Cash);
        s.max_flop = 4;
        let t = build_tree_with(&cfg(9, 100.0, Format::Cash, false), &s, 100_000_000).unwrap();
        let i = walk(&t, &[Action::Call, Action::Call]);
        assert!(acts(&t, i).contains(&Action::Call));
        let i = child(&t, i, Action::Call);
        assert!(!acts(&t, i).contains(&Action::Call));
    }
    #[test]
    fn no_limp_forbids_sb_limp() {
        let mut s = SizeSet::for_format(Format::Cash);
        s.limp = false;
        let t = build_tree_with(&cfg(2, 100.0, Format::Cash, false), &s, 1_000_000).unwrap();
        assert!(!acts(&t, 0).contains(&Action::Call));
    }
    #[test]
    fn cut_tree_size_identity() {
        for (format, stack, ante) in [(Format::Cash, 100.0, false), (Format::Tournament, 20.0, true)] {
            let mut s = SizeSet::for_format(format);
            let len = |p: u8, s: &SizeSet| build_tree_with(&cfg(p, stack, format, ante), s, 100_000_000).unwrap().nodes.len();
            for p in 3..=7u8 {
                let full = len(p, &s);
                let smaller = len(p - 1, &s);
                s.cut_first_fold = true;
                assert_eq!(len(p, &s), full - smaller + 1, "{p} {format:?}");
                s.cut_first_fold = false;
            }
        }
    }
    #[test]
    fn too_big_reports() {
        assert!(build_tree(&cfg(10, 100.0, Format::Cash, false), 1000).is_err());
    }
}
