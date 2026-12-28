//! Result files the site reads: one per config, streamed node by node from a `Run`.
//! Format: docs/result-format.md.
use crate::cfr::{f16_bits, f16_val, Run};
use crate::config::{seat_names, Format, GameConfig};
use crate::hands::{HandClass, NUM_CLASSES};
use crate::tree::{Action, Node, TerminalKind, Tree};
use std::collections::HashMap;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

const C: usize = NUM_CLASSES;
const MAGIC: &[u8; 5] = b"PFGR2";

pub struct ExportStats {
    pub nodes: u64,
    pub bytes: u64,
}

pub struct NodeRec {
    pub seat: u8,
    pub actions: Vec<Action>,
    pub reach: f32,
    pub range: [u8; 169],
    pub strat: Vec<[u8; 169]>,
    /// `ev[action][class]`: net bb from the start of the hand; NaN = no sample.
    pub ev: Vec<[f32; 169]>,
}

pub struct ResultFile {
    pub key: String,
    pub cut_first_fold: bool,
    pub nodes: HashMap<String, NodeRec>,
}

/// Up to one decimal, trailing ".0" dropped: 2.5 -> "2.5", 3.0 -> "3".
fn num(x: f32) -> String {
    let s = format!("{x:.1}");
    s.strip_suffix(".0").unwrap_or(&s).to_string()
}

/// e.g. `cash-6p-100bb`, `mtt-9p-20bb-ante`.
pub fn config_key(cfg: &GameConfig) -> String {
    let (f, ante) = match cfg.format {
        Format::Cash => ("cash", ""),
        Format::Tournament => ("mtt", if cfg.ante { "-ante" } else { "" }),
    };
    format!("{f}-{}p-{}bb{ante}", cfg.players, num(cfg.stack_bb))
}

/// e.g. `r2.5/f/c`; the root is `""`.
pub fn path_key(actions: &[Action]) -> String {
    let one = |a: &Action| match a {
        Action::Fold => "f".to_string(),
        Action::Check => "x".to_string(),
        Action::Call => "c".to_string(),
        Action::AllIn => "a".to_string(),
        Action::Raise(x) => format!("r{}", num(*x)),
    };
    actions.iter().map(one).collect::<Vec<_>>().join("/")
}

/// Which table and node the site shows for `path` in a `players` table: tables of 4+ players are
/// cut (their first seat's fold line is the next smaller table), so each leading fold there steps down one table.
pub fn lookup(players: u8, path: &[Action]) -> (u8, Vec<Action>) {
    let (mut p, mut i) = (players, 0);
    while p >= 4 && path.get(i) == Some(&Action::Fold) {
        p -= 1;
        i += 1;
    }
    (p, path[i..].to_vec())
}

fn q(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

impl Run<'_> {
    /// Writes the result file without building a full `Solution`: each decision node's strategy is
    /// read from the strategy sums, written, and dropped. Nodes reached less often than `min_reach`
    /// are left out with their whole subtree (a child is never reached more often than its parent);
    /// the root is always written. Writes `<path>.tmp`, then renames it over `path`.
    pub fn export(&self, cfg: &GameConfig, path: &Path, min_reach: f32) -> io::Result<ExportStats> {
        let tree = self.tree();
        let cut = matches!(&tree.nodes[0], Node::Decision { actions, .. }
            if matches!(tree.nodes[actions[0].1], Node::Terminal { kind: TerminalKind::Elsewhere, .. }));
        let seats: Vec<String> = seat_names(cfg.players).iter().map(|s| format!("\"{s}\"")).collect();
        let format = if cfg.format == Format::Cash { "cash" } else { "mtt" };
        let header = format!(
            "{{\"key\":\"{}\",\"players\":{},\"stack_bb\":{},\"format\":\"{format}\",\"ante\":{},\"iters\":{},\"min_reach\":{},\"cut_first_fold\":{cut},\"seats\":[{}]}}",
            config_key(cfg), cfg.players, cfg.stack_bb, cfg.ante, self.done(), min_reach, seats.join(",")
        );
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let mut w = BufWriter::new(std::fs::File::create(&tmp)?);
        w.write_all(MAGIC)?;
        w.write_all(&(header.len() as u32).to_le_bytes())?;
        w.write_all(header.as_bytes())?;
        let count_at = (MAGIC.len() + 4 + header.len()) as u64;
        w.write_all(&0u32.to_le_bytes())?; // node count, patched at the end
        let combos: [f32; C] = std::array::from_fn(|c| HandClass(c as u8).combos().len() as f32);
        let mut r = [[0f32; C]; 10];
        for s in r.iter_mut().take(cfg.players as usize) {
            *s = combos.map(|x| x / 1326.0);
        }
        let mut ex = Ex { run: self, tree, w: &mut w, players: cfg.players as usize, min_reach, combos, nodes: 0, path: vec![] };
        ex.go(0, &r)?;
        let nodes = ex.nodes;
        w.seek(SeekFrom::Start(count_at))?;
        w.write_all(&(nodes as u32).to_le_bytes())?;
        let f = w.into_inner()?;
        f.sync_all()?;
        let bytes = f.metadata()?.len();
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(ExportStats { nodes, bytes })
    }
}

struct Ex<'r, 'a, W: Write> {
    run: &'r Run<'a>,
    tree: &'a Tree,
    w: &'r mut W,
    players: usize,
    min_reach: f32,
    combos: [f32; C],
    nodes: u64,
    path: Vec<Action>,
}

impl<W: Write> Ex<'_, '_, W> {
    /// `r[seat][class]`: probability that seat holds a hand of that class and played to `node`.
    fn go(&mut self, node: usize, r: &[[f32; C]; 10]) -> io::Result<()> {
        let Node::Decision { seat, actions, .. } = &self.tree.nodes[node] else { return Ok(()) };
        // players independent, as in `reach_probs` (ignores card removal between players)
        let reach: f32 = r.iter().take(self.players).map(|x| x.iter().sum::<f32>()).product();
        if node != 0 && reach < self.min_reach {
            return Ok(());
        }
        let (s, n) = (*seat as usize, actions.len());
        let strat = self.run.node_strategy(node, n);
        let key = path_key(&self.path);
        let w = &mut *self.w;
        w.write_all(&(key.len() as u16).to_le_bytes())?;
        w.write_all(key.as_bytes())?;
        w.write_all(&[*seat, n as u8])?;
        for (a, _) in actions {
            let (kind, amount) = match a {
                Action::Fold => (0u8, 0.0f32),
                Action::Check => (1, 0.0),
                Action::Call => (2, 0.0),
                Action::Raise(x) => (3, *x),
                Action::AllIn => (4, 0.0),
            };
            w.write_all(&[kind])?;
            w.write_all(&amount.to_le_bytes())?;
        }
        w.write_all(&reach.to_le_bytes())?;
        // share of each class's combos still in the actor's range (1 at the root)
        let range: [u8; C] = std::array::from_fn(|c| q(r[s][c] * 1326.0 / self.combos[c]));
        w.write_all(&range)?;
        for row in &strat {
            w.write_all(&row.map(q))?;
        }
        for row in self.run.node_ev(node, n) {
            // f16 values decoded from the EV buffer re-encode exactly with zero rounding bits
            let b: Vec<u8> = row.iter().flat_map(|&x| f16_bits(x, 0).to_le_bytes()).collect();
            w.write_all(&b)?;
        }
        self.nodes += 1;
        for (k, &(a, child)) in actions.iter().enumerate() {
            let mut nr = *r;
            for c in 0..C {
                nr[s][c] *= strat[k][c];
            }
            self.path.push(a);
            self.go(child, &nr)?;
            self.path.pop();
        }
        Ok(())
    }
}

pub fn read_result(bytes: &[u8]) -> Result<ResultFile, String> {
    let mut p = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = bytes.get(p..p + n).ok_or("결과 파일이 잘림")?;
        p += n;
        Ok(s)
    };
    if take(5)? != MAGIC {
        return Err("결과 파일이 아님".into());
    }
    let u32_ = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let hlen = u32_(take(4)?) as usize;
    let header = std::str::from_utf8(take(hlen)?).map_err(|_| "헤더가 UTF-8이 아님")?.to_string();
    let key = header
        .split_once("\"key\":\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .ok_or("헤더에 key 없음")?
        .0
        .to_string();
    let cut_first_fold = header.contains("\"cut_first_fold\":true");
    let count = u32_(take(4)?);
    let mut nodes = HashMap::new();
    for _ in 0..count {
        let klen = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
        let path = std::str::from_utf8(take(klen)?).map_err(|_| "경로가 UTF-8이 아님")?.to_string();
        let sn = take(2)?;
        let (seat, n) = (sn[0], sn[1] as usize);
        let mut actions = vec![];
        for _ in 0..n {
            let b = take(5)?;
            let amount = f32::from_le_bytes(b[1..].try_into().unwrap());
            actions.push(match b[0] {
                0 => Action::Fold,
                1 => Action::Check,
                2 => Action::Call,
                3 => Action::Raise(amount),
                4 => Action::AllIn,
                k => return Err(format!("알 수 없는 행동 종류 {k}")),
            });
        }
        let reach = f32::from_le_bytes(take(4)?.try_into().unwrap());
        let range: [u8; C] = take(C)?.try_into().unwrap();
        let strat = (0..n).map(|_| take(C).map(|b| b.try_into().unwrap())).collect::<Result<_, _>>()?;
        let ev = (0..n)
            .map(|_| take(2 * C).map(|b| std::array::from_fn(|c| f16_val(u16::from_le_bytes([b[2 * c], b[2 * c + 1]])))))
            .collect::<Result<_, _>>()?;
        if nodes.contains_key(&path) {
            return Err(format!("결과 파일에 같은 경로가 두 번 있음: \"{path}\""));
        }
        nodes.insert(path, NodeRec { seat, actions, reach, range, strat, ev });
    }
    if p != bytes.len() {
        return Err("결과 파일 끝에 남는 데이터".into());
    }
    Ok(ResultFile { key, cut_first_fold, nodes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfr::{solve_with, Opts, Run};
    use crate::config::{Format, GameConfig, SizeSet};
    use crate::terminal::Tables;
    use crate::tree::{build_tree, build_tree_with, Action};

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("pfgr-{}-{name}", std::process::id()))
    }

    #[test]
    fn export_roundtrip_hu() {
        let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: true };
        let tree = build_tree(&cfg, 1_000_000).unwrap();
        let eq = Tables::load();
        let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
        run.step(1_000_000);
        let path = tmp("hu.pfgr");
        let stats = run.export(&cfg, &path, 1e-4).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(stats.bytes, bytes.len() as u64);
        let f = read_result(&bytes).unwrap();
        assert_eq!(f.key, "mtt-2p-10bb-ante");
        assert!(!f.cut_first_fold);
        assert_eq!(f.nodes.len() as u64, stats.nodes);
        let sol = solve_with(&tree, &cfg, &eq, 1_000_000, Opts::default());
        let root = &f.nodes[""];
        assert_eq!(root.seat, 0);
        assert!((root.reach - 1.0).abs() < 1e-5);
        assert!(root.range.iter().all(|&x| x == 255));
        for (a, row) in root.strat.iter().enumerate() {
            for c in 0..169 {
                assert!((row[c] as f32 / 255.0 - sol.strategy[0][a][c]).abs() <= 1.0 / 255.0);
            }
        }
        let bb = &f.nodes["a"];
        assert_eq!(bb.seat, 1);
        assert_eq!(bb.actions, vec![Action::Fold, Action::Call]);
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn ev_survives_export() {
        let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: false };
        let tree = build_tree(&cfg, 1_000_000).unwrap();
        let eq = Tables::load();
        let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
        run.step(1_000_000);
        run.compute_ev(100_000);
        let path = tmp("ev.pfgr");
        run.export(&cfg, &path, 1e-4).unwrap();
        let f = read_result(&std::fs::read(&path).unwrap()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let root = &f.nodes[""];
        assert_eq!(root.ev.len(), root.actions.len());
        assert!(root.ev[0].iter().all(|&v| (v + 0.5).abs() < 0.01), "{:?}", root.ev[0]);
    }

    #[test]
    fn rare_nodes_dropped() {
        let cfg = GameConfig { players: 6, stack_bb: 30.0, format: Format::Cash, ante: false };
        let tree = build_tree(&cfg, 50_000_000).unwrap();
        let eq = Tables::load();
        let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
        run.step(200_000);
        let path = tmp("rare.pfgr");
        run.export(&cfg, &path, 0.01).unwrap();
        let f = read_result(&std::fs::read(&path).unwrap()).unwrap();
        // every path key is unique: the full export has as many keys as nodes
        let all = run.export(&cfg, &path, 0.0).unwrap();
        assert_eq!(read_result(&std::fs::read(&path).unwrap()).unwrap().nodes.len() as u64, all.nodes);
        std::fs::remove_file(&path).unwrap();
        assert!(f.nodes.contains_key(""));
        assert!(f.nodes.len() > 1);
        assert!(f.nodes.values().all(|n| n.reach >= 0.01));
    }

    #[test]
    fn cut_table_skips_fold_line() {
        let eq = Tables::load();
        for (players, want) in [(4, true), (3, false)] {
            let cfg = GameConfig { players, stack_bb: 20.0, format: Format::Tournament, ante: false };
            let sizes = SizeSet { cut_first_fold: true, ..SizeSet::for_format(cfg.format) };
            let tree = build_tree_with(&cfg, &sizes, 10_000_000).unwrap();
            let mut run = Run::new(&tree, &cfg, &eq, Opts::default());
            run.step(10_000);
            let path = tmp(&format!("cut{players}.pfgr"));
            run.export(&cfg, &path, 0.0).unwrap();
            let f = read_result(&std::fs::read(&path).unwrap()).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!(f.cut_first_fold, want);
            assert_eq!(f.nodes.keys().any(|k| k.starts_with('f')), !want);
        }
    }

    #[test]
    fn duplicate_path_is_rejected() {
        let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: false };
        let tree = build_tree(&cfg, 1_000_000).unwrap();
        let eq = Tables::load();
        let path = tmp("dup.pfgr");
        // min_reach above 1 keeps only the root
        Run::new(&tree, &cfg, &eq, Opts::default()).export(&cfg, &path, 2.0).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let count_at = 9 + u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
        let root = bytes[count_at + 4..].to_vec();
        bytes.extend_from_slice(&root);
        bytes[count_at..count_at + 4].copy_from_slice(&2u32.to_le_bytes());
        let r = read_result(&bytes).err();
        assert!(r.as_ref().is_some_and(|e| e.contains("두 번")), "{r:?}");
    }

    #[test]
    fn fold_path_maps_to_smaller_table() {
        use Action::*;
        assert_eq!(lookup(6, &[Fold, Fold, Raise(2.5)]), (4, vec![Raise(2.5)]));
        assert_eq!(lookup(4, &[Fold, Fold, Check]), (3, vec![Fold, Check]));
        assert_eq!(lookup(3, &[Fold]), (3, vec![Fold]));
        assert_eq!(lookup(2, &[Fold]), (2, vec![Fold]));
    }

    #[test]
    fn config_key_examples() {
        assert_eq!(config_key(&GameConfig { players: 6, stack_bb: 100.0, format: Format::Cash, ante: false }), "cash-6p-100bb");
        assert_eq!(config_key(&GameConfig { players: 9, stack_bb: 20.0, format: Format::Tournament, ante: true }), "mtt-9p-20bb-ante");
    }

    #[test]
    fn path_key_examples() {
        use Action::*;
        assert_eq!(path_key(&[Raise(2.5), Fold, Call]), "r2.5/f/c");
        assert_eq!(path_key(&[Check, AllIn, Raise(3.0), Raise(19.8)]), "x/a/r3/r19.8");
        assert_eq!(path_key(&[]), "");
    }
}
