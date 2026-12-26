use solver::cfr::{exploitability_hu, solve};
use solver::config::{Format, GameConfig, SizeSet};
use solver::hands::HandClass;
use solver::terminal::Tables;
use solver::tree::{build_tree_with, Action, Node};
use std::time::Instant;

/// Tiny reader for the reference file: returns (sbPush, bbCall) per class; a missing hand means 0.
fn json_stack(txt: &str, stack: u32) -> (Vec<f32>, Vec<f32>) {
    let key = format!("\"stack\": {stack},");
    let start = txt.find(&key).expect("stack entry");
    let rest = &txt[start..];
    let end = rest[1..].find("\"stack\":").map(|e| e + 1).unwrap_or(rest.len());
    let block = &rest[..end];
    let map = |name: &str| {
        let s = block.find(&format!("\"{name}\"")).unwrap();
        let body = &block[s..];
        let body = &body[body.find('{').unwrap() + 1..body.find('}').unwrap()];
        let mut out = vec![0.0f32; 169];
        for kv in body.split(',').filter(|x| !x.trim().is_empty()) {
            let (k, v) = kv.split_once(':').unwrap();
            let c = HandClass::from_str(k.trim().trim_matches('"')).unwrap();
            out[c.0 as usize] = v.trim().parse().unwrap();
        }
        out
    };
    (map("sbPush"), map("bbCall"))
}

#[test]
#[cfg_attr(debug_assertions, ignore)] // slow in debug; run with --release
fn matches_published_nash_10bb() {
    let cfg = GameConfig { players: 2, stack_bb: 10.0, format: Format::Tournament, ante: false };
    let sizes = SizeSet { open: vec![], threebet: vec![], fourbet: vec![], limp: false, max_flop: 3, cut_first_fold: false };
    let tree = build_tree_with(&cfg, &sizes, 1000).unwrap();
    let Node::Decision { actions, .. } = &tree.nodes[0] else { panic!() };
    assert_eq!(actions.iter().map(|a| a.0).collect::<Vec<_>>(), vec![Action::Fold, Action::AllIn]);
    let bb_node = actions[1].1;
    let Node::Decision { seat: 1, actions: bb_acts, .. } = &tree.nodes[bb_node] else { panic!() };
    assert_eq!(bb_acts.iter().map(|a| a.0).collect::<Vec<_>>(), vec![Action::Fold, Action::Call]);

    let eq = Tables::load();
    let t = Instant::now();
    let sol = solve(&tree, &cfg, &eq, ITERS);
    let solve_time = t.elapsed();
    let expl = exploitability_hu(&tree, &cfg, &eq, &sol);

    let txt = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/pushfold-hu-nash.json")).unwrap();
    let (push, call) = json_stack(&txt, 10);
    let push_ok = (0..169).filter(|&c| (sol.strategy[0][1][c] - push[c]).abs() <= 0.1).count();
    let call_ok = (0..169).filter(|&c| (sol.strategy[bb_node][1][c] - call[c]).abs() <= 0.1).count();
    for c in 0..169 {
        let (p, q) = (sol.strategy[0][1][c], sol.strategy[bb_node][1][c]);
        if (p - push[c]).abs() > 0.1 || (q - call[c]).abs() > 0.1 {
            println!("{:4} push {p:.2} (ref {:.2})  call {q:.2} (ref {:.2})", HandClass(c as u8).name(), push[c], call[c]);
        }
    }
    println!("iters {ITERS}, solve {solve_time:?}, push match {push_ok}/169, call match {call_ok}/169, exploitability {expl:.3} bb/100");
    // Push bar is 150, not 160: the reference itself is approximate (fictitious play on Monte Carlo
    // equity), the exact Nash on our equity table matches it on only 159/169 push classes, and the
    // misses are EV-indifferent border hands. Exploitability below is the real correctness gate.
    assert!(push_ok >= 150, "push match {push_ok}");
    assert!(call_ok >= 160, "call match {call_ok}");
    assert!(expl < 0.5, "exploitability {expl}");
}

// ~4s in release (was ~9s before the no-alloc hot path). 200M iters (old averaging): push 158 / call 163, expl 0.094.
// Known gap: the exact Nash on our equity2 table (vector CFR+, expl ~0) matches the reference only
// on 159/169 push classes (marginal hands like 74s/76o/53s vs J2s/Q5o), hence the push bar of 150.
const ITERS: u64 = 50_000_000;
