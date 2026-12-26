use solver::cfr::solve;
use solver::config::{seat_names, Format, GameConfig, SizeSet};
use solver::deepfold::raise_freq;
use solver::hands::HandClass;
use solver::terminal::Tables;
use solver::tree::{build_tree_with, Action, Node};

/// Usage: compare_deepfold [--realize-oop <f32>] [--iters <n>]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let mut eq = Tables::load();
    if let Some(v) = get("--realize-oop") { eq.realize_oop = v.parse().unwrap(); }
    let iters: u64 = get("--iters").map_or(1_000_000, |v| v.parse().unwrap());

    let cfg = GameConfig { players: 6, stack_bb: 100.0, format: Format::Cash, ante: false };
    let d = SizeSet::for_format(Format::Cash);
    let sizes = SizeSet { open: vec![2.5, 3.0], threebet: d.threebet, fourbet: d.fourbet, limp: false, max_flop: 3, cut_first_fold: false };
    let tree = build_tree_with(&cfg, &sizes, 3_000_000).expect("tree");
    let sol = solve(&tree, &cfg, &eq, iters);

    println!("realize_oop={} iters={iters}", eq.realize_oop);
    println!("pos  ours_open%  deepfold_open%  mean_abs_diff");
    let names = seat_names(6);
    let (mut node, mut score) = (0usize, 0.0f32);
    for (i, (ours, theirs)) in [("LJ", "UTG"), ("HJ", "MP"), ("CO", "CO"), ("BTN", "BTN"), ("SB", "SB")].iter().enumerate() {
        assert_eq!(names[i], *ours);
        let Node::Decision { actions, .. } = &tree.nodes[node] else { panic!() };
        let df = raise_freq(theirs);
        let (mut w, mut o, mut t, mut diff) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for c in 0..169 {
            let n = HandClass(c as u8).combos().len() as f32;
            let f: f32 = actions.iter().enumerate()
                .filter(|(_, (a, _))| matches!(a, Action::Raise(_) | Action::AllIn))
                .map(|(k, _)| sol.strategy[node][k][c]).sum();
            w += n; o += n * f; t += n * df[c]; diff += n * (f - df[c]).abs();
        }
        println!("{ours:<4} {:>9.1} {:>14.1} {:>14.4}", 100.0 * o / w, 100.0 * t / w, diff / w);
        score += diff / w / 5.0;
        node = actions[0].1; // Fold -> next seat
        assert!(matches!(actions[0].0, Action::Fold));
    }
    println!("score={score:.4}");
}
