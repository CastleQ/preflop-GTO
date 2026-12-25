//! Experiments that decide how Plan 2 saves memory. All on 100bb cash, flop cap 3.
//! Usage: experiment <precision|foldreuse|reach> --iters <n> [--full]
//! (default tree = DEEPFOLD-compare sizes: open 2.5/3, no limp; --full = all cash sizes + limps)
use solver::cfr::{solve_with, Opts, Solution};
use solver::config::{Format, GameConfig, SizeSet};
use solver::hands::HandClass;
use solver::terminal::Tables;
use solver::tree::{build_tree_with, Node, Tree};

const C: usize = 169;

fn sizes(full: bool) -> SizeSet {
    let d = SizeSet::for_format(Format::Cash);
    if full { d } else { SizeSet { open: vec![2.5, 3.0], limp: false, ..d } }
}

fn cfg(players: u8) -> GameConfig {
    GameConfig { players, stack_bb: 100.0, format: Format::Cash, ante: false }
}

/// Per node: probability the node is reached, and each acting class's share at it.
/// Classes are combo-weighted and players independent (ignores card removal between players).
fn reach(tree: &Tree, sol: &Solution, players: usize) -> Vec<(f32, [f32; C])> {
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

/// Walks two trees with identical shape below (na, nb) and returns
/// (reach-weighted mean of total-variation distance between the two strategies, same over nodes reached >= 1%, max over nodes reached >= 1%).
fn diff(ta: &Tree, sa: &Solution, na: usize, tb: &Tree, sb: &Solution, nb: usize, w: &[(f32, [f32; C])]) -> (f64, f64, f64) {
    let (mut num, mut den, mut num1, mut den1, mut max1) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut stack = vec![(na, nb)];
    while let Some((a, b)) = stack.pop() {
        let (Node::Decision { actions: aa, .. }, Node::Decision { actions: ab, .. }) = (&ta.nodes[a], &tb.nodes[b]) else { continue };
        assert_eq!(aa.iter().map(|x| x.0).collect::<Vec<_>>(), ab.iter().map(|x| x.0).collect::<Vec<_>>(), "tree shapes differ");
        let (p, share) = &w[b];
        let tv: f64 = (0..C)
            .map(|c| share[c] as f64 * (0..aa.len()).map(|k| (sa.strategy[a][k][c] - sb.strategy[b][k][c]).abs() as f64).sum::<f64>() / 2.0)
            .sum();
        num += *p as f64 * tv;
        den += *p as f64;
        if *p >= 0.01 {
            num1 += *p as f64 * tv;
            den1 += *p as f64;
            max1 = max1.max(tv);
        }
        stack.extend(aa.iter().zip(ab).map(|(x, y)| (x.1, y.1)));
    }
    (num / den, num1 / den1, max1)
}

fn report(name: &str, d: (f64, f64, f64)) {
    println!("{name}: 전체 평균 차이 {:.2}%p, 도달 1% 이상 줄기 평균 {:.2}%p, 최대 {:.2}%p", d.0 * 100.0, d.1 * 100.0, d.2 * 100.0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let iters: u32 = get("--iters").expect("--iters <n>").parse().unwrap();
    let full = args.iter().any(|a| a == "--full");
    let eq = Tables::load();
    let seed2 = Opts { seed: 12345, ..Opts::default() };
    let t0 = std::time::Instant::now();
    match args[1].as_str() {
        "precision" => {
            let tree = build_tree_with(&cfg(6), &sizes(full), 30_000_000).unwrap();
            let a = solve_with(&tree, &cfg(6), &eq, iters, Opts::default());
            let b = solve_with(&tree, &cfg(6), &eq, iters, seed2);
            let h = solve_with(&tree, &cfg(6), &eq, iters, Opts { bf16: true, ..Opts::default() });
            let w = reach(&tree, &a, 6);
            report("기준(같은 방식, 다른 난수)", diff(&tree, &b, 0, &tree, &a, 0, &w));
            report("작게 저장(bf16)", diff(&tree, &h, 0, &tree, &a, 0, &w));
        }
        "foldreuse" => {
            let t7 = build_tree_with(&cfg(7), &sizes(full), 30_000_000).unwrap();
            let t6 = build_tree_with(&cfg(6), &sizes(full), 30_000_000).unwrap();
            let s7 = solve_with(&t7, &cfg(7), &eq, iters, Opts::default());
            let s6 = solve_with(&t6, &cfg(6), &eq, iters, Opts::default());
            let s6b = solve_with(&t6, &cfg(6), &eq, iters, seed2);
            let w = reach(&t6, &s6, 6);
            let Node::Decision { actions, .. } = &t7.nodes[0] else { panic!() };
            report("기준(6인끼리, 다른 난수)", diff(&t6, &s6b, 0, &t6, &s6, 0, &w));
            report("7인 UTG 폴드 뒤 vs 6인", diff(&t7, &s7, actions[0].1, &t6, &s6, 0, &w));
        }
        "reach" => {
            let tree = build_tree_with(&cfg(6), &sizes(full), 30_000_000).unwrap();
            let sol = solve_with(&tree, &cfg(6), &eq, iters, Opts::default());
            let w = reach(&tree, &sol, 6);
            let mut total = 0f64;
            let mut below = [0f64; 4];
            let th = [1e-2, 1e-3, 1e-4, 1e-5];
            for (i, n) in tree.nodes.iter().enumerate() {
                if let Node::Decision { actions, .. } = n {
                    let m = actions.len() as f64;
                    total += m;
                    for (k, &t) in th.iter().enumerate() {
                        if w[i].0 < t { below[k] += m; }
                    }
                }
            }
            println!("6인 결정 노드 메모리 중 도달 확률이 아래보다 낮은 줄기의 비율:");
            for (k, t) in ["1%", "0.1%", "0.01%", "0.001%"].iter().enumerate() {
                println!("- {t} 미만: {:.1}%", below[k] / total * 100.0);
            }
        }
        x => panic!("unknown experiment {x}"),
    }
    println!("({iters}회, {}, {:.0}초)", if full { "전체 크기" } else { "축소 크기" }, t0.elapsed().as_secs_f64());
}
