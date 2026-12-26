//! Experiments that decide how Plan 2 saves memory. All on 100bb cash, flop cap 3.
//! Usage: experiment <precision|foldreuse|reach|cap|freeze> --iters <n> [--full]
//! (default tree = DEEPFOLD-compare sizes: open 2.5/3, no limp; --full = all cash sizes + limps)
use solver::cfr::{reach_probs, solve_with, Opts, Solution};
use solver::config::{Format, GameConfig, SizeSet};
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

fn reach(tree: &Tree, sol: &Solution, players: usize) -> Vec<(f32, [f32; C])> {
    reach_probs(tree, sol, players)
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

/// Like `diff`, but the trees may differ: compares only node pairs whose action lists are equal,
/// and descends along action labels present in both. Weights come from tree a.
fn diff_common(ta: &Tree, sa: &Solution, tb: &Tree, sb: &Solution, w: &[(f32, [f32; C])]) -> (f64, f64, f64, f64) {
    let (mut num, mut den, mut num1, mut den1, mut max1, mut skipped) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let mut stack = vec![(0usize, 0usize)];
    while let Some((a, b)) = stack.pop() {
        let (Node::Decision { actions: aa, .. }, Node::Decision { actions: ab, .. }) = (&ta.nodes[a], &tb.nodes[b]) else { continue };
        let (p, share) = &w[a];
        if aa.iter().map(|x| x.0).eq(ab.iter().map(|x| x.0)) {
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
        } else {
            skipped += *p as f64;
        }
        for x in aa {
            if let Some(y) = ab.iter().find(|y| y.0 == x.0) {
                stack.push((x.1, y.1));
            }
        }
    }
    (num / den, num1 / den1, max1, skipped / (den + skipped))
}

/// Open (raise or all-in) % per first-in seat along the fold line.
fn rfi(tree: &Tree, sol: &Solution, players: usize) -> String {
    let (mut node, mut out) = (0usize, vec![]);
    for _ in 0..players - 1 {
        let Node::Decision { actions, .. } = &tree.nodes[node] else { break };
        let (mut w, mut o) = (0f32, 0f32);
        for c in 0..C {
            let n = solver::hands::HandClass(c as u8).combos().len() as f32;
            let f: f32 = actions.iter().enumerate().filter(|(_, (a, _))| matches!(a, solver::tree::Action::Raise(_) | solver::tree::Action::AllIn)).map(|(k, _)| sol.strategy[node][k][c]).sum();
            w += n;
            o += n * f;
        }
        out.push(format!("{:.1}", 100.0 * o / w));
        node = actions[0].1;
    }
    out.join(" / ")
}

fn out_dir() -> String {
    std::env::var("EXP_DIR").unwrap_or(".".into())
}

/// Raw little-endian f32 dump of every strategy row, in node order (reach is not kept).
fn save(sol: &Solution, path: &str) {
    let mut b = Vec::new();
    for node in &sol.strategy {
        for row in node {
            for x in row {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    std::fs::write(path, b).expect("save");
}

fn load(tree: &Tree, path: &str) -> Solution {
    let b = std::fs::read(path).expect("load: run `experiment cap` first with the same --full and EXP_DIR");
    let mut it = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()));
    let strategy: Vec<Vec<[f32; C]>> = tree.nodes.iter().map(|n| match n {
        Node::Decision { actions, .. } => (0..actions.len()).map(|_| std::array::from_fn(|_| it.next().expect("file too short"))).collect(),
        _ => vec![],
    }).collect();
    assert!(it.next().is_none(), "file does not match tree");
    Solution { reach: vec![], strategy }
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
        "cap" => {
            // flop cap 3 (two seeds) vs flop cap 4, in parallel threads; saves the cap-3 result for "freeze"
            let s3 = SizeSet { max_flop: 3, ..sizes(full) };
            let s4 = SizeSet { max_flop: 4, ..sizes(full) };
            let t3 = build_tree_with(&cfg(6), &s3, 30_000_000).unwrap();
            let (a, b, f4) = std::thread::scope(|sc| {
                let h4 = sc.spawn(|| {
                    let t4 = build_tree_with(&cfg(6), &s4, 30_000_000).unwrap();
                    let s = solve_with(&t4, &cfg(6), &eq, iters, Opts::default());
                    (t4, s)
                });
                let ha = sc.spawn(|| solve_with(&t3, &cfg(6), &eq, iters, Opts::default()));
                let hb = sc.spawn(|| solve_with(&t3, &cfg(6), &eq, iters, seed2));
                (ha.join().unwrap(), hb.join().unwrap(), h4.join().unwrap())
            });
            let w = reach(&t3, &a, 6);
            println!("6인 오픈 비율(LJ/HJ/CO/BTN/SB): 3명 {} | 3명(다른 난수) {} | 4명 {}", rfi(&t3, &a, 6), rfi(&t3, &b, 6), rfi(&f4.0, &f4.1, 6));
            report("기준(3명끼리, 다른 난수)", diff(&t3, &b, 0, &t3, &a, 0, &w));
            let d = diff_common(&t3, &a, &f4.0, &f4.1, &w);
            report("플랍 최대 3명 vs 4명(같은 선택지가 있는 곳만)", (d.0, d.1, d.2));
            println!("  (선택지가 달라 비교에서 빠진 곳의 도달 비중 {:.2}%)", d.3 * 100.0);
            save(&a, &format!("{}/base6.bin", out_dir()));
        }
        "freeze" => {
            // freeze low-reach lines at 1/3 of the run; compare with the saved cap-3 result
            let t3 = build_tree_with(&cfg(6), &SizeSet { max_flop: 3, ..sizes(full) }, 30_000_000).unwrap();
            let a = load(&t3, &format!("{}/base6.bin", out_dir()));
            let w = reach(&t3, &a, 6);
            let at = iters / 3;
            let (f1, f2) = std::thread::scope(|sc| {
                let h1 = sc.spawn(|| solve_with(&t3, &cfg(6), &eq, iters, Opts { freeze: Some((at, 1e-3)), ..Opts::default() }));
                let h2 = sc.spawn(|| solve_with(&t3, &cfg(6), &eq, iters, Opts { freeze: Some((at, 1e-4)), ..Opts::default() }));
                (h1.join().unwrap(), h2.join().unwrap())
            });
            for (name, sol, th) in [("고정(도달 0.1% 미만)", &f1, 1e-3f32), ("고정(도달 0.01% 미만)", &f2, 1e-4)] {
                report(name, diff(&t3, sol, 0, &t3, &a, 0, &w));
                // frozen share measured on the unfrozen result's reach, as a memory-saving estimate
                let (mut tot, mut fr) = (0f64, 0f64);
                for (i, n) in t3.nodes.iter().enumerate() {
                    if let Node::Decision { actions, .. } = n {
                        tot += actions.len() as f64;
                        if w[i].0 < th { fr += actions.len() as f64; }
                    }
                }
                println!("  고정 대상 메모리 비율(어림) {:.1}% → 1바이트 저장 시 계산 메모리 약 {:.0}% 수준", fr / tot * 100.0, (1.0 - fr / tot * 7.0 / 8.0) * 100.0);
                println!("  오픈 비율: {}", rfi(&t3, sol, 6));
            }
        }
        x => panic!("unknown experiment {x}"),
    }
    println!("({iters}회, {}, {:.0}초)", if full { "전체 크기" } else { "축소 크기" }, t0.elapsed().as_secs_f64());
}
