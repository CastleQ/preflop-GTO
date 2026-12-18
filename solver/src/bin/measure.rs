use solver::cfr::solve;
use solver::config::{Format, GameConfig};
use solver::terminal::Tables;
use solver::tree::{build_tree, Node};

const STACKS: [f32; 10] = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0];

/// One table row per combination; returns the markdown table and a totals line.
fn measure_table(max_nodes: usize) -> String {
    let mut out = String::from("| 인원 | 형식 | 스택(bb) | 앤티 | 전체 노드 | 결정 노드 | 예상 결과 바이트 | 상태 |\n|---|---|---|---|---|---|---|---|\n");
    let (mut tot_nodes, mut tot_bytes, mut over) = (0usize, 0usize, 0usize);
    for players in 2..=10u8 {
        for format in [Format::Cash, Format::Tournament] {
            for stack_bb in STACKS {
                let antes: &[bool] = if format == Format::Tournament { &[false, true] } else { &[false] };
                for &ante in antes {
                    let cfg = GameConfig { players, stack_bb, format, ante };
                    let fmt = if format == Format::Cash { "캐시" } else { "토너" };
                    let head = format!("| {players} | {fmt} | {stack_bb} | {} |", if ante { "켬" } else { "끔" });
                    match build_tree(&cfg, max_nodes) {
                        Ok(t) => {
                            let (mut dec, mut bytes) = (0usize, 0usize);
                            for n in &t.nodes {
                                if let Node::Decision { actions, .. } = n { dec += 1; bytes += actions.len() * 169 * 4; }
                            }
                            tot_nodes += t.nodes.len(); tot_bytes += bytes;
                            out += &format!("{head} {} | {dec} | {bytes} | ok |\n", t.nodes.len());
                        }
                        Err(_) => { over += 1; out += &format!("{head} - | - | - | 상한 초과 |\n"); }
                    }
                }
            }
        }
    }
    out += &format!("\n합계(ok 행): 노드 {tot_nodes}, 결과 {tot_bytes} 바이트 ({:.2} GB), 상한 초과 {over}행\n", tot_bytes as f64 / 1e9);
    out
}

fn peak_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse().ok()))
        .unwrap_or(0)
}

fn solve_sample(iters: u32, max_nodes: usize) {
    let eq = Tables::load();
    println!("\n## 표본 계산 ({iters}회, 100bb 캐시; 메모리는 누적 최대치 VmHWM)");
    for players in [2u8, 6, 9] {
        let cfg = GameConfig { players, stack_bb: 100.0, format: Format::Cash, ante: false };
        let Ok(tree) = build_tree(&cfg, max_nodes) else { println!("- {players}인: 상한 초과, 건너뜀"); continue };
        let t = std::time::Instant::now();
        let _ = solve(&tree, &cfg, &eq, iters);
        println!("- {players}인: 노드 {}, {:.1}초, 최대 메모리 {} MB", tree.nodes.len(), t.elapsed().as_secs_f64(), peak_kb() / 1024);
    }
}

/// Usage: measure --max-nodes <n> [--solve-sample <iters>]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args.get(i + 1).unwrap_or_else(|| panic!("{k} 값 필요")).parse::<usize>().expect("숫자 필요"));
    let max_nodes = get("--max-nodes").expect("--max-nodes <n> 필요");
    print!("{}", measure_table(max_nodes));
    if let Some(iters) = get("--solve-sample") { solve_sample(iters as u32, max_nodes); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_big_is_reported_not_crash() {
        let out = measure_table(1000);
        let row = out.lines().find(|l| l.starts_with("| 10 | 캐시 | 100 |")).expect("row");
        assert!(row.contains("상한 초과"), "{row}");
    }
}
