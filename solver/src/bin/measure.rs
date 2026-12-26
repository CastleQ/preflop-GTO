use solver::cfr::solve;
use solver::config::{Format, GameConfig, SizeSet};
use solver::terminal::Tables;
use solver::tree::{build_tree_with, Node};

const STACKS: [f32; 10] = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0];

fn sizes(format: Format, max_flop: u8) -> SizeSet {
    SizeSet { max_flop, ..SizeSet::for_format(format) }
}

fn cut_sizes(format: Format, max_flop: u8) -> SizeSet {
    SizeSet { cut_first_fold: true, ..sizes(format, max_flop) }
}

/// One table row per combination; returns the markdown table and a totals line.
fn measure_table(max_nodes: usize, caps: &[u8]) -> String {
    let mut out = String::from("| 플랍 최대 | 인원 | 형식 | 스택(bb) | 앤티 | 전체 노드 | 결정 노드 | 예상 결과 바이트 | 잘라낸 노드 | 상태 |\n|---|---|---|---|---|---|---|---|---|---|\n");
    let (mut tot_nodes, mut tot_bytes, mut over) = (0usize, 0usize, 0usize);
    for &cap in caps {
    for players in 2..=10u8 {
        for format in [Format::Cash, Format::Tournament] {
            for stack_bb in STACKS {
                let antes: &[bool] = if format == Format::Tournament { &[false, true] } else { &[false] };
                for &ante in antes {
                    let cfg = GameConfig { players, stack_bb, format, ante };
                    let fmt = if format == Format::Cash { "캐시" } else { "토너" };
                    let head = format!("| {cap} | {players} | {fmt} | {stack_bb} | {} |", if ante { "켬" } else { "끔" });
                    let cut = build_tree_with(&cfg, &cut_sizes(format, cap), max_nodes).map_or("-".into(), |t| t.nodes.len().to_string());
                    match build_tree_with(&cfg, &sizes(format, cap), max_nodes) {
                        Ok(t) => {
                            let (mut dec, mut bytes) = (0usize, 0usize);
                            for n in &t.nodes {
                                if let Node::Decision { actions, .. } = n { dec += 1; bytes += actions.len() * 169 * 4; }
                            }
                            tot_nodes += t.nodes.len(); tot_bytes += bytes;
                            out += &format!("{head} {} | {dec} | {bytes} | {cut} | ok |\n", t.nodes.len());
                        }
                        Err(_) => { over += 1; out += &format!("{head} - | - | - | {cut} | 상한 초과 |\n"); }
                    }
                }
            }
        }
    }
    }
    out += &format!("\n합계(ok 행): 노드 {tot_nodes}, 결과 {tot_bytes} 바이트 ({:.2} GB), 상한 초과 {over}행\n", tot_bytes as f64 / 1e9);
    out
}

/// Linux only: clear_refs=5 resets VmHWM to the current RSS (Linux 4.0+).
fn reset_peak() { let _ = std::fs::write("/proc/self/clear_refs", "5"); }

fn peak_mb() -> String {
    std::fs::read_to_string("/proc/self/status").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .map_or("unknown".into(), |kb| format!("{} MB", kb / 1024))
}

/// Bytes solve() needs for regret + strategy sums (bf16 each).
fn solve_bytes(t: &solver::tree::Tree) -> u64 {
    solver::cfr::entries(t) * 4
}

/// Linux only: MemAvailable in bytes, None if unreadable.
fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some(s.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

fn solve_sample(iters: u64, max_nodes: usize, cap: u8, players_list: &[u8]) {
    let eq = Tables::load();
    println!("\n## 표본 계산 ({iters}회, 100bb 캐시, 플랍 최대 {cap}명; 메모리는 샘플별 VmHWM, 리눅스 전용)");
    for &players in players_list {
        let cfg = GameConfig { players, stack_bb: 100.0, format: Format::Cash, ante: false };
        let Ok(tree) = build_tree_with(&cfg, &sizes(Format::Cash, cap), max_nodes) else { println!("- {players}인: 상한 초과, 건너뜀"); continue };
        let need = solve_bytes(&tree);
        // measured peak is 2.2-2.45x the regret+sum arrays (tree, f32 result copy), so require 2.5x
        if mem_available().is_some_and(|a| need as f64 * 2.5 > a as f64 * 0.9) {
            println!("- {players}인: 노드 {}, 계산 메모리 약 {:.1} GB 필요 → 이 기계 여유 메모리 부족, 건너뜀", tree.nodes.len(), need as f64 / 1e9);
            continue;
        }
        reset_peak();
        let t = std::time::Instant::now();
        let _ = solve(&tree, &cfg, &eq, iters);
        println!("- {players}인: 노드 {}, {:.1}초 ({:.2}초/10만 회), 계산 메모리 예상 {:.2} GB, 최대 메모리 {}", tree.nodes.len(), t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64() * 1e5 / iters as f64, need as f64 / 1e9, peak_mb());
    }
}

/// Usage: measure --max-nodes <n> [--caps 3,4] [--no-table] [--solve-sample <iters> --players 2,6,9]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args.get(i + 1).unwrap_or_else(|| panic!("{k} 값 필요")).clone());
    let max_nodes: usize = get("--max-nodes").expect("--max-nodes <n> 필요").parse().expect("숫자 필요");
    let list = |k: &str, d: &str| -> Vec<u8> { get(k).unwrap_or(d.into()).split(',').map(|x| x.parse().expect("숫자 목록 필요")).collect() };
    let caps = list("--caps", "3,4");
    if !args.iter().any(|a| a == "--no-table") { print!("{}", measure_table(max_nodes, &caps)); }
    if let Some(v) = get("--solve-sample") {
        for &cap in &caps { solve_sample(v.parse().expect("--solve-sample <u64> 필요"), max_nodes, cap, &list("--players", "2,6,9")); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_big_is_reported_not_crash() {
        let out = measure_table(1000, &[3]);
        let row = out.lines().find(|l| l.starts_with("| 3 | 10 | 캐시 | 100 |")).expect("row");
        assert!(row.contains("상한 초과"), "{row}");
    }
}
