//! The 240 batch configs, their iteration counts and memory/time estimates.
use crate::cfr::{run_bytes, Run};
use crate::config::{Format, GameConfig, SizeSet};
use crate::hands::HandClass;
use crate::tree::{build_tree_with, Tree};

pub const STACKS: [f32; 10] = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0];
/// With `max_flop: 3` no cut tree of the 240 exceeds this (docs/measurements/2026-12-measure.md).
pub const MAX_NODES: usize = 30_000_000;

#[derive(Clone, Debug)]
pub struct Job {
    pub cfg: GameConfig,
    pub iters: u64,
    pub est_bytes: u64,
    pub est_secs: f64,
}

pub fn default_iters(players: u8) -> u64 {
    match players {
        2 => 50_000_000,
        3 => 100_000_000,
        4 => 200_000_000,
        5 => 300_000_000,
        _ => 500_000_000,
    }
}

/// Seconds per 100k iterations measured at 100bb cash (2-7 players); 8-10 are a guess (not measured).
pub fn est_secs(players: u8, iters: u64) -> f64 {
    let per = match players {
        2 => 0.05,
        3 => 0.14,
        4 => 0.52,
        5 => 0.99,
        6 => 1.55,
        7 => 1.95,
        _ => 2.5,
    };
    per * iters as f64 / 1e5
}

pub fn can_start(running: u64, next: u64, budget: u64) -> bool {
    running + next <= budget
}

/// The batch tree: the format's sizes, first-seat fold cut (applied by the builder for 4+ players).
pub fn build(cfg: &GameConfig) -> Tree {
    let sizes = SizeSet { cut_first_fold: true, ..SizeSet::for_format(cfg.format) };
    build_tree_with(cfg, &sizes, MAX_NODES).expect("트리가 노드 상한을 넘음")
}

/// All 240 configs, smallest estimated memory first. Builds each tree once, one at a time.
pub fn all_jobs() -> Vec<Job> {
    jobs_where(|_| true)
}

/// `all_jobs` limited to the configs `keep` accepts; only those trees are built.
pub fn jobs_where(keep: impl Fn(&GameConfig) -> bool) -> Vec<Job> {
    let mut jobs = vec![];
    // shortcut: 10인은 메모리 부족으로 보류, 사이트는 "준비 중입니다"
    for players in 2..=9u8 {
        for (format, ante) in [(Format::Cash, false), (Format::Tournament, false), (Format::Tournament, true)] {
            for stack_bb in STACKS {
                let cfg = GameConfig { players, stack_bb, format, ante };
                if !keep(&cfg) {
                    continue;
                }
                let iters = default_iters(players);
                jobs.push(Job { cfg, iters, est_bytes: run_bytes(&build(&cfg)), est_secs: est_secs(players, iters) });
            }
        }
    }
    jobs.sort_by_key(|j| j.est_bytes);
    jobs
}

/// The first seat's open rate (any action but fold, the root's first action), in percent.
pub fn first_open_pct(run: &Run) -> f32 {
    let crate::tree::Node::Decision { actions, .. } = &run.tree().nodes[0] else { return 0.0 };
    let s = run.node_strategy(0, actions.len());
    (0..169).map(|c| HandClass(c as u8).combos().len() as f32 / 1326.0 * (1.0 - s[0][c])).sum::<f32>() * 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn all_jobs_count() {
        let jobs = all_jobs();
        assert_eq!(jobs.len(), 240);
        assert!(jobs.iter().all(|j| j.cfg.players <= 9));
        assert_eq!(jobs[0].cfg.players, 2);
        assert!(jobs.windows(2).all(|w| w[0].est_bytes <= w[1].est_bytes));
    }

    #[test]
    fn scheduler_respects_budget() {
        assert!(!can_start(10, 5, 14));
        assert!(can_start(10, 4, 14));
    }
}
