//! Batch runner: solves the 240 configs within a memory budget, resumable from checkpoints.
//! Usage: batch [--out results] [--jobs N] [--mem-gb G] [--only "6p,cash"] [--iters-scale X] [--max-minutes M] [--plan]
//!
//! Ctrl+C is not caught (std alone cannot do it portably); an interrupted job resumes from its
//! last checkpoint, at most 30 minutes old. `--max-minutes` or a `<out>/STOP` file stops cleanly
//! with a fresh checkpoint. The EV pass after solving is not checkpointed: stopped there, the next
//! run loads the finished solve and redoes only the EV pass.
use solver::cfr::{Opts, Run};
use solver::config::seat_names;
use solver::jobs::{build, can_start, first_open_pct, jobs_where, Job};
use solver::result::config_key;
use solver::terminal::Tables;
use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

const GB: f64 = (1u64 << 30) as f64;
/// Iterations between clock checks: under a second even for 10 players.
const CHUNK: u64 = 20_000;
const SAVE_EVERY: Duration = Duration::from_secs(30 * 60);
const PRINT_EVERY: Duration = Duration::from_secs(60);
const MIN_REACH: f32 = 1e-4;

struct Ctx {
    out: PathBuf,
    eq: Tables,
    deadline: Option<Instant>,
    start: Instant,
    log: Mutex<File>,
    save_failed: AtomicBool,
}

impl Ctx {
    /// Prints a line and appends it to `log.txt`, prefixed with the time since start.
    fn say(&self, msg: &str) {
        let m = self.start.elapsed().as_secs() / 60;
        let line = format!("[{}시간 {:02}분] {msg}", m / 60, m % 60);
        println!("{line}");
        let _ = writeln!(self.log.lock().unwrap(), "{line}");
    }
    fn past_deadline(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }
    fn stop_requested(&self) -> bool {
        self.out.join("STOP").exists()
    }
}

/// 120_000_000 -> "1.2억", 50_000 -> "5만".
fn count(x: u64) -> String {
    let trim = |s: String| s.strip_suffix(".0").map(str::to_string).unwrap_or(s);
    match x {
        100_000_000.. => trim(format!("{:.1}", x as f64 / 1e8)) + "억",
        10_000.. => format!("{}만", x / 10_000),
        _ => x.to_string(),
    }
}

fn dur(secs: f64) -> String {
    let m = (secs / 60.0).ceil() as u64;
    if m >= 60 { format!("{}시간 {}분", m / 60, m % 60) } else { format!("{m}분") }
}

fn run_job(ctx: &Ctx, job: &Job) {
    let key = config_key(&job.cfg);
    let tree = build(&job.cfg);
    let ckpt = ctx.out.join("ckpt").join(format!("{key}.ckpt"));
    let mut run = if ckpt.exists() {
        match Run::load(&tree, &job.cfg, &ctx.eq, &ckpt) {
            Ok(r) => {
                ctx.say(&format!("[{key}] {} 회부터 이어서 계산", count(r.done())));
                r
            }
            Err(e) => {
                ctx.say(&format!(
                    "[{key}] 체크포인트 파일이 손상되었거나 이 설정과 맞지 않아 이 작업은 건너뜁니다(파일은 지우지 않았습니다): {}\n  Claude에게 이 메시지를 알려 주세요. ({e})",
                    ckpt.display()
                ));
                return;
            }
        }
    } else {
        ctx.say(&format!("[{key}] 시작: {} 회, 메모리 약 {:.2}GB", count(job.iters), job.est_bytes as f64 / GB));
        Run::new(&tree, &job.cfg, &ctx.eq, Opts::default())
    };
    let save = |run: &Run| {
        let r = run.save(&ckpt);
        if let Err(e) = &r {
            ctx.say(&format!("[{key}] 체크포인트 저장 실패({}): {e}", ckpt.display()));
            ctx.save_failed.store(true, Ordering::Relaxed);
        }
        r.is_ok()
    };
    let (t0, done0) = (Instant::now(), run.done());
    let (mut last_save, mut last_print) = (t0, t0);
    while run.done() < job.iters {
        run.step(CHUNK.min(job.iters - run.done()));
        let stop = ctx.stop_requested();
        if stop || ctx.past_deadline() {
            if save(&run) {
                let why = if stop { "멈춤 요청" } else { "시간 제한" };
                ctx.say(&format!("[{key}] {why}: {} 회에서 체크포인트 저장. 다시 실행하면 이어서 계산합니다", count(run.done())));
            }
            return;
        }
        if last_save.elapsed() >= SAVE_EVERY {
            save(&run);
            last_save = Instant::now();
        }
        if last_print.elapsed() >= PRINT_EVERY {
            let (done, secs) = (run.done(), t0.elapsed().as_secs_f64());
            let left = secs / (done - done0) as f64 * (job.iters - done) as f64;
            ctx.say(&format!(
                "[{key}] {}/{} 회 ({}%), 남은 시간 약 {}, 오픈 {} {:.1}%",
                count(done),
                count(job.iters),
                done * 100 / job.iters,
                dur(left),
                seat_names(job.cfg.players)[0],
                first_open_pct(&run)
            ));
            last_print = Instant::now();
        }
    }
    // the EV pass frees the regrets, so this is the last checkpoint that can be written
    if run.done() > done0 {
        save(&run);
    }
    let ev_iters = job.iters / 10;
    ctx.say(&format!("[{key}] EV 계산 중: {} 회", count(ev_iters)));
    let (t1, mut ev_done) = (Instant::now(), 0);
    let mut last_print = t1;
    while ev_done < ev_iters {
        let k = CHUNK.min(ev_iters - ev_done);
        run.compute_ev(k);
        ev_done += k;
        let stop = ctx.stop_requested();
        if stop || ctx.past_deadline() {
            let why = if stop { "멈춤 요청" } else { "시간 제한" };
            ctx.say(&format!("[{key}] {why}: EV 계산 중이라 저장하지 않고 멈춥니다. 다시 실행하면 해 계산은 건너뛰고 EV만 처음부터 다시 합니다"));
            return;
        }
        if last_print.elapsed() >= PRINT_EVERY {
            let left = t1.elapsed().as_secs_f64() / ev_done as f64 * (ev_iters - ev_done) as f64;
            ctx.say(&format!("[{key}] EV 계산 중 {}/{} 회 ({}%), 남은 시간 약 {}", count(ev_done), count(ev_iters), ev_done * 100 / ev_iters, dur(left)));
            last_print = Instant::now();
        }
    }
    let res = ctx.out.join(format!("{key}.pfgr"));
    match run.export(&job.cfg, &res, MIN_REACH) {
        Ok(s) => {
            ctx.say(&format!("[{key}] 완료: {} ({:.1}MB, 노드 {}개)", res.display(), s.bytes as f64 / 1e6, s.nodes));
            if ckpt.exists() {
                let _ = std::fs::remove_file(&ckpt);
            }
        }
        // no save here: the regrets are gone, and the checkpoint written before the EV pass is the one to keep
        Err(e) => ctx.say(&format!("[{key}] 결과 파일 쓰기 실패({}): {e}. 다시 실행하면 마지막 체크포인트부터 이어서 합니다", res.display())),
    }
}

fn plan(jobs: &[Job], budget: u64, workers: usize) {
    println!("| 설정 | 반복 | 메모리(GB) | 예상 시간(한 코어) | 비고 |\n|:-|-:|-:|-:|:-|");
    let (mut secs, mut over) = (0.0, 0);
    for j in jobs {
        let note = if j.est_bytes > budget { over += 1; "메모리 한도 초과" } else { "" };
        println!("| {} | {} | {:.2} | {} | {note} |", config_key(&j.cfg), count(j.iters), j.est_bytes as f64 / GB, dur(j.est_secs));
        secs += j.est_secs;
    }
    println!(
        "\n합계: {}개, 한 코어 약 {}, 동시 {workers}개면 약 {} (메모리 때문에 동시에 못 도는 경우는 넣지 않은 어림). 메모리 한도 {:.1}GB 초과 {over}개",
        jobs.len(),
        dur(secs),
        dur(secs / workers as f64),
        budget as f64 / GB
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args.get(i + 1).unwrap_or_else(|| panic!("{k} 뒤에 값이 필요합니다")).clone());
    let num = |k: &str| get(k).map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("{k} 값은 숫자여야 합니다: {v}")));
    let out = PathBuf::from(get("--out").unwrap_or("results".into()));
    let workers = num("--jobs").map_or(std::thread::available_parallelism().map_or(1, |n| n.get() / 2).max(1), |x| x as usize).max(1);
    let eq = Tables::load();
    let budget = num("--mem-gb").map_or_else(
        || {
            let mut sys = sysinfo::System::new().unwrap_or_else(|e| {
                eprintln!("여유 메모리를 알 수 없습니다({e}). --mem-gb 로 쓸 메모리(GB)를 직접 정해 주세요");
                std::process::exit(1)
            });
            sys.refresh_memory();
            (sys.available_memory() as f64 * 0.85) as u64
        },
        |g| (g * GB) as u64,
    );
    let only: Vec<String> = get("--only").map_or(vec![], |s| s.split(',').map(|t| t.trim().to_string()).collect());
    let scale = num("--iters-scale").unwrap_or(1.0);
    let deadline = num("--max-minutes").map(|m| Instant::now() + Duration::from_secs_f64(m * 60.0));

    // a STOP left from last time is removed here, before the slow job listing, so one made during it counts
    if !args.iter().any(|a| a == "--plan") {
        match std::fs::remove_file(out.join("STOP")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => panic!("이전 STOP 파일을 지울 수 없습니다: {e}"),
            _ => {}
        }
    }

    println!("작업 목록을 만드는 중입니다(설정마다 트리를 한 번씩 만들어 메모리를 잽니다)...");
    let mut jobs = jobs_where(|cfg| {
        let key = config_key(cfg);
        only.iter().all(|t| key.split('-').any(|p| p == t))
    });
    for j in &mut jobs {
        j.iters = ((j.iters as f64 * scale).round() as u64).max(1);
        j.est_secs = solver::jobs::est_secs(j.cfg.players, j.iters);
    }
    if args.iter().any(|a| a == "--plan") {
        plan(&jobs, budget, workers);
        return;
    }

    std::fs::create_dir_all(out.join("ckpt")).unwrap_or_else(|e| panic!("{} 폴더를 만들 수 없습니다: {e}", out.display()));
    let log = File::options().append(true).create(true).open(out.join("log.txt")).expect("log.txt를 열 수 없습니다");
    let ctx = Ctx { out, eq, deadline, start: Instant::now(), log: Mutex::new(log), save_failed: AtomicBool::new(false) };
    ctx.say(&format!("작업 {}개, 동시 {workers}개, 메모리 한도 {:.1}GB", jobs.len(), budget as f64 / GB));
    let mut queue = VecDeque::new();
    for j in jobs {
        let key = config_key(&j.cfg);
        if ctx.out.join(format!("{key}.pfgr")).exists() {
            ctx.say(&format!("[{key}] 결과 파일이 이미 있어 건너뜀"));
            // left behind if the run was cut off between writing the result and removing the checkpoint
            for ext in ["ckpt", "ckpt.tmp"] {
                let _ = std::fs::remove_file(ctx.out.join("ckpt").join(format!("{key}.{ext}")));
            }
        } else if j.est_bytes > budget {
            ctx.say(&format!("[{key}] 필요 {:.2}GB > 여유 {:.2}GB, 건너뜀", j.est_bytes as f64 / GB, budget as f64 / GB));
        } else {
            queue.push_back(j);
        }
    }

    // (waiting jobs in order, bytes held by running jobs, any job started); a worker takes only the front job
    let state = Mutex::new((queue, 0u64, false));
    let freed = Condvar::new();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let job = {
                    let mut g = state.lock().unwrap();
                    loop {
                        // past the deadline no new job starts, except the first (`--max-minutes 0` = one chunk, then checkpoint)
                        if ctx.stop_requested() || ctx.past_deadline() && g.2 {
                            return;
                        }
                        match g.0.front() {
                            None => return,
                            Some(j) if can_start(g.1, j.est_bytes, budget) => {
                                g.1 += j.est_bytes;
                                g.2 = true;
                                break g.0.pop_front().unwrap();
                            }
                            _ => g = freed.wait(g).unwrap(),
                        }
                    }
                };
                // a panicking job must still release its memory, or the other workers wait forever
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(&ctx, &job))).is_err() {
                    ctx.say(&format!("[{}] 예기치 못한 오류로 이 작업을 멈췄습니다. Claude에게 알려 주세요", config_key(&job.cfg)));
                }
                state.lock().unwrap().1 -= job.est_bytes;
                freed.notify_all();
            });
        }
    });
    let left = state.into_inner().unwrap().0.len();
    if ctx.stop_requested() {
        ctx.say(if ctx.save_failed.load(Ordering::Relaxed) {
            "멈춤 요청을 받아 끝냈지만 저장하지 못한 작업이 있습니다. 위의 저장 실패 메시지를 Claude에게 알려 주세요"
        } else {
            "멈춤 요청을 받아 저장하고 끝냈습니다. 다시 시작하면 이어서 계산합니다."
        });
    } else if left > 0 {
        ctx.say(&format!("시간 제한으로 {left}개 작업은 시작하지 않았습니다. 다시 실행하면 이어서 합니다"));
    }
    ctx.say("끝");
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn korean_units() {
        assert_eq!(count(120_000_000), "1.2억");
        assert_eq!(count(500_000_000), "5억");
        assert_eq!(count(50_000), "5만");
        assert_eq!(count(999), "999");
        assert_eq!(dur(11_400.0), "3시간 10분");
        assert_eq!(dur(59.0), "1분");
    }
}
