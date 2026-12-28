use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn tmp_dir(name: &str) -> PathBuf {
    // a Korean name with a space: the exe must work in such folders
    let d = std::env::temp_dir().join(format!("배치 {}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn batch(dir: &Path, extra: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_batch"))
        .current_dir(dir)
        .args(["--only", "2p,mtt,10bb", "--iters-scale", "0.001"])
        .args(extra)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    text
}

fn files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == ext)).collect()
}

#[test]
fn second_run_skips_finished() {
    let dir = tmp_dir("skip");
    batch(&dir, &[]);
    let res = dir.join("results/mtt-2p-10bb.pfgr");
    let before = std::fs::metadata(&res).unwrap().modified().unwrap();
    let text = batch(&dir, &[]);
    assert!(text.contains("건너뜀"), "{text}");
    assert_eq!(std::fs::metadata(&res).unwrap().modified().unwrap(), before);
    assert!(files(&dir.join("results/ckpt"), "ckpt").is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn max_minutes_leaves_checkpoint() {
    let dir = tmp_dir("max");
    batch(&dir, &["--max-minutes", "0", "--jobs", "1"]);
    assert!(files(&dir.join("results"), "pfgr").is_empty());
    assert!(!files(&dir.join("results/ckpt"), "ckpt").is_empty());
    batch(&dir, &[]);
    assert_eq!(files(&dir.join("results"), "pfgr").len(), 2);
    assert!(files(&dir.join("results/ckpt"), "ckpt").is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn stop_file_saves_and_exits() {
    let dir = tmp_dir("stop");
    // far too many iterations to finish: only the STOP file can end this run
    let args = ["--only", "2p,mtt,10bb", "--iters-scale", "100", "--jobs", "1"];
    let run = |extra: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_batch"));
        c.current_dir(&dir).args(args).args(extra).stdout(Stdio::piped());
        c
    };
    let mut child = run(&[]).spawn().unwrap();
    std::thread::sleep(Duration::from_secs(5));
    std::fs::write(dir.join("results/STOP"), "").unwrap();
    let t0 = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if t0.elapsed() > Duration::from_secs(120) {
            child.kill().unwrap();
            panic!("batch ignored the STOP file");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("멈춤 요청을 받아 저장하고 끝냈습니다. 다시 시작하면 이어서 계산합니다."), "{text}");
    assert_eq!(text.matches("] 시작:").count(), 1, "{text}");
    assert!(files(&dir.join("results"), "pfgr").is_empty());
    assert_eq!(files(&dir.join("results/ckpt"), "ckpt").len(), 1);
    // the leftover STOP file must not stop the next run before it computes anything
    let out = run(&["--max-minutes", "0"]).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("회부터 이어서 계산") && !text.contains("] 0 회부터"), "{text}");
    assert!(!dir.join("results/STOP").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn orphan_ckpt_removed() {
    let dir = tmp_dir("orphan");
    batch(&dir, &[]);
    let ckpt = dir.join("results/ckpt");
    let orphans = [ckpt.join("mtt-2p-10bb.ckpt"), ckpt.join("mtt-2p-10bb.ckpt.tmp")];
    for f in &orphans {
        std::fs::write(f, "leftover").unwrap();
    }
    batch(&dir, &[]);
    assert!(orphans.iter().all(|f| !f.exists()));
    std::fs::remove_dir_all(&dir).unwrap();
}
