use solver::equity::*;
use std::time::Instant;

fn main() {
    let b2: usize = std::env::var("B2").ok().and_then(|v| v.parse().ok()).unwrap_or(60_000);
    let b3: usize = std::env::var("B3").ok().and_then(|v| v.parse().ok()).unwrap_or(2_000);
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/data");
    let t = Instant::now();
    write_f32(format!("{dir}/equity2.bin"), &generate_equity2(b2));
    println!("equity2: {b2} boards, {:?}", t.elapsed());
    let t = Instant::now();
    write_f32(format!("{dir}/equity3.bin"), &generate_equity3(b3));
    println!("equity3: {b3} boards, {:?}", t.elapsed());
}
