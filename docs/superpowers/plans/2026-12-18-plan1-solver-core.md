# 계획 1: 계산기 핵심 + 측정 Implementation Plan

> **2026-12-26 메모:** 이 계획의 "올인 합침 67%"·"플랍 상한" 규칙은 이후 결정으로 바뀌었다(올인 합침 90%, 플랍 최대 3명을 설정값으로). 최신 내용은 PRD(`docs/superpowers/specs/2026-12-18-preflop-gto-design.md`) 참고.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 2~10인 프리플랍 게임을 CFR로 푸는 계산기 핵심을 만들고, 1대1 올인/폴드 정답표로 검증한 뒤, 전체 범위의 계산량·용량·시간을 측정한다.

**Architecture:** Rust 라이브러리 하나(`solver/`)에 핸드 분류 → 승률표 → 게임 트리 → 끝 점수 → DCFR 계산 → 측정 CLI 순서로 쌓는다. 핸드는 169종(AA, AKs, AKo …)으로 다루고, 카드 겹침은 승률표의 조합 가중치로 반영한다. 계산 결과는 이 계획에서는 메모리 안에만 두고, 파일 형식은 계획 2에서 정한다.

**Tech Stack:** Rust (stable, cargo), 핸드 강도 판정은 crate `rs_poker` 사용(직접 만들지 않음), 병렬화 `rayon`. 승률표 검증·비교 스크립트도 Rust 테스트로 작성(파이썬 의존 없음).

**Spec:** `docs/superpowers/specs/2026-12-18-preflop-gto-design.md`

## Global Constraints
- 스택: 100bb 이하. 단계 10·15·20·25·30·40·50·60·75·100bb.
- 인원: 2~10인. 자리 이름(10인): UTG, UTG+1, UTG+2, MP, LJ, HJ, CO, BTN, SB, BB. 인원이 적으면 앞자리부터 뺀다. 헤즈업은 SB(=BTN), BB.
- 블라인드 SB 0.5bb, BB 1bb. 토너먼트만 BB 앤티 1bb 토글(켜짐/꺼짐). 캐시는 앤티·레이크 없음.
- 베팅 크기 (오픈은 bb 금액, 3벳은 "직전 레이즈 금액의 배수", 4벳은 "3벳 금액의 배수"):
  - 토너먼트: 오픈 2 · 2.5 · 3bb · 올인 / 3벳 3배 · 4배 · 올인 / 4벳 2.2배 · 올인 / 5벳 이상 올인만
  - 캐시: 오픈 2 · 2.5 · 3 · 4 · 5bb · 올인 / 3벳 3배 · 4배 · 5배 · 올인 / 4벳 2배 · 3배 · 4배 · 올인 / 5벳 이상 올인만
- 레이즈 후 그 사람의 총 베팅 금액이 시작 스택의 0.67 이상이면 올인으로 합친다. 같은 금액이 된 선택지는 하나로 합친다.
- 림프: 모든 자리에서 허용(아무도 레이즈하지 않았을 때 BB 금액 콜). BB는 레이즈가 없으면 체크/레이즈.
- 플랍 인원 상한 3명: 아직 폴드하지 않은 인원(행동 전인 사람 제외, 블라인드는 포함)이 이미 3명이면 그 뒤 사람에게는 콜·림프를 주지 않는다(폴드·레이즈·올인만). **[Claude 결정, 측정 후 재검토]**
- 빈도는 정확한 값(f32)으로 계산·보관. 반올림 단계 없음.

## Review Focus
1. 스택이 짧아 오픈 2bb도 스택의 0.67 이상인 경우(예: 2.5bb 스택) → 선택지가 폴드·올인만 남아야 하고 트리가 비어서는 안 된다.
2. 올인 금액이 상대 스택보다 큰 경우 → 콜한 사람은 자기 스택까지만 걸고, 남는 금액은 돌려받아야 한다(팟 계산 오류 방지).
3. 모두 폴드하고 BB만 남는 경우 → BB가 블라인드·앤티를 가져가고 행동 없이 끝나야 한다.
4. 앤티 토글 켬/끔 → 팟 시작 금액만 다르고 트리 구조는 같아야 한다.
5. 10인 + 림프 → 트리 노드 수가 폭증할 수 있다. 측정 CLI가 메모리를 다 쓰기 전에 "노드 수 상한 초과"를 보고하고 멈춰야 한다.

각 항목의 테스트는 아래 Task 3(1·2·3·4번)과 Task 7(5번)에 들어 있다.

---

### Task 1: 프로젝트 뼈대 + 핸드 분류

**Files:**
- Create: `solver/Cargo.toml`, `solver/src/lib.rs`, `solver/src/hands.rs`
- Test: `solver/src/hands.rs` 안 `#[cfg(test)]`

**Interfaces:**
- Produces: `pub struct HandClass(pub u8)` (0..169), `HandClass::from_str("AKs") -> Option<HandClass>`, `HandClass::name(&self) -> String`, `HandClass::combos(&self) -> Vec<(Card, Card)>`, `pub const NUM_CLASSES: usize = 169`. `Card`은 `rs_poker::core::Card`를 그대로 쓴다.

- [ ] **Step 1: 실패하는 테스트 작성**
```rust
#[test] fn class_counts() {
    let all: Vec<_> = (0..169).map(|i| HandClass(i as u8)).collect();
    assert_eq!(all.iter().map(|h| h.combos().len()).sum::<usize>(), 1326);
    assert_eq!(HandClass::from_str("AA").unwrap().combos().len(), 6);
    assert_eq!(HandClass::from_str("AKs").unwrap().combos().len(), 4);
    assert_eq!(HandClass::from_str("AKo").unwrap().combos().len(), 12);
    assert_eq!(HandClass::from_str("AKs").unwrap().name(), "AKs");
    assert!(HandClass::from_str("KAs").is_none());
}
```
- [ ] **Step 2:** `cargo test -p solver class_counts` → 컴파일 실패 확인
- [ ] **Step 3:** `hands.rs` 구현. 번호 순서는 13×13 표의 행 우선(AA=0, AKs=1, … 22=168), 대각선 위 suited, 아래 offsuit — 사이트 표 배치와 같게.
- [ ] **Step 4:** `cargo test -p solver` → PASS
- [ ] **Step 5:** 커밋 `feat(solver): hand classes`

### Task 2: 승률표 (1대1, 3인)

**Files:**
- Create: `solver/src/equity.rs`, `solver/src/bin/gen_equity.rs`
- Output (git에 커밋): `solver/data/equity2.bin`, `solver/data/equity3.bin`

**Interfaces:**
- Consumes: `HandClass`
- Produces:
  - `pub struct Equity2 { pub eq: Vec<f32> /*169*169*/, pub weight: Vec<f32> /*169*169, 겹치지 않는 조합 쌍 수*/ }`, `Equity2::get(a, b) -> (f32 /*a 승률, 무승부 절반*/, f32 /*weight*/)`, `Equity2::load(path) -> Equity2`
  - `pub struct Equity3`, `Equity3::get(a, b, c) -> ([f32; 3], f32)` (순서 무관 저장, 조회 시 정렬)

- [ ] **Step 1: 실패하는 테스트**
```rust
#[test] fn known_matchups() {
    let e = Equity2::load("data/equity2.bin");
    let g = |a, b| e.get(HandClass::from_str(a).unwrap(), HandClass::from_str(b).unwrap());
    assert!((g("AA","KK").0 - 0.82).abs() < 0.01);
    assert!((g("AKo","QQ").0 - 0.43).abs() < 0.01);
    assert!((g("AA","AA").0 - 0.50).abs() < 0.01);
    assert_eq!(g("AA","AA").1, 6.0);           // AA끼리 겹치지 않는 조합 쌍
    let (x, y) = (g("AKs","72o"), g("72o","AKs"));
    assert!((x.0 + y.0 - 1.0).abs() < 1e-4);    // 대칭
}
```
- [ ] **Step 2:** 테스트 실패 확인
- [ ] **Step 3:** `gen_equity` 구현: 1대1은 조합 쌍마다 몬테카를로 보드 표본(클래스 쌍당 총 60,000 보드 이상), 3인은 클래스 3개 조합(약 80만 개)마다 2,000 보드 이상. `rayon`으로 병렬. 파일은 f32 리틀엔디언 그대로 저장.
- [ ] **Step 4:** `cargo run --release --bin gen_equity` 후 `cargo test -p solver known_matchups` → PASS. 생성 시간과 파일 크기를 커밋 메시지에 적는다.
- [ ] **Step 5:** 커밋 `feat(solver): equity tables`

### Task 3: 게임 설정 + 트리 생성

**Files:**
- Create: `solver/src/config.rs`, `solver/src/tree.rs`

**Interfaces:**
- Produces:
  - `pub enum Format { Cash, Tournament }`
  - `pub struct GameConfig { pub players: u8, pub stack_bb: f32, pub format: Format, pub ante: bool }`
  - `pub enum Action { Fold, Check, Call, Raise(f32 /*총 베팅 금액 bb*/), AllIn }`
  - `pub struct Tree { pub nodes: Vec<Node> }`, `pub enum Node { Decision { seat: u8, actions: Vec<(Action, usize /*자식*/)>, pot: f32 }, Terminal { kind: TerminalKind, invested: Vec<f32>, alive: Vec<u8> } }`, `pub enum TerminalKind { Uncontested, AllIn, SeeFlop }`
  - `pub struct SizeSet { pub open: Vec<f32>, pub threebet: Vec<f32>, pub fourbet: Vec<f32>, pub limp: bool }` (올인은 항상 포함), `SizeSet::for_format(f: Format) -> SizeSet` (Global Constraints 값)
  - `pub fn build_tree_with(cfg: &GameConfig, sizes: &SizeSet, max_nodes: usize) -> Result<Tree, TreeTooBig>`
  - `pub fn build_tree(cfg: &GameConfig, max_nodes: usize) -> Result<Tree, TreeTooBig>` = `build_tree_with(cfg, &SizeSet::for_format(cfg.format), max_nodes)`
  - `limp: false`면 SB를 포함해 누구도 림프(레이즈 없는 상태의 Call)를 할 수 없다. BB 체크는 그대로.
  - `pub fn seat_names(players: u8) -> Vec<&'static str>`

- [ ] **Step 1: 실패하는 테스트** (`tree.rs` 안)
```rust
fn root_actions(cfg: GameConfig) -> Vec<Action> { /* tree.nodes[0]의 actions 목록 */ }
#[test] fn hu_tourney_sb_options() {   // SB가 먼저: 폴드, 림프(콜), 2, 2.5, 3, 올인
    let a = root_actions(GameConfig{players:2, stack_bb:100.0, format:Format::Tournament, ante:false});
    assert_eq!(a, vec![Action::Fold, Action::Call, Action::Raise(2.0), Action::Raise(2.5), Action::Raise(3.0), Action::AllIn]);
}
#[test] fn short_stack_collapses() {   // Review Focus 1: 2.5bb 스택 (2/2.5=0.8 ≥ 0.67 → 모든 오픈이 올인으로 합쳐짐)
    let a = root_actions(GameConfig{players:2, stack_bb:2.5, format:Format::Tournament, ante:false});
    assert_eq!(a, vec![Action::Fold, Action::Call, Action::AllIn]);
}
#[test] fn cash_6max_utg_opens() {
    let a = root_actions(GameConfig{players:6, stack_bb:100.0, format:Format::Cash, ante:false});
    assert_eq!(a.len(), 8); // 폴드, 림프, 2, 2.5, 3, 4, 5, 올인
}
#[test] fn fivebet_is_allin_only() { /* 오픈→3벳→4벳 다음 노드의 레이즈 선택지가 AllIn 하나뿐 */ }
#[test] fn walk_to_bb() { /* Review Focus 3: 전원 폴드 → Terminal Uncontested, BB가 팟 획득 */ }
#[test] fn ante_only_changes_pot() { /* Review Focus 4: 앤티 켬/끔 노드 수 같음, 루트 pot 차이 = 1.0 */ }
#[test] fn allin_overcall_refund() { /* Review Focus 2: 스택 다른 경우는 이 계획 범위 밖(모두 같은 스택). 대신 올인 콜 Terminal의 invested가 모두 stack_bb 이하인지 확인 */ }
#[test] fn flop_cap_three() { /* 9인: UTG 림프, UTG+1 림프 → 이후 사람(블라인드 제외) 액션에 Call 없음 */ }
#[test] fn too_big_reports() { assert!(build_tree(&cfg_10max_cash_100(), 1000).is_err()); }
```
- [ ] **Step 2:** 실패 확인
- [ ] **Step 3:** `build_tree` 구현. 행동 순서: 프리플랍 UTG부터 시계 방향, 헤즈업은 SB 먼저. 레이즈 금액 계산은 Global Constraints의 배수 규칙과 0.67 올인 합침 규칙을 그대로 따른다. 모든 플레이어 스택은 같다(`stack_bb`).
- [ ] **Step 4:** `cargo test -p solver` → PASS
- [ ] **Step 5:** 커밋 `feat(solver): game tree builder`

### Task 4: 끝 점수 (올인·플랍 보기·무경쟁)

**Files:**
- Create: `solver/src/terminal.rs`

**Interfaces:**
- Consumes: `Equity2`, `Equity3`, `Node::Terminal`
- Produces: `pub fn payoff(t: &TerminalKind, invested: &[f32], alive: &[u8], hands: &[HandClass], eq: &Tables) -> Vec<f32>` (자리별 순손익 bb, 합 = 0), `pub struct Tables { pub e2: Equity2, pub e3: Equity3 }`, `pub const REALIZE_IP: f32 = 1.0; pub const REALIZE_OOP: f32 = 0.85;`

- [ ] **Step 1: 실패하는 테스트**
```rust
#[test] fn payoffs_sum_to_zero() { /* AllIn, SeeFlop(2인, 3인), Uncontested 각각 합 |Σ| < 1e-4 */ }
#[test] fn allin_uses_raw_equity() { /* AA vs KK 올인 100bb: AA 기대 순손익 ≈ 0.82*200-100 = 64 (±2) */ }
#[test] fn seeflop_oop_penalized() { /* 같은 승률 50% 핸드: IP 기대값 > OOP 기대값 */ }
```
- [ ] **Step 2:** 실패 확인
- [ ] **Step 3:** 구현. 플랍 보기 실현 승률: 2인은 `e' = e*R_ip / (e*R_ip + (1-e)*R_oop)` 꼴로 합 1이 되게 정규화, 3인은 각자 `e_i * R_i`를 합 1로 정규화. 플랍 후 자리 순서 IP = 가장 늦게 행동하는 사람. 이 상수는 Task 6에서 조정.
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** 커밋 `feat(solver): terminal payoffs`

### Task 5: DCFR 계산기 + 1대1 정답 검사

**Files:**
- Create: `solver/src/cfr.rs`, `solver/tests/pushfold_hu.rs`, `solver/tests/data/pushfold-hu-nash.json` (CC0, 출처: github.com/cpunk7385-sys/preflop-ranges — 파일 머리에 출처·라이선스 주석 대신 같은 폴더 `SOURCE.md`)

**Interfaces:**
- Consumes: `Tree`, `Tables`, `payoff`
- Produces: `pub struct Solution { pub strategy: Vec<Vec<[f32; 169]>> /*노드별·액션별 빈도*/ }`, `pub fn solve(tree: &Tree, cfg: &GameConfig, eq: &Tables, iters: u32) -> Solution`, `pub fn exploitability_hu(tree, cfg, eq, sol) -> f32` (bb/100, 2인 전용)

- [ ] **Step 1: 실패하는 테스트** (`tests/pushfold_hu.rs`)
```rust
#[test] fn matches_published_nash_10bb() {
    // 10bb 헤즈업, 토너먼트 앤티 없음, 단 SB 선택지를 폴드/올인으로만 제한한 트리
    // build_tree_with(cfg, &SizeSet{open:vec![], threebet:vec![], fourbet:vec![], limp:false}, ..) → SB는 Fold/AllIn만
    // 공개 정답표와 핸드별 빈도 차이가 0.1 이하인 핸드가 169종 중 160종 이상
    // exploitability_hu < 0.5 bb/100
}
```
- [ ] **Step 2:** 실패 확인
- [ ] **Step 3:** 구현: Discounted CFR(α=1.5, β=0, γ=2), 169종 범위 벡터 단위로 계산. 속도가 필요하면 `terminal.rs`에 범위 벡터용 함수를 추가하되, Task 4의 `payoff`를 기준값으로 삼는 일치 테스트를 함께 둔다. 상대 핸드 가중치는 `Equity2/3`의 weight 사용(카드 겹침 근사). 3인 이상은 같은 방식으로 돌리되 수렴 보장 없음을 주석으로 남긴다.
- [ ] **Step 4:** `cargo test --release -p solver matches_published_nash_10bb` → PASS, 걸린 시간 기록
- [ ] **Step 5:** 커밋 `feat(solver): DCFR + HU push/fold check`

### Task 6: DEEPFOLD 6인 100bb 비교 + 실현율 조정

**Files:**
- Create: `solver/src/bin/compare_deepfold.rs`, `solver/tests/data/deepfold/` (RFI 5개 파일만, 출처 `a9876543245/deepfold-solver` `gto_output/cash/6max_100bb_2_5x_500rake/RFI`, 비상업 사용 허락 — `SOURCE.md`에 기록)

**Interfaces:**
- Consumes: `solve`, `build_tree`
- Produces: CLI `compare_deepfold --realize-oop <f32>` → 자리별 오픈 비율(우리/DEEPFOLD)과 핸드별 빈도 차이 평균을 표로 출력

- [ ] **Step 1:** DEEPFOLD RFI 파일 읽기 테스트: UTG 파일에서 `AA`의 Raise 빈도 = 1.0
- [ ] **Step 2:** 실패 확인 → 읽기 구현 → PASS
- [ ] **Step 3:** 6인 100bb 캐시를 `build_tree_with`(open [2.5], threebet·fourbet는 캐시 기본값, limp false)로 계산 후 표 출력. `REALIZE_OOP`를 0.75~0.95 사이 0.05 간격으로 돌려 차이가 가장 작은 값을 `terminal.rs` 상수에 반영.
- [ ] **Step 4:** 결과 표를 `docs/measurements/2026-12-deepfold-compare.md`에 저장 (합격 기준 없음, 기록용. 단 자리별 오픈 비율 차이가 10%p를 넘으면 사용자에게 보고)
- [ ] **Step 5:** 커밋 `feat(solver): deepfold comparison + realization tuning`

### Task 7: 측정 CLI (사용자 지시가 있을 때 실행)

**Files:**
- Create: `solver/src/bin/measure.rs`

**Interfaces:**
- Consumes: `build_tree`, `solve`
- Produces: CLI `measure --max-nodes <n>` → 모든 조합(인원 2~10 × 캐시/토너 × 스택 10단계 × 앤티 켬/끔(토너만))의 노드 수, 결정 노드 수, 예상 결과 용량(결정 노드 × 액션 수 × 169 × 4바이트), 노드 상한 초과 여부를 표로 출력. `--solve-sample` 옵션이면 (2인·6인·9인) × 100bb × 캐시 3개를 실제 계산해 1,000회 반복 시간과 메모리 최대치 출력.

- [ ] **Step 1: 실패하는 테스트** — `too_big_is_reported_not_crash`: `--max-nodes 1000`으로 10인 캐시를 돌리면 해당 줄이 "상한 초과"로 표시되고 프로그램은 정상 종료(Review Focus 5)
- [ ] **Step 2:** 실패 확인 → 구현 → PASS
- [ ] **Step 3:** **사용자 지시 후** `cargo run --release --bin measure -- --max-nodes 50000000 --solve-sample` 실행, 결과를 `docs/measurements/2026-12-measure.md`에 저장. 전체 계산 예상 시간 = 표본 시간 × 노드 수 비례로 추정하고, 이 컨테이너(4코어)와 사용자 PC 사양 차이를 적는다.
- [ ] **Step 4:** 사용자에게 보고: 림프 유지 여부, 전체 계산 예상 시간·용량, 범위 조정 필요 여부
- [ ] **Step 5:** 커밋 `feat(solver): measurement CLI + results`
