#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Cash,
    Tournament,
}

#[derive(Clone, Copy, Debug)]
pub struct GameConfig {
    pub players: u8,
    pub stack_bb: f32,
    pub format: Format,
    pub ante: bool,
}

#[derive(Clone, Debug)]
pub struct SizeSet {
    pub open: Vec<f32>,
    pub threebet: Vec<f32>,
    pub fourbet: Vec<f32>,
    pub limp: bool,
    /// Max players seeing the flop via calls: a new entrant (not BB) may call only while fewer than max_flop-1 have entered.
    pub max_flop: u8,
    /// 4+ players: replace the first seat's Fold subtree with an `Elsewhere` terminal; that line is
    /// the (N-1)-player table, solved separately. The 3-player fold line differs from HU because of
    /// postflop position, so 3 players are never cut.
    pub cut_first_fold: bool,
}

impl SizeSet {
    pub fn for_format(f: Format) -> SizeSet {
        match f {
            Format::Tournament => SizeSet {
                open: vec![2.0, 2.5, 3.0],
                threebet: vec![3.0, 4.0],
                fourbet: vec![2.2],
                limp: true,
                max_flop: 3,
                cut_first_fold: false,
            },
            Format::Cash => SizeSet {
                open: vec![2.0, 2.5, 3.0, 4.0, 5.0],
                threebet: vec![3.0, 4.0, 5.0],
                fourbet: vec![2.0, 3.0, 4.0],
                limp: true,
                max_flop: 3,
                cut_first_fold: false,
            },
        }
    }
}

const NAMES: [&str; 10] = ["UTG", "UTG+1", "UTG+2", "MP", "LJ", "HJ", "CO", "BTN", "SB", "BB"];

pub fn seat_names(players: u8) -> Vec<&'static str> {
    let n = (players as usize).clamp(2, 10);
    NAMES[10 - n..].to_vec()
}
