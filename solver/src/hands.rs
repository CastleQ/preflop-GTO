use rs_poker::core::{Card, Suit, Value};

pub const NUM_CLASSES: usize = 169;

const RANK_CHARS: &str = "AKQJT98765432";
const RANKS: [Value; 13] = [
    Value::Ace,
    Value::King,
    Value::Queen,
    Value::Jack,
    Value::Ten,
    Value::Nine,
    Value::Eight,
    Value::Seven,
    Value::Six,
    Value::Five,
    Value::Four,
    Value::Three,
    Value::Two,
];
const SUITS: [Suit; 4] = [Suit::Spade, Suit::Heart, Suit::Club, Suit::Diamond];

/// One of the 169 starting-hand classes, numbered row-major over the 13x13 chart (AA=0 .. 22=168).
/// Row i / column j: i == j pair, j > i suited, i > j offsuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandClass(pub u8);

fn rank_index(c: char) -> Option<usize> {
    RANK_CHARS.find(c)
}

impl HandClass {
    pub fn from_str(s: &str) -> Option<HandClass> {
        let chars: Vec<char> = s.chars().collect();
        let a = rank_index(*chars.first()?)?;
        let b = rank_index(*chars.get(1)?)?;
        let idx = if a == b {
            if chars.len() != 2 {
                return None;
            }
            a * 13 + a
        } else {
            if a > b || chars.len() != 3 {
                return None;
            }
            match chars[2] {
                's' => a * 13 + b,
                'o' => b * 13 + a,
                _ => return None,
            }
        };
        Some(HandClass(idx as u8))
    }

    pub fn name(&self) -> String {
        let (i, j) = self.coords();
        let high = RANK_CHARS.as_bytes()[i.min(j)] as char;
        let low = RANK_CHARS.as_bytes()[i.max(j)] as char;
        match i.cmp(&j) {
            std::cmp::Ordering::Equal => format!("{high}{low}"),
            std::cmp::Ordering::Less => format!("{high}{low}s"),
            std::cmp::Ordering::Greater => format!("{high}{low}o"),
        }
    }

    pub fn combos(&self) -> Vec<(Card, Card)> {
        let (i, j) = self.coords();
        let mut out = Vec::new();
        for (s1, suit1) in SUITS.iter().enumerate() {
            for (s2, suit2) in SUITS.iter().enumerate() {
                if i == j {
                    if s1 < s2 {
                        out.push((Card::new(RANKS[i], *suit1), Card::new(RANKS[j], *suit2)));
                    }
                } else if j > i {
                    if s1 == s2 {
                        out.push((Card::new(RANKS[i], *suit1), Card::new(RANKS[j], *suit2)));
                    }
                } else if s1 != s2 {
                    out.push((Card::new(RANKS[j], *suit1), Card::new(RANKS[i], *suit2)));
                }
            }
        }
        out
    }

    fn coords(&self) -> (usize, usize) {
        let idx = self.0 as usize;
        (idx / 13, idx % 13)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_counts() {
        let all: Vec<_> = (0..169).map(|i| HandClass(i as u8)).collect();
        assert_eq!(all.iter().map(|h| h.combos().len()).sum::<usize>(), 1326);
        assert_eq!(HandClass::from_str("AA").unwrap().combos().len(), 6);
        assert_eq!(HandClass::from_str("AKs").unwrap().combos().len(), 4);
        assert_eq!(HandClass::from_str("AKo").unwrap().combos().len(), 12);
        assert_eq!(HandClass::from_str("AKs").unwrap().name(), "AKs");
        assert!(HandClass::from_str("KAs").is_none());
    }
}
