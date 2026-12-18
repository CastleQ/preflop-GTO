use crate::hands::HandClass;

/// Total Raise frequency per hand class from tests/data/deepfold/RFI_<pos>.json
/// (pos = UTG, MP, CO, BTN, SB). A hand missing from an action means 0.
pub fn raise_freq(pos: &str) -> Vec<f32> {
    let path = format!("{}/tests/data/deepfold/RFI_{pos}.json", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = vec![0.0f32; 169];
    // shortcut: string scan, not a JSON parser; relies on `"Raise ...": "<hand:freq,...>"` pairs in upi_ranges.
    let ranges = &txt[txt.find("\"upi_ranges\"").expect("upi_ranges")..];
    for part in ranges.split("\"Raise").skip(1) {
        let body = &part[part.find(": \"").expect("range string") + 3..];
        let body = &body[..body.find('"').unwrap()];
        for kv in body.split(',').filter(|x| !x.is_empty()) {
            let (k, v) = kv.split_once(':').unwrap();
            out[HandClass::from_str(k).unwrap().0 as usize] += v.parse::<f32>().unwrap();
        }
    }
    out
}
