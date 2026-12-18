use solver::deepfold::raise_freq;
use solver::hands::HandClass;

#[test]
fn utg_aa_raises_always() {
    let f = raise_freq("UTG");
    assert_eq!(f[HandClass::from_str("AA").unwrap().0 as usize], 1.0);
    assert_eq!(f[HandClass::from_str("72o").unwrap().0 as usize], 0.0);
}
