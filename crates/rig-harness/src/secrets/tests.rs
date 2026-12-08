use super::*;

#[test]
fn values_iterates_all_loaded_secret_values() {
    let secrets = Secrets::from_iter([("linear", "lin_val"), ("other", "other_val")]);
    let mut vals: Vec<&str> = secrets.values().collect();
    vals.sort_unstable();
    assert_eq!(vals, ["lin_val", "other_val"]);
}
