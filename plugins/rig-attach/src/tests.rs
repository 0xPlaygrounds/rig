#![allow(clippy::unwrap_used)]
use super::*;

fn args(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| (*w).to_owned()).collect()
}

#[test]
fn arguments_name_one_target() {
    assert_eq!(parse_args(&[]), Ok(Target::Here));
    assert_eq!(parse_args(&args(&["--list"])), Ok(Target::List));
    assert_eq!(parse_args(&args(&["--new"])), Ok(Target::New(".".into())));
    assert_eq!(
        parse_args(&args(&["--new", "/p"])),
        Ok(Target::New("/p".into()))
    );
    assert_eq!(parse_args(&args(&["abc"])), Ok(Target::Id("abc".into())));
    for bad in [&["--bogus"][..], &["a", "b"], &["--new", "a", "b"]] {
        assert!(parse_args(&args(bad)).is_err());
    }
}
