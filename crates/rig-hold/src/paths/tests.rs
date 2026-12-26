use super::{HoldLayout, MAX_NAME_LEN, parse_socket_name, validate_name};

#[test]
fn valid_names_are_accepted() {
    assert!(validate_name("a").is_ok());
    assert!(validate_name("0").is_ok());
    assert!(validate_name("-").is_ok());
    assert!(validate_name("work-01-main").is_ok());
    let max = "a".repeat(MAX_NAME_LEN);
    assert!(validate_name(&max).is_ok());
}

#[test]
fn invalid_names_are_rejected() {
    assert!(validate_name("").is_err());
    let too_long = "a".repeat(MAX_NAME_LEN + 1);
    assert!(validate_name(&too_long).is_err());
    for bad in ["Work", "a_b", "a.b", "a/b", "a b", "caf\u{00e9}", "../x"] {
        assert!(validate_name(bad).is_err(), "expected {bad:?} to fail");
    }
}

#[test]
fn socket_filename_parsing_round_trips() {
    assert_eq!(parse_socket_name("term-dev-1.sock"), Some("dev-1"));
    assert_eq!(parse_socket_name("term-.sock"), None);
    assert_eq!(parse_socket_name("term-Bad.sock"), None);
    assert_eq!(parse_socket_name("other-dev.sock"), None);
    assert_eq!(parse_socket_name("term-dev.tmp"), None);
}

#[test]
fn layout_paths_match_contract() {
    let layout = HoldLayout::new("/tmp/rig-test-home");
    assert_eq!(
        layout.socket_path("dev-1").ok(),
        Some(std::path::PathBuf::from(
            "/tmp/rig-test-home/hold/term-dev-1.sock"
        ))
    );
    assert_eq!(
        layout.control_path("term-dev-1").ok(),
        Some(layout.hold_dir().join("term-dev-1.ctl"))
    );
    assert!(layout.socket_path("INVALID").is_err());
}
