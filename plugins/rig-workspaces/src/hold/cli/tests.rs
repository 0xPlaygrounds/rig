use std::ffi::OsString;
use std::path::PathBuf;

use super::{Command, parse_args};

fn os(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

#[test]
fn parses_start_and_run_with_optional_cwd() {
    assert_eq!(
        parse_args(&os(&["start", "dev-1", "--", "sh", "-c", "echo hi"])),
        Ok(Command::Start {
            name: "dev-1".to_owned(),
            cwd: None,
            program: OsString::from("sh"),
            args: os(&["-c", "echo hi"]),
        })
    );
    assert_eq!(
        parse_args(&os(&["run", "dev-1", "--cwd", "/tmp", "--", "vi", "a.rs"])),
        Ok(Command::Run {
            name: "dev-1".to_owned(),
            cwd: Some(PathBuf::from("/tmp")),
            program: OsString::from("vi"),
            args: os(&["a.rs"]),
        })
    );
    assert_eq!(
        parse_args(&os(&["start", "dev-1", "--cwd=/srv/app", "--", "rig"])),
        Ok(Command::Start {
            name: "dev-1".to_owned(),
            cwd: Some(PathBuf::from("/srv/app")),
            program: OsString::from("rig"),
            args: Vec::new(),
        })
    );
}

#[test]
fn parses_list_attach_stop_and_help() {
    assert_eq!(parse_args(&os(&["list"])), Ok(Command::List));
    assert_eq!(
        parse_args(&os(&["attach", "box-01"])),
        Ok(Command::Attach {
            name: "box-01".to_owned()
        })
    );
    assert_eq!(
        parse_args(&os(&["stop", "box-01"])),
        Ok(Command::Stop {
            name: "box-01".to_owned()
        })
    );
    assert_eq!(parse_args(&os(&["--help"])), Ok(Command::Help));
}

#[test]
fn rejects_malformed_invocations() {
    assert!(parse_args(&os(&[])).is_err());
    assert!(parse_args(&os(&["start", "BadName", "--", "sh"])).is_err());
    assert!(parse_args(&os(&["start", "ok", "sh"])).is_err());
    assert!(parse_args(&os(&["start", "ok", "--"])).is_err());
    assert!(parse_args(&os(&["start", "ok", "--cwd"])).is_err());
    assert!(parse_args(&os(&["list", "extra"])).is_err());
    assert!(parse_args(&os(&["attach"])).is_err());
    assert!(parse_args(&os(&["stop", "BAD"])).is_err());
    assert!(parse_args(&os(&["unknown"])).is_err());
}
