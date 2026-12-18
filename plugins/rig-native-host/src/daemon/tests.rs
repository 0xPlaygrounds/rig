#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::panic_in_result_fn
)]

use super::*;

#[test]
fn unit_name_is_stable_and_isolates_side_by_side_homes() {
    let a = systemd_unit_name(Path::new("/home/coder/native-rig/home/native/link"));
    let b = systemd_unit_name(Path::new("/home/coder/other/native/link"));
    assert!(a.starts_with("rig-native-host-"));
    assert!(a.ends_with(".service"));
    assert_ne!(a, b);
    assert_eq!(
        a,
        systemd_unit_name(Path::new("/home/coder/native-rig/home/native/link"))
    );
}

#[test]
fn rendered_systemd_unit_has_exec_and_no_api_keys() {
    let opts = StartOptions {
        sessions_dir: PathBuf::from("/tmp/s"),
        link_dir: PathBuf::from("/tmp/l"),
        custom_sessions: false,
        custom_link: false,
        relay: true,
        bind: None,
        projects: vec![PathBuf::from("/home/coder/work")],
        mode: LaunchMode::Systemd,
    };
    let unit = render_systemd_unit(
        Path::new("/home/coder/native-rig/bin/rig"),
        &opts,
        Path::new("/tmp/l/gateway.log"),
    );
    assert!(unit.contains("ExecStart=\"/home/coder/native-rig/bin/rig\" \"host\" \"serve\" \"--relay\" \"--project\" \"/home/coder/work\""));
    assert!(unit.contains("StandardOutput=append:/tmp/l/gateway.log"));
    assert!(!unit.contains("ANTHROPIC_API_KEY"));
    assert!(!unit.contains("OPENAI_API_KEY"));
}

#[test]
fn parse_start_options_defaults_to_relay_and_auto_mode() {
    let dir = std::env::temp_dir();
    let opts = parse_start_options(
        &[
            "--detached".into(),
            "--project".into(),
            dir.display().to_string(),
        ],
        PathBuf::from("/tmp/s"),
        PathBuf::from("/tmp/l"),
        false,
        false,
    )
    .unwrap();
    assert!(opts.relay);
    assert_eq!(opts.mode, LaunchMode::Detached);
    assert_eq!(opts.projects.len(), 1);
}
