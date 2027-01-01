use std::os::unix::net::UnixListener;

use rig_harness_protocol::fs;

use super::*;
use crate::test_launch;
use crate::test_support::{TempHome, need_err, need_ok};

/// A Rig that has the links of `home`, and answers `held` so, each time.
fn links(home: &Home, kind: Kind, text: &'static str) {
    let listener =
        (fs::create_dir_all(home.node())).and_then(|()| UnixListener::bind(home.node_socket()));
    let listener = need_ok!(listener);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let Ok(mut line) = Line::new(stream) else {
                return;
            };
            let asked = line.hear().ok();
            assert_eq!(asked, Some((Kind::Ask, "held".to_owned())));
            line.say(kind, text).ok();
        }
    });
}

fn with_plugin(name: &str) -> TempHome {
    let on = format!("[plugins]\nenable = [\"{PLUGIN}\"]\n");
    TempHome::with_settings("rig-node", name, &on)
}

const OTHER: &str = "the rig with process 4711, which `rig node` does not hold, has the links";

/// An ordinary Rig came first, so a held one would start without the links.
#[test]
fn a_start_is_refused_while_another_rig_has_the_links() {
    let home = with_plugin("other");
    links(&home, Kind::Failed, OTHER);
    let launch = need_ok!(test_launch(&home, std::path::Path::new("/nonexistent/rig")));
    let layout = HoldLayout::new(home.root());
    let why = need_err!(start(&launch, &home, &layout, &["--detached"])).to_string();
    assert!(
        why.contains("4711") && why.contains("Quit that one"),
        "{why}"
    );
    assert!(
        need_ok!(list_sessions(&layout)).is_empty(),
        "it started all the same"
    );
}

/// A start is over only when its own Rig answers, and not when any does.
#[test]
fn a_start_is_ready_by_its_own_rig() {
    let home = with_plugin("own");
    assert!(!need_ok!(is_ready(&home, "start-7")), "nobody is there yet");
    links(&home, Kind::Done, "start-7 3");
    assert!(need_ok!(is_ready(&home, "start-7")));
    assert!(is_ready(&home, "start-8").is_err());
    assert_eq!(need_ok!(held(&home)), ("start-7".to_owned(), 3));

    let home = with_plugin("not own");
    links(&home, Kind::Failed, OTHER);
    let why = need_err!(is_ready(&home, "start-7")).to_string();
    assert!(why.contains("4711"), "{why}");
    assert!(
        held(&home).is_err(),
        "its agents are not those of the held one"
    );
}

#[test]
fn without_the_plugin_it_says_how_to_turn_it_on() {
    let home = TempHome::new("rig-node", "off");
    let launch = need_ok!(test_launch(&home, std::path::Path::new("/nonexistent/rig")));
    let layout = HoldLayout::new(home.root());
    let why = need_err!(start(&launch, &home, &layout, &[])).to_string();
    assert!(
        why.contains("rig plugin enable rig_node::RigNodePlugin"),
        "{why}"
    );
}

/// A start that failed stops what it started itself. Another one can hold the Rig
/// by then, under the same name.
#[test]
fn a_start_that_failed_stops_no_other() {
    let home = TempHome::new("rig-node", "two starts");
    let layout = HoldLayout::new(home.root());
    let config = HolderConfig::new(HELD, std::path::Path::new("/bin/sleep"), vec!["600".into()]);
    let (ready, waits) = std::sync::mpsc::channel();
    let holds = {
        let layout = layout.clone();
        std::thread::spawn(move || {
            let ready = move || ready.send(()).unwrap_or_default();
            rig_workspaces::hold::run_holder(&layout, &config, Some(Box::new(ready))).is_ok()
        })
    };
    assert!(waits.recv_timeout(Duration::from_secs(20)).is_ok());
    let own = std::process::id();
    assert_eq!(need_ok!(holder(&layout)), Some(own));
    assert!(!need_ok!(stop_own(&layout, own.wrapping_add(1))));
    assert_eq!(need_ok!(holder(&layout)), Some(own), "it stopped another");
    assert!(need_ok!(stop_own(&layout, own)));
    assert_eq!(need_ok!(holder(&layout)), None);
    assert!(holds.join().is_ok());
}

/// Nothing says whether agents work, so somebody has to say yes.
#[test]
fn stopping_without_an_activity_report_requires_confirmation() {
    use std::io::Read;

    let home = with_plugin("unknown");
    let launch = need_ok!(test_launch(&home, std::path::Path::new("/nonexistent/rig")));
    let layout = HoldLayout::new(home.root());
    need_ok!(layout.ensure_dirs());
    let _terminal = need_ok!(UnixListener::bind(need_ok!(layout.socket_path(HELD))));
    let control = need_ok!(UnixListener::bind(need_ok!(layout.control_path(HELD))));
    let probe = std::thread::spawn(move || {
        let (mut stream, _) = need_ok!(control.accept());
        let mut status = [0];
        need_ok!(stream.read_exact(&mut status));
        assert_eq!(status, [b'?']);
        need_ok!(stream.write_all(&[1, 0, 0, 0, 0]));
    });
    let result = stop(&launch, &home, &layout, false);
    assert!(probe.join().is_ok());
    let refused = ExitCode::from(rig_harness_protocol::REFUSED_EXIT_CODE);
    assert_eq!(need_ok!(result), refused);
}
