use super::*;
use crate::test_support::{TempHome, need_ok};

#[test]
fn owner_registration_is_opt_in() {
    let off = TempHome::new("rig-node", "off");
    assert!(!need_ok!(enabled(&off)));
    let on = TempHome::with_settings(
        "rig-node",
        "on",
        "[plugins]\nenable = [\"rig_node::RigNodePlugin\"]\n",
    );
    assert!(need_ok!(enabled(&on)));
}

#[test]
fn a_different_protocol_never_starts_another_daemon() {
    use std::os::unix::net::UnixListener;
    let home = TempHome::created("rig-node", "wrong-version");
    need_ok!(rig_harness_protocol::fs::create_dir_all(home.node()));
    let listener = need_ok!(UnixListener::bind(home.node_socket()));
    let reply = std::thread::spawn(move || {
        let (stream, _) = need_ok!(listener.accept());
        let mut w = BufReader::new(stream);
        assert_eq!(need_ok!(read(&mut w)), json!({"status":true}));
        need_ok!(send(&mut w, json!({"protocol":2})));
    });
    let launch = need_ok!(crate::test_launch(&home, &home.root().join("rig")));
    assert!(ensure(&launch).is_err());
    assert!(reply.join().is_ok());
}
