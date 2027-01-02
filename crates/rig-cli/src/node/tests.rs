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

#[test]
fn attachment_prefers_an_id_and_never_guesses_between_matching_names() {
    let named = |id: &str, name: &str| rig_nodes::SessionRow {
        first: None,
        folder: None,
        fox: None,
        why: None,
        tree: Default::default(),
        id: id.into(),
        name: Some(name.into()),
        start: id.into(),
        incarnation: id.into(),
        pid: 1,
        agents: vec![],
    };
    let rows = [named("1", "2"), named("2", "shared"), named("3", "shared")];
    assert_eq!(need_ok!(held::select(&rows, Some("2"))).id, "2");
    assert!(held::select(&rows, Some("shared")).is_err());
    assert!(held::select(&rows, Some("absent")).is_err());
    let collision = [
        named("1", "roof"),
        named("2", "roof"),
        named("3", "roof (1)"),
    ];
    assert!(held::select(&collision, Some("roof (1)")).is_err());
}

#[test]
fn attaching_does_not_turn_writes_into_reads() {
    use rig_nodes::Op;
    let attached = |op| Op::Attached {
        incarnation: "current".into(),
        op: Box::new(op),
    };
    assert!(attached(Op::Read { after: None }).reads());
    assert!(
        !attached(Op::Cancel {
            id: "cancel".into(),
            turn: 1
        })
        .reads()
    );
    assert!(
        !attached(Op::Submit {
            attached: Vec::new(),
            continues: None,
            id: "send".into(),
            text: "hello".into(),
            from: rig_nodes::Origin::Person,
            queue: false,
        })
        .reads()
    );
}

#[test]
fn both_sides_explain_a_difference_without_guessing_which_build_is_older() {
    assert!(version_notice("b", "1", Some("1")).is_none());
    for (peer, here, there) in [("alpha", "2", "1"), ("bravo", "1", "2")] {
        let text = version_notice(peer, here, Some(there)).unwrap_or_default();
        assert!(text.contains(&format!("{peer} runs Rig {there}, this node runs {here}")));
    }
    assert!(version_notice("a", "1", None).is_some_and(|s| s.contains("unreachable")));
}
