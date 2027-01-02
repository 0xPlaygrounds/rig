use super::*;
use std::os::unix::net::UnixListener;

#[test]
fn a_picture_wait_cannot_outlive_its_tab_or_block_its_conversation() {
    let mut seat = seat();
    let token = enter(&seat);
    let _news = listen(&seat);
    let target = shown(&mut seat);
    let home = rig_harness_protocol::Home::at(seat.dir.path());
    let socket = need(
        UnixListener::bind(home.desktop_socket(std::process::id())).ok(),
        "screen socket",
    );
    let body = json!({"target":target,"after":null});
    assert_eq!(seat.own("/desktop", None, &body).0, 403);
    assert_eq!(
        seat.own("/desktop", Some(&token), &json!({"target":"other"}))
            .0,
        404
    );
    let agent = seat.running.agent.clone();
    let tab = seat.tab.clone();
    let producer = std::thread::spawn(move || {
        for after in [0, 7, 8] {
            let (mut wire, _) = need(socket.accept().ok(), "screen viewer");
            let mut request = String::new();
            assert!(wire.read_to_string(&mut request).is_ok());
            assert_eq!(
                serde_json::from_str::<Value>(&request).ok(),
                Some(json!(["first", agent, after]))
            );
            if after == 8 {
                tab.lock().moved();
            }
            assert!(wire.write_all(&7u64.to_le_bytes()).is_ok());
            if after != 7 {
                assert!(wire.write_all(b"iVBORw0KGgo=").is_ok());
            }
        }
    });
    assert_eq!(seat.own("/desktop", Some(&token), &body).0, 200);
    let next = |after| {
        seat.own(
            "/desktop",
            Some(&token),
            &json!({"target":target,"after":after}),
        )
        .0
    };
    assert_eq!(next("7"), 204);
    assert_eq!(next("8"), 403);
    assert!(producer.join().is_ok());
}
