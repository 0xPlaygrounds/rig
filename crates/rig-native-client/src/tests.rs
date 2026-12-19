#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::panic_in_result_fn
)]

use super::*;

#[test]
fn error_formatting_covers_all_remote_failure_modes() {
    let local_key = link::PeerKey(link::SecretKey::generate().public()).to_string();

    let unauth = format_link_error(
        link::LinkError::Refused(link::Refusal {
            code: link::RefusalCode::Unauthorized,
            message: "unauthorized".into(),
        }),
        &local_key,
        "coder",
    );
    assert_eq!(unauth.kind(), io::ErrorKind::PermissionDenied);
    assert!(unauth.to_string().contains("peer not allowed"));
    assert!(
        unauth
            .to_string()
            .contains(&format!("rig host allow {local_key}"))
    );

    let version = format_link_error(
        link::LinkError::Refused(link::Refusal {
            code: link::RefusalCode::Version,
            message: "gateway speaks v1, request has Some(99)".into(),
        }),
        &local_key,
        "coder",
    );
    assert!(
        version
            .to_string()
            .contains("incompatible protocol version")
    );
    assert!(version.to_string().contains("rebuild client and host"));

    let unreachable = format_link_error(
        link::LinkError::Transport("timed out".into()),
        &local_key,
        "coder",
    );
    assert_eq!(unreachable.kind(), io::ErrorKind::NotConnected);
    assert!(unreachable.to_string().contains("unreachable"));
    assert!(unreachable.to_string().contains("rig host status"));

    let timed = format_timeout("coder", 15);
    assert_eq!(timed.kind(), io::ErrorKind::TimedOut);
    assert!(timed.to_string().contains("unreachable"));
}

#[test]
fn classify_owner_exit_detects_missing_owner_plugin() {
    let status = Command::new("false").status().unwrap();
    let err = classify_owner_exit(
        status,
        "rig: unknown option `--native-owner`; this build's plugins take:\n  --print",
    );
    assert!(err.to_string().contains("rig_owner::OwnerPlugin"), "{err}");
    assert!(err.to_string().contains("rig build"), "{err}");
}

#[test]
fn remember_peer_rejects_reserved_local_alias() {
    let key = link::PeerKey(link::SecretKey::generate().public()).to_string();
    let err = remember_peer("local", &key).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(err.to_string().contains("reserved"));
}

fn bare(live: Option<&str>) -> (Connection, mpsc::Receiver<ClientLine>, Receiver) {
    let mail = Arc::new(Mutex::new(Mailbox {
        live: live.map(str::to_owned),
        ..Mailbox::default()
    }));
    let (tx, rx) = mpsc::channel(4);
    let (stop, _) = tokio::sync::oneshot::channel();
    let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});
    let sink = Receiver {
        mail: mail.clone(),
        wake: wake.clone(),
    };
    let connection = Connection {
        id: "s1".into(),
        client: "c1".into(),
        mail,
        tx,
        _stop: stop,
        wake,
    };
    (connection, rx, sink)
}

fn op() -> Op {
    Op::Command {
        agent: "main".into(),
        line: "/x".into(),
    }
}

#[test]
fn checkpoint_keeps_unresolved_and_undrained_without_consuming() {
    let (connection, mut rx, sink) = bare(Some("inc1"));
    let done = connection.send(op());
    let running = connection.send(op());
    let sent: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
    assert_eq!(sent.len(), 2);
    sink.result(done.clone(), Outcome::Completed);
    sink.result(running.clone(), Outcome::Delivered);

    let checkpoint = connection.checkpoint();
    assert_eq!(checkpoint.client, "c1");
    assert_eq!(
        checkpoint.pending,
        vec![PendingRequest {
            id: running.clone(),
            incarnation: "inc1".into()
        }]
    );
    assert_eq!(
        checkpoint.outcomes,
        vec![
            (done.clone(), Outcome::Completed),
            (running.clone(), Outcome::Delivered)
        ]
    );
    // Not consuming: the link still drains what it had.
    assert_eq!(
        connection.try_recv(),
        Some(Event::Outcome {
            request: done,
            result: Outcome::Completed
        })
    );

    let json = serde_json::to_string(&checkpoint).unwrap();
    let back: Checkpoint = serde_json::from_str(&json).unwrap();
    assert_eq!(back, checkpoint);
}

#[test]
fn unsent_requests_are_refused_and_never_pending() {
    let (connection, _rx, _sink) = bare(None);
    let id = connection.send(op());
    let checkpoint = connection.checkpoint();
    assert!(checkpoint.pending.is_empty());
    assert!(matches!(
        checkpoint.outcomes.as_slice(),
        [(r, Outcome::Refused(_))] if *r == id
    ));
}

async fn say(wr: &mut (impl AsyncWrite + Unpin), line: OwnerLine) {
    let mut bytes = serde_json::to_vec(&Versioned::new(line)).unwrap();
    bytes.push(b'\n');
    wr.write_all(&bytes).await.unwrap();
}

#[tokio::test]
async fn resume_asks_status_for_its_run_and_never_resends() {
    let checkpoint = Checkpoint {
        session: "s1".into(),
        client: "c1".into(),
        pending: vec![
            PendingRequest {
                id: "long".into(),
                incarnation: "inc1".into(),
            },
            PendingRequest {
                id: "old".into(),
                incarnation: "inc0".into(),
            },
        ],
        outcomes: vec![("seen".into(), Outcome::Completed)],
    };
    let mail = Arc::new(Mutex::new(Mailbox::restore(checkpoint)));
    let sink = Receiver {
        mail: mail.clone(),
        wake: Arc::new(|| {}),
    };
    let (_tx, mut rx) = mpsc::channel(4);
    let (near, far) = tokio::io::duplex(1 << 16);
    let transport = Transport {
        stream: Box::new(near),
        _client: None,
    };
    let owner = async move {
        let (rd, mut wr) = tokio::io::split(far);
        let mut lines = BufReader::new(rd).lines();
        let mut heard = Vec::new();
        let hello = lines.next_line().await.unwrap().unwrap();
        heard.push(
            serde_json::from_str::<Versioned<ClientLine>>(&hello)
                .unwrap()
                .line,
        );
        say(
            &mut wr,
            OwnerLine::Welcome {
                session: "s1".into(),
                incarnation: "inc1".into(),
                renderers: Vec::new(),
            },
        )
        .await;
        let asked = lines.next_line().await.unwrap().unwrap();
        heard.push(
            serde_json::from_str::<Versioned<ClientLine>>(&asked)
                .unwrap()
                .line,
        );
        // The worker is still running across the reload, then finishes.
        for status in ["delivered", "completed"] {
            let outcome = serde_json::from_value(serde_json::json!({
                "id": "long",
                "status": status,
            }))
            .unwrap();
            say(&mut wr, OwnerLine::Outcome(outcome)).await;
        }
        heard
    };
    let (exchanged, heard) = tokio::join!(exchange(transport, &sink, &mut rx, "c1"), owner);
    assert!(exchanged.is_err(), "owner hung up");
    assert_eq!(
        heard,
        vec![
            ClientLine::Hello {
                client: "c1".into(),
                renderers: vec![wire::JSON_RESULT.into()],
            },
            ClientLine::Status { id: "long".into() },
        ]
    );
    let m = mail.lock().unwrap();
    assert!(m.pending.is_empty());
    let outcomes: Vec<_> = m
        .queue
        .iter()
        .filter_map(|e| match e {
            Event::Outcome { request, result } => Some((request.as_str(), result.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        outcomes,
        vec![
            ("seen", Outcome::Completed),
            ("old", Outcome::Unknown),
            ("long", Outcome::Completed),
        ]
    );
}

#[test]
fn remote_info_preserves_display_alias_while_keying_id() {
    let key = link::PeerKey(link::SecretKey::generate().public()).to_string();
    let sid = link::SessionId::new("abc123").unwrap();
    let info = remote("coder", &key, sid);
    assert_eq!(info.host, "coder");
    assert_eq!(info.id, format!("{key}/abc123"));
    assert_eq!(info.label, "abc123");
}
