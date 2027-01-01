use std::time::Instant;

use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
use rig_basics::coding_tools::{AttachPlugin, ShellTool};
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::Model;
use rig_harness_test_support::{MemoryStore, app_on, calls, connect, first_agent, reply};
use rig_nodes_transport::Target;
use serde_json::json;

use super::*;

fn guard(
    calls: Query<Entity, (ReadyToStart, ToolCalls, Without<Approved>)>,
    mut commands: Commands,
) {
    for entity in &calls {
        commands
            .entity(entity)
            .queue(NeedsApproval::add("node", "Record one effect."));
    }
}

fn rights() -> Rights {
    Rights {
        submit: true,
        approve: true,
        cancel: true,
    }
}

fn target(agent: &str) -> Target {
    Target {
        node: "remote".into(),
        session: "s".into(),
        agent: agent.into(),
    }
}

fn submit(text: &str) -> Op {
    Op::Submit {
        id: "p1".into(),
        text: text.into(),
    }
}

fn ask(session: &mut Session, agent: &str, op: Op) -> Reply {
    session.request(
        "peer".into(),
        Request {
            target: target(agent),
            op,
        },
    )
}

fn until(session: &mut Session, agent: &str, kind: &str) -> Option<String> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(30) {
        session.tick().ok()?;
        if let Reply::Snapshot { events, .. } = ask(session, agent, Op::Read { after: None })
            && let Some(event) = events.iter().find(|event| event.kind == kind)
        {
            return Some(event.text.clone());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    None
}

#[test]
fn interrupted_receipt_is_never_executed_again() {
    let dir = tempfile::tempdir();
    assert!(dir.is_ok());
    let Ok(dir) = dir else { return };
    let path = dir.path().join("receipts");
    let open = || Journal::open(&path, "remote".into(), "s".into());
    let journal = open();
    assert!(journal.is_ok());
    let Ok(mut journal) = journal else { return };
    assert!(open().is_err());
    let prompt = submit("run");
    assert!(
        journal
            .append(
                "a",
                Some(("peer".into(), prompt.clone())),
                "prompt",
                "run".into()
            )
            .is_ok()
    );
    drop(journal);
    let reopened = open();
    assert!(reopened.is_ok());
    if let Ok(journal) = reopened {
        assert_eq!(
            journal.check("peer", &target("a"), &prompt, vec![]),
            Some(Reply::Rejected(Reject::Uncertain))
        );
        assert!(
            journal
                .check("peer", &target("b"), &prompt, vec![])
                .is_none()
        );
    }
}

#[test]
fn approved_tool_survives_a_lost_reply_and_focus_switch() {
    let dir = tempfile::tempdir();
    assert!(dir.is_ok());
    let Ok(dir) = dir else { return };
    let model = Model::from_stream_turns([
        calls("effect", "shell", json!({"command":"printf x >> ledger"})),
        reply("finished"),
    ]);
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        AskPlugin,
        ApprovalPlugin,
        ShellTool,
        AttachPlugin,
    ))
    .add_systems(AgentPass, guard.in_set(Stage::Gate));
    app.finish();
    app.cleanup();
    app.update();
    let agent = first_agent(app.world_mut());
    let connection = connect(&model);
    assert!(agent.is_some() && connection.is_some());
    let (Some(agent), Some(connection)) = (agent, connection) else {
        return;
    };
    app.world_mut()
        .entity_mut(agent)
        .insert((connection, WorkDir(dir.path().to_owned())));
    let id = app
        .world()
        .get::<AgentId>(agent)
        .map(|id| id.0.clone())
        .unwrap_or_default();
    spawn_root(app.world_mut(), AgentId("other".into()));
    let session = Session::open(app, &dir.path().join("log"), "remote".into(), "s".into());
    assert!(session.is_ok());
    let Ok(mut session) = session else { return };
    let prompt = submit("record one effect");
    assert_eq!(
        ask(&mut session, &id, prompt.clone()),
        Reply::Rejected(Reject::Denied)
    );
    session.grant(
        "peer".into(),
        id.clone(),
        Some(Rights {
            submit: true,
            ..Rights::default()
        }),
    );
    session.grant("peer".into(), "other".into(), Some(rights()));
    let receipt = ask(&mut session, &id, prompt.clone());
    assert_eq!(receipt, Reply::Accepted { through: 1 });
    let approval = until(&mut session, &id, "approval");
    assert!(approval.is_some());
    let pending = approval
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| value.get("pending")?.as_str().map(str::to_owned))
        .unwrap_or_default();
    let approve = Op::Approve {
        id: "yes".into(),
        pending,
    };
    let ledger = dir.path().join("ledger");
    assert!(!ledger.exists());
    assert_eq!(
        ask(&mut session, &id, approve.clone()),
        Reply::Rejected(Reject::Denied)
    );
    assert_eq!(
        ask(&mut session, "other", approve.clone()),
        Reply::Rejected(Reject::Stale)
    );
    session.grant("peer".into(), id.clone(), Some(rights()));
    // The decoded operation still matches, but its displayed bytes differ.
    for challenge in session.pending.values_mut() {
        challenge.arguments_json.push(' ');
    }
    assert_eq!(
        ask(&mut session, &id, approve.clone()),
        Reply::Rejected(Reject::Stale)
    );
    assert!(!ledger.exists());
    for challenge in session.pending.values_mut() {
        challenge.arguments_json.pop();
    }
    let decision = ask(&mut session, &id, approve.clone());
    assert_eq!(decision, Reply::Accepted { through: 3 });
    assert_eq!(
        until(&mut session, &id, "answer").as_deref(),
        Some("finished")
    );
    assert_eq!(ask(&mut session, &id, prompt), receipt);
    assert_eq!(ask(&mut session, &id, approve), decision);
    assert_eq!(
        ask(&mut session, &id, submit("different")),
        Reply::Rejected(Reject::Conflict)
    );
    let delta = ask(&mut session, &id, Op::Read { after: Some(3) });
    assert!(
        matches!(delta, Reply::Delta { through: 5, ref events } if events.iter().map(|e| e.kind.as_str()).eq(["tool_result", "answer"])),
        "{delta:?}"
    );
    assert_eq!(std::fs::read_to_string(ledger).as_deref().ok(), Some("x"));
    assert_eq!(model.requests().len(), 2);
}

#[tokio::test]
async fn attached_reader_cost() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("journal");
    let (client, owner) = channel();
    let runner = std::thread::spawn(move || {
        let (mut app, _wakes) = app_on(&MemoryStore::default());
        app.add_plugins((AgentPlugin, SessionLogPlugin));
        app.finish();
        app.cleanup();
        app.update();
        spawn_root(app.world_mut(), AgentId("a".into()));
        let mut session = Session::open(app, &path, "remote".into(), "s".into())?;
        session.grant("peer".into(), "a".into(), Some(rights()));
        for _ in 0..500 {
            session.log.append("a", None, "answer", "message".into())?;
        }
        owner.run(session)
    });
    let mut samples = Vec::new();
    for step in 0..=1000 {
        let start = Instant::now();
        let response = client
            .request(
                "peer".into(),
                Request {
                    target: target("a"),
                    op: Op::Read { after: Some(499) },
                },
            )
            .await;
        if !matches!(response, Reply::Delta { through: 500, ref events } if events.len() == 1) {
            return Err(io::Error::other(format!("unexpected delta: {response:?}")));
        }
        if step > 0 {
            samples.push(start.elapsed().as_nanos());
        }
    }
    samples.sort();
    println!(
        "500 events, 1000 reads, p50_ns={:?} p95_ns={:?}",
        samples.get(499),
        samples.get(949)
    );
    drop(client);
    runner
        .join()
        .map_err(|_| io::Error::other("session thread failed"))?
}

#[test]
fn a_remote_prompt_is_not_typed_input_for_local_plugins() {
    let dir = tempfile::tempdir();
    assert!(dir.is_ok());
    let Ok(dir) = dir else { return };
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, AskPlugin, AttachPlugin));
    app.finish();
    app.cleanup();
    app.update();
    let Some(agent) = first_agent(app.world_mut()) else {
        return;
    };
    let id = app
        .world()
        .get::<AgentId>(agent)
        .map(|id| id.0.clone())
        .unwrap_or_default();
    app.world_mut()
        .entity_mut(agent)
        .insert(WorkDir(dir.path().to_owned()));
    let question = app
        .world_mut()
        .spawn((Ask::new("A local question").free_text(), ForAgent(agent)))
        .id();
    let session = Session::open(app, &dir.path().join("log"), "remote".into(), "s".into());
    assert!(session.is_ok());
    let Ok(mut session) = session else { return };
    session.grant("peer".into(), id.clone(), Some(rights()));
    assert_eq!(
        ask(&mut session, &id, submit("/reload")),
        Reply::Rejected(Reject::Invalid)
    );
    assert!(std::fs::write(dir.path().join("secret"), "canary").is_ok());
    assert_eq!(
        ask(&mut session, &id, submit("look at @secret")),
        Reply::Accepted { through: 1 }
    );
    let world = session.app.world_mut();
    world.flush();
    let mut incoming = world.query::<&Incoming>();
    assert!(
        incoming
            .iter(world)
            .any(|message| message.literal && message.author.kind != AuthorKind::User)
    );
    assert!(session.tick().is_ok());
    let world = session.app.world_mut();
    assert!(world.get::<Ask>(question).is_some());
    assert!(world.get::<Outcome>(question).is_none());
    assert!(!incoming.iter(world).any(|message| {
        message
            .parts
            .iter()
            .any(|part| matches!(part, MessagePart::Attachment(_)))
    }));
}

#[test]
fn restart_replays_the_original_prompt_receipt_not_the_head() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("journal");
    let open = || Journal::open(&path, "remote".into(), "s".into());
    let mut journal = open()?;
    let first = submit("one");
    let second = Op::Submit {
        id: "p2".into(),
        text: "two".into(),
    };
    for op in [&first, &second] {
        let Op::Submit { text, .. } = op else {
            return Err(io::Error::other("expected prompt"));
        };
        journal.append(
            "a",
            Some(("peer".into(), op.clone())),
            "prompt",
            text.clone(),
        )?;
        journal.append("a", None, "answer", format!("reply: {text}"))?;
    }
    drop(journal);
    let journal = open()?;
    let retry = |peer, op: &Op| journal.check(peer, &target("a"), op, Vec::new());
    if retry("peer", &first) != Some(Reply::Accepted { through: 1 })
        || retry("peer", &second) != Some(Reply::Accepted { through: 3 })
        || retry("peer", &submit("changed")) != Some(Reply::Rejected(Reject::Conflict))
        || retry("another peer", &first).is_some()
        || !matches!(retry("peer", &Op::Read { after: Some(0) }), Some(Reply::Delta { through: 4, events }) if events.iter().map(|e| e.seq).eq(1..=4))
    {
        return Err(io::Error::other(
            "lost command identity or advanced the read cursor",
        ));
    }
    drop(journal);
    use std::io::Write;
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)?
        .write_all(b"{\"target\":")?;
    if open().is_ok() {
        return Err(io::Error::other("torn receipt admitted"));
    }
    Ok(())
}

#[test]
fn a_historical_agent_name_confers_no_rights_even_if_reused() {
    let dir = tempfile::tempdir();
    assert!(dir.is_ok());
    let Ok(dir) = dir else { return };
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins(AgentPlugin);
    let id = AgentId("orchestrator".into());
    let original = spawn_root(app.world_mut(), id.clone()).id();
    app.finish();
    app.cleanup();
    app.update();
    let session = Session::open(app, &dir.path().join("log"), "remote".into(), "s".into());
    assert!(session.is_ok());
    let Ok(mut session) = session else { return };
    let read = Op::Read { after: None };
    assert_eq!(
        ask(&mut session, &id.0, read.clone()),
        Reply::Rejected(Reject::Denied)
    );
    session.grant("peer".into(), id.0.clone(), Some(Rights::default()));
    assert!(matches!(
        ask(&mut session, &id.0, read.clone()),
        Reply::Snapshot { .. }
    ));
    assert_eq!(
        ask(&mut session, &id.0, submit("hi")),
        Reply::Rejected(Reject::Denied)
    );
    session.app.world_mut().despawn(original);
    spawn_root(session.app.world_mut(), id.clone());
    assert_eq!(
        ask(&mut session, &id.0, read),
        Reply::Rejected(Reject::Missing)
    );
}

#[test]
fn approval_preserves_large_numbers_and_rejects_ambiguous_arguments() {
    use rig_nodes_transport::Event;
    use terminal::Transcript;

    let read = |arguments: &str| {
        Transcript::from_events(&[
            Event {
                seq: 1,
                kind: "prompt".into(),
                text: "write".into(),
            },
            Event {
                seq: 2,
                kind: "approval".into(),
                text: json!({"pending":"challenge", "call":"same", "tool":"write",
                    "arguments_json":arguments})
                .to_string(),
            },
        ])
    };
    let exact = r#"{"id":9007199254740993}"#;
    let view = read(exact);
    assert!(view.is_ok());
    if let Ok(view) = view {
        let text = view.calls.first().map(|call| call.display(&target("a")));
        assert!(text.is_some_and(|line| line.contains("9007199254740993")));
    }
    assert!(read(r#"{"nested":{"id":1,"\u0069d":2}}"#).is_err());
    assert!(read(r#"{"id":1.00}"#).is_err());
}

mod dispatch;
