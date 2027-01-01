//! Twenty agents in one session.

use super::unasked::{Runs, Scripted, calling, start, statuses};
use super::*;

const AGENTS: usize = 20;

/// Two agents have a tool that never ends. All twenty take their message at
/// once, and the other eighteen come to their answer.
#[test]
fn twenty_agents_work_at_once_and_two_stuck_ones_hold_up_none() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("no directory")
    };
    let (store, runs) = (MemoryStore::default(), Runs::default());
    let stuck = calling("hang");
    let Some((mut session, first)) = start(&store, dir.path(), &stuck, &runs) else {
        panic!("no session")
    };
    let mut agents = vec![first];
    for at in 1..AGENTS {
        let model = calling(if at == 1 { "hang" } else { "work" });
        let Some(connection) = connect(&model) else {
            panic!("no model")
        };
        let id = format!("agent {at}");
        spawn_root(session.world_mut(), (AgentId(id.clone()), connection));
        session.grant("peer".into(), id.clone(), Some(rights()));
        agents.push(id);
    }
    for id in &agents {
        let taken = ask(&mut session, id, submit("go"));
        assert_eq!(taken, Reply::Accepted { through: 1 }, "{id}");
    }
    let began = Instant::now();
    let mut frames = 0;
    let working = loop {
        assert!(session.tick().is_ok());
        frames += 1;
        let working = agents.iter().filter(|id| session.log.active(id).is_some());
        let working = working.count();
        if (working == 2 && runs.count() == AGENTS) || began.elapsed() > Duration::from_secs(30) {
            break working;
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    println!("{AGENTS} agents: {frames} frames, {:?}", began.elapsed());
    assert_eq!((working, runs.count()), (2, AGENTS));
    for (at, id) in agents.iter().enumerate() {
        let expected = match at {
            0 | 1 => terminal::Status::Running,
            _ => terminal::Status::Done,
        };
        assert_eq!(statuses(&mut session, id), [expected], "{id}");
    }
    // A stuck agent is stopped by itself, and another is asked again.
    let stop = Op::Cancel {
        id: "stop".into(),
        turn: "1".into(),
    };
    let stuck = agents.first().cloned().unwrap_or_default();
    assert!(matches!(
        ask(&mut session, &stuck, stop),
        Reply::Accepted { .. }
    ));
    assert!(until(&mut session, &stuck, "cancelled").is_some());
    let working = agents.iter().filter(|id| session.log.active(id).is_some());
    assert_eq!(working.count(), 1);
}

/// Nothing but reads arrives once the session is idle.
#[tokio::test]
async fn a_grant_changes_for_an_idle_reader_at_once() -> io::Result<()> {
    grants_change("work").await
}

/// The same while another agent works, when an owner batches what it is asked
/// or keeps what it read before.
#[tokio::test]
async fn a_grant_changes_at_once_while_the_session_works() -> io::Result<()> {
    grants_change("hang").await
}

/// A reader whose grant goes reads no more. One that gets it back reads on,
/// with what came meanwhile.
async fn grants_change(how: &'static str) -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().to_owned();
    let (client, owner) = channel();
    let (send, ready) = tokio::sync::oneshot::channel();
    let runner = std::thread::spawn(move || {
        let (store, runs) = (MemoryStore::default(), Runs::default());
        let started = start(&store, &path, &calling(how), &runs);
        let (mut session, works) = started.ok_or_else(|| io::Error::other("no session"))?;
        let id = "read".to_owned();
        let model: Scripted = Model::from_stream_turns([reply("one"), reply("two")]);
        let connection = connect(&model).ok_or_else(|| io::Error::other("no model"))?;
        spawn_root(session.world_mut(), (AgentId(id.clone()), connection));
        for (reader, agent) in [("peer", &id), ("other", &id), ("other", &works)] {
            session.grant(reader.into(), agent.clone(), Some(rights()));
        }
        let told = send.send((session.orders(), id, works));
        told.map_err(|_| io::Error::other("nobody waits"))?;
        owner.run(session)
    });
    let (orders, id, works) = ready.await.map_err(io::Error::other)?;
    let supervisor = Supervisor::new(orders, client.clone());
    let read = || Request {
        target: target(&id),
        op: Op::Read { after: None },
    };
    let grant = |rights: Option<Rights>| -> Order {
        let id = id.clone();
        Box::new(move |session| session.grant("peer".into(), id, rights))
    };
    let other = |agent: &str, op: Op| {
        let (client, target) = (client.clone(), target(agent));
        async move { client.request("other".into(), Request { target, op }).await }
    };
    if how == "hang" {
        other(&works, submit("work")).await;
    }
    let say = |id: &str| Op::Submit {
        id: id.into(),
        text: "hello".into(),
    };
    let answers = async |count: usize| {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(20) {
            let seen = other(&id, Op::Read { after: None }).await;
            if let Reply::Snapshot { events, .. } = seen
                && events.iter().filter(|e| e.kind == "answer").count() == count
            {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        false
    };
    let mut seen = Vec::new();
    other(&id, say("first")).await;
    let first = answers(1).await;
    seen.push(client.request("peer".into(), read()).await);
    supervisor.order(grant(None)).await?;
    // It was read before, and changes while it is not to be read.
    seen.push(client.request("peer".into(), read()).await);
    other(&id, say("second")).await;
    let second = answers(2).await;
    for _ in 0..3 {
        seen.push(client.request("peer".into(), read()).await);
    }
    supervisor.order(grant(Some(Rights::default()))).await?;
    seen.push(client.request("peer".into(), read()).await);
    let events: Vec<_> = seen
        .iter()
        .map(|reply| match reply {
            Reply::Snapshot { events, .. } => Some(events.len()),
            _ => None,
        })
        .collect();
    drop((client, supervisor));
    runner
        .join()
        .map_err(|_| io::Error::other("the session failed"))??;
    if !(first && second) || events != [Some(2), None, None, None, None, Some(4)] {
        return Err(io::Error::other(format!("{first} {second} {seen:?}")));
    }
    Ok(())
}
