use super::*;
use crate::{AgentRow, AgentState, Cursor, Origin, Row, RowKind};
use iroh::{RelayMap, test_utils::run_relay_server};
use iroh_relay::tls::CaTlsConfig;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tokio::sync::{Mutex, Notify, mpsc, oneshot};

fn row(text: &str) -> Row {
    Row {
        id: "m0".to_owned(),
        kind: RowKind::Agent,
        text: text.to_owned(),
        by: None,
        call: None,
        cut: false,
        sent: None,
    }
}

fn cursor(at: u64) -> Cursor {
    Cursor {
        run: "run".to_owned(),
        at,
    }
}

fn submit(id: impl Into<String>, text: impl Into<String>) -> Op {
    Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: id.into(),
        text: text.into(),
        from: Origin::Person,
        queue: false,
    }
}

async fn relayed(map: RelayMap) -> Result<Node> {
    // Only this private, ephemeral relay uses the Iroh test certificate.
    let ep = endpoint()
        .relay_mode(RelayMode::Custom(map))
        .ca_tls_config(CaTlsConfig::insecure_skip_verify())
        .bind()
        .await?;
    timeout(DEADLINE, ep.online()).await?;
    Ok(Node::new(ep))
}

#[derive(Default)]
struct Ledger {
    writes: Mutex<Vec<(String, Request)>>,
    admitted: Notify,
    resume: Notify,
}

impl Ledger {
    async fn dispatch(&self, peer: String, request: Request) -> Reply {
        let mut writes = self.writes.lock().await;
        match &request.op {
            Op::Submit { id, .. } => {
                for (caller, previous) in writes.iter() {
                    if caller == &peer
                        && previous.target == request.target
                        && matches!(&previous.op, Op::Submit { id: old, .. } if old == id)
                    {
                        return if previous == &request {
                            Reply::Accepted { through: cursor(1) }
                        } else {
                            Reply::Rejected(Reject::Conflict)
                        };
                    }
                }
                self.admitted.notify_one();
                self.resume.notified().await;
                writes.push((peer, request));
                Reply::Accepted { through: cursor(1) }
            }
            Op::Read { after: Some(_) } if writes.len() == 1 => Reply::Delta {
                through: cursor(1),
                turn: None,
                at: 0,
                rows: vec![row("synthetic result")],
            },
            Op::Read { .. } => Reply::Snapshot {
                through: cursor(writes.len() as u64),
                turn: None,
                first: 0,
                rows: vec![],
            },
            _ => Reply::Rejected(Reject::Stale),
        }
    }
}

async fn trial(server: Node, client: Node, relay: bool) -> Result<()> {
    let disconnected = server.disconnected.clone();
    let owner = server.id();
    let address = server.address();
    let target = Target {
        node: owner,
        session: "synthetic-session".into(),
        agent: "oak".into(),
    };
    let observer = Target {
        agent: "pine".into(),
        ..target.clone()
    };
    let grants = Grants::default();
    grants.set(Grant {
        peer: client.id(),
        target: target.clone(),
        write: true,
    });
    grants.set(Grant {
        peer: client.id(),
        target: observer.clone(),
        write: false,
    });
    let ledger = Arc::new(Ledger::default());
    let state = ledger.clone();
    let task = tokio::spawn(async move {
        server
            .serve(grants, move |pending| {
                let state = state.clone();
                async move {
                    match pending.accept() {
                        Ok((peer, request)) => state.dispatch(peer, request).await,
                        Err(reason) => Reply::Rejected(reason),
                    }
                }
            })
            .await;
    });
    let link = client.connect(address.clone()).await?;
    let first = Request {
        target: target.clone(),
        op: submit("cmd-1", "run"),
    };
    let call = link.request(first.clone());
    tokio::pin!(call);
    tokio::select! {
        result = &mut call => anyhow::bail!("unexpected early response: {result:?}"),
        () = ledger.admitted.notified() => {}
    }
    link.close();
    ensure!(call.await.is_err());
    timeout(DEADLINE, disconnected.notified()).await?;
    ledger.resume.notify_one();
    let recovery = Instant::now();
    let reconnected = client.connect(address).await?;
    let read = Request {
        target: target.clone(),
        op: Op::Read {
            after: Some(cursor(0)),
        },
    };
    let result = reconnected.request(read.clone()).await?;
    let elapsed = recovery.elapsed();
    ensure!(
        matches!(&result, Reply::Delta { through, rows, .. } if *through == cursor(1) && rows.len() == 1)
    );
    ensure!(reconnected.request(first.clone()).await? == Reply::Accepted { through: cursor(1) });
    let conflict = Request {
        target: target.clone(),
        op: submit("cmd-1", "changed"),
    };
    ensure!(reconnected.request(conflict).await? == Reply::Rejected(Reject::Conflict));
    let denied = Request {
        target: observer,
        op: first.op,
    };
    ensure!(reconnected.request(denied).await? == Reply::Rejected(Reject::Denied));
    let other = Request {
        target: Target {
            session: "other".into(),
            ..target
        },
        op: read.op.clone(),
    };
    ensure!(reconnected.request(other).await? == Reply::Rejected(Reject::Denied));
    let writes = ledger.writes.lock().await;
    ensure!(matches!(writes.as_slice(), [(caller, _)] if caller == &client.id()));
    drop(writes);

    let paths = reconnected.0.paths();
    ensure!(!paths.is_empty());
    ensure!(
        paths
            .iter()
            .all(|p| if relay { p.is_relay() } else { p.is_ip() })
    );
    let path = if relay { "local-relay" } else { "direct" };
    println!("{path} reconnect_and_read_us={}", elapsed.as_micros());
    let peer = client.id();
    for i in 0..32 {
        let direct = async {
            let start = Instant::now();
            let reply = ledger.dispatch(peer.clone(), read.clone()).await;
            (reply, start.elapsed())
        };
        let network = async {
            let start = Instant::now();
            let reply = reconnected.request(read.clone()).await;
            (reply, start.elapsed())
        };
        let ((local, cpu), (received, rtt)) = if i % 2 == 0 {
            (direct.await, network.await)
        } else {
            let remote = network.await;
            (direct.await, remote)
        };
        ensure!(received? == local && local == result);
        println!(
            "{path} sample={i} call_ns={} iroh_ns={}",
            cpu.as_nanos(),
            rtt.as_nanos()
        );
    }
    reconnected.close();
    task.abort();
    Ok(())
}

#[tokio::test]
async fn admission_precedes_dispatch() -> Result<()> {
    let server = Node::loopback().await?;
    let client = Node::loopback().await?;
    let other = Node::loopback().await?;
    let address = server.address();
    let target = Target {
        node: server.id(),
        session: "s".into(),
        agent: "a".into(),
    };
    let grants = Grants::default();
    grants.set(Grant {
        peer: client.id(),
        target: target.clone(),
        write: false,
    });
    let count = Arc::new(AtomicUsize::new(0));
    let dispatched = count.clone();
    let task = tokio::spawn(async move {
        server
            .serve(grants, move |pending| {
                dispatched.fetch_add(1, Ordering::SeqCst);
                async move { accept(pending) }
            })
            .await;
    });
    let read = Request {
        target,
        op: Op::Read { after: None },
    };
    if let Ok(link) = other.connect(address.clone()).await {
        ensure!(link.request(read.clone()).await.is_err());
    }
    let link = client.connect(address).await?;
    let mut oversized = serde_json::to_vec(&read)?;
    oversized.resize(MAX_REQUEST + 1, b' ');
    let (mut send, mut recv) = link.0.open_bi().await?;
    send.write_all(&oversized).await?;
    send.finish()?;
    let response = timeout(DEADLINE, recv.read_to_end(MAX_REPLY)).await?;
    ensure!(response.is_err() || response.is_ok_and(|bytes| bytes.is_empty()));
    ensure!(count.load(Ordering::SeqCst) == 0);
    ensure!(link.request(read).await? == Reply::Accepted { through: cursor(1) });
    ensure!(count.load(Ordering::SeqCst) == 1);
    task.abort();
    Ok(())
}

fn accept(pending: Pending) -> Reply {
    match pending.accept() {
        Ok(_) => Reply::Accepted { through: cursor(1) },
        Err(reason) => Reply::Rejected(reason),
    }
}

fn read(target: &Target) -> Request {
    Request {
        target: target.clone(),
        op: Op::Read { after: None },
    }
}

#[tokio::test]
async fn twenty_live_links_survive_target_changes() -> Result<()> {
    let server = Node::loopback().await?;
    let address = server.address();
    let grants = Grants::default();
    let access = grants.clone();
    let task = tokio::spawn(async move {
        server
            .serve(access, |pending| async move { accept(pending) })
            .await;
    });
    let accepted = Reply::Accepted { through: cursor(1) };
    let denied = Reply::Rejected(Reject::Denied);
    let mut links = Vec::new();
    for i in 0..20 {
        let client = Node::loopback().await?;
        let target = Target {
            node: address.id.to_string(),
            session: "session".into(),
            agent: format!("agent-{i}"),
        };
        grants.set(Grant {
            peer: client.id(),
            target: target.clone(),
            write: false,
        });
        let link = client.connect(address.clone()).await?;
        ensure!(link.request(read(&target)).await? == accepted);
        links.push((client, link, target));
    }
    let [(client, link, old), (other, second, _), ..] = links.as_slice() else {
        anyhow::bail!("missing live peers");
    };
    let new = Target {
        agent: "new".into(),
        ..old.clone()
    };
    ensure!(link.request(read(&new)).await? == denied);
    grants.set(Grant {
        peer: client.id(),
        target: new.clone(),
        write: false,
    });
    grants.set(Grant {
        peer: other.id(),
        target: old.clone(),
        write: false,
    });
    grants.remove(&client.id(), old);
    ensure!(link.request(read(&new)).await? == accepted);
    ensure!(second.request(read(old)).await? == accepted);
    ensure!(second.request(read(&new)).await? == denied);
    for (_, link, target) in &links {
        let expected = if target == old { &denied } else { &accepted };
        ensure!(&link.request(read(target)).await? == expected);
    }
    task.abort();
    Ok(())
}

async fn queued(
    link: &Link,
    request: Request,
    queue: &mut mpsc::Receiver<(Pending, oneshot::Sender<Reply>)>,
    owner: impl FnOnce(Pending) -> Result<Reply>,
) -> Result<Reply> {
    let (response, dispatch) = tokio::join!(link.request(request), async {
        let Some((pending, reply)) = timeout(DEADLINE, queue.recv()).await? else {
            anyhow::bail!("owner queue closed")
        };
        ensure!(reply.send(owner(pending)?).is_ok());
        Ok::<_, anyhow::Error>(())
    });
    dispatch?;
    response
}

#[tokio::test]
async fn revocation_fences_the_owner_queue_not_accepted_work() -> Result<()> {
    let server = Node::loopback().await?;
    let client = Node::loopback().await?;
    let target = Target {
        node: server.id(),
        session: "s".into(),
        agent: "a".into(),
    };
    let grants = Grants::default();
    let set = |write| {
        grants.set(Grant {
            peer: client.id(),
            target: target.clone(),
            write,
        });
    };
    set(true);
    let address = server.address();
    let access = grants.clone();
    let drained = server.disconnected.clone();
    let (tx, mut queue) = mpsc::channel(8);
    let task = tokio::spawn(async move {
        server
            .serve(access, move |pending| {
                let tx = tx.clone();
                async move {
                    let (answer, rx) = oneshot::channel();
                    if tx.send((pending, answer)).await.is_err() {
                        return Reply::Rejected(Reject::Busy);
                    }
                    rx.await.unwrap_or(Reply::Rejected(Reject::Uncertain))
                }
            })
            .await;
    });
    let link = client.connect(address).await?;
    let write = |id: &str| Request {
        target: target.clone(),
        op: submit(id, "run"),
    };
    let denied = Reply::Rejected(Reject::Denied);
    let issued = Reply::Accepted { through: cursor(1) };
    for id in ["narrow", "remove"] {
        let response = queued(&link, write(id), &mut queue, |pending| {
            ensure!(pending.request().target == target);
            if id == "narrow" {
                set(false);
            } else {
                grants.remove(&client.id(), &target);
            }
            set(true);
            let decision = accept(pending);
            ensure!(decision == denied);
            Ok(decision)
        })
        .await?;
        ensure!(response == denied);
    }
    let stale = queued(&link, read(&target), &mut queue, |pending| {
        grants.remove(&client.id(), &target);
        set(true);
        let decision = accept(pending);
        ensure!(decision == denied);
        Ok(decision)
    })
    .await?;
    ensure!(stale == denied);
    let reading = queued(&link, read(&target), &mut queue, |pending| {
        set(false);
        ensure!(accept(pending) == issued);
        grants.remove(&client.id(), &target);
        set(true);
        Ok(Reply::Delta {
            through: cursor(0),
            turn: None,
            at: 0,
            rows: vec![],
        })
    })
    .await?;
    ensure!(reading == denied);
    let accepted = queued(&link, write("accepted"), &mut queue, |pending| {
        set(true);
        let decision = accept(pending);
        ensure!(decision == issued);
        grants.remove(&client.id(), &target);
        Ok(decision)
    })
    .await?;
    ensure!(accepted == issued);
    ensure!(link.request(write("later")).await? == denied);
    timeout(DEADLINE * 2, drained.notified()).await?;
    task.abort();
    Ok(())
}

#[tokio::test]
async fn revoke_while_a_projection_waits_for_flow_control() -> Result<()> {
    use iroh::endpoint::{QuicTransportConfig, ReadError, ReadToEndError};

    let server = Node::loopback().await?;
    let address = server.address();
    let client = Node::new(
        endpoint()
            .relay_mode(RelayMode::Disabled)
            .bind_addr((Ipv4Addr::LOCALHOST, 0))?
            .transport_config(
                QuicTransportConfig::builder()
                    .stream_receive_window(1024u32.into())
                    .build(),
            )
            .bind()
            .await?,
    );
    let target = Target {
        node: server.id(),
        session: "s".into(),
        agent: "a".into(),
    };
    let grants = Grants::default();
    grants.set(Grant {
        peer: client.id(),
        target: target.clone(),
        write: false,
    });
    let access = grants.clone();
    let task = tokio::spawn(async move {
        server
            .serve(access, |pending| async move {
                match pending.accept() {
                    Ok(_) => Reply::Snapshot {
                        through: cursor(0),
                        turn: None,
                        first: 0,
                        rows: vec![row(&"x".repeat(64 * 1024))],
                    },
                    Err(reason) => Reply::Rejected(reason),
                }
            })
            .await;
    });
    let link = client.connect(address).await?;
    let (mut send, mut recv) = link.0.open_bi().await?;
    send.write_all(&serde_json::to_vec(&read(&target))?).await?;
    send.finish()?;
    let mut prefix = [0; 16];
    timeout(DEADLINE, recv.read_exact(&mut prefix)).await??;
    grants.remove(&client.id(), &target);
    let rest = timeout(DEADLINE, recv.read_to_end(MAX_REPLY)).await?;
    ensure!(matches!(
        rest,
        Err(ReadToEndError::Read(ReadError::Reset(_)))
    ));
    task.abort();
    Ok(())
}

#[tokio::test]
async fn direct_disconnect() -> Result<()> {
    let server = Node::loopback().await?;
    let client = Node::loopback().await?;
    timeout(Duration::from_secs(45), trial(server, client, false)).await?
}

#[tokio::test]
async fn relay_disconnect() -> Result<()> {
    let (map, _, _relay) = run_relay_server().await?;
    let server = relayed(map.clone()).await?;
    let client = relayed(map).await?;
    timeout(Duration::from_secs(45), trial(server, client, true)).await?
}

#[tokio::test]
async fn a_list_has_only_the_agents_that_may_be_read() -> Result<()> {
    let server = Node::loopback().await?;
    let client = Node::loopback().await?;
    let of = |session: &str, agent: &str| Target {
        node: server.id(),
        session: session.into(),
        agent: agent.into(),
    };
    let grants = Grants::default();
    let set = |target: Target| {
        grants.set(Grant {
            peer: client.id(),
            target,
            write: false,
        });
    };
    set(of("s", "a"));
    set(of("s", "b"));
    // An agent of the same name in a session that cannot be listed here.
    set(of("other", "c"));
    let rows = |agents: &[&str]| {
        let rows = agents.iter().map(|agent| AgentRow {
            agent: (*agent).into(),
            title: format!("title of {agent}"),
            state: AgentState::Idle,
            kept: false,
            tool: None,
            about: None,
        });
        Reply::Agents {
            session: "s".into(),
            agents: rows.collect(),
        }
    };
    let (address, access) = (server.address(), grants.clone());
    let (tx, mut queue) = mpsc::channel(8);
    let serving = server.clone();
    let task = tokio::spawn(async move {
        let handler = move |pending| {
            let tx = tx.clone();
            async move {
                let (answer, rx) = oneshot::channel();
                let sent = tx.send((pending, answer)).await.is_ok();
                let reply = rx.await.ok().filter(|_| sent);
                reply.unwrap_or(Reply::Rejected(Reject::Uncertain))
            }
        };
        serving.serve(access, handler).await;
    });
    let link = client.connect(address).await?;
    let list = || Request {
        target: of("", ""),
        op: Op::List,
    };
    let all = |pending: Pending| {
        Ok(match pending.accept() {
            Ok(_) => rows(&["a", "b", "c", "secret"]),
            Err(why) => Reply::Rejected(why),
        })
    };
    let denied = Reply::Rejected(Reject::Denied);
    ensure!(queued(&link, list(), &mut queue, all).await? == rows(&["a", "b"]));
    ensure!(link.request(read(&of("other", "a"))).await? == denied);
    // One goes while the question waits, and while its answer does.
    let waited = queued(&link, list(), &mut queue, |pending| {
        grants.remove(&client.id(), &of("s", "b"));
        set(of("s", "b"));
        all(pending)
    });
    ensure!(waited.await? == denied);
    let answered = queued(&link, list(), &mut queue, |pending| {
        let reply = all(pending);
        grants.remove(&client.id(), &of("s", "b"));
        reply
    });
    ensure!(answered.await? == denied);
    ensure!(queued(&link, list(), &mut queue, all).await? == rows(&["a"]));
    task.abort();
    Ok(())
}
