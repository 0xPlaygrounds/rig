use super::*;
use crate::Event;
use iroh::{RelayMap, test_utils::run_relay_server};
use iroh_relay::tls::CaTlsConfig;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tokio::sync::{Mutex, Notify};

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
                            Reply::Accepted { through: 1 }
                        } else {
                            Reply::Rejected(Reject::Conflict)
                        };
                    }
                }
                self.admitted.notify_one();
                self.resume.notified().await;
                writes.push((peer, request));
                Reply::Accepted { through: 1 }
            }
            Op::Read { after: Some(0) } if writes.len() == 1 => Reply::Delta {
                through: 1,
                events: vec![Event {
                    seq: 1,
                    kind: "answer".into(),
                    text: "synthetic result".into(),
                }],
            },
            Op::Read { .. } => Reply::Snapshot {
                through: writes.len() as u64,
                events: vec![],
                plugins: vec!["owner-only".into()],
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
    let grants = vec![
        Grant {
            peer: client.id(),
            target: target.clone(),
            write: true,
        },
        Grant {
            peer: client.id(),
            target: observer.clone(),
            write: false,
        },
    ];
    let ledger = Arc::new(Ledger::default());
    let state = ledger.clone();
    let task = tokio::spawn(async move {
        server
            .serve(grants, move |peer, request| {
                let state = state.clone();
                async move { state.dispatch(peer, request).await }
            })
            .await;
    });
    let link = client.connect(address.clone()).await?;
    let submit = Request {
        target: target.clone(),
        op: Op::Submit {
            id: "cmd-1".into(),
            text: "run".into(),
        },
    };
    let call = link.request(submit.clone());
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
        op: Op::Read { after: Some(0) },
    };
    let result = reconnected.request(read.clone()).await?;
    let elapsed = recovery.elapsed();
    ensure!(matches!(&result, Reply::Delta { through: 1, events } if events.len() == 1));
    ensure!(reconnected.request(submit.clone()).await? == Reply::Accepted { through: 1 });
    let conflict = Request {
        target: target.clone(),
        op: Op::Submit {
            id: "cmd-1".into(),
            text: "changed".into(),
        },
    };
    ensure!(reconnected.request(conflict).await? == Reply::Rejected(Reject::Conflict));
    let denied = Request {
        target: observer,
        op: submit.op,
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
    let grant = Grant {
        peer: client.id(),
        target: target.clone(),
        write: false,
    };
    let count = Arc::new(AtomicUsize::new(0));
    let dispatched = count.clone();
    let task = tokio::spawn(async move {
        server
            .serve(vec![grant], move |_, _| {
                dispatched.fetch_add(1, Ordering::SeqCst);
                async { Reply::Accepted { through: 1 } }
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
    ensure!(link.request(read).await? == Reply::Accepted { through: 1 });
    ensure!(count.load(Ordering::SeqCst) == 1);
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
