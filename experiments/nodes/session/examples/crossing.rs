//! Exercise two isolated apps over real Iroh loopback with a lost approval reply.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
use rig_basics::coding_tools::{AttachPlugin, ShellTool};
use rig_harness::ask::AskPlugin;
use rig_harness::prelude::*;
use rig_harness::rig_core::Model;
use rig_harness_test_support::{MemoryStore, app_on, calls, connect, reply};
use rig_node_companion::{Companion, Effect as Action, Input, Target as Pin, Voice};
use rig_nodes_session::{Client, Owner, Rights, Session, channel};
use rig_nodes_transport::{Grant, Grants, Link, Node, Op, Reject, Reply, Request, Target};
use serde_json::json;
use tokio::sync::Notify;
use tokio::time::{sleep, timeout};

fn guard(
    calls: Query<Entity, (ReadyToStart, ToolCalls, Without<Approved>)>,
    mut commands: Commands,
) {
    for call in &calls {
        commands
            .entity(call)
            .queue(NeedsApproval::add("trial", "Append one byte."));
    }
}

fn run(
    owner: Owner,
    path: PathBuf,
    node: String,
    peer: String,
    shell: bool,
    ready: tokio::sync::oneshot::Sender<Target>,
) -> Result<()> {
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        AskPlugin,
        ApprovalPlugin,
        AttachPlugin,
    ));
    if shell {
        app.add_plugins(ShellTool)
            .add_systems(AgentPass, guard.in_set(Stage::Gate));
    }
    let model = if shell {
        Model::from_stream_turns([
            calls("effect", "shell", json!({"command":"printf x >> ledger"})),
            reply("finished"),
        ])
    } else {
        Model::from_stream_turns([reply("local")])
    };
    let connection = connect(&model).ok_or_else(|| anyhow::anyhow!("scripted model"))?;
    let agent = spawn_root(app.world_mut(), WorkDir(path.clone())).id();
    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().entity_mut(agent).insert(connection);
    let id = app
        .world()
        .get::<AgentId>(agent)
        .ok_or_else(|| anyhow::anyhow!("fresh root"))?;
    let target = Target {
        node,
        session: "s".into(),
        agent: id.0.clone(),
    };
    ready
        .send(target.clone())
        .map_err(|_| anyhow::anyhow!("client left"))?;
    let mut session = Session::open(app, &path.join("receipts"), target.node, target.session)?;
    session.grant(
        peer,
        target.agent,
        Some(Rights {
            submit: true,
            approve: shell,
            cancel: true,
        }),
    );
    owner.run(session)?;
    ensure!(
        model.request_count() == if shell { 2 } else { 1 },
        "unexpected execution count"
    );
    Ok(())
}

async fn start(
    path: &Path,
    node: String,
    peer: String,
    shell: bool,
) -> Result<(Client, JoinHandle<Result<()>>, Target)> {
    let (client, owner) = channel();
    let (ready, root) = tokio::sync::oneshot::channel();
    let path = path.to_owned();
    let task = std::thread::spawn(move || run(owner, path, node, peer, shell, ready));
    Ok((client, task, root.await?))
}

fn pin(target: &Target) -> Pin {
    Pin::new(
        target.node.clone(),
        target.session.clone(),
        target.agent.clone(),
    )
}

fn request(target: &Target, op: Op) -> Request {
    Request {
        target: target.clone(),
        op,
    }
}

async fn wait_event(link: &Link, target: &Target, after: u64, kind: &str) -> Result<String> {
    let start = Instant::now();
    loop {
        let response = link
            .request(request(target, Op::Read { after: Some(after) }))
            .await?;
        let Reply::Delta { events, .. } = response else {
            anyhow::bail!("expected delta: {response:?}")
        };
        if let Some(event) = events.into_iter().find(|event| event.kind == kind) {
            return Ok(event.text);
        }
        ensure!(start.elapsed() < Duration::from_secs(20), "missing {kind}");
        sleep(Duration::from_millis(10)).await;
    }
}

#[derive(Default)]
struct LostAck {
    first: AtomicBool,
    admitted: Notify,
    release: Notify,
}

async fn crossing() -> Result<()> {
    let laptop = Node::loopback().await?;
    let machine = Node::loopback().await?;
    let address = machine.address();
    let local_dir = tempfile::tempdir()?;
    let remote_dir = tempfile::tempdir()?;
    let (local, local_owner, here) =
        start(local_dir.path(), laptop.id(), laptop.id(), false).await?;
    let (remote, remote_owner, there) =
        start(remote_dir.path(), machine.id(), laptop.id(), true).await?;
    let grants = Grants::default();
    grants.set(Grant {
        peer: laptop.id(),
        target: there.clone(),
        write: true,
    });
    let lost = Arc::new(LostAck::default());
    let pause = lost.clone();
    let handler = remote.clone();
    let server = tokio::spawn(async move {
        machine
            .serve(grants, move |pending| {
                let handler = handler.clone();
                let pause = pause.clone();
                async move {
                    let (peer, req) = match pending.accept() {
                        Ok(accepted) => accepted,
                        Err(reject) => return Reply::Rejected(reject),
                    };
                    let block = matches!(req.op, Op::Approve { .. })
                        && !pause.first.swap(true, Ordering::SeqCst);
                    let response = handler.request(peer, req).await;
                    if block {
                        pause.admitted.notify_one();
                        pause.release.notified().await;
                    }
                    response
                }
            })
            .await;
    });
    let link = laptop.connect(address.clone()).await?;
    let read = Op::Read { after: None };
    let local_view = local
        .request(laptop.id(), request(&here, read.clone()))
        .await;
    let remote_view = link.request(request(&there, read.clone())).await?;
    ensure!(
        matches!(&local_view, Reply::Snapshot { plugins, .. } if !plugins.iter().any(|s| s == "shell")),
        "{local_view:?}"
    );
    ensure!(
        matches!(&remote_view, Reply::Snapshot { plugins, .. } if plugins.iter().any(|s| s == "shell")),
        "{remote_view:?}"
    );
    let mut fox = Companion::default();
    ensure!(fox.step(Input::Pin(pin(&there))).is_empty());
    let opened = fox.step(Input::Talk(true));
    let [Action::Open { epoch, target }] = opened.as_slice() else {
        anyhow::bail!("open failed")
    };
    ensure!(*target == pin(&there));
    let words = fox.step(Input::Voice {
        epoch: *epoch,
        event: Voice::Heard("run once".into()),
    });
    let [
        Action::Submit {
            command,
            target,
            text,
        },
    ] = words.as_slice()
    else {
        anyhow::bail!("not a submit")
    };
    ensure!(*target == pin(&there));
    let prompt = request(
        &there,
        Op::Submit {
            id: uuid::Uuid::new_v4().to_string(),
            text: text.clone(),
        },
    );
    let receipt = link.request(prompt.clone()).await?;
    ensure!(receipt == Reply::Accepted { through: 1 });
    let question = wait_event(&link, &there, 1, "approval").await?;
    let question = serde_json::from_str::<serde_json::Value>(&question)?;
    let pending = question
        .get("pending")
        .and_then(|p| p.as_str())
        .ok_or_else(|| anyhow::anyhow!("pending"))?
        .to_owned();
    let approval = Op::Approve {
        id: "yes".into(),
        pending,
    };
    ensure!(
        local
            .request(laptop.id(), request(&here, approval.clone()))
            .await
            == Reply::Rejected(Reject::Denied)
    );
    let ledger = remote_dir.path().join("ledger");
    ensure!(!ledger.exists());
    let decision = request(&there, approval);
    let mut interrupted = Box::pin(link.request(decision.clone()));
    tokio::select! {
        () = lost.admitted.notified() => {},
        received = &mut interrupted => anyhow::bail!("reply was not withheld: {received:?}"),
    }
    link.close();
    drop(interrupted);
    lost.release.notify_one();
    let gone = fox.step(Input::Gone {
        target: target.clone(),
        why: "disconnected".into(),
    });
    ensure!(matches!(
        gone.as_slice(),
        [Action::Silence(_), Action::Close(_), Action::Show(_)]
    ));
    ensure!(fox.step(Input::Released(*epoch)).is_empty());
    ensure!(fox.step(Input::Pin(pin(&here))).is_empty());
    ensure!(
        matches!(fox.step(Input::Talk(true)).as_slice(), [Action::Open { epoch: new, target }] if new != epoch && *target == pin(&here))
    );
    ensure!(matches!(
        fox.step(Input::Voice {
            epoch: *epoch,
            event: Voice::Heard("stale".into())
        })
        .as_slice(),
        [Action::Discarded(_)]
    ));
    let submit = Op::Submit {
        id: "local".into(),
        text: "new work".into(),
    };
    ensure!(
        local.request(laptop.id(), request(&here, submit)).await == Reply::Accepted { through: 1 }
    );
    let waiting = Instant::now();
    while !ledger.exists() {
        ensure!(
            waiting.elapsed() < Duration::from_secs(15),
            "approval produced no ledger entry"
        );
        sleep(Duration::from_millis(10)).await;
    }
    let link = laptop.connect(address).await?;
    ensure!(link.request(prompt).await? == receipt);
    ensure!(link.request(decision).await? == Reply::Accepted { through: 3 });
    let output = wait_event(&link, &there, 2, "answer").await?;
    ensure!(output == "finished");
    ensure!(fox.step(Input::Back(target.clone())).is_empty());
    ensure!(matches!(
        fox.step(Input::Answered {
            command: *command,
            target: target.clone(),
            output
        })
        .as_slice(),
        [Action::Discarded(_)]
    ));
    let waiting = Instant::now();
    loop {
        ensure!(
            waiting.elapsed() < Duration::from_secs(15),
            "missing local response"
        );
        let snapshot = local
            .request(laptop.id(), request(&here, read.clone()))
            .await;
        if matches!(snapshot, Reply::Snapshot { events, .. } if events.last().is_some_and(|event| event.kind == "answer" && event.text == "local"))
        {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    ensure!(std::fs::read(&ledger)? == b"x");
    ensure!(!local_dir.path().join("ledger").exists());
    link.close();
    server.abort();
    let _ = server.await;
    drop((local, remote));
    for owner in [local_owner, remote_owner] {
        tokio::task::spawn_blocking(move || {
            owner
                .join()
                .map_err(|_| anyhow::anyhow!("session owner failed"))
        })
        .await???;
    }
    println!(
        "two nodes; shell only on remote; approval reply lost; one ledger byte; two model calls remote, one local"
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    timeout(Duration::from_secs(60), crossing()).await?
}
