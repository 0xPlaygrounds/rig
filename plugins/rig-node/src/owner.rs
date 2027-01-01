//! One outgoing connection from the session. Losing it never ends the app.
use super::*;
use rig_nodes::{PairedNode, SessionRow};
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(super) fn install(app: &mut App) {
    let (Ok(node), Ok(start), Ok(incarnation)) = (
        std::env::var("CROSS_NODE"),
        std::env::var("CROSS_START"),
        std::env::var("CROSS_RUN"),
    ) else {
        app.refuse_run("Missing node reservation".to_owned());
        return;
    };
    let world = app.world();
    let Some(id) = world.resource::<SessionPaths>().id() else {
        app.refuse_run("Missing session".to_owned());
        return;
    };
    let home = RigHome::of(world);
    let path = home.node();
    let rt = world.resource::<TokioRuntime>().0.clone();
    let client = join(app, node.clone(), id.to_string(), vec![]);
    let_in(app, Senders::Saved(path.clone()));
    wait_for_tools(app);
    // A new agent's initial components alone do not start its log. Persist its
    // identity before publishing it, even if the user never sends a message.
    let birth = serde_json::json!({"start":start, "incarnation":incarnation});
    app.add_systems(
        PostStartup,
        move |mut roots: Query<&mut Conversation, Without<SpawnedBy>>| {
            for mut log in &mut roots {
                if log.messages().is_empty() && !log.asides().any(|(_, aside)| aside.saved) {
                    log.add_aside(Aside::new(
                        "rig.node-start",
                        Author::plugin("rig-node"),
                        birth.clone(),
                    ));
                }
            }
        },
    );
    app.insert_resource(ResumeWithoutMessages);
    let stop = Arc::new(AtomicBool::new(false));
    let quit = stop.clone();
    let wake = app.world().resource::<Wake>().clone();
    app.add_systems(Update, move |mut commands: Commands| {
        if quit.swap(false, Ordering::SeqCst) {
            commands.trigger(Exit(ExitReason::Quit));
        }
    });
    let mut boot = Some(move || {
        let session = id.to_string();
        let _ = std::thread::spawn(move || {
            let handle = || -> io::Result<()> {
                let stream = UnixStream::connect(path.join("control.sock"))?;
                let mut reader = BufReader::new(stream);
                let target = rig_nodes::Target {
                    node: node.clone(),
                    session: session.clone(),
                    agent: String::new(),
                };
                let listed = rt.block_on(client.request(
                    node.clone(),
                    Request {
                        target,
                        op: Op::List,
                    },
                ));
                let Reply::Agents { agents, .. } = listed else {
                    return Ok(());
                };
                if agents.is_empty() {
                    return Ok(());
                }
                let row = SessionRow {
                    id: session.clone(),
                    start: start.clone(),
                    incarnation: incarnation.clone(),
                    pid: std::process::id(),
                    agents,
                };
                writeln!(reader.get_mut(), "{}", serde_json::json!({"owner":row}))?;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line)? == 0 {
                        return Ok(());
                    }
                    let (peer, request): (String, Request) = serde_json::from_str(&line)?;
                    let dir = path.clone();
                    let sender = peer.clone();
                    let valid = move || {
                        PairedNode::known(&dir)
                            .ok()
                            .flatten()
                            .is_some_and(|v| v.contains(&sender))
                    };
                    let reply = if let Op::Stop {
                        incarnation: expected,
                        ..
                    } = &request.op
                    {
                        if *expected == incarnation && valid() {
                            writeln!(
                                reader.get_mut(),
                                "{}",
                                serde_json::to_string(&Reply::Stopping)?
                            )?;
                            stop.store(true, Ordering::SeqCst);
                            wake.wake();
                            return Ok(());
                        } else {
                            Reply::Rejected(Reject::Denied)
                        }
                    } else {
                        rt.block_on(client.ask(
                            request.op.reads(),
                            Box::new(move || {
                                if valid() {
                                    Ok((peer, request))
                                } else {
                                    Err(Reject::Denied)
                                }
                            }),
                        ))
                    };
                    writeln!(reader.get_mut(), "{}", serde_json::to_string(&reply)?)?;
                }
            };
            while !stop.load(Ordering::SeqCst) {
                let _ = handle();
                std::thread::sleep(Duration::from_millis(150));
            }
        });
    });
    app.add_systems(
        Persist,
        (move |log: Log| {
            if boot.is_some()
                && log.keeps()
                && let Some(start) = boot.take()
            {
                start();
            }
        })
        .after(WriteLogs)
        .after(MarkSaved),
    );
}
