//! One outgoing connection from the session. Losing it never ends the app.
mod background;
mod commands;
mod line;
#[cfg(test)]
pub(crate) use line::unsent;
mod presentation;
mod settings;
mod status;
mod work;
use super::*;
use rig_nodes::{PairedNode, SessionRow};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// An agent to make like another, and who waits for its id.
struct Wish {
    peer: String,
    id: String,
    like: String,
    birth: Option<rig_nodes::Birth>,
    tell: std::sync::mpsc::Sender<Option<String>>,
}

/// An agent to close, and who waits for what became of it.
struct Close {
    peer: String,
    agent: String,
    tell: std::sync::mpsc::Sender<Reply>,
}

/// Closes the agents that were asked for, by the rule of the plugin that addresses them.
fn close(world: &mut World, asked: &std::sync::mpsc::Receiver<Close>) {
    while let Ok(Close {
        peer,
        agent: id,
        tell,
    }) = asked.try_recv()
    {
        let dir = RigHome::of(world).node();
        let known = PairedNode::known(&dir).ok().flatten();
        let rule = world.get_resource::<rig_harness::roster::Closes>().copied();
        let reply = match (agent(world, &id), rule) {
            _ if !known.is_some_and(|ids| ids.contains(&peer)) => Reply::Rejected(Reject::Denied),
            (None, _) => Reply::Rejected(Reject::Missing),
            (_, None) => Reply::Failed("The plugin Agent bar is off in this session.".to_owned()),
            (Some(agent), Some(rule)) => match rule.0(world, agent) {
                Ok(()) => Reply::Closed,
                Err(why) => Reply::Failed(why.to_string()),
            },
        };
        let _ = tell.send(reply);
    }
}

/// The agents that were made and are not known to be saved.
#[derive(Resource, Default)]
struct Made(Vec<(String, std::sync::mpsc::Sender<Option<String>>)>);

fn agent(world: &mut World, id: &str) -> Option<Entity> {
    let mut all = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let mut found = all.iter(world).filter(|(_, it)| it.0 == id);
    found.next().map(|(agent, _)| agent)
}

/// Makes the agents that were asked for. The id of each says what asked for it.
fn make(world: &mut World, wishes: &std::sync::mpsc::Receiver<Wish>) {
    while let Ok(Wish {
        peer,
        id,
        like,
        birth,
        tell,
    }) = wishes.try_recv()
    {
        let dir = RigHome::of(world).node();
        if !PairedNode::known(&dir)
            .ok()
            .flatten()
            .is_some_and(|ids| ids.contains(&peer))
        {
            let _ = tell.send(None);
            continue;
        }
        let id = format!("{peer}-{id}");
        let fresh = format!("{}{id}", list::FRESH);
        if agent(world, &fresh).is_none() {
            let made = agent(world, &like).and_then(|like| {
                let mut name = String::new();
                let mut work = world.get::<WorkDir>(like).cloned();
                if let Some(options) = birth {
                    if !options.name.trim().is_empty() {
                        name = rig_harness::agent_title::checked(&options.name).ok()?;
                    }
                    if !options.folder.is_empty() {
                        let path = std::path::Path::new(&options.folder);
                        let root = world.get_resource::<ProjectRoot>()?;
                        let folder = match path.strip_prefix("~") {
                            Ok(rest) => std::env::home_dir()?.join(rest),
                            Err(_) => root.0.join(path),
                        }
                        .canonicalize()
                        .ok()?;
                        if !folder.is_dir() {
                            return None;
                        }
                        work = Some(WorkDir(folder));
                    }
                }
                let spec = AgentSpec {
                    name: name.clone(),
                    id: Some(AgentId(fresh.clone())),
                    ..Default::default()
                };
                let like = rig_harness::prelude::Origin::Like(like);
                let agent = rig_harness::rig_ecs::spawn::spawn(world, like, spec).ok()?;
                if !name.is_empty() {
                    world.entity_mut(agent).insert(AgentTitle(name));
                }
                if let Some(work) = work {
                    world.entity_mut(agent).insert(work);
                }
                Some(agent)
            });
            let log = made.and_then(|agent| world.get_mut::<Conversation>(agent));
            let Some(mut log) = log else {
                let _ = tell.send(None);
                continue;
            };
            let birth = serde_json::json!({ "fresh": id });
            log.add_aside(Aside::new(
                "rig.node-start",
                Author::plugin("rig-node"),
                birth,
            ));
        }
        world.resource_mut::<Made>().0.push((fresh, tell));
    }
}

pub(super) fn install(app: &mut App) {
    let world = app.world();
    let Some(id) = world.resource::<SessionPaths>().id() else {
        app.refuse_run("Missing session".to_owned());
        return;
    };
    let home = RigHome::of(world);
    let path = home.node();
    let settings = world
        .get_resource::<Settings>()
        .cloned()
        .unwrap_or_default();
    let mut form = settings::Form::new(home.settings(), settings);
    let Some(node) = PairedNode::known(&path)
        .ok()
        .flatten()
        .and_then(|ids| ids.into_iter().next())
    else {
        app.refuse_run("No node identity. Start rig node serve.".to_owned());
        return;
    };
    let start = std::env::var("RIG_NODE_START").unwrap_or_else(|_| id.to_string());
    let incarnation =
        std::env::var("RIG_NODE_RUN").unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
    let rt = world.resource::<TokioRuntime>().0.clone();
    let client = join(app, node.clone(), id.to_string(), vec![]);
    let_in(app, Senders::Saved(path.clone()));
    if app
        .world()
        .get_resource::<Invoked>()
        .is_some_and(|run| run.args.has_flag("node-owner"))
    {
        wait_for_tools(app);
    }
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
    let folder = std::env::current_dir().ok();
    let folder = folder.map(|folder| folder.to_string_lossy().into_owned());
    let stop = Arc::new(AtomicBool::new(false));
    let quit = stop.clone();
    let wake = app.world().resource::<Wake>().clone();
    app.add_systems(Update, move |mut commands: Commands| {
        if quit.load(Ordering::SeqCst) {
            commands.trigger(Exit(ExitReason::Quit));
        }
    });
    background::install(app);
    crate::notices::install(app);
    presentation::install(app);
    let actions = commands::install(app);
    let (wish, wishes) = std::sync::mpsc::channel::<Wish>();
    let wishes = Mutex::new(wishes);
    let (closing, closes) = std::sync::mpsc::channel::<Close>();
    let closes = Mutex::new(closes);
    app.init_resource::<Made>()
        .add_systems(First, move |world: &mut World| {
            if let Ok(wishes) = wishes.lock() {
                make(world, &wishes);
            }
            if let Ok(closes) = closes.lock() {
                close(world, &closes);
            }
        })
        .add_systems(
            Persist,
            (|log: Log, mut made: ResMut<Made>| {
                if !made.0.is_empty() && log.keeps() {
                    for (id, tell) in made.0.drain(..) {
                        let _ = tell.send(Some(id));
                    }
                }
            })
            .after(WriteLogs)
            .after(MarkSaved),
        );
    let mut boot = Some(move || {
        let session = id.to_string();
        let _ = std::thread::spawn(move || {
            let mut handle = || -> io::Result<()> {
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
                    // The node reads those anew each time.
                    name: None,
                    first: None,
                    folder: folder.clone(),
                    fox: None,
                    why: None,
                    tree: Default::default(),
                };
                writeln!(
                    reader.get_mut(),
                    "{}",
                    serde_json::json!({"owner":row,"about":true,"continues":true,"closes":true,"settings":true,"commands":1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 512 | 1024 | 2048 | 4096 | rig_nodes::SETTINGS_EDIT | 16384,"protocol":1})
                )?;
                loop {
                    let mut line = String::new();
                    if (&mut reader).take(65537).read_line(&mut line)? == 0 || !line.ends_with('\n')
                    {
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
                    let reply = if let Op::Command {
                        incarnation: expected,
                        id,
                        command,
                    } = request.op
                    {
                        if expected != incarnation
                            || request.target.session != session
                            || request.target.node != node
                        {
                            Reply::Rejected(Reject::Stale)
                        } else {
                            actions.ask(&wake, peer, request.target.agent, id, command)
                        }
                    } else if let Op::EditSettings {
                        incarnation: expected,
                        id,
                        page,
                        edit,
                    } = request.op
                    {
                        if expected != incarnation
                            || request.target.session != session
                            || request.target.node != node
                        {
                            Reply::Rejected(Reject::Stale)
                        } else if !valid() {
                            Reply::Rejected(Reject::Denied)
                        } else {
                            form.edit(peer, id, page, edit, valid)
                        }
                    } else if let Op::Settings {
                        incarnation: expected,
                        revision,
                    } = &request.op
                    {
                        if expected != &incarnation {
                            Reply::Rejected(Reject::Stale)
                        } else if !valid() {
                            Reply::Rejected(Reject::Denied)
                        } else {
                            form.read(revision.as_deref())
                        }
                    } else if let Op::Stop {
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
                    } else if let Op::CloseAgent { .. } = &request.op {
                        let (tell, closed) = std::sync::mpsc::channel();
                        let agent = request.target.agent.clone();
                        if !valid() || closing.send(Close { peer, agent, tell }).is_err() {
                            Reply::Rejected(Reject::Denied)
                        } else {
                            wake.wake();
                            let closed = closed.recv_timeout(Duration::from_secs(6));
                            closed.unwrap_or(Reply::Rejected(Reject::Uncertain))
                        }
                    } else if let Op::NewAgent { id, birth } = &request.op {
                        let (tell, made) = std::sync::mpsc::channel();
                        let like = request.target.agent.clone();
                        if birth
                            .as_ref()
                            .is_some_and(|it| it.incarnation != incarnation)
                        {
                            Reply::Rejected(Reject::Stale)
                        } else if !(1..=128).contains(&id.len())
                            || !valid()
                            || wish
                                .send(Wish {
                                    peer,
                                    id: id.clone(),
                                    like,
                                    birth: birth.clone(),
                                    tell,
                                })
                                .is_err()
                        {
                            Reply::Rejected(Reject::Denied)
                        } else {
                            wake.wake();
                            let made = made.recv_timeout(Duration::from_secs(6)).ok().flatten();
                            let target = rig_nodes::Target {
                                node: node.clone(),
                                session: session.clone(),
                                agent: String::new(),
                            };
                            let list = Request {
                                target,
                                op: Op::List,
                            };
                            let listed = rt.block_on(client.request(node.clone(), list));
                            let row = match listed {
                                Reply::Agents { agents, .. } => agents
                                    .into_iter()
                                    .find(|row| Some(&row.agent) == made.as_ref()),
                                _ => None,
                            };
                            row.map_or(Reply::Rejected(Reject::Invalid), Reply::Agent)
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
            let mut delay = Duration::from_millis(150);
            while !stop.load(Ordering::SeqCst) {
                let began = std::time::Instant::now();
                let _ = handle();
                if began.elapsed() >= Duration::from_secs(2) {
                    delay = Duration::from_millis(150);
                }
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_secs(4));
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
