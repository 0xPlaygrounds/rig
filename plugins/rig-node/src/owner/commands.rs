//! Session commands run on the owning app's thread, against its current plugins.
mod pick;
mod plugins;
mod profile;
mod questions;
use super::*;
use bevy_ecs::message::Messages;
use rig_harness::rig_ecs::agent::NoticeLevel;
use rig_harness::rig_ecs::commands::{Args, SlashCommand, run_chosen};
use rig_harness::workspace::{HeldTerminal, TerminalInput};
use rig_nodes::SessionCommand;
use serde_json::json;
use std::sync::OnceLock;

type Job = (String, Request, mpsc::Sender<Answer>);
pub(super) struct Actions(mpsc::Sender<Job>);

impl Actions {
    pub(super) fn ask(&self, wake: &Wake, peer: String, request: Request) -> Answer {
        let create = matches!(request.op, Op::NewAgent { .. });
        let missing = if matches!(request.op, Op::Command { .. }) {
            Reject::Missing
        } else {
            Reject::Denied
        };
        let (tell, answer) = mpsc::channel();
        if self.0.send((peer, request, tell)).is_err() {
            return Answer::Said(Reply::Rejected(missing));
        }
        wake.wake();
        answer
            .recv_timeout(Duration::from_secs(6))
            .unwrap_or(if create {
                Answer::Made(None)
            } else {
                Answer::Said(Reply::Rejected(Reject::Uncertain))
            })
    }
}

pub(super) fn install(app: &mut App) -> Actions {
    line::install(app);
    questions::install(app);
    let (send, jobs) = mpsc::channel::<Job>();
    let jobs = Mutex::new(jobs);
    let mut recent = VecDeque::new();
    app.add_systems(First, move |world: &mut World| {
        let Ok(jobs) = jobs.lock() else { return };
        while let Ok((peer, Request { target, op }, tell)) = jobs.try_recv() {
            let dir = RigHome::of(world).node();
            let allowed = PairedNode::known(&dir)
                .ok()
                .flatten()
                .is_some_and(|ids| ids.contains(&peer));
            let reply = match op {
                Op::NewAgent { id, birth } => {
                    if allowed && let Some(fresh) = make(world, &peer, &id, &target.agent, birth) {
                        world.resource_mut::<Made>().0.push((fresh, tell));
                    } else {
                        let _ = tell.send(Answer::Made(None));
                    }
                    continue;
                }
                _ if !allowed => Reply::Rejected(Reject::Denied),
                Op::CloseAgent { .. } => close(world, &target.agent),
                Op::Command { id, command, .. } => {
                    match apply(
                        world,
                        &peer,
                        &target.agent,
                        &id,
                        &command,
                        &mut recent,
                        &tell,
                    ) {
                        Ok(Some(reply)) => reply,
                        Ok(None) => continue,
                        Err(why) => Reply::Rejected(why),
                    }
                }
                _ => Reply::Rejected(Reject::Invalid),
            };
            let _ = tell.send(Answer::Said(reply));
        }
    });
    Actions(send)
}

struct Receipt {
    key: String,
    hash: String,
    reply: Arc<OnceLock<Reply>>,
}

fn apply(
    world: &mut World,
    peer: &str,
    target: &str,
    id: &str,
    command: &SessionCommand,
    recent: &mut VecDeque<Receipt>,
    tell: &mpsc::Sender<Answer>,
) -> Result<Option<Reply>, Reject> {
    let entity = agent(world, target).ok_or(Reject::Missing)?;
    if matches!(command, SessionCommand::Put { .. }) {
        return world
            .resource_mut::<crate::files::Files>()
            .put(peer, entity, command)
            .map(Some);
    }
    if command.reads() {
        return Ok(Some(execute(world, entity, command)));
    }
    if !(1..=128).contains(&id.len()) {
        return Err(Reject::Invalid);
    }
    let key = serde_json::to_vec(&(peer, target, id)).map_err(|_| Reject::Invalid)?;
    let key = content_hash(&key).0;
    let hash = content_hash(&serde_json::to_vec(command).map_err(|_| Reject::Invalid)?).0;
    if let Some(old) = recent.iter().find(|old| old.key == key) {
        return if old.hash == hash {
            old.reply.get().cloned().map(Some).ok_or(Reject::Uncertain)
        } else {
            Err(Reject::Conflict)
        };
    }
    let rewind = match command {
        SessionCommand::Rewind { message } => {
            Some(message.parse::<MessageId>().map_err(|_| Reject::Invalid)?)
        }
        _ => None,
    };
    // A reload can keep the same incarnation but lose the reply. Claim the ID
    // before running a plugin, without writing arguments or notices to disk.
    let dir = RigHome::of(world).node().join("commands");
    std::fs::create_dir_all(&dir).map_err(|_| Reject::Unsaved)?;
    std::fs::File::create_new(dir.join(&key)).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            Reject::Uncertain
        } else {
            Reject::Unsaved
        }
    })?;
    std::fs::File::open(dir)
        .and_then(|dir| dir.sync_all())
        .map_err(|_| Reject::Unsaved)?;
    let receipt = Arc::new(OnceLock::new());
    if recent.len() == 32 {
        recent.pop_front();
    }
    recent.push_back(Receipt {
        key,
        hash,
        reply: receipt.clone(),
    });
    // The kernel makes the fork later in the frame. Never wait on the app thread.
    if let Some(id) = rewind {
        let tell = tell.clone();
        rig_basics::sessions::forks::rewind_at(
            world,
            entity,
            id,
            Some(Arc::new(move |result| {
                let reply = match result {
                    Ok((show, draft)) => {
                        Reply::Command(json!({"ok":{"show": show.0, "draft": draft}}))
                    }
                    Err(notice) => invalid(&notice.text),
                };
                let _ = receipt.set(reply.clone());
                let _ = tell.send(Answer::Said(reply));
            })),
        );
        return Ok(None);
    }
    let reply = execute(world, entity, command);
    let _ = receipt.set(reply.clone());
    Ok(Some(reply))
}

fn invalid(text: &str) -> Reply {
    Reply::Command(json!({"error":{"why":"invalid", "text":text}}))
}

fn execute(world: &mut World, entity: Entity, command: &SessionCommand) -> Reply {
    match command {
        SessionCommand::Plugins | SessionCommand::Turn { .. } | SessionCommand::Build { .. } => {
            plugins::apply(world, entity, command)
        }
        SessionCommand::Terminal => {
            let Some(viewer) = world.get_resource::<HeldTerminal>() else {
                return Reply::Rejected(Reject::Denied);
            };
            let terminal = (viewer.view)(world)
                .map(|view| json!({"id":view.id,"name":view.name,"text":view.text}));
            Reply::Command(json!({"ok":{"terminal":terminal}}))
        }
        SessionCommand::TerminalKey { id, key } => {
            terminal(world, id, TerminalInput::Key(key.clone()))
        }
        SessionCommand::TerminalPaste { id, text } => {
            terminal(world, id, TerminalInput::Paste(text.clone()))
        }
        SessionCommand::TerminalSize { id, cols, rows } => terminal(
            world,
            id,
            TerminalInput::Resize {
                cols: *cols,
                rows: *rows,
            },
        ),
        SessionCommand::Tree => Reply::Command(json!({"ok":line::tree(world)})),
        SessionCommand::Complete { text } => {
            Reply::Command(json!({"ok":line::complete(world, entity, text)}))
        }
        SessionCommand::Writing => Reply::Command(json!({"ok":line::writing(world)})),
        SessionCommand::Keep { text } => match line::keep(world, text) {
            Ok(()) => Reply::Command(json!({"ok":{}})),
            Err(_) => Reply::Rejected(Reject::Unsaved),
        },
        SessionCommand::Unsent { newest } => {
            Reply::Command(json!({"ok":line::unsent(world, entity, *newest)}))
        }
        SessionCommand::Status => {
            let question = questions::number(world, entity);
            Reply::Command(json!({"ok": super::status::read(world, entity, question)}))
        }
        SessionCommand::Image { row, at } => {
            crate::files::image(world, entity, row, *at).unwrap_or(Reply::Rejected(Reject::Missing))
        }
        SessionCommand::Put { .. } | SessionCommand::Rewind { .. } => {
            Reply::Rejected(Reject::Invalid)
        }
        SessionCommand::Presentation { width } => super::presentation::read(world, entity, *width),
        SessionCommand::Work => Reply::Command(json!({"ok": super::work::read(world, entity)})),
        SessionCommand::Rename { name, session } => profile::rename(world, entity, name, *session),
        SessionCommand::Picker => pick::show(world, entity),
        SessionCommand::Choose {
            id,
            revision,
            items,
            text,
        } => pick::answer(world, entity, id, revision, Some((items, text.as_deref()))),
        SessionCommand::Cancel { id, revision } => pick::answer(world, entity, id, revision, None),
        SessionCommand::ModelOptions => profile::options(world, entity),
        SessionCommand::Model { model, effort } => {
            profile::change(world, entity, model.as_deref(), effort.as_deref())
        }
        SessionCommand::Question => questions::show(world, entity),
        SessionCommand::Answer {
            question,
            choices,
            text,
        } => questions::answer(world, entity, question, choices, text.as_deref()),
        SessionCommand::Commands => {
            let mut commands: Vec<_> = world
                .query::<(&Name, &SlashCommand)>()
                .iter(world)
                .collect();
            commands.sort_by_key(|(name, _)| name.as_str());
            let commands: Vec<_> = commands.into_iter().map(|(name, entry)| json!({"name":name.as_str(),"help":entry.help,"args":entry.args == Args::Text})).collect();
            Reply::Command(json!({"ok":{"commands":commands}}))
        }
        SessionCommand::Run { line } => run(world, entity, line),
    }
}

fn terminal(world: &mut World, id: &str, input: TerminalInput) -> Reply {
    let Some(viewer) = world.get_resource::<HeldTerminal>() else {
        return Reply::Rejected(Reject::Denied);
    };
    let apply = viewer.input;
    if apply(world, id, input) {
        Reply::Command(json!({"ok":{}}))
    } else {
        invalid("The held terminal did not take that input.")
    }
}

fn run(world: &mut World, entity: Entity, line: &str) -> Reply {
    let Some(line) = line.strip_prefix('/') else {
        return invalid("Start a command with /.");
    };
    let mut cursor = world.resource::<Messages<Notice>>().get_cursor_current();
    run_chosen(entity, line).apply(world);
    let mut notices = vec![];
    let mut failed = false;
    for note in cursor.read(world.resource::<Messages<Notice>>()) {
        if note.agent.is_none_or(|about| about == entity) {
            failed |= note.level == NoticeLevel::Error;
            notices.push(&note.text);
        }
    }
    if failed {
        return invalid(&notices.into_iter().cloned().collect::<Vec<_>>().join("\n"));
    }
    Reply::Command(json!({"ok":{"notices":notices}}))
}
