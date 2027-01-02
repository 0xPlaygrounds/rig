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
use std::sync::mpsc;

struct Job {
    peer: String,
    target: String,
    id: String,
    command: SessionCommand,
    tell: mpsc::Sender<Reply>,
}

pub(super) struct Actions(mpsc::Sender<Job>);

impl Actions {
    pub(super) fn ask(
        &self,
        wake: &Wake,
        peer: String,
        target: String,
        id: String,
        command: SessionCommand,
    ) -> Reply {
        let (tell, answer) = mpsc::channel();
        if self
            .0
            .send(Job {
                peer,
                target,
                id,
                command,
                tell,
            })
            .is_err()
        {
            return Reply::Rejected(Reject::Missing);
        }
        wake.wake();
        answer
            .recv_timeout(Duration::from_secs(6))
            .unwrap_or(Reply::Rejected(Reject::Uncertain))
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
        while let Ok(job) = jobs.try_recv() {
            let reply = apply(world, &job, &mut recent).unwrap_or_else(Reply::Rejected);
            let _ = job.tell.send(reply);
        }
    });
    Actions(send)
}

struct Receipt {
    key: String,
    hash: String,
    reply: Reply,
}

fn apply(world: &mut World, job: &Job, recent: &mut VecDeque<Receipt>) -> Result<Reply, Reject> {
    let dir = RigHome::of(world).node();
    if !PairedNode::known(&dir)
        .ok()
        .flatten()
        .is_some_and(|ids| ids.contains(&job.peer))
    {
        return Err(Reject::Denied);
    }
    let entity = agent(world, &job.target).ok_or(Reject::Missing)?;
    if matches!(job.command, SessionCommand::Put { .. }) {
        return world
            .resource_mut::<crate::files::Files>()
            .put(&job.peer, entity, &job.command);
    }
    if job.command.reads() {
        return Ok(execute(world, entity, &job.command));
    }
    if !(1..=128).contains(&job.id.len()) {
        return Err(Reject::Invalid);
    }
    let key =
        serde_json::to_vec(&(&job.peer, &job.target, &job.id)).map_err(|_| Reject::Invalid)?;
    let key = content_hash(&key).0;
    let hash = content_hash(&serde_json::to_vec(&job.command).map_err(|_| Reject::Invalid)?).0;
    if let Some(old) = recent.iter().find(|old| old.key == key) {
        return if old.hash == hash {
            Ok(old.reply.clone())
        } else {
            Err(Reject::Conflict)
        };
    }
    // A reload can keep the same incarnation but lose the reply. Claim the ID
    // before running a plugin, without writing arguments or notices to disk.
    let dir = dir.join("commands");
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
    let reply = execute(world, entity, &job.command);
    if recent.len() == 32 {
        recent.pop_front();
    }
    recent.push_back(Receipt {
        key,
        hash,
        reply: reply.clone(),
    });
    Ok(reply)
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
        SessionCommand::Put { .. } => Reply::Rejected(Reject::Invalid),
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
