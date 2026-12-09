//! `rig replay <session> [--at N] [--json]`: a saved session's agents as
//! they stood at one of its records, read without changing anything. The
//! session is opened through the [`StoreOpener`], so a session a plugin
//! keeps elsewhere, such as in a database, replays as one in its
//! directory does, also when this machine has no directory for it.
//!
//! `--at N` is the session's record counter (rig-memory's `Stamp::n`, which
//! every record of every log of the session takes the next of), not a
//! time: the replay holds the records up to and including `N`. A fork
//! made by an older rig copied its source's stamps, so its first records
//! can come before the fork. Without `--at` the replay holds every record.
//! The session is read once, and everything shown comes from that read.
//! The agents are projected into a world of their own, which runs no
//! system or observer; `--json` prints the summary as JSON.

use std::fmt::Write as _;
use std::io;
use std::sync::Arc;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::reflect::AppTypeRegistry;
use rig_core::completion::Message;
use rig_ecs::agent::{AgentId, Conversation};
use rig_ecs::prelude::{ReflectSaved, SavedKeys};
use rig_ecs::restore::project_session;
use rig_harness::harness_protocol::end::FailCode;
use rig_harness::harness_protocol::{Home, SessionId};
use rig_harness::prelude::{AppCliExt, Exit, ExitReason, Front, Invoked, RigHome, StoreOpener};
use rig_memory::{Files, MemoryStore, Session, SessionError, Store, excerpt};
use serde::{Deserialize, Serialize};

/// The command that users invoke.
pub const COMMAND: &str = "replay";

/// Distinct internal front ID so it never collides with `corpus/base`'s `"replay"` front.
const FRONT: &str = "sessions-replay";

/// What `rig help` shows after the command.
const USAGE: &str = "<session-id> [--at N] [--json]";

/// Offers the command: sessionless, its own session kept in memory, and
/// read-only, so a replay leaves no session behind, writes to no store and
/// finishes no other session's delete.
pub(super) fn add(app: &mut App) {
    let front = Front::new(FRONT)
        .sessionless()
        .read_only()
        .session_store(|_| Ok(Arc::new(MemoryStore::default())));
    app.add_front(front.on_command(
        COMMAND,
        USAGE,
        "A saved session's agents at its record N (--at N, the session's record counter), read-only",
    ));
}

/// Runs the command once every plugin is built, if it has the run.
pub(super) fn finish(app: &mut App) {
    if app.runs_front(FRONT) {
        app.add_systems(Startup, replay_command);
    }
}

/// What a run of `rig replay` printed and the status it exits with.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplayRun {
    /// The summary, or the help.
    pub stdout: String,
    /// Why the replay failed.
    pub stderr: String,
    /// 0, 1 when the session cannot be found or read, 2 for bad options.
    pub status: u8,
}

/// A session replayed to a record.
#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct Replay {
    /// The session's id.
    pub session_id: String,
    /// The record `--at` asked for.
    pub requested_at: Option<u64>,
    /// The last record the replay holds: the one asked for, at most the
    /// session's last; `None` for a session with no records.
    pub replayed_at: Option<u64>,
    /// The session's first stamp, its logs' headers included.
    pub min_stamp: Option<u64>,
    /// The session's last stamp, its logs' headers included.
    pub max_stamp: Option<u64>,
    /// The records of every log, headers aside.
    pub total_records: usize,
    /// Those up to [`Self::replayed_at`].
    pub replayed_records: usize,
    /// The agents not retired at that record, by id.
    pub agents: Vec<AgentState>,
    /// What reading repaired, and the saved values this build does not
    /// restore.
    pub repairs: Vec<String>,
}

/// One agent of a [`Replay`].
#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct AgentState {
    /// Its `AgentId`.
    pub id: String,
    /// The agent that spawned it.
    pub parent: Option<String>,
    /// Its saved title, such as a subagent's task.
    pub title: Option<String>,
    /// Its saved model, `vendor/model`.
    pub model: Option<String>,
    /// The messages of its conversation.
    pub message_count: usize,
    /// Whether a turn of it was open: a tool call without a result, or a
    /// conversation waiting on the model.
    pub active_turn: bool,
    /// Who wrote its last message: `system`, `user` or `assistant`.
    pub last_role: Option<String>,
    /// One line of its last message.
    pub last_message: Option<String>,
}

/// What the command reads from the app.
#[derive(bevy_ecs::system::SystemParam)]
struct Sources<'w> {
    invoked: Option<Res<'w, Invoked>>,
    home: Option<Res<'w, RigHome>>,
    stores: Option<Res<'w, StoreOpener>>,
    registry: Option<Res<'w, AppTypeRegistry>>,
    keys: Option<Res<'w, SavedKeys>>,
}

/// Runs the command, prints what it made and exits with its status.
fn replay_command(sources: Sources, mut commands: Commands) {
    let words = (sources.invoked.as_ref())
        .and_then(|invoked| invoked.command())
        .map_or(&[][..], |(_, words)| words);
    let home = sources
        .home
        .map_or_else(Home::from_env, |home| home.0.clone());
    let stores = sources
        .stores
        .map(|stores| stores.clone())
        .unwrap_or_default();
    let registry = sources
        .registry
        .map(|registry| registry.clone())
        .unwrap_or_default();
    let keys = sources.keys.map(|keys| keys.clone()).unwrap_or_default();
    let mut run = run(words, &home, &stores, &registry, &keys);
    let wrote = [
        emit(io::stdout().lock(), &run.stdout),
        emit(io::stderr().lock(), &run.stderr),
    ];
    if run.status == 0 && wrote.iter().any(Result::is_err) {
        run.status = 1;
    }
    let reason = match run.status {
        0 => ExitReason::Quit,
        status => ExitReason::Failed(FailCode::or_failure(status)),
    };
    commands.insert_resource(run);
    commands.trigger(Exit(reason));
}

/// Writes `text` to `out`; a reader that stopped reading, as `head` does,
/// is no failure.
fn emit(mut out: impl io::Write, text: &str) -> io::Result<()> {
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(failure) if failure.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        done => done,
    }
}

/// What `rig replay` asks for.
#[derive(Debug, PartialEq, Eq)]
struct Options {
    session: String,
    at: Option<u64>,
    json: bool,
}

const HELP: &str = "usage: rig replay <session-id> [--at N] [--json]

Shows a saved session's agents as they stood at its record N, reading the
session without changing it. N is the session's record counter (each record
of the session takes the next), not a time; without --at, every record. The
session is an id, the start of one, or a name.

  --at N    replay the records up to and including N
  --json    print the summary as JSON
";

/// Reads the words after `rig replay`; `None` for `--help`.
fn parse(words: &[String]) -> Result<Option<Options>, String> {
    let (mut session, mut at, mut json) = (None, None, false);
    let mut words = words.iter().map(String::as_str);
    while let Some(word) = words.next() {
        let (name, inline) = match word.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value)),
            _ => (word, None),
        };
        match name {
            "--help" | "-h" | "--json" if inline.is_some() => {
                return Err(format!("{name} takes no value"));
            }
            "--help" | "-h" => return Ok(None),
            "--json" => json = true,
            "--at" => {
                let value = inline
                    .or_else(|| words.next())
                    .ok_or("--at needs a record number")?;
                let n = value.parse::<u64>().map_err(|_| {
                    format!("--at takes a record number (the session's counter), not `{value}`")
                })?;
                at = Some(n);
            }
            option if option.starts_with('-') => return Err(format!("unknown option `{option}`")),
            id if session.is_none() => session = Some(id.to_owned()),
            extra => return Err(format!("one session at a time, not also `{extra}`")),
        }
    }
    let session = session.ok_or("name the session to replay")?;
    Ok(Some(Options { session, at, json }))
}

/// `rig replay` with the arguments `words`, over the sessions of `home`,
/// each opened by `stores`, its saved values read with `registry` and
/// `keys`.
pub fn run(
    words: &[String],
    home: &Home,
    stores: &StoreOpener,
    registry: &AppTypeRegistry,
    keys: &SavedKeys,
) -> ReplayRun {
    let failed = |status, why: String| ReplayRun {
        stderr: format!("rig replay: {why}\n"),
        status,
        ..ReplayRun::default()
    };
    let options = match parse(words) {
        Ok(Some(options)) => options,
        Ok(None) => {
            return ReplayRun {
                stdout: HELP.to_owned(),
                ..ReplayRun::default()
            };
        }
        Err(why) => return failed(2, format!("{why}\n\n{HELP}")),
    };
    let replay_of = |id: &SessionId| {
        (stores.open(&home.session(id)))
            .and_then(|store| replay(&*store, id.as_str(), options.at, registry, keys))
    };
    let wanted = options.session.trim();
    if wanted.is_empty() {
        return failed(1, format!("`{}` names no saved session", options.session));
    }
    // An exact SessionId held by the store wins over local session names and prefixes.
    let exact = wanted.parse::<SessionId>().ok().map(|id| {
        let replayed = replay_of(&id);
        (id, replayed)
    });
    let (id, replayed) = match exact {
        Some((id, Ok(Some(replay)))) => (id, Ok(Some(replay))),
        other => match home.find(wanted) {
            Ok(id) => {
                let replayed = replay_of(&id);
                (id, replayed)
            }
            Err(found) => match (other, locate(home, wanted, found)) {
                (_, Ok(id)) => {
                    let replayed = replay_of(&id);
                    (id, replayed)
                }
                (Some((id, Err(failure))), Err(_)) => (id, Err(failure)),
                (_, Err(why)) => return failed(1, why),
            },
        },
    };
    match replayed {
        Ok(None) => failed(1, format!("`{}` names no saved session", options.session)),
        Ok(Some(replay)) if options.json => match serde_json::to_string_pretty(&replay) {
            Ok(json) => ReplayRun {
                stdout: format!("{json}\n"),
                ..ReplayRun::default()
            },
            Err(failure) => failed(1, failure.to_string()),
        },
        Ok(Some(replay)) => ReplayRun {
            stdout: render(&replay),
            ..ReplayRun::default()
        },
        Err(failure) => failed(1, format!("session {id} cannot be read: {failure}")),
    }
}

/// The one saved session whose id starts with `wanted`, which names no
/// saved session's id or name, as [`Home::find`] said with `found`. A name
/// several sessions have, or one that cannot be read, is refused as
/// `found` says.
fn locate(home: &Home, wanted: &str, found: String) -> Result<SessionId, String> {
    let named = (home.saved_sessions().into_iter()).any(|(_, dir)| {
        dir.name()
            .map_or(true, |name| name.as_deref() == Some(wanted))
    });
    if named {
        return Err(found);
    }
    let mut started: Vec<SessionId> = (home.saved_sessions().into_iter())
        .map(|(id, _)| id)
        .filter(|id| id.as_str().starts_with(wanted))
        .collect();
    started.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    match started.as_slice() {
        [id] => Ok(id.clone()),
        [] => Err(found),
        several => {
            let ids: Vec<&str> = several.iter().map(SessionId::as_str).collect();
            Err(format!(
                "`{wanted}` starts {} saved sessions' ids: {}; give more of it",
                ids.len(),
                ids.join(", ")
            ))
        }
    }
}

/// The session `store` holds, read once and replayed through record `at`
/// (every record without it) into a world of its own; `None` when it
/// holds no log. Reads only; records after `at` are not parsed.
///
/// # Errors
///
/// When the store fails or a record up to `at` cannot be read.
pub fn replay(
    store: &dyn Store,
    session_id: &str,
    at: Option<u64>,
    registry: &AppTypeRegistry,
    keys: &SavedKeys,
) -> Result<Option<Replay>, SessionError> {
    let Some((snapshot, stamps)) = snapshot(store)? else {
        return Ok(None);
    };
    let session = match at {
        // Records made before `at + 1`; no record comes after `u64::MAX`.
        Some(at) if at < u64::MAX => Session::as_of(&snapshot, at + 1)?,
        _ => Session::read(&snapshot)?,
    };
    let all = || stamps.iter().map(|(n, _)| *n);
    let records = || stamps.iter().filter(|(_, header)| !header).map(|(n, _)| *n);
    let (min, max) = (all().min(), all().max());
    let last = records().max();
    let replayed_at = match at {
        Some(at) => last.map(|last| at.min(last)),
        None => last,
    };
    let mut world = World::new();
    world.insert_resource(registry.clone());
    world.insert_resource(keys.clone());
    project_session(&mut world, &session);
    let mut agents: Vec<AgentState> = world
        .query::<(&AgentId, &Conversation)>()
        .iter(&world)
        .map(|(id, conversation)| agent_state(&session, id, conversation))
        .collect();
    agents.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(Some(Replay {
        session_id: session_id.to_owned(),
        requested_at: at,
        replayed_at,
        min_stamp: min,
        max_stamp: max,
        total_records: records().count(),
        replayed_records: records()
            .filter(|n| replayed_at.is_some_and(|at| *n <= at))
            .count(),
        agents,
        repairs: repairs(&session, registry, keys),
    }))
}

/// The record counter of one line of a log.
#[derive(Deserialize)]
struct Head {
    n: u64,
}

/// A copy of `store`'s logs and files, each read once, with the stamp of
/// every complete line of its logs and whether it is a log's header;
/// `None` when it holds no log. A line whose stamp cannot be read is left
/// to the session's own read to refuse.
fn snapshot(store: &dyn Store) -> Result<Option<(MemoryStore, Vec<(u64, bool)>)>, SessionError> {
    let logs = store.logs()?;
    if logs.is_empty() {
        return Ok(None);
    }
    let copy = MemoryStore::default();
    let mut stamps = Vec::new();
    for log in &logs {
        let bytes = match store.read_log(log) {
            Ok(bytes) => bytes,
            Err(failure) if failure.kind() == io::ErrorKind::NotFound => continue,
            Err(failure) => return Err(failure.into()),
        };
        copy.append_log(log, 0, &bytes)
            .map_err(|failure| io::Error::other(failure.to_string()))?;
        let complete = bytes.split_inclusive(|byte| *byte == b'\n');
        let lines = complete
            .filter(|line| line.ends_with(b"\n"))
            .filter(|line| !line.iter().all(u8::is_ascii_whitespace));
        for (index, line) in lines.enumerate() {
            if let Ok(head) = serde_json::from_slice::<Head>(line) {
                stamps.push((head.n, index == 0));
            }
        }
    }
    for file in store.files()? {
        match store.read_file(&file) {
            Ok(bytes) => copy.write_file(&file, &bytes)?,
            Err(failure) if failure.kind() == io::ErrorKind::NotFound => {}
            Err(failure) => return Err(failure.into()),
        }
    }
    Ok(Some((copy, stamps)))
}

/// The agent `id` with `conversation`, as projected, with what `session`
/// saved of it.
fn agent_state(session: &Session, id: &AgentId, conversation: &Conversation) -> AgentState {
    let saved = session.agent(&id.0);
    let last = conversation.entries().next_back();
    AgentState {
        id: id.0.clone(),
        parent: saved.and_then(|agent| agent.parent.clone()),
        title: saved.and_then(|agent| agent.title()),
        model: saved.and_then(|agent| agent.model()),
        message_count: conversation.messages().len(),
        active_turn: !conversation.pending_calls().is_empty() || conversation.awaits_model(),
        last_role: last.as_ref().map(|entry| {
            match entry.message {
                Message::System { .. } => "system",
                Message::User { .. } => "user",
                Message::Assistant(_) => "assistant",
            }
            .to_owned()
        }),
        last_message: last.as_ref().map(excerpt),
    }
}

/// What reading `session` repaired, then each saved value of the session
/// or an active agent that no type of `registry` saves (under `keys`), so
/// the replay leaves it out.
fn repairs(session: &Session, registry: &AppTypeRegistry, keys: &SavedKeys) -> Vec<String> {
    let registry = registry.read();
    let restored = |key: &str| {
        let path = keys.path(key).unwrap_or(key);
        (registry.get_with_type_path(path))
            .is_some_and(|registration| registration.data::<ReflectSaved>().is_some())
    };
    let mut repairs: Vec<String> = session.repairs.iter().map(ToString::to_string).collect();
    let resources = session.saved.keys().map(|key| (None, key));
    let agents = (session.active_agents())
        .flat_map(|agent| agent.saved.keys().map(move |key| (Some(&agent.id), key)));
    for (agent, key) in resources.chain(agents) {
        if !restored(key) {
            repairs.push(match agent {
                Some(agent) => format!(
                    "agent {agent}: saved `{key}` left out: no plugin of this build restores it"
                ),
                None => {
                    format!("session: saved `{key}` left out: no plugin of this build restores it")
                }
            });
        }
    }
    repairs
}

/// The replay as text.
fn render(replay: &Replay) -> String {
    let shown = |n: Option<u64>| n.map_or_else(|| "-".to_owned(), |n| n.to_string());
    let mut text = format!(
        "session {} at record {} (records {}..={}; {} of {} replayed)\n",
        replay.session_id,
        shown(replay.replayed_at),
        shown(replay.min_stamp),
        shown(replay.max_stamp),
        replay.replayed_records,
        replay.total_records,
    );
    let _ = writeln!(text, "{} agent(s)", replay.agents.len());
    for agent in &replay.agents {
        let _ = write!(text, "  {}", agent.id);
        for part in [&agent.parent, &agent.title, &agent.model]
            .into_iter()
            .flatten()
        {
            let _ = write!(text, " · {part}");
        }
        let turn = if agent.active_turn {
            "turn open"
        } else {
            "idle"
        };
        let _ = write!(text, " · {} message(s) · {turn}", agent.message_count);
        if let Some(last) = &agent.last_message {
            let _ = write!(text, " · last {last}");
        }
        text.push('\n');
    }
    if replay.repairs.is_empty() {
        text.push_str("repairs: none\n");
    }
    for repair in &replay.repairs {
        let _ = writeln!(text, "repair: {repair}");
    }
    text
}

#[cfg(test)]
mod tests;
