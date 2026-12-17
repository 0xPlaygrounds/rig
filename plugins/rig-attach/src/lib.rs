//! `rig attach`: a terminal front for a persistent Native Rig session.
//!
//! The session runs in a detached owner (`rig --native-owner`), the same
//! one the graphical client attaches to. This front only presents it: it
//! renders the owner's published state, sends requests through
//! [`rig_native_client::Connection`] and shows each request's correlated
//! outcome. It runs no agent, tools or model of its own, keeps no
//! history and writes nothing; leaving it (`:detach`, or Ctrl-D on an empty
//! draft) drops the subscription and the session keeps running.
//!
//! ```text
//! rig attach              attach to this directory's session, starting one if none runs
//! rig attach --new [DIR]  start a new session in DIR (default: here) and attach
//! rig attach ID           attach to a local session, or HOST/ID over iroh
//! rig attach --list       list the live local sessions
//! ```
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_attach::AttachPlugin);
//! ```

mod draft;
mod model;
mod render;
mod term;

use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::mpsc::{self, TryRecvError};

use rig_harness::prelude::*;
use rig_native_client::SessionInfo;

/// The front's and command's name.
pub const FRONT: &str = "attach";

const USAGE: &str = "[ID | HOST/ID | --new [DIR] | --list]";

/// How often the loop checks whether the client finished.
const POLL: Duration = Duration::from_millis(200);

/// Adds the `rig attach` command front.
#[derive(Default)]
pub struct AttachPlugin;

impl Plugin for AttachPlugin {
    fn build(&self, app: &mut App) {
        app.add_front(Front::new(FRONT).sessionless().on_command(
            FRONT,
            USAGE,
            "Attach this terminal to a persistent session, starting one if needed",
        ));
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front(FRONT) {
            app.add_systems(Startup, start)
                .add_systems(Update, end_when_done);
        }
    }
}

/// What `rig attach` was asked to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// This directory's one live session, or a new one.
    Here,
    /// A new session in this directory.
    New(PathBuf),
    /// A session by id, or `HOST/ID`.
    Id(String),
    /// Print the live local sessions.
    List,
}

/// Reads the words after `attach`.
pub fn parse_args(args: &[String]) -> Result<Target, String> {
    match args {
        [] => Ok(Target::Here),
        [flag] if flag == "--list" => Ok(Target::List),
        [flag] if flag == "--new" => Ok(Target::New(PathBuf::from("."))),
        [flag, dir] if flag == "--new" => Ok(Target::New(PathBuf::from(dir))),
        [id] if !id.starts_with('-') => Ok(Target::Id(id.clone())),
        _ => Err(format!("usage: rig attach {USAGE}")),
    }
}

fn listing(sessions: &[SessionInfo]) -> String {
    sessions
        .iter()
        .map(|s| format!("{}  {}", s.id, s.project.display()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The session `target` names, starting one where asked; `Err` carries what
/// to print instead, such as a listing.
fn resolve(target: Target) -> io::Result<Result<SessionInfo, String>> {
    match target {
        Target::List => Ok(Err(listing(&rig_native_client::discover()?))),
        Target::New(dir) => rig_native_client::spawn_session(&dir).map(Ok),
        Target::Id(id) => {
            if let Some(found) = rig_native_client::discover()?
                .into_iter()
                .find(|s| s.id == id)
            {
                return Ok(Ok(found));
            }
            if let Some((host, _)) = id.split_once('/') {
                return Ok(Ok(SessionInfo {
                    label: id.clone(),
                    host: host.to_owned(),
                    id,
                    project: PathBuf::new(),
                    attachable: true,
                }));
            }
            Err(io::Error::other(format!(
                "no live local session {id}; `rig attach --list` shows them"
            )))
        }
        Target::Here => {
            let here = std::env::current_dir()?.canonicalize()?;
            let mut mine: Vec<_> = rig_native_client::discover()?
                .into_iter()
                .filter(|s| s.project == here)
                .collect();
            match mine.len() {
                0 => rig_native_client::spawn_session(&here).map(Ok),
                1 => Ok(Ok(mine
                    .pop()
                    .ok_or_else(|| io::Error::other("no session"))?)),
                _ => Err(io::Error::other(format!(
                    "several sessions run here; name one:\n{}",
                    listing(&mine)
                ))),
            }
        }
    }
}

/// Runs the whole command: choose, attach, present, and return what to
/// print once the terminal is restored.
pub fn run(args: &[String]) -> io::Result<String> {
    let target = parse_args(args).map_err(io::Error::other)?;
    match resolve(target)? {
        Ok(session) => term::run(&session),
        Err(output) => Ok(output),
    }
}

/// The running client; its thread owns the terminal.
#[derive(Resource)]
struct AttachRun(Mutex<mpsc::Receiver<io::Result<String>>>);

#[derive(Component)]
struct AttachPoll;

fn start(invoked: Option<Res<Invoked>>, mut commands: Commands) {
    let args = invoked
        .as_deref()
        .and_then(Invoked::command)
        .map(|(_, args)| args.to_vec())
        .unwrap_or_default();
    let (done, rx) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("rig-attach".into())
        .spawn(move || {
            let _ = done.send(run(&args));
        });
    match spawned {
        Ok(_) => {
            commands.insert_resource(AttachRun(Mutex::new(rx)));
            commands.spawn((AttachPoll, KeepAwake(POLL)));
        }
        Err(e) => {
            eprintln!("rig attach: {e}");
            commands.trigger(Exit(ExitReason::Failed(FailCode::FAILURE)));
        }
    }
}

fn end_when_done(
    run: Option<Res<AttachRun>>,
    polls: Query<Entity, With<AttachPoll>>,
    mut commands: Commands,
) {
    let Some(run) = run else { return };
    let result = match run.0.lock().unwrap_or_else(|e| e.into_inner()).try_recv() {
        Ok(result) => result,
        Err(TryRecvError::Empty) => return,
        Err(TryRecvError::Disconnected) => Err(io::Error::other("the client stopped unexpectedly")),
    };
    let reason = match result {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            ExitReason::Quit
        }
        Err(why) => {
            eprintln!("rig attach: {why}");
            ExitReason::Failed(FailCode::FAILURE)
        }
    };
    for entity in &polls {
        commands.entity(entity).despawn();
    }
    commands.remove_resource::<AttachRun>();
    commands.trigger(Exit(reason));
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| (*w).to_owned()).collect()
    }

    #[test]
    fn arguments_name_one_target() {
        assert_eq!(parse_args(&[]), Ok(Target::Here));
        assert_eq!(parse_args(&args(&["--list"])), Ok(Target::List));
        assert_eq!(parse_args(&args(&["--new"])), Ok(Target::New(".".into())));
        assert_eq!(
            parse_args(&args(&["--new", "/p"])),
            Ok(Target::New("/p".into()))
        );
        assert_eq!(parse_args(&args(&["abc"])), Ok(Target::Id("abc".into())));
        for bad in [&["--bogus"][..], &["a", "b"], &["--new", "a", "b"]] {
            assert!(parse_args(&args(bad)).is_err());
        }
    }
}
