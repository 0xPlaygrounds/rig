//! `rig host …`: the host side of Native Rig's iroh link, as a sessionless
//! command front. It manages the host key, pairing, allowed peers, and the
//! foreground (`serve`) or background (`start` / `stop` / `status`) gateway
//! that lists, launches and bridges this machine's owner sessions.
//!
//! The command runs on a thread of its own with its own runtime, so the app's
//! loop stays free; no graphics are involved. Ending the run (a signal, or the
//! app exiting for any other reason) stops the gateway, closing every peer
//! connection, and joins the thread.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_native_host::HostPlugin);
//! ```

mod daemon;

use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use rig_harness::prelude::*;
use tokio::sync::oneshot;

pub use rig_native_client::host;

/// The front's and command's name.
pub const FRONT: &str = "host";

const USAGE: &str = "[init | id | list | allow KEY [ALIAS] | revoke KEY | pair ALIAS HOST_KEY [MY_LABEL] | peers | forget ALIAS | sessions | start [--no-relay] [--bind ADDR] [--project DIR]... [--systemd|--detached] | stop | status | serve [--bind ADDR] [--relay] [--project DIR]... [--pidfile PATH]] [--sessions DIR] [--link DIR]";

const HELP: &str = "\
usage: rig host [--sessions DIR] [--link DIR] COMMAND
  init                        create the host key if missing; print its public key
  id                          print this machine's public key
  list                        list allowed incoming peers
  allow KEY [ALIAS...]        allow a peer (z-base-32 public key)
  revoke KEY                  revoke a peer; a running gateway closes its connections
  pair ALIAS HOST_KEY [LABEL] remember HOST_KEY as ALIAS and print the allow line for the host
  peers                       list remembered remote hosts
  forget ALIAS                remove a remembered remote host alias
  sessions                    list live local sessions
  start [--no-relay] [--bind ADDR] [--project DIR]... [--systemd | --detached]
                              start the gateway detached (survives SSH logout; relay on by default)
  stop                        stop a gateway started by `rig host start`
  status                      show gateway status, host key, peer count and live sessions
  serve [--bind ADDR] [--relay] [--project DIR]... [--pidfile PATH]
                              run the gateway in the foreground until interrupted
Defaults: $RIG_HOME/native/sessions and $RIG_HOME/native/link ($RIG_HOME defaults to ~/.rig).";

const MISSING_OWNER_ERROR: &str = "this host build does not include rig_owner::OwnerPlugin; add \"rig_owner::OwnerPlugin\" to [plugins].enable in settings.toml and run `rig build`";

/// How often the loop checks whether the command finished.
const POLL: Duration = Duration::from_millis(200);

/// Whether this agent build includes `rig_owner::OwnerPlugin`.
#[derive(Resource, Clone, Copy)]
struct HasOwnerPlugin(bool);

/// Adds the `rig host` command front.
#[derive(Default)]
pub struct HostPlugin;

impl Plugin for HostPlugin {
    fn build(&self, app: &mut App) {
        app.add_front(Front::new(FRONT).sessionless().on_command(
            FRONT,
            USAGE,
            "Expose this machine's Rig sessions to allowed peers over iroh",
        ));
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front(FRONT) {
            let has_owner = app
                .world_mut()
                .query::<&Front>()
                .iter(app.world())
                .any(|front| front.name == "native-owner");
            app.insert_resource(HasOwnerPlugin(has_owner))
                .add_systems(Startup, start)
                .add_systems(Update, end_when_done);
        }
    }
}

/// A running `rig host` command. Dropping it stops `serve` and joins the thread.
#[derive(Resource)]
pub struct HostRun {
    done: Mutex<mpsc::Receiver<Result<String, String>>>,
    stop: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl HostRun {
    /// Runs `rig host` with `args` (the words after `host`) on its own thread,
    /// launching sessions with [`rig_native_client::Launcher`].
    pub fn spawn(args: Vec<String>) -> io::Result<Self> {
        Self::spawn_checked(args, true)
    }

    /// Like [`Self::spawn`], rejecting `serve` / `start` when `has_owner` is false.
    pub fn spawn_checked(args: Vec<String>, has_owner: bool) -> io::Result<Self> {
        let (done_tx, done) = mpsc::channel();
        let (stop, stop_rx) = oneshot::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("rig-host".into())
            .spawn(move || {
                let result = run_command(args, has_owner, stop_rx);
                let _ = done_tx.send(result);
            })?;
        Ok(Self {
            done: Mutex::new(done),
            stop: Some(stop),
            thread: Some(thread),
        })
    }

    /// The command's output once it finished; `None` while it runs.
    pub fn try_finish(&self) -> Option<Result<String, String>> {
        let done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        match done.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("rig host stopped unexpectedly".into())),
        }
    }

    /// Stops `serve` (closing every peer connection) and waits for the thread.
    pub fn stop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for HostRun {
    fn drop(&mut self) {
        self.stop();
    }
}

fn split_dir_flags(
    args: &[String],
) -> Result<(Option<PathBuf>, Option<PathBuf>, Vec<String>), String> {
    let mut sessions = None;
    let mut link = None;
    let mut iter = args.iter();
    let mut rest = Vec::new();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--sessions" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "--sessions needs a value".to_owned())?;
                sessions = Some(PathBuf::from(v));
            }
            "--link" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "--link needs a value".to_owned())?;
                link = Some(PathBuf::from(v));
            }
            _ => {
                rest.push(arg.clone());
                rest.extend(iter.cloned());
                break;
            }
        }
    }
    Ok((sessions, link, rest))
}

fn resolve_dirs(
    sessions: Option<PathBuf>,
    link: Option<PathBuf>,
) -> Result<(PathBuf, PathBuf), String> {
    match (sessions, link) {
        (Some(s), Some(l)) => Ok((s, l)),
        (s, l) => {
            let (ds, dl) = rig_native_link::default_dirs().map_err(|e| e.to_string())?;
            Ok((s.unwrap_or(ds), l.unwrap_or(dl)))
        }
    }
}

fn run_command(
    args: Vec<String>,
    has_owner: bool,
    stop_rx: oneshot::Receiver<()>,
) -> Result<String, String> {
    let (custom_sessions, custom_link, rest) = split_dir_flags(&args)?;
    let cmd = rest.first().map(String::as_str).unwrap_or_default();
    let cmd_args = rest.get(1..).unwrap_or_default();

    match cmd {
        "" | "-h" | "--help" | "help" => return Ok(HELP.to_owned()),
        "pair" => {
            let Some(alias) = cmd_args.first() else {
                return Err("usage: rig host pair ALIAS HOST_KEY [MY_LABEL]".to_owned());
            };
            let Some(host_key) = cmd_args.get(1) else {
                return Err("usage: rig host pair ALIAS HOST_KEY [MY_LABEL]".to_owned());
            };
            let label = cmd_args.get(2).map(String::as_str);
            if cmd_args.len() > 3 {
                return Err("usage: rig host pair ALIAS HOST_KEY [MY_LABEL]".to_owned());
            }
            let pair = rig_native_client::pair_peer(alias, host_key, label)
                .map_err(|e| e.to_string())?;
            return Ok(format!(
                "remembered {} ({})\nlaptop key: {}\non {}, run:\n  {}\nthen in Native Rig:\n  :connect {}\n  :new {}:/path/to/project",
                pair.alias,
                pair.host_key,
                pair.local_key,
                pair.alias,
                pair.allow_command,
                pair.alias,
                pair.alias,
            ));
        }
        "peers" => {
            if !cmd_args.is_empty() {
                return Err("usage: rig host peers".to_owned());
            }
            let peers = rig_native_client::known_peers().map_err(|e| e.to_string())?;
            return Ok(peers
                .into_iter()
                .map(|(alias, key)| format!("{alias} {key}"))
                .collect::<Vec<_>>()
                .join("\n"));
        }
        "forget" => {
            let [alias] = cmd_args else {
                return Err("usage: rig host forget ALIAS".to_owned());
            };
            let removed = rig_native_client::forget_peer(alias).map_err(|e| e.to_string())?;
            return Ok(if removed {
                format!("forgot {alias}")
            } else {
                format!("{alias} was not remembered")
            });
        }
        "start" => {
            if !has_owner {
                return Err(MISSING_OWNER_ERROR.to_owned());
            }
            let has_s = custom_sessions.is_some();
            let has_l = custom_link.is_some();
            let (sessions_dir, link_dir) = resolve_dirs(custom_sessions, custom_link)?;
            let opts =
                daemon::parse_start_options(cmd_args, sessions_dir, link_dir, has_s, has_l)?;
            return daemon::start(&opts);
        }
        "stop" => {
            if !cmd_args.is_empty() {
                return Err("usage: rig host stop".to_owned());
            }
            let (_, link_dir) = resolve_dirs(custom_sessions, custom_link)?;
            return daemon::stop(&link_dir);
        }
        "status" => {
            if !cmd_args.is_empty() {
                return Err("usage: rig host status".to_owned());
            }
            let (sessions_dir, link_dir) = resolve_dirs(custom_sessions, custom_link)?;
            return daemon::status(&sessions_dir, &link_dir);
        }
        "serve" if !has_owner => {
            return Err(MISSING_OWNER_ERROR.to_owned());
        }
        _ => {}
    }

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
        .and_then(|runtime| {
            runtime
                .block_on(rig_native_link::cli_with_shutdown(
                    args,
                    Some(Arc::new(rig_native_client::Launcher)),
                    async {
                        // A dropped sender is a stop too.
                        let _ = stop_rx.await;
                    },
                ))
                .map_err(|e| e.to_string())
        })
}

/// Marks the entity that keeps the loop polling while the command runs.
#[derive(Component)]
struct HostPoll;

fn start(
    invoked: Option<Res<Invoked>>,
    has_owner: Option<Res<HasOwnerPlugin>>,
    mut commands: Commands,
) {
    let args = invoked
        .as_deref()
        .and_then(Invoked::command)
        .map(|(_, args)| args.to_vec())
        .unwrap_or_default();
    let owner_ok = has_owner.is_none_or(|flag| flag.0);
    match HostRun::spawn_checked(args, owner_ok) {
        Ok(run) => {
            commands.insert_resource(run);
            commands.spawn((HostPoll, KeepAwake(POLL)));
        }
        Err(e) => {
            eprintln!("rig host: {e}");
            commands.trigger(Exit(ExitReason::Failed(FailCode::FAILURE)));
        }
    }
}

fn end_when_done(
    run: Option<Res<HostRun>>,
    polls: Query<Entity, With<HostPoll>>,
    mut commands: Commands,
) {
    let Some(result) = run.as_deref().and_then(HostRun::try_finish) else {
        return;
    };
    let reason = match result {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            ExitReason::Quit
        }
        Err(why) => {
            eprintln!("rig host: {why}");
            ExitReason::Failed(FailCode::FAILURE)
        }
    };
    for entity in &polls {
        commands.entity(entity).despawn();
    }
    commands.remove_resource::<HostRun>();
    commands.trigger(Exit(reason));
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::panic_in_result_fn
    )]

    use super::*;
    use std::time::Instant;

    fn dirs(name: &str) -> Vec<String> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp")
            .join(format!("native-host-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        vec![
            "--sessions".into(),
            root.join("sessions").display().to_string(),
            "--link".into(),
            root.join("link").display().to_string(),
        ]
    }

    fn wait(run: &HostRun) -> Result<String, String> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(result) = run.try_finish() {
                return result;
            }
            assert!(Instant::now() < deadline, "rig host did not finish");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn commands_finish_with_their_output() {
        let mut args = dirs("cmd");
        args.push("init".into());
        let key = wait(&HostRun::spawn(args.clone()).unwrap()).unwrap();
        args.pop();
        args.push("id".into());
        assert_eq!(wait(&HostRun::spawn(args.clone()).unwrap()).unwrap(), key);
        args.pop();
        args.push("status".into());
        let st = wait(&HostRun::spawn(args.clone()).unwrap()).unwrap();
        assert!(st.contains("status: stopped"));
        assert!(st.contains(&key));
        args.pop();
        args.push("bogus".into());
        assert!(wait(&HostRun::spawn(args).unwrap()).is_err());
    }

    #[test]
    fn serve_and_start_refuse_without_owner_plugin() {
        let mut args = dirs("no-owner");
        args.push("serve".into());
        let err = wait(&HostRun::spawn_checked(args.clone(), false).unwrap()).unwrap_err();
        assert!(err.contains("rig_owner::OwnerPlugin"), "{err}");

        args.pop();
        args.push("start".into());
        let err = wait(&HostRun::spawn_checked(args, false).unwrap()).unwrap_err();
        assert!(err.contains("rig_owner::OwnerPlugin"), "{err}");
    }

    #[test]
    fn dropping_a_serving_run_stops_it() {
        let mut args = dirs("serve");
        args.extend(["serve".into(), "--bind".into(), "127.0.0.1:0".into()]);
        let run = HostRun::spawn(args).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(run.try_finish().is_none(), "serve runs until stopped");
        let started = Instant::now();
        drop(run);
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
