//! `rig host …`: the host side of Native Rig's iroh link, as a sessionless
//! command front. It manages the host key and allowed peers, and `rig host
//! serve` runs the gateway that lists, launches and bridges this machine's
//! owner sessions until the run exits.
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

use std::io;
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use rig_harness::prelude::*;
use tokio::sync::oneshot;

pub use rig_native_client::host;

/// The front's and command's name.
pub const FRONT: &str = "host";

const USAGE: &str = "[init | id | list | allow KEY [ALIAS] | revoke KEY | sessions | serve [--bind ADDR] [--relay] [--project DIR]...] [--sessions DIR] [--link DIR]";

/// How often the loop checks whether the command finished.
const POLL: Duration = Duration::from_millis(200);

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
            app.add_systems(Startup, start)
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
        let (done_tx, done) = mpsc::channel();
        let (stop, stop_rx) = oneshot::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("rig-host".into())
            .spawn(move || {
                let result = tokio::runtime::Builder::new_current_thread()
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
                    });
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

/// Marks the entity that keeps the loop polling while the command runs.
#[derive(Component)]
struct HostPoll;

fn start(invoked: Option<Res<Invoked>>, mut commands: Commands) {
    let args = invoked
        .as_deref()
        .and_then(Invoked::command)
        .map(|(_, args)| args.to_vec())
        .unwrap_or_default();
    match HostRun::spawn(args) {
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
        args.push("bogus".into());
        assert!(wait(&HostRun::spawn(args).unwrap()).is_err());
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
