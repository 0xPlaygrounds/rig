//! Opt-in local control of one Canvas launcher. Only the window dispatches actions.

use std::fs;
use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use bevy::prelude::*;
use rig_basics::reload::ReloadStatus;
use rig_ecs::tasks::Wake;
use rig_harness::harness_protocol::{Home, RunDir};
use rig_harness::prelude::{AppCliExt, Exit, ExitReason, FailCode, Front, Invoked, TokioRuntime};
use rig_native_voice::VoiceProviderKind;
use rig_tui::RequestRedraw;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixListener;
use tokio::sync::{mpsc, oneshot};

use crate::client::ops::{self, Action};
use crate::client::plugin::{ClientUi, NativeClient, run_action_without_editor};
use crate::voice::VoiceBridge;

pub(super) const FRONT: &str = "control";
const USAGE: &str = "--list | LAUNCHER_PID status | LAUNCHER_PID :COMMAND [ARGS...]";
const SOCKET: &str = "canvas.sock";
const LIMIT: u64 = 4096;
const TIMEOUT: Duration = Duration::from_secs(5);

pub(super) fn declare(app: &mut App) {
    app.add_front(Front::new(FRONT).sessionless().on_command(
        FRONT,
        USAGE,
        "Inspect or command a local window started with RIG_CANVAS_CONTROL=1",
    ));
}

pub(super) fn send(invoked: Res<Invoked>, mut commands: Commands) {
    let args = invoked.command().map(|(_, args)| args).unwrap_or_default();
    let reason = match request(&Home::from_env(), args) {
        Ok(output) => {
            println!("{output}");
            ExitReason::Quit
        }
        Err(error) => {
            eprintln!("rig control: {error}");
            ExitReason::Failed(FailCode::FAILURE)
        }
    };
    commands.trigger(Exit(reason));
}

fn request(home: &Home, args: &[String]) -> io::Result<String> {
    if matches!(args, [flag] if flag == "--list") {
        let mut windows = Vec::new();
        for entry in fs::read_dir(home.runs())? {
            let entry = entry?;
            if let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>()
                && let Ok(meta) = fs::symlink_metadata(home.run(pid).path().join(SOCKET))
                && meta.file_type().is_socket()
            {
                windows.push(pid.to_string());
            }
        }
        windows.sort();
        return Ok(windows.join("\n"));
    }
    let usage = || io::Error::other(format!("usage: rig control {USAGE}"));
    let (id, words) = args.split_first().ok_or_else(usage)?;
    let pid = id.parse::<u32>().map_err(|_| usage())?;
    let line = words.join(" ");
    if line.is_empty() || line.len() as u64 > LIMIT {
        return Err(usage());
    }
    let mut stream = UnixStream::connect(home.run(pid).path().join(SOCKET))?;
    stream.set_read_timeout(Some(TIMEOUT + Duration::from_secs(1)))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    stream.write_all(line.as_bytes())?;
    stream.shutdown(Shutdown::Write)?;
    let mut reply = String::new();
    stream.take(LIMIT).read_to_string(&mut reply)?;
    match reply.strip_prefix("ok ") {
        Some(output) => Ok(output.to_owned()),
        None if reply.is_empty() => Err(io::Error::other("window closed; outcome unknown")),
        None => Err(io::Error::other(reply)),
    }
}

struct Request {
    line: String,
    reply: oneshot::Sender<String>,
}

#[derive(Resource)]
struct Control {
    inbox: mpsc::Receiver<Request>,
    task: tokio::task::JoinHandle<()>,
    path: PathBuf,
}

impl Drop for Control {
    fn drop(&mut self) {
        self.task.abort();
        let _ = fs::remove_file(&self.path);
    }
}

pub(super) fn install(app: &mut App) -> io::Result<()> {
    let run = RunDir::from_env().ok_or_else(|| io::Error::other("no launcher run directory"))?;
    let runtime = app
        .world()
        .get_resource::<TokioRuntime>()
        .ok_or_else(|| io::Error::other("no Tokio runtime"))?;
    let wake = app.world().resource::<Wake>().clone();
    let control = listen(&run, runtime, wake)?;
    app.insert_resource(control).add_systems(
        PreUpdate,
        dispatch
            .after(rig_tui::TuiPreUpdateSystems::RunKeys)
            .run_if(not(resource_exists::<ExitReason>)),
    );
    Ok(())
}

fn listen(run: &RunDir, runtime: &TokioRuntime, wake: Wake) -> io::Result<Control> {
    let path = run.path().join(SOCKET);
    // A replacement child inherits the launcher directory, not the listener.
    if let Ok(meta) = fs::symlink_metadata(&path)
        && meta.file_type().is_socket()
        && let Err(error) = UnixStream::connect(&path)
        && error.kind() == io::ErrorKind::ConnectionRefused
    {
        fs::remove_file(&path)?;
    }
    let _entered = runtime.0.enter();
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    let uid = fs::symlink_metadata(&path)?.uid();
    let (tx, inbox) = mpsc::channel(1);
    let task = runtime.0.spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            if !stream.peer_cred().is_ok_and(|peer| peer.uid() == uid) {
                continue;
            }
            let exchange = async {
                let mut line = String::new();
                (&mut stream)
                    .take(LIMIT + 1)
                    .read_to_string(&mut line)
                    .await?;
                if line.len() as u64 > LIMIT || line.chars().any(char::is_control) {
                    return stream.write_all(b"invalid command").await;
                }
                let (reply, result) = oneshot::channel();
                if tx.try_send(Request { line, reply }).is_err() {
                    return stream.write_all(b"window busy").await;
                }
                wake.wake();
                if let Ok(output) = result.await {
                    stream.write_all(output.as_bytes()).await?;
                }
                Ok(())
            };
            let _ = tokio::time::timeout(TIMEOUT, exchange).await;
        }
    });
    Ok(Control { inbox, task, path })
}

fn dispatch(
    mut control: ResMut<Control>,
    mut client: ResMut<NativeClient>,
    mut ui: ResMut<ClientUi>,
    voice: Res<VoiceBridge>,
    reload: Res<ReloadStatus>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let Ok(Request { line, reply }) = control.inbox.try_recv() else {
        return;
    };
    if reply.is_closed() {
        return;
    }
    let output = if line == "status" {
        status(&voice, &reload)
    } else {
        execute(&line, &mut client, &mut ui, &voice)
    };
    let _ = reply.send(output);
    redraw.write(RequestRedraw);
}

fn status(voice: &VoiceBridge, reload: &ReloadStatus) -> String {
    let build = match reload {
        ReloadStatus::Idle => "idle",
        ReloadStatus::Queued { .. } => "queued",
        ReloadStatus::Building { .. } => "building",
        ReloadStatus::Ready => "ready",
        ReloadStatus::Failed => "failed",
    };
    let status = voice.status();
    format!(
        "ok window_pid={} reload={build} provider={} ready={} mode={:?} mic_open={} voice_error={}",
        std::process::id(),
        status
            .active_provider
            .map_or("none", VoiceProviderKind::as_str),
        status.provider_ready,
        status.mic_mode,
        status.mic_stream_open,
        voice.last_error.is_some()
    )
}

fn execute(
    line: &str,
    client: &mut NativeClient,
    ui: &mut ClientUi,
    voice: &VoiceBridge,
) -> String {
    let Some(line) = line.strip_prefix(':') else {
        return "expected status or :COMMAND".into();
    };
    let line = line.strip_prefix("client:").unwrap_or(line);
    let (name, args) = line.split_once(' ').unwrap_or((line, ""));
    let Some(entry) = ops::by_name(name) else {
        return "unknown Canvas command".into();
    };
    let args = args.trim();
    if (ui.picker.is_some() || ui.prompt.is_some())
        && !(entry.action == Action::VoiceToggle && args == "off")
    {
        return "finish the open picker or prompt first".into();
    }
    match entry.action {
        Action::VoiceProvider if VoiceProviderKind::parse(args).is_none() => {
            return "unknown voice provider".into();
        }
        Action::VoiceToggle if !matches!(args, "on" | "off") => {
            return "usage: :voice on|off".into();
        }
        Action::VoiceToggle
            if args == "on" && (!voice.ready_to_listen() || !client.voice.is_empty()) =>
        {
            return "select a voice provider and wait for it to be ready".into();
        }
        Action::Reload if !matches!(args, "" | "cancel") => {
            return "usage: :reload [cancel]".into();
        }
        _ => {}
    }
    run_action_without_editor(entry.action, args, client, ui);
    format!("ok dispatched :{name}")
}

#[cfg(test)]
mod tests;
