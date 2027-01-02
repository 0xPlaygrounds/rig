//! The primary window of a session kept by the launcher.

use std::io::{self, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::*;
use crate::WindowPresence;
use rig_harness::harness_protocol::{env, without_secrets};

#[derive(Resource)]
pub(super) struct Resident {
    channel: UnixStream,
    window: Window,
    show: Arc<AtomicBool>,
}

pub(super) fn install(app: &mut App, window: Window) -> io::Result<Option<Window>> {
    if std::env::var_os(env::WINDOW_CONTROL).is_none() {
        return Ok(Some(window));
    }
    let mut channel = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
    let mut hidden = [0];
    channel.read_exact(&mut hidden)?;
    let show = Arc::new(AtomicBool::new(false));
    app.insert_resource(Resident {
        channel,
        window: window.clone(),
        show,
    })
    .add_systems(Startup, listen)
    .add_systems(First, reveal);
    if hidden == [1] {
        app.add_systems(PostStartup, |mut commands: Commands| {
            commands.trigger(WindowPresence::Closed)
        });
        return Ok(None);
    }
    Ok(Some(window))
}

fn listen(resident: Res<Resident>, wake: Res<Wake>) -> bevy_ecs::error::Result {
    let mut read = resident.channel.try_clone()?;
    let show = resident.show.clone();
    let wake = (*wake).clone();
    std::thread::Builder::new()
        .name("rig-window".into())
        .spawn(move || {
            while read.read_exact(&mut [0]).is_ok() {
                show.store(true, Ordering::Release);
                wake.wake();
            }
        })?;
    Ok(())
}

fn reveal(
    mut resident: ResMut<Resident>,
    own: Query<(Entity, Has<RawHandleWrapper>), With<RigWindow>>,
    mut commands: Commands,
) {
    if !resident.show.load(Ordering::Acquire) {
        return;
    }
    match own.single() {
        Ok((entity, true)) => {
            WINIT_WINDOWS.with_borrow(|all| {
                if let Some(w) = all.get_window(entity) {
                    w.set_minimized(false);
                    w.focus_window();
                    resident.show.store(false, Ordering::Release);
                    let _ = resident.channel.write_all(b"+");
                }
            });
        }
        Ok((_, false)) => {}
        Err(_) => {
            commands.spawn(main_window(resident.window.clone()));
            commands.write_message(crate::RequestRedraw);
            commands.trigger(WindowPresence::Shown(Instant::now()));
        }
    }
}

impl Resident {
    pub(super) fn close(&mut self, entity: Entity, commands: &mut Commands) {
        if self.channel.write_all(b"-").is_err() {
            commands.trigger(Exit(ExitReason::Quit));
            return;
        }
        commands.trigger(WindowPresence::Closed);
        commands.entity(entity).despawn();
        std::thread::spawn(|| {
            #[cfg(target_os = "macos")]
            let args = [
                "/usr/bin/osascript",
                "-e",
                r#"display notification "Run rig node attach to return" with title "Rig is still running""#,
            ];
            #[cfg(not(target_os = "macos"))]
            let args = [
                "/usr/bin/notify-send",
                "Rig is still running",
                "Run rig node attach to return",
            ];
            let [program, title, message] = args;
            #[allow(
                clippy::disallowed_methods,
                reason = "a desktop notification runs outside the tool session"
            )]
            if !without_secrets(&mut std::process::Command::new(program))
                .stdin(std::process::Stdio::null())
                .args([title, message])
                .status()
                .is_ok_and(|s| s.success())
            {
                bevy_log::warn!("Rig is still running. Run rig node attach to return.");
            }
        });
    }
}
