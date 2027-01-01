//! The primary window of a session kept by the launcher.

use std::io::{self, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::*;
use crate::WindowPresence;
use rig_harness::harness_protocol::{env, fs, without_secrets};
use rig_harness::prelude::{AppCommandsExt, CommandArgs, Notice, Picked, Picker, RigHome};

#[derive(Resource)]
pub(super) struct Resident {
    channel: UnixStream,
    window: Window,
    show: Arc<AtomicBool>,
    asking: Option<Entity>,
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
        asking: None,
    })
    .add_command("window", "On close: keep, quit or ask", preference)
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

fn preference(In(args): In<CommandArgs>, home: Res<RigHome>, mut notices: MessageWriter<Notice>) {
    let path = home.0.root().join("window-close");
    let text = args.args.trim();
    let notice = match text {
        "keep" | "quit" | "ask" => match fs::replace(&path, text.as_bytes()) {
            Ok(()) => Notice::info(args.agent, format!("On close: {text}")),
            Err(e) => Notice::error(args.agent, e.to_string()),
        },
        _ => Notice::info(args.agent, "/window keep, /window quit or /window ask"),
    };
    notices.write(notice);
}

impl Resident {
    pub(super) fn close(&mut self, entity: Entity, home: &RigHome, commands: &mut Commands) {
        let path = home.0.root().join("window-close");
        match std::fs::read_to_string(&path).as_deref() {
            Ok("keep") => self.hide(entity, commands),
            Ok("quit") => commands.trigger(Exit(ExitReason::Quit)),
            _ => {
                if let Some(question) = self.asking {
                    commands.queue(move |world: &mut World| {
                        let shown = &world.resource::<crate::view::TuiView>().surfaces.0;
                        if shown.iter().any(|(id, area)| {
                            *id == crate::selection::SurfaceId::Choice(question) && !area.is_empty()
                        }) {
                            world.trigger(Exit(ExitReason::Quit));
                        }
                    });
                    return;
                }
                let question = commands
                    .spawn(
                        Picker::new("When closing this window? Change later with /window")
                            .item("Quit", "")
                            .item("Keep Rig running", ""),
                    )
                    .observe(
                        move |picked: On<Picked>,
                              mut resident: ResMut<Resident>,
                              mut commands: Commands| {
                            resident.asking = None;
                            let choice = picked
                                .chosen
                                .as_ref()
                                .and_then(|c| c.items.first())
                                .copied();
                            if let Some(index) = choice {
                                let value = if index == 1 { "keep" } else { "quit" };
                                if let Err(error) = fs::replace(&path, value.as_bytes()) {
                                    commands.write_message(Notice::error(
                                        None,
                                        format!("Could not save the close choice: {error}"),
                                    ));
                                    return;
                                }
                            }
                            if choice == Some(1) {
                                resident.hide(entity, &mut commands);
                            } else {
                                commands.trigger(Exit(ExitReason::Quit));
                            }
                        },
                    )
                    .id();
                self.asking = Some(question);
                commands.queue(move |world: &mut World| {
                    world
                        .resource_mut::<crate::view::TuiView>()
                        .queue
                        .insert(0, question);
                });
            }
        }
    }

    fn hide(&mut self, entity: Entity, commands: &mut Commands) {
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
                r#"display notification "Run rig --window to return" with title "Rig is still running""#,
            ];
            #[cfg(not(target_os = "macos"))]
            let args = [
                "/usr/bin/notify-send",
                "Rig is still running",
                "Run rig --window to return",
            ];
            let [program, title, message] = args;
            if !without_secrets(&mut std::process::Command::new(program))
                .stdin(std::process::Stdio::null())
                .args([title, message])
                .status()
                .is_ok_and(|s| s.success())
            {
                bevy_log::warn!("Rig is still running. Run rig --window to return.");
            }
        });
    }
}
