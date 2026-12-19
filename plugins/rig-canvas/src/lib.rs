//! Rig Canvas — an opt-in native Bevy `0.20.1` windowed front (`rig --canvas`)
//! for the existing Rig coding agent.
//!
//! Renders the real `rig-tui` view directly into `bevy_ratatui 0.14.0`'s
//! windowed backend through `rig-tui`'s graphics-free [`rig_tui::ExternalScreen`]
//! seam, and lets the user hot-swap `main_pane` mid-stream between the terminal
//! transcript and an opaque, clipped Bevy Parley streaming Markdown renderer
//! (`Alt+M`, `F2`, or `/canvas`) without losing drafts, status, completions,
//! pickers, or approvals.

pub mod client;
#[cfg(unix)]
mod control;
pub mod desktop;
pub mod input;
pub mod markdown;
mod report;
pub mod screen;
pub mod selection;
pub mod transcript;
mod voice;

use std::time::Duration;

use bevy::prelude::*;
use bevy::ui::UiSystems;
use bevy::window::{ExitCondition, RequestRedraw as WindowRedraw, WindowPlugin};
use bevy::winit::{EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent};
use bevy_ratatui::WindowedPlugins;
use bevy_ratatui::windowed::{TerminalSystems, WindowedSystems};
use rig_ecs::tasks::Wake;
use rig_harness::prelude::{
    AppCliExt, AppCommandsExt, AppPluginExt, AppSettingsExt, CommandArgs, Flag, Front, Invoked,
};
use rig_tui::{
    RequestRedraw as TuiRedraw, Theme, TuiPlugins, TuiPreUpdateSystems, TuiSystems,
    add_external_view,
};

pub use screen::{CanvasMode, CanvasScreen, LogicalRect, NativePanePlacement};
pub use selection::{CanvasSelection, Select, SelectionKey};

/// The Canvas front's name and CLI option (`rig --canvas`).
pub const FRONT: &str = "canvas";

/// Optional CLI flag to start directly with the native Markdown transcript active.
pub const FLAG_NATIVE: &str = "canvas-native";

/// The Rig Canvas plugin (`rig --canvas`).
#[derive(Default)]
pub struct CanvasPlugin;

impl Plugin for CanvasPlugin {
    fn build(&self, app: &mut App) {
        // Ensure the real TUI view/widgets exist once; when Canvas owns the
        // front, `TuiViewPlugin::finish` skips opening a TTY.
        app.ensure_plugin(TuiPlugins);
        #[cfg(unix)]
        control::declare(app);

        app.add_setting::<client::ops::Bindings>("canvas_keys")
            .init_resource::<CanvasMode>()
            .init_resource::<CanvasSelection>()
            .init_resource::<NativePanePlacement>()
            .init_resource::<screen::CanvasFitted>()
            .init_resource::<input::CanvasInputState>()
            .init_resource::<transcript::CanvasImageCache>()
            .init_resource::<transcript::NativeTranscriptState>()
            .add_front(
                Front::new(FRONT)
                    .on_flag(FRONT, "Open Native Rig: a window onto live Rig sessions")
                    .sessionless()
                    .shows_pickers(),
            )
            .add_flag(Flag::new(
                FLAG_NATIVE,
                "Start Rig Canvas with the native Markdown transcript active",
            ))
            .add_command(
                "canvas",
                "Switch transcript renderer: /canvas [native|tui]",
                canvas_command,
            )
            .add_observer(selection::apply_select)
            .add_observer(transcript::on_toggle_collapsible)
            .add_observer(transcript::on_copy_source);

        // `Invoked` is absent during `rig build`'s `DESCRIBE` pass, so no OS
        // window or GPU resources are initialized during build metadata inspection.
        let invoked = app.world().get_resource::<Invoked>();
        let active = invoked.is_some_and(|invoked| invoked.flag(FRONT));
        if !active {
            return;
        }
        if invoked.is_some_and(|invoked| invoked.flag(FLAG_NATIVE)) {
            app.insert_resource(CanvasMode::Native);
        }

        rig_basics::reload::front_reload(app);
        let window = WindowPlugin {
            primary_window: Some(Window {
                title: "rig canvas".to_owned(),
                ..default()
            }),
            exit_condition: ExitCondition::OnPrimaryClosed,
            ..default()
        };
        let mode = UpdateMode::reactive_low_power(Duration::from_secs(1));

        app.add_plugins((
            rig_harness::windowed(DefaultPlugins.set(window)),
            WindowedPlugins,
        ))
        .insert_resource(WinitSettings {
            focused_mode: mode,
            unfocused_mode: mode,
        });
    }

    fn finish(&self, app: &mut App) {
        #[cfg(unix)]
        if app.runs_front(control::FRONT) {
            app.add_systems(Startup, control::send);
            return;
        }
        if !app.runs_front(FRONT) {
            return;
        }

        // Explicit dark theme (never probe stdio with `Theme::of_terminal()`).
        app.insert_resource(Theme::on((20, 22, 28), true));

        // Wire the real `rig-tui` view directly to `WindowedContext`.
        add_external_view::<CanvasScreen>(app);

        // Connect Rig's async `Wake` to winit so streaming tokens and tool
        // completions wake the sleeping reactive loop immediately.
        if let Some(proxy) = app.world().get_resource::<EventLoopProxyWrapper>() {
            let proxy = (**proxy).clone();
            app.insert_resource(Wake::new(move || {
                proxy.send_event(WinitUserEvent::WakeUp).ok();
            }));
        }

        client::plugin::install(app);
        let bindings = app.world().resource::<client::ops::Bindings>().clone();
        app.world_mut()
            .resource_mut::<client::plugin::ClientUi>()
            .keys
            .bindings = bindings;
        desktop::install(app);
        voice::install(app);
        #[cfg(unix)]
        if std::env::var_os("RIG_CANVAS_CONTROL").as_deref() == Some(std::ffi::OsStr::new("1"))
            && let Err(error) = control::install(app)
        {
            app.refuse_run(format!("RIG_CANVAS_CONTROL: {error}"));
        }
        report::install(app);
        // Only the native front opts in, never the owner or a headless tool.
        if !rig_harness::harness_protocol::handoff::expected()
            && std::env::var_os("RIG_VOICE_HANDS_FREE").as_deref()
                == Some(std::ffi::OsStr::new("1"))
        {
            app.add_systems(Startup, voice::hands_free_start);
        }

        app.add_systems(
            Startup,
            (spawn_camera, transcript::setup_native_overlay).chain(),
        )
        .add_systems(
            PreUpdate,
            (screen::track_window_fit, input::translate_window_input)
                .chain()
                .after(WindowedSystems)
                .before(TuiPreUpdateSystems::RunKeys),
        )
        .configure_sets(PostUpdate, TuiSystems::Render.before(TerminalSystems::Sync))
        .add_systems(
            PostUpdate,
            (
                screen::update_native_placement,
                transcript::sync_overlay_layout,
                transcript::sync_header,
                transcript::sync_native_transcript,
                transcript::apply_native_scroll,
            )
                .chain()
                .after(TerminalSystems::Sync)
                .before(UiSystems::Prepare),
        )
        .add_systems(Last, input::bridge_clipboard_copy);
    }
}

fn spawn_camera(mut commands: Commands) {
    commands.spawn((Name::new("canvas:camera"), Camera2d));
}

fn canvas_command(
    In(args): In<CommandArgs>,
    mut mode: ResMut<CanvasMode>,
    mut selection: ResMut<CanvasSelection>,
    mut tui_redraw: MessageWriter<TuiRedraw>,
    mut win_redraw: MessageWriter<WindowRedraw>,
) {
    let arg = args.args.trim().to_ascii_lowercase();
    let next = match arg.as_str() {
        "" | "toggle" => mode.toggled(),
        "native" | "md" | "markdown" => CanvasMode::Native,
        "tui" | "term" | "terminal" => CanvasMode::Terminal,
        _ => {
            selection.hint = Some("Usage: /canvas [native|tui]".to_owned());
            return;
        }
    };
    *mode = next;
    selection.hint = Some(format!("Renderer: {}", next.label()));
    tui_redraw.write(TuiRedraw);
    win_redraw.write(WindowRedraw);
}

#[cfg(test)]
mod tests;
