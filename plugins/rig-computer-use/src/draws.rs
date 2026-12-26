//! Bevy's renderer in a run whose front is a terminal, for the fox to have a window beside it.
//!
//! With Rig's own window there is a renderer already, and nothing here is done. Where the system shows
//! no windows, such as over SSH, or has no graphics card, Rig runs as it would without the fox.

use bevy::prelude::{DefaultPlugins, PluginGroup};
use bevy::render::RenderPlugin;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::renderer::{
    RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue,
};
use bevy::render::settings::RenderCreation;
use bevy::window::{ExitCondition, WindowPlugin};
use rig_harness::describe::WindowRunner;
use rig_harness::harness_protocol::WINDOW_FLAG;
use rig_harness::prelude::*;
use rig_tui::TuiSurfacePlugin;

use crate::system;

/// Asks for it, before the run's loop is chosen, if the run is a terminal's and the system shows
/// windows.
pub fn offer(app: &mut App) {
    let run = app.world().get_resource::<Invoked>();
    let terminal = run.is_some_and(|run| run.interactive() && !run.args.has_flag(WINDOW_FLAG));
    if terminal && !app.world().contains_resource::<WindowRunner>() && system::shows_windows() {
        app.insert_resource(WindowRunner(install));
    }
}

fn install(app: &mut App) {
    if !app.runs_front(rig_tui::FRONT) {
        return;
    }
    let Some(renderer) = bevy_tasks::block_on(renderer()) else {
        bevy_log::info!("no graphics card, so no fox");
        return;
    };
    let window = WindowPlugin {
        // The terminal is what the person works in, and what ends the run.
        primary_window: None,
        exit_condition: ExitCondition::DontExit,
        close_when_requested: false,
        ..WindowPlugin::default()
    };
    let render = RenderPlugin {
        render_creation: renderer,
        ..RenderPlugin::default()
    };
    let plugins = rig_harness::windowed(DefaultPlugins.set(window).set(render));
    // She is too little to draw for a thread and a world of its own.
    let plugins = plugins.disable::<PipelinedRenderingPlugin>();
    // Her surface is not winit's here, so Rig's own loop goes on.
    #[cfg(target_os = "linux")]
    let plugins = plugins.disable::<bevy::winit::WinitPlugin>();
    app.add_plugins((plugins, TuiSurfacePlugin));
    #[cfg(target_os = "macos")]
    pace::add(app);
}

/// The graphics card, for as little memory and power as it goes. Bevy looks for one itself, but ends
/// Rig where there is none.
pub async fn renderer() -> Option<RenderCreation> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let wanted = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        ..Default::default()
    };
    let adapter = instance.request_adapter(&wanted).await.ok()?;
    let device = wgpu::DeviceDescriptor {
        label: Some("fox"),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        ..Default::default()
    };
    let (device, queue) = adapter.request_device(&device).await.ok()?;
    Some(RenderCreation::manual(
        RenderDevice::from(device),
        RenderQueue::new(queue),
        RenderAdapterInfo::new(adapter.get_info()),
        RenderAdapter::new(adapter),
        RenderInstance::new(instance),
    ))
}

/// Winit's loop, which macOS needs for a window, woken and paced as Rig's own.
#[cfg(target_os = "macos")]
mod pace {
    use bevy::winit::{EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent};
    use rig_harness::host::runner::NextFrame;
    use rig_harness::prelude::*;

    pub fn add(app: &mut App) {
        if let Some(proxy) = app.world().get_resource::<EventLoopProxyWrapper>() {
            let proxy = (**proxy).clone();
            app.insert_resource(Wake::new(move || {
                proxy.send_event(WinitUserEvent::WakeUp).ok();
            }));
        }
        app.add_systems(Last, next_frame.after(OnAppExitSystems));
    }

    fn next_frame(world: &mut World, mut due: Local<NextFrame>) {
        let wait = due.after(world).max(Duration::from_millis(16));
        let mode = UpdateMode::reactive_low_power(wait);
        world.insert_resource(WinitSettings {
            focused_mode: mode,
            unfocused_mode: mode,
        });
    }
}
