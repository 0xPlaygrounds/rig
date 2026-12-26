//! Bevy's renderer in a run whose front is a terminal, for the fox to have a window beside it.
//!
//! With Rig's own window there is a renderer already, and nothing here is done. A thread looks for a
//! desktop and a graphics card while the other plugins are built. Where the system shows no windows,
//! such as over SSH, or has no card that can draw on them, Rig runs as it would without the fox.

use std::sync::Mutex;
use std::sync::mpsc::{Receiver, channel};
use std::thread;
use std::time::{Duration, Instant};

use bevy::app::PanicHandlerPlugin;
use bevy::prelude::{DefaultPlugins, PluginGroup};
use bevy::render::RenderPlugin;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::renderer::{
    RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue,
};
use bevy::render::settings::RenderCreation;
use bevy::window::{ExitCondition, WindowPlugin};
use rig_harness::describe::WindowRunner;
use rig_harness::harness_protocol::{WINDOW_FLAG, env};
use rig_harness::prelude::*;
use rig_tui::TuiSurfacePlugin;

use crate::system;

/// How long Rig waits for the desktop and the graphics card. Only a broken one takes this long: a
/// tenth of a second is usual, half a second the longest seen.
const LIMIT: Duration = Duration::from_secs(2);

/// What the thread that looks for them finds.
#[derive(Resource)]
struct Looks(Mutex<Receiver<Option<RenderCreation>>>);

/// Has a terminal's run look for them, and draw if it finds them.
pub fn offer(app: &mut App) {
    let invoked = app.world().get_resource::<Invoked>();
    let terminal = invoked.is_some_and(|run| {
        run.interactive() && !run.args.has_flag(WINDOW_FLAG) && run.command().is_none()
    });
    let describes = std::env::var_os(env::DESCRIBE).is_some();
    if !terminal || describes || app.world().contains_resource::<WindowRunner>() {
        return;
    }
    let (tell, looks) = channel();
    let look = move || tell.send(bevy_tasks::block_on(renderer())).ok();
    let thread = thread::Builder::new().name("fox-card".to_owned());
    if thread.spawn(look).is_ok() {
        app.insert_resource(Looks(Mutex::new(looks)))
            .insert_resource(WindowRunner(install));
    }
}

fn install(app: &mut App) {
    let looks = app.world_mut().remove_resource::<Looks>();
    if !app.runs_front(rig_tui::FRONT) {
        return;
    }
    let begun = Instant::now();
    let looks = looks.and_then(|looks| looks.0.into_inner().ok());
    let Some(Ok(found)) = looks.map(|looks| looks.recv_timeout(LIMIT)) else {
        bevy_log::warn!("no fox: the desktop or the graphics card does not answer");
        return;
    };
    let Some(renderer) = found else {
        return;
    };
    let waited = begun.elapsed();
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
    let plugins = rig_harness::windowed(DefaultPlugins.set(window).set(render))
        // The terminal view's own restores the terminal.
        .disable::<PanicHandlerPlugin>()
        // She is too little to draw for a thread and a world of its own. On a Mac that thread could also
        // hold the last of her window as Rig ends, and both would wait for ever.
        .disable::<PipelinedRenderingPlugin>();
    // Her surface is not winit's here, so Rig's own loop goes on.
    #[cfg(target_os = "linux")]
    let plugins = plugins.disable::<bevy::winit::WinitPlugin>();
    app.add_plugins((plugins, TuiSurfacePlugin));
    #[cfg(target_os = "macos")]
    pace::add(app);
    let took = begun.elapsed();
    bevy_log::info!("fox: waited {waited:.0?} for the card, ready to draw after {took:.0?}");
}

/// The graphics card, for as little memory and power as it goes, if one can draw on this desktop. Bevy
/// looks for one itself, but ends Rig where there is none.
pub async fn renderer() -> Option<RenderCreation> {
    let begun = Instant::now();
    let Some(shown) = system::canvas() else {
        bevy_log::info!("no fox: no desktop that has a place for her");
        return None;
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let made = begun.elapsed();
    let creation = on(&instance, shown).await;
    if creation.is_none() {
        bevy_log::info!("no fox: no graphics card that can draw her");
    }
    let took = begun.elapsed();
    bevy_log::info!("fox: the desktop and the driver took {made:.0?}, with the card {took:.0?}");
    creation
}

async fn on(instance: &wgpu::Instance, shown: Option<system::Canvas>) -> Option<RenderCreation> {
    let surface = match shown {
        Some(canvas) => Some(instance.create_surface(canvas).ok()?),
        None => None,
    };
    let wanted = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: surface.as_ref(),
        ..Default::default()
    };
    let adapter = instance.request_adapter(&wanted).await.ok()?;
    // Bevy takes it for granted that there is a format.
    if surface.is_some_and(|surface| surface.get_capabilities(&adapter).formats.is_empty()) {
        return None;
    }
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
        RenderInstance::new(instance.clone()),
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
