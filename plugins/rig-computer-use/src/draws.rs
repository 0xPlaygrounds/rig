//! Bevy's renderer in a run whose front is a terminal, for the fox to have a window beside it.
//!
//! With Rig's own window there is a renderer already, and nothing here is done. Rig is there first: a
//! thread then looks for a desktop and a graphics card, and what draws joins the app once it found
//! them. Where the system shows no windows, such as over SSH, or has no card that can draw on them,
//! Rig goes on as it would without the fox.

use std::sync::mpsc::channel;
use std::thread;

use bevy::app::{MainScheduleOrder, PanicHandlerPlugin};
use bevy::ecs::schedule::{Schedules, SingleThreadedExecutor};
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
use rig_harness::host::runner::{finish_plugins, frames};
use rig_harness::prelude::*;
use rig_tui::TuiSurfacePlugin;

use crate::system;

/// Has a terminal's run look for it.
pub fn offer(app: &mut App) {
    let invoked = app.world().get_resource::<Invoked>();
    let terminal = invoked.is_some_and(|run| run.interactive() && !run.args.has_flag(WINDOW_FLAG));
    if terminal && !app.world().contains_resource::<WindowRunner>() {
        app.insert_resource(WindowRunner(|app| {
            if app.runs_front(rig_tui::FRONT) {
                app.set_runner(run);
            }
        }));
    }
}

/// Rig's own loop, and once there is a renderer, the same with it.
fn run(mut app: App) -> AppExit {
    finish_plugins(&mut app);
    let (tell, found) = channel();
    let mut tell = Some(tell);
    let mut card = None;
    let wake = app.world().get_resource::<Wake>().cloned();
    let exit = frames(&mut app, || {
        // Rig's first frame is there.
        if let (Some(tell), Some(wake)) = (tell.take(), wake.clone()) {
            let looks = move || {
                tell.send(bevy_tasks::block_on(renderer())).ok();
                wake.wake();
            };
            thread::Builder::new()
                .name("fox-card".to_owned())
                .spawn(looks)
                .ok();
        }
        card = found.try_recv().ok().flatten();
        card.is_some()
    });
    match (exit, card) {
        (Some(exit), _) => exit,
        (None, Some(card)) => go_on(joined(app, card)),
        (None, None) => AppExit::Success,
    }
}

/// `before`, with what it takes to draw. Bevy takes plugins only before an app runs, so its world goes
/// on in a new app.
fn joined(mut before: App, renderer: RenderCreation) -> App {
    let mut app = App::empty();
    app.main_mut().update_schedule = before.main().update_schedule;
    std::mem::swap(app.world_mut(), before.world_mut());
    app.set_error_handler(rig_harness::error::warn);
    // What was to start has: from here on, these are for what comes now.
    let order = app.world().get_resource::<MainScheduleOrder>();
    let starts = order.map(|order| order.startup_labels.clone());
    let starts = starts.unwrap_or_default();
    if let Some(mut schedules) = app.world_mut().get_resource_mut::<Schedules>() {
        for start in &starts {
            schedules.remove(*start);
        }
    }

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
        // She is too little to draw for a thread and a world of its own.
        .disable::<PipelinedRenderingPlugin>();
    // Her surface is not winit's here, so Rig's own loop goes on.
    #[cfg(target_os = "linux")]
    let plugins = plugins.disable::<bevy::winit::WinitPlugin>();
    app.add_plugins((plugins, TuiSurfacePlugin));
    #[cfg(target_os = "macos")]
    pace::add(&mut app);
    crate::fox(&mut app);
    finish_plugins(&mut app);
    // As Rig runs them all.
    if let Some(mut schedules) = app.world_mut().get_resource_mut::<Schedules>() {
        for (_, schedule) in schedules.iter_mut() {
            schedule.set_executor(SingleThreadedExecutor::new());
        }
    }
    for start in starts {
        app.world_mut().try_run_schedule(start).ok();
    }
    app
}

#[cfg(target_os = "linux")]
fn go_on(mut app: App) -> AppExit {
    frames(&mut app, || false).unwrap_or(AppExit::Success)
}

/// On winit's loop, which macOS needs for a window.
#[cfg(target_os = "macos")]
fn go_on(mut app: App) -> AppExit {
    app.run()
}

/// The graphics card, for as little memory and power as it goes, if one can draw on this desktop. Bevy
/// looks for one itself, but ends Rig where there is none.
pub async fn renderer() -> Option<RenderCreation> {
    let shown = system::canvas().or_else(|| {
        bevy_log::info!("no desktop that has a place for the fox");
        None
    })?;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let creation = on(&instance, shown).await;
    if creation.is_none() {
        bevy_log::info!("no graphics card that can draw the fox");
    }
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

/// Winit's loop, woken and paced as Rig's own.
#[cfg(target_os = "macos")]
mod pace {
    use std::thread;

    use bevy::winit::{EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent};
    use rig_harness::host::runner::{NextFrame, Wakes};
    use rig_harness::prelude::*;

    pub fn add(app: &mut App) {
        // Whatever holds Rig's `Wake` goes on using it.
        let proxy = app.world().get_resource::<EventLoopProxyWrapper>();
        let wakes = app.world().get_resource::<Wakes>().cloned();
        if let (Some(proxy), Some(wakes)) = (proxy, wakes) {
            let proxy = (**proxy).clone();
            let hands_on =
                move || while wakes.wait() && proxy.send_event(WinitUserEvent::WakeUp).is_ok() {};
            thread::Builder::new()
                .name("fox-wake".to_owned())
                .spawn(hands_on)
                .ok();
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
