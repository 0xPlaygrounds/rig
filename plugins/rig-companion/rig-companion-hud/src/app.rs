//! The Bevy app on a native layer surface: `LayerShellBridgePlugin` stands
//! where `WinitPlugin` would, and `run` is its event loop.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Instant;

use bevy::app::{PluginsState, TerminalCtrlCHandlerPlugin};
use bevy::input::ButtonState;
use bevy::input::mouse::MouseButtonInput;
use bevy::log::{Level, LogPlugin};
use bevy::math::DVec2;
use bevy::prelude::*;
use bevy::render::render_resource::PipelineCache;
use bevy::render::settings::{Backends, MemoryHints, WgpuSettings, WgpuSettingsPriority};
use bevy::render::view::ExtractedWindow;
use bevy::render::{RenderApp, RenderPlugin};
use bevy::window::{
    CompositeAlphaMode, CursorEntered, CursorLeft, CursorMoved, ExitCondition, PresentMode,
    PrimaryWindow, RawHandleWrapper, RawHandleWrapperHolder, WindowResized,
    WindowScaleFactorChanged, WindowWrapper,
};
use rig_companion_proto::PROTOCOL_VERSION;
use rig_companion_proto::hud::{HitKind, HudToPlugin, Metrics, PluginToHud};
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as CursorShape;

use crate::demo::Demo;
use crate::ipc::{Link, Wake, hard_exit, now_ms};
use crate::model::{Hud, Motion};
use crate::render::{Drawn, HudRenderPlugin, Warm};
use crate::wl::{Event, Wayland};
use crate::{capabilities, exit};

/// Longest nap of the loop when nothing is due.
const IDLE_POLL_MS: u64 = 250;
/// Frame callbacks arrive a little early or late; do not skip a beat for it.
const SLACK: f64 = 0.0015;

/// Who the HUD talks to.
pub enum Peer {
    Plugin(Link),
    Demo(Demo),
}

/// The exit code a panic turns into: 7 until the renderer is up, then 1.
static PANIC_CODE: AtomicI32 = AtomicI32::new(exit::INTERNAL);

pub fn exit_on_panic() {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        hard_exit(PANIC_CODE.load(Ordering::Relaxed));
    }));
}

/// Gives the primary window a `zwlr_layer_surface_v1` before `RenderPlugin`
/// looks for a surface to choose its adapter by.
struct LayerShellBridgePlugin;

impl Plugin for LayerShellBridgePlugin {
    fn build(&self, app: &mut App) {
        let world = app.world_mut();
        let wl = world.non_send_mut::<Wayland>();
        let (size, scale) = (wl.buffer_size(), wl.scale());
        let handle = wl.handle().and_then(|h| RawHandleWrapper::new(&WindowWrapper::new(h)).ok());
        let Some(handle) = handle else {
            eprintln!("rig-companion-hud: the overlay surface has no native handle");
            hard_exit(exit::RENDERER);
        };
        let mut windows = world
            .query_filtered::<(Entity, &mut Window, &RawHandleWrapperHolder), With<PrimaryWindow>>();
        let Ok((entity, mut window, holder)) = windows.single_mut(world) else { return };
        window.resolution.set_scale_factor_override(Some(scale));
        window.resolution.set_physical_resolution(size.0, size.1);
        if let Ok(mut slot) = holder.0.lock() {
            *slot = Some(handle.clone());
        }
        world.entity_mut(entity).insert(handle);
    }
}

pub fn build(wl: Wayland, demo: bool) -> App {
    PANIC_CODE.store(exit::RENDERER, Ordering::Relaxed);
    let software = !wl.support.dmabuf;
    if software && std::env::var_os("VK_LOADER_DRIVERS_SELECT").is_none() {
        // Only a software device can present here, so do not make the loader
        // open every GPU driver on the machine first.
        // SAFETY: no other thread of ours touches the environment.
        unsafe { std::env::set_var("VK_LOADER_DRIVERS_SELECT", "*lvp*") };
    }
    let window = Window {
        title: "rig-companion".into(),
        name: Some("rig-companion".into()),
        transparent: true,
        decorations: false,
        composite_alpha_mode: CompositeAlphaMode::PreMultiplied,
        present_mode: PresentMode::Fifo,
        ..default()
    };
    let gpu = WgpuSettings {
        backends: Some(Backends::VULKAN),
        // Web-level limits are plenty for quads and text, and are the ones
        // every driver here agrees on, lavapipe included.
        priority: WgpuSettingsPriority::WebGPU,
        force_fallback_adapter: software,
        memory_hints: MemoryHints::MemoryUsage,
        ..default()
    };
    let mut hud = Hud::new(now_ms());
    hud.always_stoppable = demo;
    hud.set_outputs(&wl.output(), wl.size(), &wl.outputs());

    let mut app = App::new();
    app.insert_resource(ClearColor(Color::NONE)).insert_resource(hud).insert_non_send(wl);
    app.add_plugins(
        // `WinitPlugin` and `PipelinedRenderingPlugin` are not even compiled
        // in: rendering has to happen on this thread, inside `update`, for
        // `stage_frame` to share a commit with the pixels.
        DefaultPlugins
            .build()
            .disable::<TerminalCtrlCHandlerPlugin>()
            .set(LogPlugin { level: Level::WARN, filter: "warn,bevy_render::renderer=error".into(), ..default() })
            .set(WindowPlugin {
                primary_window: Some(window),
                exit_condition: ExitCondition::DontExit,
                close_when_requested: false,
                ..default()
            })
            .set(RenderPlugin {
                render_creation: gpu.into(),
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .add_before::<RenderPlugin>(LayerShellBridgePlugin),
    )
    .add_plugins(HudRenderPlugin);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    PANIC_CODE.store(exit::INTERNAL, Ordering::Relaxed);
    app
}

/// Work time of recent frames: simulation, layout, encoding and present, but
/// not the wait for the next one.
#[derive(Default)]
struct FrameTimes {
    recent: VecDeque<u32>,
    frames: u64,
}

impl FrameTimes {
    fn record(&mut self, us: u32) {
        self.frames += 1;
        if self.recent.len() == 1024 {
            self.recent.pop_front();
        }
        self.recent.push_back(us);
    }

    fn report(&self, started: Instant) -> Metrics {
        let mut sorted: Vec<u32> = self.recent.iter().copied().collect();
        sorted.sort_unstable();
        let at = |q: f64| {
            let last = sorted.len().saturating_sub(1);
            sorted.get((last as f64 * q).round() as usize).copied().unwrap_or(0)
        };
        Metrics {
            frames: self.frames,
            frame_p50_us: at(0.50),
            frame_p99_us: at(0.99),
            rss_kib: rss_kib(),
            uptime_ms: started.elapsed().as_millis() as u64,
        }
    }
}

fn rss_kib() -> u64 {
    // SAFETY: plain sysconf query.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |pages| pages * page / 1024)
}

struct Runner {
    app: App,
    window: Entity,
    peer: Peer,
    wake: Arc<Wake>,
    started: Instant,
    times: FrameTimes,
    last_frame: Instant,
    /// Ready is owed until the first complete picture is on screen.
    ready_after: Option<u64>,
    ready: bool,
    /// The surface size and scale the window was last told about.
    shape: ((u32, u32), f32),
    reopen_at: Instant,
}

/// Runs until told to stop; never returns.
pub fn run(mut app: App, peer: Peer, wake: Arc<Wake>, started: Instant) -> ! {
    let mut q = app.world_mut().query_filtered::<Entity, With<PrimaryWindow>>();
    let Ok(window) = q.single(app.world()) else { hard_exit(exit::INTERNAL) };
    let mut r = Runner {
        app,
        window,
        peer,
        wake,
        started,
        times: FrameTimes::default(),
        last_frame: Instant::now(),
        ready_after: None,
        ready: false,
        shape: ((0, 0), 0.0),
        reopen_at: Instant::now(),
    };
    loop {
        r.turn();
    }
}

impl Runner {
    fn hud(&mut self) -> Mut<'_, Hud> {
        self.app.world_mut().resource_mut::<Hud>()
    }

    fn wl(&mut self) -> Mut<'_, Wayland> {
        self.app.world_mut().non_send_mut::<Wayland>()
    }

    /// Seconds until the next frame should start; `None` while it may not.
    fn due_in(&mut self) -> Option<f64> {
        let wl = self.wl();
        if wl.frame_pending() || !wl.is_open() {
            return None;
        }
        let warm = self.app.world().resource::<Warm>().0;
        let interval = if warm { self.hud().frame_interval() } else { 0.0 };
        interval
            .is_finite()
            .then(|| interval - SLACK - self.last_frame.elapsed().as_secs_f64())
    }

    fn turn(&mut self) {
        let mut wait = self.due_in().map_or(IDLE_POLL_MS, |s| (s.max(0.0) * 1000.0).ceil() as u64);
        if let Some(d) = self.hud().next_deadline_ms() {
            wait = wait.min(d);
        }
        let wake = self.wake.clone();
        let pumped = self.wl().pump(&[wake.fd()], wait.min(IDLE_POLL_MS) as i32);
        if let Some(code) = wake.quitting() {
            hard_exit(code);
        }
        if let Err(e) = pumped {
            eprintln!("rig-companion-hud: {e}");
            hard_exit(exit::NO_DISPLAY);
        }
        wake.clear();

        self.hud().poll(now_ms());
        if !self.wl().is_open() && self.app.world().get::<RawHandleWrapper>(self.window).is_some() {
            self.close_surface();
        }
        // Messages first: a cancelled review must not win against a click
        // that arrived in the same instant.
        self.take_messages();
        self.take_input();
        self.follow_outputs();
        // Ready is a capability handshake, not proof of presentation. Even
        // the very first frame callback can stall on a sleeping output.
        if !self.ready && self.started.elapsed().as_secs_f32() > 3.0 {
            self.announce();
        }
        self.answer();

        if self.due_in().is_some_and(|s| s <= 0.0) {
            self.frame();
            self.answer();
        }
    }

    fn take_messages(&mut self) {
        let hud = self.app.world_mut().resource_mut::<Hud>().into_inner();
        match &mut self.peer {
            Peer::Demo(demo) => demo.play(hud),
            Peer::Plugin(link) => {
                for frame in link.drain() {
                    if let PluginToHud::QueryMetrics { req } = frame.msg {
                        let metrics = self.times.report(self.started);
                        link.send(HudToPlugin::HudMetrics { req, metrics });
                    }
                    hud.apply(frame.seq, frame.msg);
                }
            }
        }
    }

    fn answer(&mut self) {
        let out = self.hud().take_out();
        match &mut self.peer {
            Peer::Plugin(link) => out.into_iter().for_each(|m| link.send(m)),
            Peer::Demo(demo) => demo.hear(out),
        }
    }

    /// Feed input to the model at once, frame or no frame, and mirror it into
    /// Bevy's own messages so ordinary Bevy systems see a normal window.
    fn take_input(&mut self) {
        let events = self.wl().take_events();
        let window = self.window;
        for ev in events {
            if let Event::Presented { frame, .. } = ev
                && self.ready_after.is_some_and(|f| frame >= f)
            {
                self.announce();
            }
            let world = self.app.world_mut();
            let before = world.get::<Window>(window).and_then(|w| w.cursor_position());
            match ev {
                Event::Motion { x, y } => {
                    let position = Vec2::new(x, y);
                    if before.is_none() {
                        world.write_message(CursorEntered { window });
                    }
                    let delta = before.map(|b| position - b);
                    world.write_message(CursorMoved { window, position, delta });
                    if let Some(mut w) = world.get_mut::<Window>(window) {
                        let scale = w.resolution.scale_factor();
                        let p: DVec2 = (position * scale).as_dvec2();
                        w.bypass_change_detection().set_physical_cursor_position(Some(p));
                    }
                }
                Event::Down { .. } | Event::Up { .. } => {
                    let state = if matches!(ev, Event::Down { .. }) {
                        ButtonState::Pressed
                    } else {
                        ButtonState::Released
                    };
                    world.write_message(MouseButtonInput { button: MouseButton::Left, state, window });
                }
                Event::Leave => {
                    world.write_message(CursorLeft { window });
                    if let Some(mut w) = world.get_mut::<Window>(window) {
                        w.bypass_change_detection().set_physical_cursor_position(None);
                    }
                }
                Event::Presented { .. } | Event::Unmapped { .. } => {}
            }
            world.resource_mut::<Hud>().event(ev);
        }
        let hud = self.hud();
        let shape = match (hud.body.motion, hud.hovered()) {
            (Motion::Drag { .. }, _) => CursorShape::Grabbing,
            (_, Some(HitKind::Companion)) => CursorShape::Grab,
            (_, Some(_)) => CursorShape::Pointer,
            _ => CursorShape::Default,
        };
        self.wl().set_cursor(shape);
    }

    fn announce(&mut self) {
        self.ready_after = None;
        self.ready = true;
        let capabilities = capabilities(self.wl().support);
        if let Peer::Plugin(link) = &self.peer {
            link.send(HudToPlugin::Ready {
                protocol_version: PROTOCOL_VERSION,
                backend: "bevy-0.20.1/zwlr_layer_shell_v1".into(),
                capabilities,
            });
        }
    }

    /// React to resizes, scale changes, lost outputs and trips to another one.
    fn follow_outputs(&mut self) {
        if self.hud().stay_unmapped() {
            if self.wl().is_open() && let Some(frame) = self.hud().unmapping() {
                self.close_surface();
                self.wl().sync_unmap(frame);
            }
            return;
        }
        let want = self.hud().want_output.clone();
        let known = |wl: &Wayland, name: &String| wl.outputs().iter().any(|o| o.name == *name);
        let want = want.filter(|name| known(&self.wl(), name));
        let lost = !self.wl().is_open();
        if (want.is_some() || lost) && Instant::now() >= self.reopen_at && self.wl().has_outputs() {
            let previous = self.hud().screen_name.clone();
            self.move_surface(want.as_deref().or(Some(&previous)));
        }
        let changed = self.wl().take_outputs_changed();
        let shape = (self.wl().buffer_size(), self.wl().scale());
        if !self.wl().is_open() || (!changed && shape == self.shape) {
            return;
        }
        let (current, size, all) = {
            let wl = self.wl();
            (wl.output(), wl.size(), wl.outputs())
        };
        self.hud().set_outputs(&current, size, &all);
        if shape == self.shape {
            return;
        }
        self.shape = shape;
        let window = self.window;
        let world = self.app.world_mut();
        let Some(mut w) = world.get_mut::<Window>(window) else { return };
        w.resolution.set_scale_factor_override(Some(shape.1));
        w.resolution.set_physical_resolution(shape.0.0, shape.0.1);
        let (width, height) = (w.resolution.width(), w.resolution.height());
        world.write_message(WindowScaleFactorChanged { window, scale_factor: f64::from(shape.1) });
        world.write_message(WindowResized { window, width, height });
    }

    fn close_surface(&mut self) {
        self.app.world_mut().entity_mut(self.window).remove::<RawHandleWrapper>();
        // This update extracts the removal and tears the swapchain down.
        self.app.update();
        self.wl().close();
        self.ready_after = None;
        self.hud().surface_lost();
    }

    /// A layer surface cannot change outputs, so build a new one. Bevy drops
    /// the swapchain when the raw handle goes and makes another when it returns.
    fn move_surface(&mut self, output: Option<&str>) {
        if self.wl().is_open() {
            self.close_surface();
        }
        if let Err((_, why)) = self.wl().open(output) {
            // An output can vanish mid-way. Try again in a moment.
            eprintln!("rig-companion-hud: {why}");
            self.reopen_at = Instant::now() + std::time::Duration::from_millis(500);
            return;
        }
        let handle = self.wl().handle();
        if let Some(h) = handle.and_then(|h| RawHandleWrapper::new(&WindowWrapper::new(h)).ok()) {
            self.app.world_mut().entity_mut(self.window).insert(h);
        }
        self.hud().want_output = None;
        self.shape = ((0, 0), 0.0);
    }

    fn frame(&mut self) {
        let began = Instant::now();
        let dt = (began - self.last_frame).as_secs_f32();
        self.last_frame = began;
        self.hud().step(dt);
        self.app.update();

        let render = self.app.sub_app_mut(RenderApp).world_mut();
        // The view stays when a swapchain image was acquired; the texture goes
        // when it was presented.
        let presented = render.query::<&ExtractedWindow>().iter(render).any(|w| {
            w.swap_chain_texture_view.is_some() && w.swap_chain_texture.is_none()
        });
        let compiled = render.resource::<PipelineCache>().waiting_pipelines().next().is_none();
        if !presented {
            self.wl().unstage_frame();
            return;
        }
        let was_warm = std::mem::replace(
            &mut self.app.world_mut().resource_mut::<Warm>().0,
            compiled && self.times.frames >= 1,
        );
        let hits = std::mem::take(&mut self.app.world_mut().resource_mut::<Drawn>().0);
        let mut hud = self.hud();
        let (frame, origin) = (hud.frame, hud.screen.min);
        hud.committed(hits, origin);
        self.wl().flush();
        self.times.record(began.elapsed().as_micros() as u32);

        if was_warm && !self.ready && self.ready_after.is_none() {
            self.ready_after = Some(frame);
        }
    }
}
