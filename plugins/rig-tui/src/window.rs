//! Native device for the shared TUI. Install the runner only after front selection.

use std::time::Duration;
#[cfg(target_os = "linux")]
use std::time::Instant;

use bevy::app::{PluginGroup, PluginGroupBuilder};
use bevy::asset::Assets;
use bevy::camera::RenderTarget;
use bevy::color::Alpha;
use bevy::input::InputSystems as BevyInputSystems;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::math::DVec2;
use bevy::prelude::{
    AlignSelf, CalculatedClip, Camera, Camera2d, ClearColor, ComputedNode, DefaultPlugins,
    ImageNode, InheritedVisibility, JustifySelf, Node, NodeImageMode, PositionType, UVec2,
    UiGlobalTransform, UiScale, Val, Vec2, Window, px,
};
#[cfg(target_os = "macos")]
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::{
    RenderPlugin,
    settings::{RenderCreation, WgpuSettings, WgpuSettingsPriority},
};
use bevy::text::Font;
use bevy::ui::UiSystems;
use bevy::window::{
    ExitCondition, PresentMode, PrimaryWindow, RawHandleWrapper, WindowCloseRequested, WindowRef,
    WindowTheme,
};
#[cfg(target_os = "linux")]
use bevy::window::{Monitor, OnMonitor};
use bevy::winit::{
    EventLoopProxyWrapper, RawWinitWindowEvent, UpdateMode, WINIT_WINDOWS, WinitSettings,
    WinitUserEvent, converters,
};
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::query::QueryData;
use bevy_terminal_ratatui::prelude::{
    FontFaces, FontSource, GridSize, RatatuiPlugin, RatatuiTerminal, TerminalRenderConfig,
    TerminalSystems, TerminalTexture,
};
use crossterm::event::{
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::layout::Size;
use rig_ecs::tasks::Wake;
use rig_harness::{
    harness_protocol::WINDOW_FLAG,
    prelude::{AppCliExt, Exit, ExitReason, Front, Invoked},
};
use winit::event::{Ime, MouseButton as Button, MouseScrollDelta, WindowEvent};

use crate::surface::{Shipped, TuiSurfacePlugin};
use crate::{CopyToClipboard, KeyInput, PendingInput, TuiSystems, WindowPlugin, input};

#[cfg(target_os = "macos")]
mod quit;
#[cfg(unix)]
mod resident;

impl WindowPlugin {
    /// Returns a marker bundle that hosts the graphical terminal surface inside
    /// any Bevy UI container [`Node`].
    ///
    /// Spawn this on a UI container node (for example beside a sidebar or top
    /// bar) to mount, fit, clip, and position the terminal grid inside that
    /// node's content box instead of the whole camera viewport. When no slot
    /// entity exists, the terminal stays centered full screen.
    pub fn surface_slot() -> impl Bundle {
        TerminalSlot
    }
}

/// Marker on the primary window's [`RatatuiTerminal`] entity.
#[derive(Component, Default)]
pub(crate) struct WindowScreen {
    fitted: bool,
}

/// Marker on the UI node that presents the terminal texture.
#[derive(Component)]
struct TerminalView;

/// Marker on an optional external Bevy UI container hosting [`TerminalView`].
#[derive(Component, Default)]
struct TerminalSlot;

/// Per-frame `PreUpdate` ordering for fitting and reading the graphical window.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum WindowSystems {
    Fit,
    Read,
}

/// The graphical front is installed, even while its window is closed.
#[derive(Resource)]
pub struct WindowFront;

/// The native window displaying Rig's terminal view.
#[derive(Component)]
pub struct RigWindow;

fn main_window(window: Window) -> impl Bundle {
    (
        window,
        RigWindow,
        PrimaryWindow,
        bevy::window::RawHandleWrapperHolder(Default::default()),
    )
}

impl Plugin for WindowPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(unix)]
        app.insert_resource(rig_harness::describe::ResidentWindow);
        app.add_front(
            Front::new(crate::FRONT)
                .on_flag(WINDOW_FLAG, "Show the terminal view in a window")
                .shows_pickers(),
        );
        if !app
            .world()
            .get_resource::<Invoked>()
            .is_some_and(|run| run.interactive() && run.args.has_flag(WINDOW_FLAG))
        {
            return;
        }
        app.insert_resource(rig_harness::describe::WindowRunner(install));
    }
}

/// Bevy's plugins for windows in Rig, drawn by `render`: its own window `primary`, or none. Closing one
/// does not end Rig.
pub fn window_plugins(primary: Option<Window>, render: RenderCreation) -> PluginGroupBuilder {
    let window = bevy::window::WindowPlugin {
        primary_window: primary,
        exit_condition: ExitCondition::DontExit,
        close_when_requested: false,
        ..Default::default()
    };
    let render = RenderPlugin {
        render_creation: render,
        ..Default::default()
    };
    let plugins = rig_harness::windowed(DefaultPlugins.set(window).set(render));
    // On a Mac Rig does not always end while a thread of its own draws: each may wait for the other.
    #[cfg(target_os = "macos")]
    let plugins = plugins.disable::<PipelinedRenderingPlugin>();
    plugins
}

/// Has winit's loop woken and paced as Rig's own, once [`window_plugins`] are added with winit's.
pub fn follow_winit(app: &mut App) {
    if let Some(proxy) = app.world().get_resource::<EventLoopProxyWrapper>() {
        let proxy = (**proxy).clone();
        app.insert_resource(Wake::new(move || {
            proxy.send_event(WinitUserEvent::WakeUp).ok();
        }));
    }
    app.add_systems(Last, next_frame.after(bevy_app::OnAppExitSystems));
}

fn install(app: &mut App) {
    if !app.runs_front(crate::FRONT) {
        return;
    }
    if app.is_plugin_added::<bevy::winit::WinitPlugin>() {
        app.refuse_run(
            "--window cannot share the event loop with another window plugin; use --terminal"
                .into(),
        );
        return;
    }
    let window = Window {
        title: "rig".into(),
        // Else a Mac shows it white until the first frame.
        window_theme: cfg!(target_os = "macos").then_some(WindowTheme::Dark),
        // A Wayland compositor asks for no pictures of a window out of sight, and waiting to be
        // asked stops the whole app, its agents too.
        present_mode: if cfg!(target_os = "linux") {
            PresentMode::Mailbox
        } else {
            PresentMode::default()
        },
        ..Default::default()
    };
    // The grid needs only WebGPU features. Requesting every advertised
    // Vulkan extension can fail at device creation on software adapters.
    let render = WgpuSettings {
        priority: WgpuSettingsPriority::WebGPU,
        ..Default::default()
    };
    #[cfg(unix)]
    let primary = match resident::install(app, window) {
        Ok(primary) => primary,
        Err(e) => {
            app.refuse_run(format!("window holder: {e}"));
            return;
        }
    };
    #[cfg(not(unix))]
    let primary = Some(window);
    if let Some(window) = primary {
        app.world_mut().spawn(main_window(window));
    }
    app.insert_resource(WindowFront)
        .add_plugins(window_plugins(None, render.into()))
        .add_systems(Startup, warm_up_highlight)
        .add_systems(Update, (compose, closed))
        .configure_sets(
            PreUpdate,
            (
                WindowSystems::Fit
                    .after(BevyInputSystems)
                    .before(WindowSystems::Read),
                WindowSystems::Read.before(input::run_keys),
            ),
        )
        .add_systems(PreUpdate, read.in_set(WindowSystems::Read))
        .configure_sets(
            PostUpdate,
            (
                TuiSystems::Layout.run_if(crate::terminal::has_screen),
                TuiSystems::Fit.run_if(crate::terminal::has_screen),
                TuiSystems::Render.before(TerminalSystems::Sync),
            ),
        )
        .add_systems(Last, copy.after(bevy_app::OnAppExitSystems));
    #[cfg(target_os = "linux")]
    app.add_systems(First, pace);
    #[cfg(target_os = "macos")]
    quit::add(app);
    follow_winit(app);
    add_surface_systems(app);
}

/// Registers the Bevy terminal surface, layout fitting, presentation, and IME
/// caret tracking systems. Shared between [`WindowPlugin`] and headless UI tests.
fn add_surface_systems(app: &mut App) {
    app.add_plugins((RatatuiPlugin, TuiSurfacePlugin))
        .add_systems(Startup, setup_surface)
        .add_systems(
            PreUpdate,
            (attach_surface, fit).chain().in_set(WindowSystems::Fit),
        )
        .add_systems(
            PostUpdate,
            (
                (attach_surface, present)
                    .chain()
                    .after(TerminalSystems::Sync)
                    .before(UiSystems::Content),
                sync_ime.after(UiSystems::PostLayout),
            ),
        );
}

/// Has input methods write to the window. Bevy takes that only from a window that is there already.
fn compose(mut windows: Query<&mut Window, (With<RigWindow>, Added<RawHandleWrapper>)>) {
    for mut window in &mut windows {
        window.ime_enabled = true;
    }
}

fn closed(
    mut asked: MessageReader<WindowCloseRequested>,
    own: Query<Entity, With<RigWindow>>,
    #[cfg(unix)] resident: Option<ResMut<resident::Resident>>,
    #[cfg(unix)] home: Res<rig_harness::prelude::RigHome>,
    mut commands: Commands,
) {
    if let Some(close) = asked
        .read()
        .filter(|asked| own.contains(asked.window))
        .last()
    {
        #[cfg(unix)]
        if let Some(mut resident) = resident {
            return resident.close(close.window, &home, &mut commands);
        }
        commands.trigger(Exit(ExitReason::Quit));
    }
}

fn warm_up_highlight() {
    crate::highlight::warm_up(std::thread::Builder::new());
}

/// JetBrains Mono, so the window has real bold and italics on every machine.
/// The system's fonts supply what it lacks.
pub(crate) fn shipped_font(fonts: &mut Assets<Font>) -> FontFaces {
    let mut add = |bytes: &[u8]| FontSource::from(fonts.add(Font::from_bytes(bytes.to_vec())));
    FontFaces {
        bold: Some(add(include_bytes!("../fonts/JetBrainsMono-Bold.ttf"))),
        italic: Some(add(include_bytes!("../fonts/JetBrainsMono-Italic.ttf"))),
        bold_italic: Some(add(include_bytes!("../fonts/JetBrainsMono-BoldItalic.ttf"))),
        ..FontFaces::regular(add(include_bytes!("../fonts/JetBrainsMono-Regular.ttf")))
    }
}

/// How Rig draws text in a window of its own: xterm's colors, but for its
/// blue, which is too dark to read on a dark background.
pub fn render_config() -> TerminalRenderConfig {
    let mut config = TerminalRenderConfig::default();
    config.theme.ansi[4] = bevy::color::Color::srgb_u8(100, 140, 255);
    config
}

/// Spawns the window's camera, terminal entity, and presentation UI node.
fn setup_surface(mut commands: Commands, mut fonts: ResMut<Assets<Font>>) {
    let shipped = Shipped(shipped_font(&mut fonts));
    commands.insert_resource(shipped.clone());
    let config = TerminalRenderConfig {
        font: shipped.0,
        ..render_config()
    };
    commands.insert_resource(ClearColor(config.theme.background));
    commands.spawn(Camera2d);
    commands.spawn((
        WindowScreen { fitted: false },
        RatatuiTerminal::new(80, 24),
        config,
    ));
    spawn_view(&mut commands);
}

fn spawn_view(commands: &mut Commands) {
    commands.spawn((
        TerminalView,
        ImageNode {
            image_mode: NodeImageMode::Stretch,
            ..Default::default()
        },
        Node {
            justify_self: JustifySelf::Center,
            align_self: AlignSelf::Center,
            ..Default::default()
        },
    ));
}

/// Logical bounds of a rendered terminal grid inside the window.
///
/// Coordinates are in logical window pixels from the window's top-left corner,
/// so a non-zero `origin` places the grid anywhere inside the window (centered,
/// inset behind chrome, or offset inside a camera viewport or UI container).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GridRect {
    /// Top-left corner of the grid in logical window pixels.
    pub(crate) origin: Vec2,
    /// Logical width and height of the grid in pixels.
    pub(crate) size: Vec2,
    /// Dimensions of the grid in terminal cells.
    pub(crate) grid: Size,
}

impl GridRect {
    /// Creates a grid rectangle at `origin` with logical extent `size` and cell
    /// dimensions `grid`.
    #[cfg(test)]
    pub(crate) const fn new(origin: Vec2, size: Vec2, grid: Size) -> Self {
        Self { origin, size, grid }
    }

    /// Builds logical grid bounds from physical window-space `[phys_min, phys_max]`
    /// corners and the window's scale factor.
    pub(crate) fn from_physical_bounds(
        phys_min: Vec2,
        phys_max: Vec2,
        scale_factor: f32,
        grid: Size,
    ) -> Option<Self> {
        if !scale_factor.is_finite() || scale_factor <= 0.0 {
            return None;
        }
        let phys_size = phys_max - phys_min;
        if !phys_min.is_finite() || !phys_size.is_finite() || !phys_size.cmpgt(Vec2::ZERO).all() {
            return None;
        }
        Some(Self {
            origin: phys_min / scale_factor,
            size: phys_size / scale_factor,
            grid,
        })
    }

    /// Whether `point` (in logical window pixels) lies inside `[origin, origin + size)`.
    pub(crate) fn contains(&self, point: Vec2) -> bool {
        if !self.origin.is_finite()
            || !self.size.is_finite()
            || !self.size.cmpgt(Vec2::ZERO).all()
            || !point.is_finite()
        {
            return false;
        }
        let local = point - self.origin;
        local.cmpge(Vec2::ZERO).all() && local.cmplt(self.size).all()
    }

    /// Maps a logical window point to its `(column, row)` cell, or `None` if
    /// outside the grid or if either grid dimension is zero.
    pub(crate) fn cell_at(&self, point: Vec2) -> Option<(u16, u16)> {
        if self.grid.width == 0 || self.grid.height == 0 || !self.contains(point) {
            return None;
        }
        let local = (point - self.origin).as_dvec2();
        let span = self.size.as_dvec2();
        let dims = DVec2::new(f64::from(self.grid.width), f64::from(self.grid.height));
        let col = ((local.x * dims.x) / span.x)
            .floor()
            .clamp(0.0, dims.x - 1.0) as u16;
        let row = ((local.y * dims.y) / span.y)
            .floor()
            .clamp(0.0, dims.y - 1.0) as u16;
        Some((col, row))
    }

    fn cell_size(&self, column: u16, row: u16) -> Option<Vec2> {
        if column >= self.grid.width
            || row >= self.grid.height
            || !self.origin.is_finite()
            || !self.size.is_finite()
            || !self.size.cmpgt(Vec2::ZERO).all()
        {
            return None;
        }
        Some(Vec2::new(
            self.size.x / f32::from(self.grid.width),
            self.size.y / f32::from(self.grid.height),
        ))
    }

    /// Logical window center of cell `(column, row)`, or `None` if out of bounds.
    pub(crate) fn cell_center(&self, column: u16, row: u16) -> Option<Vec2> {
        let cell = self.cell_size(column, row)?;
        Some(self.origin + Vec2::new(f32::from(column) + 0.5, f32::from(row) + 0.5) * cell)
    }

    /// Logical window anchor for the IME candidate box at drawn caret
    /// `(column, row)` (bottom-left of the caret cell so candidate UI opens
    /// beneath the active line), or `None` if out of bounds.
    pub(crate) fn ime_position(&self, column: u16, row: u16) -> Option<Vec2> {
        let cell = self.cell_size(column, row)?;
        Some(self.origin + Vec2::new(f32::from(column), f32::from(row) + 1.0) * cell)
    }
}

fn positive_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

fn ui_scale_factor(window: &Window, ui_scale: Option<&UiScale>) -> f32 {
    positive_scale(window.scale_factor() * ui_scale.map_or(1.0, |scale| scale.0))
}

fn viewport_rect(window: &Window, camera: Option<&Camera>) -> (UVec2, UVec2) {
    camera
        .and_then(Camera::physical_viewport_rect)
        .map(|rect| (rect.min, rect.size()))
        .unwrap_or((UVec2::ZERO, window.physical_size()))
}

/// The camera of Rig's own window. Another plugin's window has its own.
fn own_camera<'a>(
    cameras: &'a Query<(&Camera, &RenderTarget), With<Camera2d>>,
) -> Option<&'a Camera> {
    let mut own = cameras
        .iter()
        .filter(|(_, target)| matches!(target, RenderTarget::Window(WindowRef::Primary)))
        .map(|(camera, _)| camera);
    own.next().filter(|_| own.next().is_none())
}

fn active_slot<'a>(
    slots: &'a Query<(Entity, &ComputedNode), With<TerminalSlot>>,
) -> Option<&'a ComputedNode> {
    slots
        .iter()
        .min_by_key(|(entity, _)| *entity)
        .map(|(_, computed)| computed)
}

/// Physical pixel extent available to the terminal grid: the active
/// [`TerminalSlot`]'s content box when hosted in a container, or the visible
/// camera viewport when running full screen.
fn available_physical_size(
    window: &Window,
    camera: Option<&Camera>,
    slot: Option<&ComputedNode>,
) -> Option<Vec2> {
    let (_, viewport_size) = viewport_rect(window, camera);
    let viewport_size = viewport_size.as_vec2();
    if viewport_size.min_element() <= 0.0 {
        return None;
    }
    match slot {
        Some(slot) => {
            let content = slot.content_box().size();
            (content.is_finite() && content.cmpgt(Vec2::ZERO).all()).then_some(content)
        }
        None => Some(viewport_size),
    }
}

/// Largest grid of `texture`'s measured cells fitting the available container
/// or viewport, or `None` before cells/container are measured or while minimized.
fn fitted_grid(
    window: &Window,
    ui_scale: Option<&UiScale>,
    camera: Option<&Camera>,
    slot: Option<&ComputedNode>,
    texture: &TerminalTexture,
) -> Option<GridSize> {
    let size = available_physical_size(window, camera, slot)?;
    let cell = texture.cell()?;
    let scale = cell.raster_scale() / ui_scale_factor(window, ui_scale);
    Some(cell.grid_for(size * scale))
}

/// Keeps [`TerminalView`] mounted inside the active [`TerminalSlot`] (out of
/// flex flow via `PositionType::Absolute` so it never inflates or blocks
/// shrinking of the slot), or centered full screen when no slot exists.
fn attach_surface(
    mut commands: Commands,
    slots: Query<Entity, With<TerminalSlot>>,
    view: Option<Single<(Entity, Option<&ChildOf>, &mut Node), With<TerminalView>>>,
) {
    let Some(view) = view else {
        // Despawning a slot also removes its children, but not the terminal.
        spawn_view(&mut commands);
        return;
    };
    let (view_entity, parent, mut node) = view.into_inner();
    if let Some(slot) = slots.iter().min() {
        if parent.map(ChildOf::parent) != Some(slot) {
            commands.entity(view_entity).insert(ChildOf(slot));
        }
        node.reborrow()
            .map_unchanged(|n| &mut n.position_type)
            .set_if_neq(PositionType::Absolute);
    } else {
        if parent.is_some() {
            commands.entity(view_entity).remove::<ChildOf>();
        }
        node.reborrow()
            .map_unchanged(|n| &mut n.position_type)
            .set_if_neq(PositionType::Relative);
        node.reborrow()
            .map_unchanged(|n| &mut n.left)
            .set_if_neq(Val::Auto);
        node.reborrow()
            .map_unchanged(|n| &mut n.top)
            .set_if_neq(Val::Auto);
        node.reborrow()
            .map_unchanged(|n| &mut n.justify_self)
            .set_if_neq(JustifySelf::Center);
        node.map_unchanged(|n| &mut n.align_self)
            .set_if_neq(AlignSelf::Center);
    }
}

/// Syncs `bevy_terminal` raster scale with DPI / [`UiScale`] and resizes the
/// [`RatatuiTerminal`] grid to fit the active [`TerminalSlot`] or viewport.
fn fit(
    window: Option<Single<&Window, With<RigWindow>>>,
    ui_scale: Option<Res<UiScale>>,
    cameras: Query<(&Camera, &RenderTarget), With<Camera2d>>,
    slots: Query<(Entity, &ComputedNode), With<TerminalSlot>>,
    screen: Option<
        Single<(
            &TerminalTexture,
            &mut TerminalRenderConfig,
            &mut RatatuiTerminal,
            &mut WindowScreen,
        )>,
    >,
) {
    let (Some(window), Some(screen)) = (window, screen) else {
        return;
    };
    let (texture, config, mut terminal, mut marker) = screen.into_inner();
    let scale = ui_scale_factor(&window, ui_scale.as_deref());
    config
        .map_unchanged(|c| &mut c.raster.scale)
        .set_if_neq(scale);
    let slot = active_slot(&slots);
    let Some(grid) = fitted_grid(
        &window,
        ui_scale.as_deref(),
        own_camera(&cameras),
        slot,
        texture,
    ) else {
        if slot.is_some() {
            marker.bypass_change_detection().fitted = false;
        }
        return;
    };
    if grid != terminal.grid().size() {
        terminal.resize_grid(grid.width, grid.height);
    }
    marker.bypass_change_detection().fitted = true;
}

/// Presents the rendered terminal texture at its measured logical size once
/// fitted to the active container or viewport, waking the loop if fitting is
/// still pending.
fn present(
    window: Option<Single<&Window, With<RigWindow>>>,
    ui_scale: Option<Res<UiScale>>,
    cameras: Query<(&Camera, &RenderTarget), With<Camera2d>>,
    slots: Query<(Entity, &ComputedNode), With<TerminalSlot>>,
    added_slots: Query<(), Added<TerminalSlot>>,
    screen: Option<Single<(&TerminalTexture, &WindowScreen)>>,
    view: Option<Single<(&mut Node, &mut ImageNode), With<TerminalView>>>,
    wake: Option<Res<Wake>>,
) {
    let Some(view) = view else {
        return;
    };
    let (mut node, image) = view.into_inner();
    let camera = own_camera(&cameras);
    let slot = active_slot(&slots);
    let viewport_non_empty = window
        .as_deref()
        .is_some_and(|w| viewport_rect(w, camera).1.min_element() > 0);
    let target_grid = |texture: &TerminalTexture| {
        fitted_grid(
            window.as_deref()?,
            ui_scale.as_deref(),
            camera,
            slot,
            texture,
        )
    };
    let needs_fit = viewport_non_empty
        && (!added_slots.is_empty()
            || screen.as_deref().is_some_and(|(texture, marker)| {
                let Some(grid) = target_grid(texture) else {
                    return false;
                };
                !marker.fitted || texture.measured().is_none_or(|geo| geo.grid() != grid)
            }));
    if needs_fit && let Some(wake) = wake.as_deref() {
        wake.wake();
    }
    let ready = screen
        .as_deref()
        .and_then(|(texture, marker)| marker.fitted.then_some(texture))
        .and_then(|texture| {
            let geometry = texture.measured()?;
            (Some(geometry.grid()) == target_grid(texture)).then_some((texture, geometry))
        });
    let (width, height, shown) = match ready {
        Some((texture, geometry)) => {
            let size = geometry.logical_size();
            (px(size.x), px(size.y), texture.image().clone())
        }
        None => (Val::Auto, Val::Auto, ImageNode::default().image),
    };
    node.reborrow()
        .map_unchanged(|n| &mut n.width)
        .set_if_neq(width);
    node.reborrow()
        .map_unchanged(|n| &mut n.height)
        .set_if_neq(height);
    if let Some(slot) = slot {
        let (left, top) = match (window.as_deref(), ready) {
            (Some(window), Some((_, geometry))) => {
                let scale = ui_scale_factor(window, ui_scale.as_deref());
                let pad = slot.padding().min_inset / scale;
                let content = slot.content_box().size() / scale;
                let offset = pad + ((content - geometry.logical_size()) * 0.5).max(Vec2::ZERO);
                (px(offset.x), px(offset.y))
            }
            _ => (px(0.0), px(0.0)),
        };
        node.reborrow()
            .map_unchanged(|n| &mut n.left)
            .set_if_neq(left);
        node.map_unchanged(|n| &mut n.top).set_if_neq(top);
    }
    image.map_unchanged(|i| &mut i.image).set_if_neq(shown);
}

/// Syncs [`Window::ime_position`] with the drawn caret inside the laid-out
/// terminal surface, and wakes the loop if a [`TerminalSlot`] resize left the
/// grid needing a refit on the next frame.
fn sync_ime(
    window: Option<Single<&mut Window, With<RigWindow>>>,
    ui_scale: Option<Res<UiScale>>,
    cameras: Query<(&Camera, &RenderTarget), With<Camera2d>>,
    slots: Query<(Entity, &ComputedNode), With<TerminalSlot>>,
    changed_slots: Query<(), (With<TerminalSlot>, Changed<ComputedNode>)>,
    screen: Option<Single<(&RatatuiTerminal, &TerminalTexture, &WindowScreen)>>,
    view: Option<Single<TerminalViewLayout, With<TerminalView>>>,
    wake: Option<Res<Wake>>,
) {
    let (Some(window), Some(screen)) = (window, screen) else {
        return;
    };
    let mut window = window.into_inner();
    let (terminal, texture, marker) = *screen;
    let camera = own_camera(&cameras);
    if !changed_slots.is_empty()
        && let Some(wake) = wake.as_deref()
    {
        let slot = active_slot(&slots);
        if let Some(grid) = fitted_grid(&window, ui_scale.as_deref(), camera, slot, texture)
            && (!marker.fitted || grid != terminal.grid().size())
        {
            wake.wake();
        }
    }
    let grid = terminal.grid();
    if !grid.cursor_visible() {
        return;
    }
    let Some(view) = view.as_deref() else {
        return;
    };
    let Some(surface) = presented_surface(&window, terminal, texture, marker, view, camera) else {
        return;
    };
    let caret = grid.cursor_position();
    let Some(pos) = surface.ime_position(caret.x, caret.y) else {
        return;
    };
    if (window.ime_position - pos).length_squared() > 1e-4 {
        window.ime_position = pos;
    }
}

/// Keeps frames as far apart as the screen shows them, since on Linux drawing does not wait for it. A
/// frame that comes later than that is not held up.
#[cfg(target_os = "linux")]
fn pace(
    window: Option<Single<&OnMonitor, With<RigWindow>>>,
    monitors: Query<&Monitor>,
    mut last: Local<Option<Instant>>,
) {
    let monitor = window.and_then(|on| monitors.get(on.0).ok());
    let rate = monitor.and_then(|monitor| monitor.refresh_rate_millihertz);
    // Not every screen has a rate.
    let rate = rate.filter(|rate| *rate >= 30_000).unwrap_or(60_000);
    let frame = Duration::from_secs(1_000) / rate;
    if let Some(rest) = last.and_then(|last| frame.checked_sub(last.elapsed())) {
        std::thread::sleep(rest);
    }
    *last = Some(Instant::now());
}

/// Paces winit's reactive wake interval with the harness [`NextFrame`] clock.
fn next_frame(world: &mut World, mut due: Local<rig_harness::host::runner::NextFrame>) {
    let wait = due.after(world).max(Duration::from_millis(16));
    let mode = UpdateMode::reactive_low_power(wait);
    world.insert_resource(WinitSettings {
        focused_mode: mode,
        unfocused_mode: mode,
    });
}

/// Copies [`CopyToClipboard`] messages into the system clipboard via Bevy.
fn copy(
    mut copies: MessageReader<CopyToClipboard>,
    mut clipboard: ResMut<bevy::clipboard::Clipboard>,
) {
    for CopyToClipboard(text) in copies.read() {
        if let Err(error) = clipboard.set_text(text.as_str()) {
            bevy_log::warn!("could not copy to the clipboard: {error}");
        }
    }
}

/// Stateful translator from ordered winit window events into crossterm events.
#[derive(Default)]
pub(crate) struct Device {
    state: winit::keyboard::ModifiersState,
    held: Vec<(bevy::input::keyboard::KeyCode, KeyEvent)>,
    pointer: Option<Vec2>,
    last_cell: Option<(u16, u16)>,
    button: Option<MouseButton>,
    wheel: f32,
    size: Option<Size>,
    /// The modifier keys down, for a window whose modifiers nothing else tells.
    sides: Vec<(
        bevy::input::keyboard::KeyCode,
        winit::keyboard::ModifiersState,
    )>,
}

impl Device {
    /// Takes in a modifier key's own press or release, for a window whose modifiers nothing else
    /// tells.
    pub(crate) fn modifier(&mut self, key: &KeyboardInput) {
        use winit::keyboard::ModifiersState as Held;
        let held = match key.logical_key {
            Key::Shift => Held::SHIFT,
            Key::Control => Held::CONTROL,
            Key::Alt => Held::ALT,
            Key::Super => Held::SUPER,
            _ => return,
        };
        // There are two of each.
        self.sides.retain(|(side, _)| *side != key.key_code);
        if key.state.is_pressed() {
            self.sides.push((key.key_code, held));
        }
        self.state = self.sides.iter().map(|(_, held)| *held).collect();
    }

    /// Whether any key is down.
    pub(crate) fn is_held(&self) -> bool {
        !self.held.is_empty() || !self.state.is_empty()
    }

    pub(crate) fn modifiers(&self) -> KeyModifiers {
        let mut mods = KeyModifiers::NONE;
        mods.set(KeyModifiers::SHIFT, self.state.shift_key());
        mods.set(KeyModifiers::CONTROL, self.state.control_key());
        mods.set(KeyModifiers::SUPER, self.state.super_key());
        mods.set(KeyModifiers::ALT, self.state.alt_key());
        mods
    }

    fn resize(&mut self, size: Size, mut send: impl FnMut(Event)) {
        if self.size.replace(size) != Some(size) {
            send(Event::Resize(size.width, size.height));
        }
    }

    pub(crate) fn blur(&mut self, mut send: impl FnMut(Event)) {
        for (_, release) in self.held.drain(..) {
            send(Event::Key(release));
        }
        self.state = Default::default();
        self.sides.clear();
        self.button = None;
        self.pointer = None;
        self.wheel = 0.0;
        send(Event::FocusLost);
    }

    pub(crate) fn key(&mut self, key: &KeyboardInput, mut send: impl FnMut(Event)) {
        // A release belongs to the chord that was pressed, even if the
        // modifier was released first or focus moved to another window.
        if !key.state.is_pressed() {
            self.held.retain(|(physical, release)| {
                if *physical != key.key_code {
                    return true;
                }
                send(Event::Key(*release));
                false
            });
            return;
        }
        let mut mods = self.modifiers();
        // Option types on a Mac, such as @ on a German keyboard.
        if cfg!(target_os = "macos")
            && mods.difference(KeyModifiers::SHIFT) == KeyModifiers::ALT
            && matches!(key.logical_key, Key::Character(_) | Key::Space)
        {
            mods.remove(KeyModifiers::ALT);
        }
        let kind = if key.repeat {
            KeyEventKind::Repeat
        } else {
            KeyEventKind::Press
        };
        let mut emit = |code| {
            if !key.repeat {
                self.held.push((
                    key.key_code,
                    KeyEvent::new_with_kind(code, mods, KeyEventKind::Release),
                ));
            }
            send(Event::Key(KeyEvent::new_with_kind(code, mods, kind)));
        };
        let code = match &key.logical_key {
            Key::Character(text) => {
                let value = if mods.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
                    text.as_str()
                } else {
                    key.text.as_deref().unwrap_or(text)
                };
                for ch in value.chars() {
                    emit(KeyCode::Char(ch));
                }
                return;
            }
            Key::Space => KeyCode::Char(' '),
            Key::Enter => KeyCode::Enter,
            Key::Tab if mods.contains(KeyModifiers::SHIFT) => KeyCode::BackTab,
            Key::Tab => KeyCode::Tab,
            Key::Escape => KeyCode::Esc,
            Key::ArrowUp => KeyCode::Up,
            Key::ArrowDown => KeyCode::Down,
            Key::ArrowLeft => KeyCode::Left,
            Key::ArrowRight => KeyCode::Right,
            Key::PageUp => KeyCode::PageUp,
            Key::PageDown => KeyCode::PageDown,
            Key::End => KeyCode::End,
            Key::Home => KeyCode::Home,
            Key::Backspace => KeyCode::Backspace,
            Key::Delete => KeyCode::Delete,
            Key::Insert => KeyCode::Insert,
            Key::F1 => KeyCode::F(1),
            Key::F2 => KeyCode::F(2),
            Key::F3 => KeyCode::F(3),
            Key::F4 => KeyCode::F(4),
            Key::F5 => KeyCode::F(5),
            Key::F6 => KeyCode::F(6),
            Key::F7 => KeyCode::F(7),
            Key::F8 => KeyCode::F(8),
            Key::F9 => KeyCode::F(9),
            Key::F10 => KeyCode::F(10),
            Key::F11 => KeyCode::F(11),
            Key::F12 => KeyCode::F(12),
            Key::F13 => KeyCode::F(13),
            Key::F14 => KeyCode::F(14),
            Key::F15 => KeyCode::F(15),
            Key::F16 => KeyCode::F(16),
            Key::F17 => KeyCode::F(17),
            Key::F18 => KeyCode::F(18),
            Key::F19 => KeyCode::F(19),
            Key::F20 => KeyCode::F(20),
            Key::F21 => KeyCode::F(21),
            Key::F22 => KeyCode::F(22),
            Key::F23 => KeyCode::F(23),
            Key::F24 => KeyCode::F(24),
            Key::F25 => KeyCode::F(25),
            Key::F26 => KeyCode::F(26),
            Key::F27 => KeyCode::F(27),
            Key::F28 => KeyCode::F(28),
            Key::F29 => KeyCode::F(29),
            Key::F30 => KeyCode::F(30),
            Key::F31 => KeyCode::F(31),
            Key::F32 => KeyCode::F(32),
            Key::F33 => KeyCode::F(33),
            Key::F34 => KeyCode::F(34),
            Key::F35 => KeyCode::F(35),
            _ => return,
        };
        emit(code);
    }

    pub(crate) fn ime_commit(&mut self, value: &str, mut send: impl FnMut(Event)) {
        for ch in value.chars() {
            send(Event::Key(KeyEvent::from(KeyCode::Char(ch))));
        }
    }

    fn cursor_left(&mut self) {
        self.pointer = None;
    }

    fn cursor_moved(
        &mut self,
        position: Vec2,
        cell: Option<(u16, u16)>,
        mut send: impl FnMut(Event),
    ) {
        self.pointer = Some(position);
        let Some((column, row)) = cell else {
            return;
        };
        self.last_cell = Some((column, row));
        let kind = self
            .button
            .map_or(MouseEventKind::Moved, MouseEventKind::Drag);
        send(Event::Mouse(MouseEvent {
            kind,
            column,
            row,
            modifiers: self.modifiers(),
        }));
    }

    fn mouse_input(
        &mut self,
        pressed: bool,
        button: Button,
        cell: Option<(u16, u16)>,
        mut send: impl FnMut(Event),
    ) {
        let Some(button) = mouse_button(button) else {
            return;
        };
        if !pressed {
            if self.button == Some(button)
                && let Some((column, row)) = self.last_cell
            {
                self.button = None;
                send(Event::Mouse(MouseEvent {
                    kind: MouseEventKind::Up(button),
                    column,
                    row,
                    modifiers: self.modifiers(),
                }));
            }
            return;
        }
        if self.pointer.is_none() {
            return;
        }
        let Some((column, row)) = cell else {
            return;
        };
        self.last_cell = Some((column, row));
        self.button = Some(button);
        send(Event::Mouse(MouseEvent {
            kind: MouseEventKind::Down(button),
            column,
            row,
            modifiers: self.modifiers(),
        }));
    }

    fn mouse_wheel(
        &mut self,
        delta: MouseScrollDelta,
        physical_cell_height: f32,
        cell: Option<(u16, u16)>,
        mut send: impl FnMut(Event),
    ) {
        if self.pointer.is_none() {
            return;
        }
        let Some((column, row)) = cell else {
            return;
        };
        self.last_cell = Some((column, row));
        let delta_lines = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => {
                if !physical_cell_height.is_finite() || physical_cell_height <= 0.0 {
                    return;
                }
                pos.y as f32 / physical_cell_height
            }
        };
        if !delta_lines.is_finite() {
            return;
        }
        self.wheel += delta_lines;
        let lines = self.wheel.trunc().clamp(-100.0, 100.0) as i32;
        self.wheel = self.wheel.fract();
        let modifiers = self.modifiers();
        let kind = if lines > 0 {
            MouseEventKind::ScrollUp
        } else {
            MouseEventKind::ScrollDown
        };
        for _ in 0..lines.unsigned_abs() {
            send(Event::Mouse(MouseEvent {
                kind,
                column,
                row,
                modifiers,
            }));
        }
    }
}

/// Terminal-emulator paste gestures: `Shift+Insert` and `Ctrl+Shift+V`, and
/// `Cmd+V` on a Mac.
/// Plain `Ctrl+V` stays unbound here so Rig's own image/text paste binding runs.
pub(crate) fn is_paste_gesture(key: &KeyboardInput, modifiers: KeyModifiers) -> bool {
    match &key.logical_key {
        Key::Insert => modifiers == KeyModifiers::SHIFT,
        Key::Character(ch) => {
            ch.eq_ignore_ascii_case("v")
                && (modifiers == (KeyModifiers::CONTROL | KeyModifiers::SHIFT)
                    || cfg!(target_os = "macos") && modifiers == KeyModifiers::SUPER)
        }
        _ => false,
    }
}

fn mouse_button(button: Button) -> Option<MouseButton> {
    match button {
        Button::Left => Some(MouseButton::Left),
        Button::Right => Some(MouseButton::Right),
        Button::Middle => Some(MouseButton::Middle),
        _ => None,
    }
}

#[derive(QueryData)]
struct TerminalViewLayout {
    computed: &'static ComputedNode,
    transform: &'static UiGlobalTransform,
    visibility: &'static InheritedVisibility,
    image: &'static ImageNode,
    clip: Option<&'static CalculatedClip>,
}

/// Live, non-stale presented terminal surface ready for pointer hit-testing and
/// IME caret placement.
#[derive(Clone, Copy)]
struct PresentedSurface<'a> {
    rect: GridRect,
    viewport_origin: Vec2,
    viewport_size: Vec2,
    window_scale: f32,
    clip: Option<&'a CalculatedClip>,
}

impl PresentedSurface<'_> {
    /// Whether `point` (in logical window pixels) lies inside the visible
    /// camera viewport and every ancestor UI clip rect.
    fn point_visible(&self, point: Vec2) -> bool {
        if !point.is_finite() {
            return false;
        }
        let viewport_pos = point * self.window_scale - self.viewport_origin;
        if !viewport_pos.cmpge(Vec2::ZERO).all() || !viewport_pos.cmplt(self.viewport_size).all() {
            return false;
        }
        self.clip
            .is_none_or(|clip| clip.contains_point(viewport_pos))
    }

    /// Maps a visible logical window point to its `(column, row)` cell, or
    /// `None` if outside the viewport, clipped by an ancestor, or outside the
    /// grid.
    fn cell_at(&self, point: Vec2) -> Option<(u16, u16)> {
        self.point_visible(point)
            .then(|| self.rect.cell_at(point))
            .flatten()
    }

    /// Logical window anchor for the IME candidate box at drawn caret
    /// `(column, row)`, or `None` if the caret cell is clipped or out of view.
    fn ime_position(&self, column: u16, row: u16) -> Option<Vec2> {
        let center = self.rect.cell_center(column, row)?;
        self.point_visible(center)
            .then(|| self.rect.ime_position(column, row))
            .flatten()
    }
}

/// Resolves the live presented surface only when it is fitted, non-stale
/// (`texture.measured().grid() == terminal.grid().size()`), visible, and bound
/// to the current texture. Never falls back to an unshown or stale rectangle.
fn presented_surface<'a>(
    window: &Window,
    terminal: &RatatuiTerminal,
    texture: &TerminalTexture,
    marker: &WindowScreen,
    view: &'a TerminalViewLayoutItem<'_, '_>,
    camera: Option<&Camera>,
) -> Option<PresentedSurface<'a>> {
    if !marker.fitted {
        return None;
    }
    let geometry = texture.measured()?;
    let dims = geometry.grid();
    if dims != terminal.grid().size() {
        return None;
    }
    if !view.visibility.get()
        || view.image.image != *texture.image()
        || view.image.color.is_fully_transparent()
        || !view.computed.size().cmpgt(Vec2::ZERO).all()
    {
        return None;
    }
    let (viewport_origin, viewport_size) = viewport_rect(window, camera);
    if viewport_size.min_element() == 0 {
        return None;
    }
    let viewport_origin = viewport_origin.as_vec2();
    let viewport_size = viewport_size.as_vec2();
    let content = view.computed.content_box();
    let corner_a = view.transform.transform_point2(content.min);
    let corner_b = view.transform.transform_point2(content.max);
    let phys_min = viewport_origin + corner_a.min(corner_b);
    let phys_max = viewport_origin + corner_a.max(corner_b);
    let window_scale = positive_scale(window.scale_factor());
    let rect = GridRect::from_physical_bounds(
        phys_min,
        phys_max,
        window_scale,
        Size::new(dims.width, dims.height),
    )?;
    Some(PresentedSurface {
        rect,
        viewport_origin,
        viewport_size,
        window_scale,
        clip: view.clip,
    })
}

// Bevy reconciles modifier-only changes at the end of a batch. Wayland
// may send Ctrl down, a key and Ctrl up in one batch without modifier keys.
// Read the ordered raw messages and convert each key at its own position.
fn read(
    mut events: MessageReader<RawWinitWindowEvent>,
    mut device: Local<Device>,
    mut clipboard: ResMut<bevy::clipboard::Clipboard>,
    pending: Option<ResMut<PendingInput>>,
    primary: Option<Single<(Entity, &Window), With<RigWindow>>>,
    screen: Option<Single<(&RatatuiTerminal, &TerminalTexture, &WindowScreen)>>,
    view: Option<Single<TerminalViewLayout, With<TerminalView>>>,
    cameras: Query<(&Camera, &RenderTarget), With<Camera2d>>,
) {
    let (Some(mut pending), Some(primary), Some(screen)) = (pending, primary, screen) else {
        return;
    };
    let (id, window) = *primary;
    let (terminal, texture, marker) = *screen;
    let mut send = |event| {
        pending.0.push(KeyInput::Event(event));
    };
    let dims = terminal.grid().size();
    device.resize(Size::new(dims.width, dims.height), &mut send);
    let primary_id = WINIT_WINDOWS.with_borrow(|windows| windows.get_window(id).map(|w| w.id()));
    let scale = positive_scale(window.scale_factor());
    let surface = view.as_deref().and_then(|view| {
        presented_surface(
            window,
            terminal,
            texture,
            marker,
            view,
            own_camera(&cameras),
        )
    });
    let physical_cell_height = texture
        .measured()
        .map_or(0.0, |geometry| geometry.physical_cell_size().y);
    for raw in events
        .read()
        .filter(|raw| Some(raw.window_id) == primary_id)
    {
        match &raw.event {
            WindowEvent::ModifiersChanged(mods) => {
                device.state = mods.state();
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                let key = converters::convert_keyboard_input(event, id);
                if !key.state.is_pressed() || !is_paste_gesture(&key, device.modifiers()) {
                    device.key(&key, &mut send);
                } else if !key.repeat {
                    match clipboard.fetch_text().poll_result() {
                        Some(Ok(text)) => send(Event::Paste(text)),
                        _ => bevy_log::warn!("could not read text from the clipboard"),
                    }
                }
            }
            WindowEvent::Ime(Ime::Commit(value)) => {
                device.ime_commit(value, &mut send);
            }
            WindowEvent::Focused(focus) => {
                if *focus {
                    send(Event::FocusGained);
                } else {
                    device.blur(&mut send);
                }
            }
            WindowEvent::CursorLeft { .. } => device.cursor_left(),
            WindowEvent::CursorMoved { position, .. } => {
                let point = Vec2::new(position.x as f32, position.y as f32) / scale;
                let cell = surface.and_then(|surface| surface.cell_at(point));
                device.cursor_moved(point, cell, &mut send);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if device.pointer.is_none() {
                    device.pointer = window.cursor_position();
                }
                let cell = device
                    .pointer
                    .and_then(|point| surface.and_then(|surface| surface.cell_at(point)));
                device.mouse_input(state.is_pressed(), *button, cell, &mut send);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if device.pointer.is_none() {
                    device.pointer = window.cursor_position();
                }
                let cell = device
                    .pointer
                    .and_then(|point| surface.and_then(|surface| surface.cell_at(point)));
                device.mouse_wheel(*delta, physical_cell_height, cell, &mut send);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests;
