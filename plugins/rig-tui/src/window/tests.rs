use super::*;
use bevy::asset::{AssetApp, AssetPlugin};
use bevy::camera::visibility::VisibilityPlugin;
use bevy::camera::{CameraUpdateSystems, RenderTarget, RenderTargetInfo};
use bevy::input::keyboard::KeyCode as PhysicalKey;
use bevy::input::{ButtonState, InputPlugin};
use bevy::mesh::MeshPlugin;
use bevy::prelude::{
    BackgroundColor, Color, FlexDirection, Image, MinimalPlugins, Overflow, TextureAtlasLayout,
    UiRect,
};
use bevy::text::TextPlugin;
use bevy::ui::UiPlugin;
use bevy::window::{WindowRef, WindowResolution};
use bevy_ecs::system::RunSystemOnce;
use winit::dpi::PhysicalPosition;
use winit::keyboard::ModifiersState;

fn key_input(
    key_code: PhysicalKey,
    logical_key: Key,
    state: ButtonState,
    text: Option<&str>,
    repeat: bool,
) -> KeyboardInput {
    KeyboardInput {
        key_code,
        logical_key,
        state,
        text: text.map(Into::into),
        repeat,
        window: Entity::PLACEHOLDER,
    }
}

/// Syncs `Camera::computed.target_info` from the primary `Window` so Bevy UI
/// runs real layout without a GPU or winit runner.
fn sync_camera_targets(
    primary: Query<&Window, With<PrimaryWindow>>,
    windows: Query<&Window>,
    mut cameras: Query<(&mut Camera, &RenderTarget)>,
) {
    let primary_window = primary.single().ok();
    for (mut camera, target) in &mut cameras {
        camera.computed.target_info = match target {
            RenderTarget::Window(WindowRef::Primary) => primary_window,
            RenderTarget::Window(WindowRef::Entity(entity)) => windows.get(*entity).ok(),
            _ => None,
        }
        .map(|window| RenderTargetInfo {
            physical_size: window.resolution.physical_size(),
            scale_factor: window.scale_factor(),
        });
    }
}

/// Builds a headless Bevy app running the real `UiPlugin`, `RatatuiPlugin`, and
/// `window.rs` surface systems without opening a window or touching a GPU.
fn headless_surface_app(width: u32, height: u32) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        TextPlugin,
        InputPlugin,
        MeshPlugin,
        VisibilityPlugin,
        UiPlugin,
    ))
    // Workspace feature unification can enable UI picking. Supply the
    // empty pointer state a headless app has instead of adding a second
    // input pipeline to the surface tests.
    .init_resource::<bevy_picking::hover::HoverMap>()
    .init_resource::<bevy_picking::events::PointerState>()
    .add_message::<bevy_picking::pointer::PointerInput>()
    .add_message::<bevy_picking::backend::PointerHits>()
    .init_asset::<Image>()
    .init_asset::<TextureAtlasLayout>()
    .add_systems(PostUpdate, sync_camera_targets.in_set(CameraUpdateSystems));
    add_surface_systems(&mut app);
    app.world_mut().spawn((
        Window {
            resolution: WindowResolution::new(width, height),
            ime_enabled: true,
            ..Default::default()
        },
        PrimaryWindow,
        RigWindow,
    ));
    app
}

fn step(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

/// Evaluates `presented_surface` against the live ECS world and returns the
/// resolved [`GridRect`].
fn live_surface_rect(app: &mut App) -> Option<GridRect> {
    app.world_mut()
        .run_system_once(
            |window: Option<Single<&Window, With<PrimaryWindow>>>,
             screen: Option<Single<(&RatatuiTerminal, &TerminalTexture, &WindowScreen)>>,
             view: Option<Single<TerminalViewLayout, With<TerminalView>>>,
             camera: Query<&Camera, With<Camera2d>>| {
                let (window, screen, view) = (window?, screen?, view?);
                let (terminal, texture, marker) = *screen;
                presented_surface(
                    &window,
                    terminal,
                    texture,
                    marker,
                    &view,
                    camera.single().ok(),
                )
                .map(|surface| surface.rect)
            },
        )
        .ok()
        .flatten()
}

fn live_cell_at(app: &mut App, point: Vec2) -> Option<(u16, u16)> {
    app.world_mut()
        .run_system_once(
            move |window: Option<Single<&Window, With<PrimaryWindow>>>,
                  screen: Option<Single<(&RatatuiTerminal, &TerminalTexture, &WindowScreen)>>,
                  view: Option<Single<TerminalViewLayout, With<TerminalView>>>,
                  camera: Query<&Camera, With<Camera2d>>| {
                let (window, screen, view) = (window?, screen?, view?);
                let (terminal, texture, marker) = *screen;
                presented_surface(
                    &window,
                    terminal,
                    texture,
                    marker,
                    &view,
                    camera.single().ok(),
                )
                .and_then(|surface| surface.cell_at(point))
            },
        )
        .ok()
        .flatten()
}

fn live_grid_size(app: &mut App) -> Option<GridSize> {
    app.world_mut()
        .run_system_once(
            |screen: Option<Single<&RatatuiTerminal, With<WindowScreen>>>| {
                screen.map(|terminal| terminal.grid().size())
            },
        )
        .ok()
        .flatten()
}

fn live_ime_position(app: &mut App) -> Option<Vec2> {
    app.world_mut()
        .run_system_once(|window: Option<Single<&Window, With<PrimaryWindow>>>| {
            window.map(|window| window.ime_position)
        })
        .ok()
        .flatten()
}

#[derive(Component)]
struct Sidebar;

#[derive(Component)]
struct ClipBox;

#[test]
fn constrained_surface_beside_bevy_ui_fits_shrinks_and_tracks_ime() {
    // Baseline full-screen grid in the same 1000x600 window so we can prove the
    // constrained surface fits its slot rather than the whole camera viewport.
    let mut fullscreen = headless_surface_app(1000, 600);
    step(&mut fullscreen, 4);
    let full_grid = live_grid_size(&mut fullscreen);
    assert!(full_grid.is_some(), "fullscreen terminal should exist");
    let Some(full_grid) = full_grid else {
        return;
    };
    let full_rect = live_surface_rect(&mut fullscreen);
    assert!(full_rect.is_some(), "fullscreen surface should be ready");

    // Now build a real Bevy UI layout with an ordinary top header (40px) and
    // left sidebar (240px) beside the terminal surface slot (remaining 760x560,
    // with 12px padding and Overflow::clip()).
    let mut app = headless_surface_app(1000, 600);
    let slot_entity = {
        let world = app.world_mut();
        let root = world
            .spawn(Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                ..Default::default()
            })
            .id();
        world.spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Px(40.0),
                ..Default::default()
            },
            BackgroundColor(Color::srgb(0.15, 0.17, 0.22)),
            ChildOf(root),
        ));
        let row = world
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_grow: 1.0,
                    min_height: Val::Px(0.0),
                    flex_direction: FlexDirection::Row,
                    ..Default::default()
                },
                ChildOf(root),
            ))
            .id();
        world.spawn((
            Sidebar,
            Node {
                width: Val::Px(240.0),
                height: Val::Percent(100.0),
                ..Default::default()
            },
            BackgroundColor(Color::srgb(0.12, 0.14, 0.18)),
            ChildOf(row),
        ));
        world
            .spawn((
                Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    min_height: Val::Px(0.0),
                    height: Val::Percent(100.0),
                    padding: UiRect::all(Val::Px(12.0)),
                    overflow: Overflow::clip(),
                    ..Default::default()
                },
                WindowPlugin::surface_slot(),
                ChildOf(row),
            ))
            .id()
    };

    step(&mut app, 4);

    // TerminalView is mounted inside the slot and offset past sidebar + header + padding.
    let parent = app
        .world_mut()
        .run_system_once(|view: Option<Single<&ChildOf, With<TerminalView>>>| {
            view.map(|parent| parent.parent())
        })
        .ok()
        .flatten();
    assert_eq!(parent, Some(slot_entity));

    let rect = live_surface_rect(&mut app);
    assert!(rect.is_some(), "constrained surface should present");
    let Some(rect) = rect else {
        return;
    };
    let grid = live_grid_size(&mut app);
    assert!(grid.is_some(), "constrained grid should exist");
    let Some(grid) = grid else {
        return;
    };

    // Grid must fit the 736x536 inner content box, strictly smaller than 1000x600 fullscreen.
    assert!(
        grid.width < full_grid.width && grid.height < full_grid.height,
        "constrained grid {grid:?} must be strictly smaller than fullscreen {full_grid:?}"
    );
    assert!(
        rect.origin.x >= 252.0 - 0.5 && rect.origin.y >= 52.0 - 0.5,
        "surface origin {:?} must sit right of 240px sidebar + 12px pad and below 40px header + 12px pad",
        rect.origin
    );
    assert!(
        rect.origin.x + rect.size.x <= 1000.0 - 12.0 + 0.5
            && rect.origin.y + rect.size.y <= 600.0 - 12.0 + 0.5,
        "surface {:?} must stay inside slot content box",
        rect
    );

    // Pointer on the ordinary Bevy sidebar / header hits nothing; pointer inside
    // the constrained surface maps to the exact offset cell through Device.
    assert_eq!(live_cell_at(&mut app, Vec2::new(100.0, 200.0)), None);
    assert_eq!(live_cell_at(&mut app, Vec2::new(500.0, 20.0)), None);
    let cell_3_2 = rect.cell_center(3, 2);
    assert!(cell_3_2.is_some());
    if let Some(point) = cell_3_2 {
        assert_eq!(live_cell_at(&mut app, point), Some((3, 2)));
        let mut device = Device::default();
        let mut sent = Vec::new();
        let cell = live_cell_at(&mut app, point);
        device.cursor_moved(point, cell, |e| sent.push(e));
        device.mouse_input(true, Button::Left, cell, |e| sent.push(e));
        assert_eq!(
            sent,
            vec![
                Event::Mouse(MouseEvent {
                    kind: MouseEventKind::Moved,
                    column: 3,
                    row: 2,
                    modifiers: KeyModifiers::NONE,
                }),
                Event::Mouse(MouseEvent {
                    kind: MouseEventKind::Down(MouseButton::Left),
                    column: 3,
                    row: 2,
                    modifiers: KeyModifiers::NONE,
                }),
            ]
        );
    }

    // Widen the ordinary Bevy sidebar from 240px to 440px: the slot must shrink
    // without Taffy min-width lockup and refit the terminal grid smaller.
    let _ = app
        .world_mut()
        .run_system_once(|mut sidebars: Query<&mut Node, With<Sidebar>>| {
            for mut sidebar in &mut sidebars {
                sidebar.width = Val::Px(440.0);
            }
        });
    step(&mut app, 4);

    let shrunk_grid = live_grid_size(&mut app);
    let shrunk_rect = live_surface_rect(&mut app);
    assert!(shrunk_grid.is_some() && shrunk_rect.is_some());
    let (Some(shrunk_grid), Some(shrunk_rect)) = (shrunk_grid, shrunk_rect) else {
        return;
    };
    assert!(
        shrunk_grid.width < grid.width,
        "widening sidebar must shrink grid width ({} -> {})",
        grid.width,
        shrunk_grid.width
    );
    assert!(
        shrunk_rect.origin.x >= 452.0 - 0.5,
        "shrunk surface origin {:?} must shift past 440px sidebar + 12px pad",
        shrunk_rect.origin
    );

    // Draw a visible caret at (5, 3) and verify Window::ime_position tracks it
    // in offset window coordinates, then moves to (10, 6), and holds steady when hidden.
    let _ = app.world_mut().run_system_once(
        |mut terminals: Query<&mut RatatuiTerminal, With<WindowScreen>>| {
            for mut terminal in &mut terminals {
                terminal.draw(|frame| {
                    frame.set_cursor_position((5, 3));
                });
            }
        },
    );
    step(&mut app, 2);

    let ime_a = live_ime_position(&mut app);
    let expected_a = shrunk_rect.ime_position(5, 3);
    assert!(ime_a.is_some() && expected_a.is_some());
    if let (Some(ime_a), Some(expected_a)) = (ime_a, expected_a) {
        assert!(
            (ime_a - expected_a).length() < 0.5,
            "IME position {ime_a:?} should follow drawn caret at {expected_a:?}"
        );
    }

    let _ = app.world_mut().run_system_once(
        |mut terminals: Query<&mut RatatuiTerminal, With<WindowScreen>>| {
            for mut terminal in &mut terminals {
                terminal.draw(|frame| {
                    frame.set_cursor_position((10, 6));
                });
            }
        },
    );
    step(&mut app, 2);

    let ime_b = live_ime_position(&mut app);
    let expected_b = shrunk_rect.ime_position(10, 6);
    assert!(ime_b.is_some() && expected_b.is_some());
    if let (Some(ime_b), Some(expected_b)) = (ime_b, expected_b) {
        assert!(
            (ime_b - expected_b).length() < 0.5,
            "IME position {ime_b:?} should move to updated caret at {expected_b:?}"
        );
    }

    // Drawing without a cursor hides it; IME position should not jump to (0, 0).
    let _ = app.world_mut().run_system_once(
        |mut terminals: Query<&mut RatatuiTerminal, With<WindowScreen>>| {
            for mut terminal in &mut terminals {
                terminal.draw(|_| {});
            }
        },
    );
    step(&mut app, 2);
    assert_eq!(live_ime_position(&mut app), ime_b);

    app.world_mut().despawn(slot_entity);
    step(&mut app, 4);
    assert_eq!(live_grid_size(&mut app), Some(full_grid));
    assert_eq!(live_surface_rect(&mut app), full_rect);
}

#[test]
fn stale_texture_and_clipped_surface_reject_mouse_input_and_ime() {
    let mut app = headless_surface_app(800, 500);
    // Wrap the slot in a 300x500 clipping ancestor while the slot itself is
    // 600x500, so Bevy UI computes a real CalculatedClip cutting off the right
    // half of the presented terminal surface.
    {
        let world = app.world_mut();
        let clip_box = world
            .spawn((
                ClipBox,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(100.0),
                    top: Val::Px(50.0),
                    width: Val::Px(300.0),
                    height: Val::Px(400.0),
                    overflow: Overflow::clip(),
                    ..Default::default()
                },
            ))
            .id();
        world.spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Px(600.0),
                height: Val::Px(400.0),
                ..Default::default()
            },
            WindowPlugin::surface_slot(),
            ChildOf(clip_box),
        ));
    }

    step(&mut app, 4);

    let rect = live_surface_rect(&mut app);
    assert!(rect.is_some(), "partially clipped surface should present");
    let Some(rect) = rect else {
        return;
    };

    // Left column (inside x=[100, 400)) is visible and clickable.
    let visible_pt = rect.cell_center(2, 2);
    assert!(visible_pt.is_some());
    if let Some(pt) = visible_pt {
        assert!(pt.x < 400.0);
        assert_eq!(live_cell_at(&mut app, pt), Some((2, 2)));
    }

    // Far-right column lies inside GridRect (x in [400, 700)) but is clipped
    // away by ClipBox's Overflow::clip() CalculatedClip -> must be rejected.
    let far_col = rect.grid.width.saturating_sub(2);
    let clipped_pt = rect.cell_center(far_col, 2);
    assert!(clipped_pt.is_some());
    if let Some(pt) = clipped_pt {
        assert!(pt.x > 400.0 && rect.contains(pt));
        assert_eq!(live_cell_at(&mut app, pt), None);
    }

    // Draw caret in the visible region first, then move it into the clipped
    // region: IME position must stay at the visible anchor, not follow a clipped caret.
    let _ = app.world_mut().run_system_once(
        |mut terminals: Query<&mut RatatuiTerminal, With<WindowScreen>>| {
            for mut terminal in &mut terminals {
                terminal.draw(|frame| frame.set_cursor_position((2, 2)));
            }
        },
    );
    step(&mut app, 2);
    let visible_ime = live_ime_position(&mut app);
    assert!(visible_ime.is_some_and(|p| p.x >= 100.0 && p.x < 400.0));

    let _ = app.world_mut().run_system_once(
        move |mut terminals: Query<&mut RatatuiTerminal, With<WindowScreen>>| {
            for mut terminal in &mut terminals {
                terminal.draw(|frame| frame.set_cursor_position((far_col, 2)));
            }
        },
    );
    step(&mut app, 2);
    assert_eq!(
        live_ime_position(&mut app),
        visible_ime,
        "clipped caret must not move window.ime_position outside clip bounds"
    );

    // Stale texture proof: resize RatatuiTerminal without running Sync so
    // texture.measured().grid() != terminal.grid().size(). Input must be rejected.
    let _ = app.world_mut().run_system_once(
        |mut terminals: Query<&mut RatatuiTerminal, With<WindowScreen>>| {
            for mut terminal in &mut terminals {
                let cur = terminal.grid().size();
                terminal.resize_grid(cur.width.saturating_sub(4).max(1), cur.height);
            }
        },
    );
    assert_eq!(
        live_surface_rect(&mut app),
        None,
        "stale texture after resize before Sync must be rejected"
    );
    if let Some(pt) = visible_pt {
        assert_eq!(live_cell_at(&mut app, pt), None);
    }

    // Recover, then prove unshown/hidden ImageNode is also rejected (no fallback).
    step(&mut app, 3);
    assert!(live_surface_rect(&mut app).is_some());
    let _ =
        app.world_mut()
            .run_system_once(|mut images: Query<&mut ImageNode, With<TerminalView>>| {
                for mut image in &mut images {
                    image.image = ImageNode::default().image;
                }
            });
    assert_eq!(
        live_surface_rect(&mut app),
        None,
        "unshown ImageNode must not fall back to centered rect"
    );
}

#[test]
fn fullscreen_default_fits_entire_viewport_without_slot() {
    let mut app = headless_surface_app(800, 480);
    step(&mut app, 4);

    let parent = app
        .world_mut()
        .run_system_once(
            |view: Option<Single<Option<&ChildOf>, With<TerminalView>>>| {
                view.and_then(|parent| (*parent).map(ChildOf::parent))
            },
        )
        .ok()
        .flatten();
    assert!(
        parent.is_none(),
        "default fullscreen view has no slot parent"
    );

    let rect = live_surface_rect(&mut app);
    assert!(rect.is_some(), "fullscreen surface should be presented");
    let Some(rect) = rect else {
        return;
    };
    // Centered inside 800x480 with at most one cell of margin on each side.
    assert!(rect.origin.x >= 0.0 && rect.origin.y >= 0.0);
    assert!(rect.size.x <= 800.0 + 0.5 && rect.size.y <= 480.0 + 0.5);
    assert!(rect.size.x > 700.0 && rect.size.y > 400.0);
    if let Some(center) = rect.cell_center(0, 0) {
        assert_eq!(live_cell_at(&mut app, center), Some((0, 0)));
    }
}

#[test]
fn offset_grid_rect_containment_and_cell_mapping() {
    let rect = GridRect::new(
        Vec2::new(120.0, 48.0),
        Vec2::new(800.0, 480.0),
        Size::new(80, 24),
    );

    assert!(!rect.contains(Vec2::new(0.0, 0.0)));
    assert!(!rect.contains(Vec2::new(119.99, 48.0)));
    assert!(!rect.contains(Vec2::new(120.0, 47.99)));
    assert_eq!(rect.cell_at(Vec2::new(119.99, 48.0)), None);
    assert_eq!(rect.cell_at(Vec2::new(120.0, 47.99)), None);

    assert!(rect.contains(Vec2::new(120.0, 48.0)));
    assert_eq!(rect.cell_at(Vec2::new(120.0, 48.0)), Some((0, 0)));
    assert_eq!(rect.cell_at(Vec2::new(129.99, 67.99)), Some((0, 0)));
    assert_eq!(rect.cell_at(Vec2::new(130.0, 68.0)), Some((1, 1)));
    assert_eq!(rect.cell_at(Vec2::new(155.0, 148.0)), Some((3, 5)));

    assert!(!rect.contains(Vec2::new(920.0, 48.0)));
    assert!(!rect.contains(Vec2::new(120.0, 528.0)));
    assert_eq!(rect.cell_at(Vec2::new(920.0, 528.0)), None);
    assert_eq!(rect.cell_at(Vec2::new(919.99, 527.99)), Some((79, 23)));
    assert_eq!(rect.ime_position(3, 5), Some(Vec2::new(150.0, 168.0)));
}

#[test]
fn grid_rect_from_physical_bounds_and_degenerate_inputs() {
    let rect = GridRect::from_physical_bounds(
        Vec2::new(200.0, 140.0),
        Vec2::new(400.0, 260.0),
        2.0,
        Size::new(10, 3),
    );
    assert_eq!(
        rect,
        Some(GridRect::new(
            Vec2::new(100.0, 70.0),
            Vec2::new(100.0, 60.0),
            Size::new(10, 3),
        ))
    );
    assert_eq!(
        GridRect::from_physical_bounds(Vec2::ZERO, Vec2::new(10.0, 10.0), 0.0, Size::new(10, 3)),
        None
    );
    let zero_grid = GridRect::new(
        Vec2::new(10.0, 20.0),
        Vec2::new(100.0, 50.0),
        Size::new(0, 5),
    );
    assert_eq!(zero_grid.cell_at(Vec2::new(15.0, 25.0)), None);
    assert_eq!(zero_grid.ime_position(0, 0), None);
}

#[test]
fn device_preserves_key_chord_on_release_and_blur() {
    let mut device = Device::default();
    let mut events = Vec::new();

    device.state = ModifiersState::CONTROL;
    device.key(
        &key_input(
            PhysicalKey::KeyC,
            Key::Character("c".into()),
            ButtonState::Pressed,
            Some("\u{3}"),
            false,
        ),
        |e| events.push(e),
    );
    device.state = ModifiersState::empty();
    device.key(
        &key_input(
            PhysicalKey::KeyC,
            Key::Character("c".into()),
            ButtonState::Released,
            None,
            false,
        ),
        |e| events.push(e),
    );

    assert_eq!(
        events,
        vec![
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('c'),
                KeyModifiers::CONTROL,
                KeyEventKind::Press,
            )),
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('c'),
                KeyModifiers::CONTROL,
                KeyEventKind::Release,
            )),
        ]
    );

    events.clear();
    device.state = ModifiersState::SHIFT;
    device.key(
        &key_input(
            PhysicalKey::Tab,
            Key::Tab,
            ButtonState::Pressed,
            None,
            false,
        ),
        |e| events.push(e),
    );
    device.blur(|e| events.push(e));

    assert_eq!(
        events,
        vec![
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::BackTab,
                KeyModifiers::SHIFT,
                KeyEventKind::Press,
            )),
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::BackTab,
                KeyModifiers::SHIFT,
                KeyEventKind::Release,
            )),
            Event::FocusLost,
        ]
    );
    assert_eq!(device.modifiers(), KeyModifiers::NONE);
}

#[test]
fn device_translates_special_keys_ime_paste_and_resize() {
    let mut device = Device::default();
    let mut events = Vec::new();

    device.resize(Size::new(100, 40), |e| events.push(e));
    device.resize(Size::new(100, 40), |e| events.push(e));
    device.resize(Size::new(120, 40), |e| events.push(e));
    device.ime_commit("λ!", |e| events.push(e));
    device.key(
        &key_input(
            PhysicalKey::Escape,
            Key::Escape,
            ButtonState::Pressed,
            None,
            true,
        ),
        |e| events.push(e),
    );

    assert_eq!(
        events,
        vec![
            Event::Resize(100, 40),
            Event::Resize(120, 40),
            Event::Key(KeyEvent::from(KeyCode::Char('λ'))),
            Event::Key(KeyEvent::from(KeyCode::Char('!'))),
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Esc,
                KeyModifiers::NONE,
                KeyEventKind::Repeat,
            )),
        ]
    );

    let ctrl_v = key_input(
        PhysicalKey::KeyV,
        Key::Character("v".into()),
        ButtonState::Pressed,
        None,
        false,
    );
    let shift_ins = key_input(
        PhysicalKey::Insert,
        Key::Insert,
        ButtonState::Pressed,
        None,
        false,
    );
    assert!(!is_paste_gesture(&ctrl_v, KeyModifiers::CONTROL));
    assert!(is_paste_gesture(
        &ctrl_v,
        KeyModifiers::CONTROL | KeyModifiers::SHIFT
    ));
    assert!(is_paste_gesture(&shift_ins, KeyModifiers::SHIFT));
    assert!(!is_paste_gesture(&shift_ins, KeyModifiers::NONE));
    assert_eq!(
        is_paste_gesture(&ctrl_v, KeyModifiers::SUPER),
        cfg!(target_os = "macos")
    );
}

/// What `logical` types with `held` down.
fn typed_with(held: &[(PhysicalKey, Key)], logical: Key, text: &str) -> Vec<KeyEvent> {
    let mut device = Device::default();
    let press = |code, logical, text| key_input(code, logical, ButtonState::Pressed, text, false);
    for (code, key) in held {
        device.modifier(&press(*code, key.clone(), None));
    }
    let mut sent = Vec::new();
    device.key(&press(PhysicalKey::KeyL, logical, Some(text)), |event| {
        if let Event::Key(key) = event {
            sent.push(key);
        }
    });
    sent
}

#[test]
fn all_function_keys_keep_their_number() {
    let keys = [
        Key::F1,
        Key::F2,
        Key::F3,
        Key::F4,
        Key::F5,
        Key::F6,
        Key::F7,
        Key::F8,
        Key::F9,
        Key::F10,
        Key::F11,
        Key::F12,
        Key::F13,
        Key::F14,
        Key::F15,
        Key::F16,
        Key::F17,
        Key::F18,
        Key::F19,
        Key::F20,
        Key::F21,
        Key::F22,
        Key::F23,
        Key::F24,
        Key::F25,
        Key::F26,
        Key::F27,
        Key::F28,
        Key::F29,
        Key::F30,
        Key::F31,
        Key::F32,
        Key::F33,
        Key::F34,
        Key::F35,
    ];
    for (number, key) in (1..=35).zip(keys) {
        assert_eq!(
            typed_with(&[], key, ""),
            [KeyEvent::from(KeyCode::F(number))]
        );
    }
}

/// On a Mac Option types, unless Control or Cmd is held too, and never where a key types nothing.
#[test]
fn option_types_characters_on_a_mac_and_is_alt_elsewhere() {
    let option = (PhysicalKey::AltLeft, Key::Alt);
    let shift = (PhysicalKey::ShiftLeft, Key::Shift);
    let command = (PhysicalKey::SuperLeft, Key::Super);
    let at = || Key::Character("@".into());
    let mac = cfg!(target_os = "macos");
    let alt = |held: KeyModifiers| if mac { held } else { held | KeyModifiers::ALT };
    for (held, modifiers) in [
        (vec![option.clone()], alt(KeyModifiers::NONE)),
        (vec![option.clone(), shift], alt(KeyModifiers::SHIFT)),
        (
            vec![option.clone(), command],
            KeyModifiers::ALT | KeyModifiers::SUPER,
        ),
    ] {
        let sent = typed_with(&held, at(), "@");
        assert_eq!(sent, [KeyEvent::new(KeyCode::Char('@'), modifiers)]);
    }
    let left = typed_with(&[option], Key::ArrowLeft, "");
    assert_eq!(left, [KeyEvent::new(KeyCode::Left, KeyModifiers::ALT)]);
}

#[test]
fn device_translates_mouse_events_within_offset_grid_rect() {
    let rect = GridRect::new(
        Vec2::new(50.0, 30.0),
        Vec2::new(100.0, 100.0),
        Size::new(10, 5),
    );
    let mut device = Device::default();
    let mut events = Vec::new();

    let outside = Vec2::new(20.0, 10.0);
    device.cursor_moved(outside, rect.cell_at(outside), |e| events.push(e));
    device.mouse_input(true, Button::Left, rect.cell_at(outside), |e| {
        events.push(e)
    });
    device.mouse_wheel(
        MouseScrollDelta::LineDelta(0.0, 1.0),
        20.0,
        rect.cell_at(outside),
        |e| events.push(e),
    );
    assert!(events.is_empty());

    let p1 = Vec2::new(75.0, 55.0);
    let p2 = Vec2::new(95.0, 75.0);
    let p3 = Vec2::new(10.0, 10.0);
    device.cursor_moved(p1, rect.cell_at(p1), |e| events.push(e));
    device.mouse_input(true, Button::Left, rect.cell_at(p1), |e| events.push(e));
    device.cursor_moved(p2, rect.cell_at(p2), |e| events.push(e));
    device.cursor_moved(p3, rect.cell_at(p3), |e| events.push(e));
    device.mouse_input(false, Button::Left, rect.cell_at(p3), |e| events.push(e));

    device.state = ModifiersState::SHIFT;
    let p4 = Vec2::new(62.0, 95.0);
    device.cursor_moved(p4, rect.cell_at(p4), |e| events.push(e));
    device.mouse_wheel(
        MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, -10.0)),
        20.0,
        rect.cell_at(p4),
        |e| events.push(e),
    );
    device.mouse_wheel(
        MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, -30.0)),
        20.0,
        rect.cell_at(p4),
        |e| events.push(e),
    );

    device.mouse_wheel(
        MouseScrollDelta::LineDelta(0.0, 1.0),
        20.0,
        rect.cell_at(p4),
        |e| events.push(e),
    );

    let mouse = |kind, column, row, modifiers| {
        Event::Mouse(MouseEvent {
            kind,
            column,
            row,
            modifiers,
        })
    };
    assert_eq!(
        events,
        vec![
            mouse(MouseEventKind::Moved, 2, 1, KeyModifiers::NONE),
            mouse(
                MouseEventKind::Down(MouseButton::Left),
                2,
                1,
                KeyModifiers::NONE
            ),
            mouse(
                MouseEventKind::Drag(MouseButton::Left),
                4,
                2,
                KeyModifiers::NONE
            ),
            mouse(
                MouseEventKind::Up(MouseButton::Left),
                4,
                2,
                KeyModifiers::NONE
            ),
            mouse(MouseEventKind::Moved, 1, 3, KeyModifiers::SHIFT),
            mouse(MouseEventKind::ScrollDown, 1, 3, KeyModifiers::SHIFT),
            mouse(MouseEventKind::ScrollDown, 1, 3, KeyModifiers::SHIFT),
            mouse(MouseEventKind::ScrollUp, 1, 3, KeyModifiers::SHIFT),
        ]
    );
}

#[test]
fn the_window_flag_installs_the_runner_even_without_a_terminal() {
    use rig_harness::{describe::WindowRunner, harness_protocol::Invocation};

    for (args, windowed) in [(vec![], false), (vec!["--window"], true)] {
        let mut app = App::new();
        app.insert_resource(Invoked {
            args: crate::tests::need_ok!(Invocation::parse(&args)),
            terminal: false,
        })
        .add_plugins(WindowPlugin);
        assert_eq!(app.world().contains_resource::<WindowRunner>(), windowed);
        if windowed {
            assert!(app.runs_front(crate::FRONT));
        }
    }
}

#[test]
fn ime_commit_and_multiline_paste_insert_at_the_cursor() {
    use crate::tests::{press, push, typed, view_app};

    let (mut app, _) = view_app();
    press(&mut app, "a b left");
    let mut device = Device::default();
    device.ime_commit("日本", |event| push(&mut app, KeyInput::Event(event)));
    app.update();
    assert_eq!(typed(&app), "a日本b");

    let paste = key_input(
        PhysicalKey::KeyV,
        Key::Character("V".into()),
        ButtonState::Pressed,
        Some("V"),
        false,
    );
    device.state = ModifiersState::CONTROL | ModifiersState::SHIFT;
    assert!(is_paste_gesture(&paste, device.modifiers()));
    push(&mut app, KeyInput::Event(Event::Paste("x\ny".to_owned())));
    app.update();
    assert_eq!(typed(&app), "a日本x\nyb");
}
