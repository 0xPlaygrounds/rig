//! The fox's window on macOS without Rig, a striped square in her place, for the tests to use as a
//! person does. It takes commands as lines, and writes what it hears as lines.

// As in the crate, where they are found.
#[cfg(target_os = "macos")]
#[path = "../src"]
#[allow(dead_code)]
mod src {
    pub mod figure;
    pub mod fox;
    pub mod macos {
        pub mod toy;
    }
    pub mod sense;
    pub mod toy;
}
#[cfg(target_os = "macos")]
use src::{figure, fox, macos::toy as system, sense, toy};

#[cfg(not(target_os = "macos"))]
fn main() {}

/// With `own`, beside a window as Rig's.
#[cfg(target_os = "macos")]
fn main() -> bevy::app::AppExit {
    mac::run(std::env::args().any(|arg| arg == "own"))
}

#[cfg(target_os = "macos")]
mod mac {
    use std::io::BufRead;
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::Duration;

    use bevy::camera::RenderTarget;
    use bevy::input::ButtonState;
    use bevy::input::keyboard::KeyboardInput;
    use bevy::input::mouse::MouseButtonInput;
    use bevy::math::{IVec2, Vec2};
    use bevy::prelude::{
        BackgroundColor, Camera, Camera2d, ClearColorConfig, Color, DefaultPlugins, Node,
        PluginGroup, PositionType, px,
    };
    use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
    use bevy::ui::UiTargetCamera;
    use bevy::window::{
        CompositeAlphaMode, ExitCondition, Ime, PresentMode, PrimaryWindow, Window, WindowFocused,
        WindowPlugin, WindowPosition, WindowRef,
    };
    use bevy::winit::{EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent};
    use bevy_ecs::prelude::*;
    use rig_harness::prelude::{App, AppExit, Last, PostUpdate, Startup, Update};

    use crate::fox::{Look, Mood};
    use crate::toy::{Did, FoxWindow, Mouse, Shown, Solid, ToySystems, WINDOW, her};

    #[derive(Resource)]
    struct Told(Mutex<Receiver<String>>);

    #[derive(Component)]
    struct LineBox;

    /// On all that is hers.
    #[derive(Component)]
    struct Hers;

    pub fn run(own: bool) -> AppExit {
        let resting = Look {
            mood: Mood::Resting,
            talk: crate::figure::Talk::None,
            reached: true,
            hears: true,
            number: None,
            waits: false,
            line: false,
            said: None,
        };
        let mode = UpdateMode::reactive_low_power(Duration::from_secs(1));
        let mut app = App::new();
        let window = WindowPlugin {
            primary_window: own.then(|| Window {
                title: "own".to_owned(),
                resolution: (300, 200).into(),
                position: WindowPosition::At(IVec2::new(20, 60)),
                ..Default::default()
            }),
            exit_condition: ExitCondition::DontExit,
            close_when_requested: true,
            ..Default::default()
        };
        // As in Rig. That thread could hold the last of a window as the app ends, which a Mac lets go of
        // only on the main one, and both would wait for ever.
        let plugins = DefaultPlugins
            .set(window)
            .disable::<PipelinedRenderingPlugin>();
        app.add_plugins(plugins)
            .insert_resource(WinitSettings {
                focused_mode: mode,
                unfocused_mode: mode,
            })
            .insert_resource(Shown(resting))
            .add_message::<Did>()
            .configure_sets(Update, ToySystems::Face)
            .configure_sets(PostUpdate, ToySystems::Body)
            .configure_sets(Last, ToySystems::System)
            .add_systems(Startup, (listen, spawn_her))
            .add_systems(Update, (obey, hear, drag).in_set(ToySystems::Face))
            .add_systems(PostUpdate, solid.in_set(ToySystems::Body));
        crate::system::add(&mut app);
        app.run()
    }

    fn listen(mut commands: Commands, proxy: Res<EventLoopProxyWrapper>) {
        let (tell, told) = channel();
        let proxy = (**proxy).clone();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                tell.send(line).ok();
                proxy.send_event(WinitUserEvent::WakeUp).ok();
            }
            tell.send("quit".to_owned()).ok();
            proxy.send_event(WinitUserEvent::WakeUp).ok();
        });
        commands.insert_resource(Told(Mutex::new(told)));
    }

    /// Her window, as `face` spawns it.
    fn spawn_her(mut commands: Commands) {
        let [wide, high] = WINDOW;
        let window = Window {
            title: "fox".to_owned(),
            resolution: (wide as u32, high as u32).into(),
            present_mode: PresentMode::AutoNoVsync,
            composite_alpha_mode: CompositeAlphaMode::PostMultiplied,
            transparent: true,
            decorations: false,
            resizable: false,
            has_shadow: false,
            focused: false,
            ..Default::default()
        };
        let window = commands
            .spawn((FoxWindow, window, Solid::default(), Hers))
            .id();
        let camera = commands
            .spawn((
                Camera2d,
                Hers,
                Camera {
                    clear_color: ClearColorConfig::Custom(Color::NONE),
                    ..Default::default()
                },
                RenderTarget::Window(WindowRef::Entity(window)),
            ))
            .id();
        let place = |left: f32, wide: f32| Node {
            position_type: PositionType::Absolute,
            left: px(left),
            top: px(her().min.y),
            width: px(wide),
            height: px(her().height()),
            ..Default::default()
        };
        // The screen probe recognizes white strokes one cell wide between black cells.
        let cell = crate::figure::CELL as f32;
        let edge = (her().width() - cell) / 2.0;
        let mut x = her().min.x;
        for (width, color) in [
            (edge, Color::BLACK),
            (cell, Color::WHITE),
            (edge, Color::BLACK),
        ] {
            commands.spawn((
                place(x, width),
                BackgroundColor(color),
                UiTargetCamera(camera),
                Hers,
            ));
            x += width;
        }
        let none = BackgroundColor(Color::NONE);
        let left = her().min.x - 4.0;
        commands.spawn((
            place(0.0, left),
            none,
            UiTargetCamera(camera),
            LineBox,
            Hers,
        ));
    }

    fn obey(
        told: Res<Told>,
        mut shown: ResMut<Shown>,
        own: Query<Entity, With<PrimaryWindow>>,
        hers: Query<Entity, With<Hers>>,
        mut windows: Query<(&mut Window, Has<FoxWindow>)>,
        mut exits: MessageWriter<AppExit>,
        mut commands: Commands,
        mut frames: Local<u32>,
    ) {
        *frames += 1;
        let Ok(told) = told.0.lock() else { return };
        for line in told.try_iter() {
            match line.as_str() {
                "line" => shown.0.line = true,
                "close" => shown.0.line = false,
                "deaf" => shown.0.hears = false,
                "hears" => shown.0.hears = true,
                "frames" => println!("frames {}", std::mem::take(&mut *frames)),
                "minimize" => {
                    if let Some((mut own, _)) =
                        own.single().ok().and_then(|own| windows.get_mut(own).ok())
                    {
                        own.set_minimized(true);
                    }
                }
                "away" => hers.iter().for_each(|part| commands.entity(part).despawn()),
                "back" => commands.run_system_cached(spawn_her),
                "own gone" => own.iter().for_each(|own| commands.entity(own).despawn()),
                _ => {
                    exits.write(AppExit::Success);
                }
            }
            println!("did {line}");
        }
        // As her body does: Bevy takes it only from a window that is there already.
        let line = shown.0.line;
        for (mut window, hers) in &mut windows {
            if hers && window.ime_enabled != line {
                window.ime_enabled = line;
            }
        }
    }

    fn hear(
        fox: Query<(Entity, &Window), With<FoxWindow>>,
        mut did: MessageReader<Did>,
        mut keys: MessageReader<KeyboardInput>,
        mut ime: MessageReader<Ime>,
        mut focus: MessageReader<WindowFocused>,
        mut before: Local<Option<WindowPosition>>,
    ) {
        let Ok((fox, window)) = fox.single() else {
            return;
        };
        let name = |window: Entity| if window == fox { "fox" } else { "own" };
        for did in did.read() {
            println!("{did:?}");
        }
        for focus in focus.read() {
            println!("{} focused {}", name(focus.window), focus.focused);
        }
        for key in keys.read() {
            let way = if key.state == ButtonState::Pressed {
                "key"
            } else {
                "up"
            };
            println!("{} {way} {:?}", name(key.window), key.logical_key);
        }
        for ime in ime.read() {
            if let Ime::Commit { window, value } = ime {
                println!("{} commit {value}", name(*window));
            }
        }
        if *before != Some(window.position) {
            *before = Some(window.position);
            println!("at {:?} scale {}", window.position, window.scale_factor());
        }
    }

    /// She follows the mouse while its button is down, and a click is no drag.
    fn drag(
        mut fox: Query<(Entity, &mut Window), With<FoxWindow>>,
        mut buttons: MessageReader<MouseButtonInput>,
        mouse: Res<Mouse>,
        mut held: Local<Option<(Vec2, bool)>>,
    ) {
        let (Ok((fox, mut window)), Some(mouse)) = (fox.single_mut(), mouse.0) else {
            return;
        };
        let WindowPosition::At(at) = window.position else {
            return;
        };
        for button in buttons.read().filter(|button| button.window == fox) {
            if button.state == ButtonState::Pressed {
                *held = Some((mouse - at.as_vec2(), false));
            } else if let Some((_, dragged)) = held.take() {
                println!("{}", if dragged { "dragged" } else { "clicked" });
            }
        }
        if let Some((from, dragged)) = &mut *held {
            let to = (mouse - *from).round().as_ivec2();
            if to != at {
                *dragged = true;
                window.position = WindowPosition::At(to);
            }
        }
    }

    fn solid(
        shown: Res<Shown>,
        mut solid: Query<&mut Solid>,
        mut line: Query<&mut BackgroundColor, With<LineBox>>,
    ) {
        let line_open = shown.0.line;
        let mut taken = her();
        if line_open {
            taken.min.x = 0.0;
        }
        let now = Solid(vec![taken]);
        for mut solid in &mut solid {
            solid.set_if_neq(now.clone());
        }
        let ink = if line_open {
            Color::srgb_u8(30, 22, 19)
        } else {
            Color::NONE
        };
        for mut line in &mut line {
            line.set_if_neq(BackgroundColor(ink));
        }
    }
}
