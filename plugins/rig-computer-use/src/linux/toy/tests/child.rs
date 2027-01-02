//! The app the tests start: this test program again, in which Rig, or an app without winit, has her
//! window. Winit wants a process's first thread, which libtest does not give a test, so this runs
//! before libtest does.
//!
//! It draws a square for her and a box for the line, writes what it hears to `log`, and does what is
//! in `order`.

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use bevy::camera::{Camera, Camera2d, ClearColorConfig, RenderTarget};
use bevy::color::Color;
use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::math::{Rect, Vec2};
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::ui::{BackgroundColor, Node, PositionType, UiTargetCamera, px};
use bevy::window::{
    CompositeAlphaMode, CursorOptions, Monitor, OnMonitor, PresentMode, PrimaryWindow, Window,
    WindowEvent, WindowPosition, WindowRef,
};
use rig_harness::harness_protocol::Invocation;
use rig_harness::prelude::*;

use crate::fox::{Look, Mood};
use crate::toy::{Did, FoxWindow, Mouse, Shown, Solid, ToySystems, WINDOW, her as hers};

#[used]
#[unsafe(link_section = ".init_array")]
static BEFORE_LIBTEST: extern "C" fn() = {
    extern "C" fn start() {
        let Some(kind) = std::env::var_os("RIG_TOY") else {
            return;
        };
        let begun = Instant::now();
        let dir = std::env::var_os("RIG_TOY_DIR").map(PathBuf::from);
        let dir = dir.unwrap_or_default();
        let Ok(log) = File::create(dir.join("log")) else {
            return;
        };
        let mut app = match &*kind.to_string_lossy() {
            "window" | "alone" | "fifo" => rig(),
            kind => plain(matches!(kind, "terminal" | "ink" | "ink-home")),
        };
        let mut last = log.try_clone().ok();
        app.add_plugins(Stand {
            kind: kind.to_string_lossy().into_owned(),
            log,
            dir,
            begun,
        });
        let exit = rig_harness::run(app);
        if let Some(log) = &mut last {
            writeln!(log, "ended {exit:?}").ok();
        }
        std::process::exit(0);
    }
    start
};

/// Rig with its window.
fn rig() -> App {
    let mut app = App::new();
    app.insert_resource(Invoked {
        args: Invocation::parse(&["--window"]).unwrap_or_default(),
        terminal: false,
    })
    .add_plugins((
        HeadlessPlugins,
        RigHarnessPlugins,
        rig_tui::TuiPlugin,
        rig_tui::WindowPlugin,
    ));
    app
}

/// Rig's own loop, as in a terminal: with Bevy's renderer if it `draws`, and no winit.
fn plain(draws: bool) -> App {
    let mut app = App::new();
    app.add_plugins(HeadlessPlugins);
    if draws {
        let Some(renderer) = bevy_tasks::block_on(crate::draws::renderer()) else {
            return app;
        };
        let plugins = rig_tui::window_plugins(None, renderer)
            .disable::<bevy::winit::WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>();
        app.add_plugins(plugins);
    }
    app
}

/// Stands in for what she looks like and does, and writes all down.
struct Stand {
    kind: String,
    log: File,
    dir: PathBuf,
    begun: Instant,
}

#[derive(Resource)]
struct Log {
    file: File,
    dir: PathBuf,
    frames: Arc<AtomicUsize>,
    /// How many milliseconds apart it is woken, if at all.
    busy: Arc<AtomicU64>,
}

impl Log {
    fn say(&mut self, what: impl std::fmt::Display) {
        writeln!(self.file, "{what}").ok();
    }
}

/// The milliseconds since `begun`, and what memory is this process's own.
fn so_far(begun: Instant) -> String {
    let rollup = fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let of = |name: &str| {
        let line = rollup.lines().find(|line| line.starts_with(name));
        let line = line.and_then(|line| line.split_whitespace().nth(1));
        line.and_then(|kb| kb.parse::<u64>().ok())
            .unwrap_or_default()
            / 1024
    };
    let (all, own) = (of("Rss:"), of("Private_Dirty:") + of("Private_Clean:"));
    format!(
        "after {} ms, {all} MB, {own} its own",
        begun.elapsed().as_millis()
    )
}

impl Plugin for Stand {
    fn build(&self, app: &mut App) {
        let Ok(file) = self.log.try_clone() else {
            return;
        };
        let mut log = Log {
            file,
            dir: self.dir.clone(),
            frames: Arc::default(),
            busy: Arc::default(),
        };
        log.say(format!("built {}", so_far(self.begun)));
        app.insert_resource(log);
    }

    fn finish(&self, app: &mut App) {
        let begun = self.begun;
        app.add_systems(PostStartup, move |mut log: ResMut<Log>, wake: Res<Wake>| {
            log.say(format!("ready {}", so_far(begun)));
            watch(&log, wake.clone());
        })
        .add_systems(First, obey);
        if self.kind == "fifo" {
            app.add_systems(PreStartup, |mut window: Single<&mut Window>| {
                window.present_mode = PresentMode::Fifo;
            });
        }
        if let Some(file) = std::env::var_os("RIG_TOY_PLACES") {
            app.insert_resource(super::super::KeptIn(file.into()));
        }
        if self.kind.starts_with("ink") {
            crate::toy::body::add(app);
            super::super::add(app);
            app.insert_resource(LongestSleep(crate::toy::REST))
                .insert_resource(Shown(moods(Mood::Resting)))
                .add_message::<Did>()
                .add_systems(Startup, |mut commands: Commands| {
                    let mut window = commands.spawn((FoxWindow, crate::face::surface()));
                    window.insert(PrimaryWindow).remove::<CursorOptions>();
                });
            return;
        }
        if !matches!(self.kind.as_str(), "window" | "terminal") {
            return;
        }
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
        app.insert_resource(Shown(resting))
            .add_message::<Did>()
            .init_resource::<Line>()
            .add_systems(Startup, appear)
            .add_systems(Update, (hear, answer).chain().in_set(ToySystems::Face))
            .add_systems(PostUpdate, (draw, note_editor).in_set(ToySystems::Body))
            .add_systems(
                Last,
                move |her: Query<
                    (),
                    (With<FoxWindow>, Changed<bevy::window::RawHandleWrapper>),
                >,
                      on: Query<&OnMonitor, With<FoxWindow>>,
                      monitors: Query<&Monitor>,
                      mut placed: Local<usize>,
                      mut log: ResMut<Log>| {
                    // The second frame after is the first with a picture.
                    if !her.is_empty() {
                        *placed = 1;
                    } else if *placed > 0 {
                        *placed += 1;
                        if *placed == 4 {
                            *placed = 0;
                            let on = on.iter().next();
                            let on = on.and_then(|on| monitors.get(on.0).ok());
                            let on = on.map(|on| {
                                let size = on.physical_size();
                                let name = on.name.as_deref().unwrap_or_default();
                                let at = on.physical_position;
                                format!("{name} {size} at {at} by {}", on.scale_factor)
                            });
                            log.say(format!("on {}", on.unwrap_or_default()));
                            log.say(format!("placed {}", so_far(begun)));
                        }
                    }
                },
            );
        super::super::add(app);
    }
}

/// Wakes the app when there is an order, or all the time while it is busy.
fn watch(log: &Log, wake: Wake) {
    let (order, count) = (log.dir.join("order"), log.dir.join("frames"));
    let (frames, busy) = (log.frames.clone(), log.busy.clone());
    thread::spawn(move || {
        loop {
            let apart = busy.load(Ordering::Relaxed);
            let busy = apart > 0;
            thread::sleep(Duration::from_millis(if busy { apart } else { 100 }));
            if busy {
                // Whole at once: half of it would be read as another number.
                let new = count.with_extension("new");
                let now = frames.load(Ordering::Relaxed).to_string();
                fs::write(&new, now)
                    .and_then(|()| fs::rename(&new, &count))
                    .ok();
            }
            if busy || order.exists() {
                wake.wake();
            }
        }
    });
}

/// How long this process ran in all, and its thread that listens to the compositor, in hundredths of a
/// second.
fn ran() -> [u64; 2] {
    let ticks = |stat: PathBuf| {
        let stat = fs::read_to_string(stat).unwrap_or_default();
        let after = stat.rsplit(") ").next().unwrap_or_default();
        let ticks = after.split(' ').skip(11).take(2);
        ticks.filter_map(|ticks| ticks.parse::<u64>().ok()).sum()
    };
    let threads = fs::read_dir("/proc/self/task")
        .into_iter()
        .flatten()
        .flatten();
    let listens = threads.map(|thread| thread.path()).find(|thread| {
        fs::read_to_string(thread.join("comm")).is_ok_and(|name| name.trim() == "fox-screen")
    });
    let listens = listens.map(|thread| ticks(thread.join("stat")));
    [
        ticks(PathBuf::from("/proc/self/stat")),
        listens.unwrap_or_default(),
    ]
}

fn obey(
    mut log: ResMut<Log>,
    mut told: Option<MessageWriter<Did>>,
    mut exit: MessageWriter<AppExit>,
    mut commands: Commands,
) {
    log.frames.fetch_add(1, Ordering::Relaxed);
    // Taken before it is read: the next one, which may come at any time, must not go with it.
    let taken = log.dir.join("order.taken");
    if fs::rename(log.dir.join("order"), &taken).is_err() {
        return;
    }
    let what = fs::read_to_string(taken).unwrap_or_default();
    match what.as_str() {
        "idle" => log.busy.store(0, Ordering::Relaxed),
        "busy" => log.busy.store(100, Ordering::Relaxed),
        "stream" => log.busy.store(1, Ordering::Relaxed),
        "cost" => {
            let ([all, listens], frames) = (ran(), log.frames.load(Ordering::Relaxed));
            log.say(format!(
                "cost {all} {listens} {frames} {}",
                so_far(Instant::now())
            ));
        }
        "call" => {
            if let Some(told) = &mut told {
                told.write(Did::Called);
            }
        }
        "window" => {
            commands.spawn(Window {
                title: "second".to_owned(),
                present_mode: PresentMode::Mailbox,
                ..Window::default()
            });
        }
        "exit" => {
            exit.write(AppExit::Success);
        }
        what => match what.split_once(' ') {
            Some(("fox", session)) => {
                let mut line = rig_ink::Line::default();
                let mut genome = rig_ink::Genome::default();
                // The family as it is once so many sessions were there.
                for one in 1..=session.parse().unwrap_or(0) {
                    genome = line.of(&format!("session {one}")).genome();
                }
                log.say(format!("fox {} {}", genome.name, genome.digits()));
                commands.insert_resource(crate::toy::Hers(genome));
            }
            Some(("look", number)) => {
                let number: usize = number.parse().unwrap_or(0);
                let mood = Mood::ALL.get(number).copied().unwrap_or(Mood::Resting);
                let mut look = moods(mood);
                (look.talk, look.reached) = match number {
                    6 => (crate::figure::Talk::Open, true),
                    7 => (crate::figure::Talk::None, false),
                    _ => (look.talk, true),
                };
                log.say(format!("look {number}"));
                commands.insert_resource(Shown(look));
            }
            _ => log.say(format!("no such order: {what}")),
        },
    }
}

fn moods(mood: Mood) -> Look {
    Look {
        mood,
        talk: crate::figure::Talk::None,
        reached: true,
        hears: mood == Mood::Resting,
        number: None,
        waits: false,
        line: false,
        said: None,
    }
}

/// The box of the line.
#[derive(Component)]
struct LineBox;

/// What is typed, the key that ended it, and where she was taken hold of.
#[derive(Resource, Default)]
struct Line {
    text: String,
    ended: Option<Key>,
    /// Where in her window, and where the mouse is in it now.
    grabbed: Option<Vec2>,
    cursor: Vec2,
    travelled: bool,
    held: Vec<Key>,
}

fn appear(mut commands: Commands, primary: Query<(), With<PrimaryWindow>>) {
    let [wide, high] = WINDOW;
    let mut her = commands.spawn((
        FoxWindow,
        Solid::default(),
        Window {
            title: "fox".to_owned(),
            resolution: (wide as u32, high as u32).into(),
            present_mode: PresentMode::AutoNoVsync,
            composite_alpha_mode: CompositeAlphaMode::PreMultiplied,
            transparent: true,
            decorations: false,
            focused: false,
            ..Window::default()
        },
    ));
    if primary.is_empty() {
        her.insert(PrimaryWindow);
    }
    let her = her.remove::<CursorOptions>().id();
    let camera = commands
        .spawn((
            Camera2d,
            Camera {
                order: 1,
                clear_color: ClearColorConfig::Custom(Color::NONE),
                ..Camera::default()
            },
            RenderTarget::Window(WindowRef::Entity(her)),
        ))
        .id();
    let block = |left: f32, wide: f32| Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(hers().min.y),
        width: px(wide),
        height: px(hers().height()),
        ..Node::default()
    };
    let middle = hers().min.x;
    commands.spawn((
        UiTargetCamera(camera),
        block(middle, hers().width()),
        BackgroundColor(Color::srgb_u8(255, 128, 0)),
    ));
    commands.spawn((
        LineBox,
        UiTargetCamera(camera),
        block(0.0, middle),
        BackgroundColor(Color::srgb_u8(40, 60, 200)),
        bevy::camera::visibility::Visibility::Hidden,
    ));
}

/// Does what the person does to her window, by Bevy's messages alone.
fn hear(
    mut events: MessageReader<WindowEvent>,
    mut her: Query<(Entity, &mut Window), With<FoxWindow>>,
    mouse: Res<Mouse>,
    shown: Res<Shown>,
    mut line: ResMut<Line>,
    mut told: MessageWriter<Did>,
    mut log: ResMut<Log>,
) {
    let Ok((entity, mut window)) = her.single_mut() else {
        return;
    };
    let open = shown.0.line;
    let WindowPosition::At(base) = window.position else {
        return;
    };
    let scale = window.scale_factor();
    for event in events.read() {
        match event {
            WindowEvent::MouseButtonInput(button) if button.window == entity => {
                let at = line.cursor;
                let down = button.state.is_pressed();
                let way = if down { "down" } else { "up" };
                let of = button.button;
                let all = mouse.0.unwrap_or_default();
                log.say(format!(
                    "{way} {of:?} {:.0},{:.0} of all {:.0},{:.0}",
                    at.x, at.y, all.x, all.y
                ));
                if down {
                    line.grabbed = Some(at);
                    line.travelled = false;
                } else if line.grabbed.take().is_some() && !line.travelled {
                    told.write(Did::Called);
                }
            }
            WindowEvent::CursorMoved(to) if to.window == entity => {
                line.cursor = to.position;
                if let Some(from) = line.grabbed {
                    let by = to.position - from;
                    line.travelled |= by.length() > 4.0;
                    if line.travelled {
                        // All of these messages are of where she was before them.
                        let place = base + (by * scale).round().as_ivec2();
                        window.position = WindowPosition::At(place);
                    }
                }
            }
            WindowEvent::CursorEntered(entered) if entered.window == entity => {
                log.say(format!("entered {:?}", mouse.0));
            }
            WindowEvent::CursorLeft(left) if left.window == entity => {
                log.say(format!("left {:?}", mouse.0));
            }
            WindowEvent::WindowScaleFactorChanged(scale) if scale.window == entity => {
                log.say(format!("scale {}", scale.scale_factor));
            }
            WindowEvent::WindowResized(size) if size.window == entity => {
                log.say(format!("size {} {}", size.width, size.height));
            }
            WindowEvent::WindowFocused(focus) if focus.window == entity => {
                // Several may come at once, of which the window has the last.
                log.say(format!("focused {}", focus.focused));
            }
            WindowEvent::KeyboardInput(key) if key.window == entity => {
                let KeyboardInput {
                    key_code,
                    logical_key,
                    state,
                    text,
                    repeat,
                    ..
                } = key;
                let again = if *repeat { " again" } else { "" };
                log.say(format!(
                    "key {state:?} {key_code:?} {logical_key:?} {text:?}{again}"
                ));
                if *state == ButtonState::Released {
                    line.held.retain(|held| held != logical_key);
                    if line.ended.take_if(|ended| ended == logical_key).is_some() {
                        let wrote = std::mem::take(&mut line.text);
                        let wrote = (*logical_key == Key::Enter).then_some(wrote);
                        told.write(Did::Wrote(wrote));
                    }
                    continue;
                }
                line.held.push(logical_key.clone());
                let command = [Key::Control, Key::Alt, Key::Super];
                match (logical_key, text) {
                    (Key::Enter | Key::Escape, _) => line.ended = Some(logical_key.clone()),
                    (_, Some(text))
                        if open && !line.held.iter().any(|key| command.contains(key)) =>
                    {
                        line.text.push_str(text);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    if let WindowPosition::At(place) = window.position {
        line.cursor -= (place - base).as_vec2() / scale;
    }
}

/// Opens and closes the line, as `face` does.
fn answer(mut told: MessageReader<Did>, mut shown: ResMut<Shown>, mut log: ResMut<Log>) {
    for did in told.read() {
        shown.0.line = *did == Did::Called;
        match did {
            Did::Called | Did::Stays => {}
            Did::Wrote(Some(text)) => log.say(format!("wrote {text}")),
            Did::Wrote(None) => log.say("never mind"),
        }
    }
}

fn draw(
    shown: Res<Shown>,
    mut solid: Query<&mut Solid>,
    mut line: Query<&mut bevy::camera::visibility::Visibility, With<LineBox>>,
) {
    use bevy::camera::visibility::Visibility;
    let her = hers();
    let open = shown.0.line;
    let mut parts = vec![her];
    parts.extend(open.then(|| Rect::new(0.0, her.min.y, her.min.x, her.max.y)));
    for mut solid in &mut solid {
        solid.set_if_neq(Solid(parts.clone()));
    }
    for mut line in &mut line {
        line.set_if_neq(if open {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

/// Nothing that is typed to her may show up there.
fn note_editor(
    editors: Query<&rig_tui::Editor, (With<rig_tui::MainEditor>, Changed<rig_tui::Editor>)>,
    mut log: ResMut<Log>,
) {
    for editor in &editors {
        if !editor.text().is_empty() {
            log.say(format!("rig's editor: {}", editor.text()));
        }
    }
}
