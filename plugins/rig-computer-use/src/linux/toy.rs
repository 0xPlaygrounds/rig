//! Her Bevy window as a surface of wlr's layer shell, above all others. Bevy's renderer draws on it as
//! on any window's, and the compositor's input for it becomes Bevy's own messages.
//!
//! `layer` has the surface, `listen` the thread that sleeps until the compositor says something. The
//! systems here do the rest, where Bevy has winit's runner for its windows.

mod kwin;
mod layer;
mod listen;
#[cfg(feature = "companion")]
mod locks;
mod places;

#[cfg(feature = "companion")]
pub use locks::follow as tell_locks;

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bevy::input::keyboard::KeyboardInput;
use bevy::input::mouse::MouseButtonInput;
use bevy::input::{InputSystems, mouse::MouseButton};
use bevy::log::warn;
use bevy::math::{DVec2, IVec2, UVec2, Vec2};
use bevy::render::sync_world::RenderEntity;
use bevy::render::view::{ExtractedWindow, SurfaceData};
use bevy::render::{Extract, ExtractSchedule, RenderApp};
use bevy::window::{
    CursorEntered, CursorIcon, CursorLeft, CursorMoved, HasWindows, Monitor, OnMonitor,
    RawHandleWrapper, SystemCursorIcon, Window, WindowCreated, WindowEvent, WindowFocused,
    WindowPosition, WindowResized, WindowScaleFactorChanged, WindowWrapper,
};
use rig_basics::orchestrator::TalkKey;
use rig_harness::prelude::*;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::{
    Shape, WpCursorShapeDeviceV1,
};

use self::layer::{Asks, Layers, Probe, Screen, Sheet, Typing};
use self::listen::Told;
pub use self::places::KeptIn;
use self::places::Places;
use crate::fox::{SCALE, SIDE};
use crate::screen::lock;
use crate::toy::{Did, FoxWindow, KeyName, Mouse, Shown, Solid, ToySystems, WINDOW};

/// How long until she looks for a place again when the compositor took hers.
const AGAIN: Duration = Duration::from_secs(1);

/// Gives the fox's window its surface on the person's desktop. For the plugins' `finish`, once Bevy's
/// renderer is there: without one there is no fox.
pub fn add(app: &mut App) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        warn!("no fox: nothing here draws windows");
        return;
    };
    render.add_systems(ExtractSchedule, commit);
    app.init_resource::<Mouse>()
        .add_message::<TalkKey>()
        .add_systems(
            PreUpdate,
            hear.before(InputSystems).run_if(resource_exists::<Toy>),
        )
        .add_systems(
            Last,
            (
                begin
                    .run_if(not(resource_exists::<Toy>))
                    .run_if(not(resource_exists::<Reaching>)),
                meet.run_if(resource_exists::<Reaching>),
                tend.run_if(resource_exists::<Toy>),
            )
                .chain()
                .in_set(ToySystems::System),
        );
}

/// Her place on the desktop.
#[derive(Resource)]
struct Toy {
    layers: Layers,
    told: Mutex<Receiver<Told>>,
    screens: Vec<Screen>,
    /// The surface her window has.
    sheet: Option<Arc<Sheet>>,
    /// The one it is about to have.
    coming: Option<Coming>,
    /// Not before this is she put on a screen.
    again: Option<Instant>,
    /// Where she lives, and where her middle was among all screens when this was last looked at.
    places: Places,
    at: DVec2,
    /// Let go of after a press, so she may be over another screen.
    dropped: bool,
    /// The mouse is on her.
    over: bool,
    /// What shapes the mouse, and the number it asks for.
    cursor: Option<(WpCursorShapeDeviceV1, u32)>,
    shape: Option<Shape>,
    can_type: bool,
    /// Listened to only while the line is open.
    keyboard: Option<Typing>,
    /// What its keys mean is known. Only then does she take them: else nobody could close the line, nor
    /// type anywhere else.
    reads: bool,
    /// What they mean cannot be known, for as long as this line is open.
    deaf: bool,
    /// How often the keys went although the line is open: each time they are asked for
    /// anew.
    lost: u32,
}

/// A surface on its way.
enum Coming {
    /// Finding out which screen the person is at, and how much of it is free.
    Probing {
        probe: Probe,
        screen: Option<u32>,
        free: Option<IVec2>,
        /// Where her window is to be among all screens, if not in the corner.
        place: Option<DVec2>,
    },
    /// Waiting for the compositor to place it at this, in logical pixels of the free part.
    Placing(Arc<Sheet>, DVec2),
}

impl Toy {
    /// Has a surface made on `screen`, or where the person is.
    fn probe(&mut self, screen: Option<&Screen>, place: Option<DVec2>) {
        let screen = screen.or(match self.screens.as_slice() {
            [only] => Some(only),
            _ => None,
        });
        self.coming = Some(Coming::Probing {
            probe: self.layers.probe(screen),
            screen: screen.map(|screen| screen.number),
            free: None,
            place,
        });
    }

    /// Makes her surface once it is known where.
    fn lay(&mut self) {
        let Some(Coming::Probing {
            screen: Some(number),
            free: Some(free),
            place,
            ..
        }) = &self.coming
        else {
            return;
        };
        let Some(screen) = self.screens.iter().find(|screen| screen.number == *number) else {
            return;
        };
        let (free, place) = (free.as_dvec2(), *place);
        // Bars are taken to be at the top and the left: the compositor does not say.
        let origin = screen.at.as_dvec2() + screen.size.as_dvec2() - free;
        let window = Vec2::from(WINDOW).as_dvec2();
        // She is at the middle of a larger window.
        let side = DVec2::splat((SIDE / SCALE) as f64);
        let most = free - (window + side) / 2.0;
        let place = match place {
            Some(place) => (place - origin).min(most).max((side - window) / 2.0),
            None => {
                let at = self.places.on(screen.name.as_deref(), screen.size);
                let at = at + screen.at.as_dvec2() - origin - window / 2.0;
                at.min(most).max((side - window) / 2.0)
            }
        };
        let sheet = self.layers.sheet(screen, origin, place);
        self.coming = Some(Coming::Placing(Arc::new(sheet), place));
    }

    /// Without her nothing is on the desktop. The connection stays for when she is back.
    fn quit(&mut self) {
        self.sheet = None;
        self.coming = None;
        self.over = false;
        self.unlisten();
    }

    /// Lets go of the keyboard.
    fn unlisten(&mut self) {
        self.reads = false;
        if let Some(keyboard) = self.keyboard.take() {
            keyboard.release();
        }
    }
}

/// The connection on its way, with what the compositor says on it.
#[derive(Resource)]
struct Reaching(Mutex<Receiver<Result<(Layers, Receiver<Told>), String>>>);

/// Connects to the compositor at `socket`, or else to the person's own, on the thread that then listens
/// to it: one that does not answer holds up nothing else.
fn reach(socket: Option<PathBuf>, wake: Wake) -> Result<Reaching, String> {
    let (tell, reached) = channel();
    let live = move || {
        let (say, told) = channel();
        match Layers::connect(socket.as_deref(), say) {
            Ok((layers, listener, queue)) => {
                if tell.send(Ok((layers, told))).is_ok() {
                    wake.wake();
                    listener.live(queue, &wake);
                }
            }
            Err(why) => {
                tell.send(Err(why)).ok();
                wake.wake();
            }
        }
    };
    thread::Builder::new()
        .name("fox-screen".to_owned())
        .spawn(live)
        .map_err(|why| why.to_string())?;
    Ok(Reaching(Mutex::new(reached)))
}

/// Looks for the compositor when she is first wanted.
fn begin(her: Query<(), Added<FoxWindow>>, wake: Res<Wake>, mut commands: Commands) {
    if her.is_empty() {
        return;
    }
    match reach(None, wake.clone()) {
        Ok(reaching) => commands.insert_resource(reaching),
        Err(why) => warn!("no fox: {why}"),
    }
}

/// Goes on once the compositor answered.
fn meet(reaching: Res<Reaching>, kept: Option<Res<KeptIn>>, mut commands: Commands) {
    let Ok(reached) = lock(&reaching.0).try_recv() else {
        return;
    };
    commands.remove_resource::<Reaching>();
    match reached {
        Ok((layers, told)) => commands.insert_resource(Toy {
            layers,
            told: Mutex::new(told),
            screens: Vec::new(),
            sheet: None,
            coming: None,
            again: None,
            places: Places::open(kept.as_ref().map(|kept| kept.0.as_path())),
            at: DVec2::ZERO,
            dropped: false,
            over: false,
            cursor: None,
            shape: None,
            can_type: false,
            keyboard: None,
            reads: false,
            deaf: false,
            lost: 0,
        }),
        Err(why) => warn!("no fox: this desktop has no place for her: {why}"),
    }
}

/// Writes an input message as winit's runner does: by itself, and as one of all kinds.
fn say<M: Message + Clone>(world: &mut World, message: M)
where
    WindowEvent: From<M>,
{
    world.write_message(WindowEvent::from(message.clone()));
    world.write_message(message);
}

/// Takes note of `what` in the companion's trial.
pub(crate) fn trace(what: &str) {
    if cfg!(feature = "companion-trial") && std::env::var_os("COMPANION_LOG").is_some() {
        let at = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        eprintln!("TRACE {} {what}", at.as_millis());
    }
}

/// Takes in what the compositor said.
fn hear(world: &mut World) {
    world.resource_scope(|world, mut toy: Mut<Toy>| {
        let told: Vec<Told> = lock(&toy.told).try_iter().collect();
        if told.is_empty() {
            return;
        }
        let mut her = world.query_filtered::<Entity, (With<FoxWindow>, With<Window>)>();
        let her = her.iter(world).next();
        for told in told {
            match &told {
                Told::Focused(it) => trace(&format!("told focused {it}")),
                Told::Reads(it) => trace(&format!("told reads {it}")),
                Told::LetGo => trace("told let go"),
                Told::Key { state, .. } => trace(&format!("told a key {state:?}")),
                _ => {}
            }
            // What is about a surface or a key means nothing without her.
            let window = match told {
                Told::Screens(screens) => {
                    screens_are(world, &mut toy, screens, her);
                    continue;
                }
                Told::CanType(can) => {
                    toy.can_type = can;
                    if !can {
                        // It never speaks again, also when there is another.
                        toy.unlisten();
                    }
                    continue;
                }
                Told::Reads(reads) => {
                    if !reads {
                        toy.unlisten();
                    }
                    (toy.reads, toy.deaf) = (reads, !reads);
                    continue;
                }
                Told::Called => {
                    world.write_message(Did::Called);
                    continue;
                }
                Told::Talk(key) => {
                    world.write_message(key);
                    continue;
                }
                Told::TalkIs(name) => {
                    world.insert_resource(KeyName(Some(name)));
                    continue;
                }
                Told::LetGo => {
                    let window = her.and_then(|her| world.get::<Window>(her));
                    if !line(world.get_resource::<Shown>()) {
                        toy.unlisten();
                    } else if window.is_some_and(|window| !window.focused) {
                        // A line was opened while the keys of the one before were on their
                        // way back. Where no window takes them, sway then gives them to
                        // nobody, though she asked for them again.
                        toy.lost += 1;
                    }
                    continue;
                }
                _ => her,
            };
            if let Some(window) = window {
                hear_one(world, &mut toy, window, told);
            }
        }
    });
}

fn hear_one(world: &mut World, toy: &mut Toy, window: Entity, told: Told) {
    match told {
        Told::Free(surface, size) => {
            if let Some(Coming::Probing { probe, free, .. }) = &mut toy.coming
                && probe.surface == surface
            {
                *free = Some(size);
                toy.lay();
            }
        }
        Told::On(surface, output) => {
            let on = toy.screens.iter().find(|screen| screen.output == output);
            let on = on.map(|screen| screen.number);
            if let Some(Coming::Probing { probe, screen, .. }) = &mut toy.coming
                && probe.surface == surface
            {
                *screen = on;
                toy.lay();
            }
        }
        Told::Placed(surface) => {
            // It says so again now and then.
            if let Some(Coming::Placing(sheet, place)) = &toy.coming
                && sheet.surface == surface
            {
                let (sheet, place) = (sheet.clone(), *place);
                toy.coming = None;
                place_her(world, toy, window, sheet, place);
            }
        }
        Told::Closed(surface) => {
            let coming = match &toy.coming {
                Some(Coming::Probing { probe, .. }) => probe.surface == surface,
                Some(Coming::Placing(sheet, _)) => sheet.surface == surface,
                None => false,
            };
            if toy
                .sheet
                .as_ref()
                .is_some_and(|sheet| sheet.surface == surface)
            {
                lose(world, toy, window);
            } else if !coming {
                return;
            }
            toy.coming = None;
            toy.again = Some(Instant::now() + AGAIN);
        }
        Told::Over => {
            toy.screens.clear();
            toy.coming = None;
            lose(world, toy, window);
        }
        Told::Shapes(device, serial) => {
            toy.cursor = Some((device, serial));
            toy.shape = None;
        }
        Told::Moved(at) => {
            let Some((scale, place)) = place_of(world, window) else {
                return;
            };
            let Some(origin) = toy.sheet.as_ref().map(|sheet| sheet.origin) else {
                return;
            };
            // Her window may have moved since the compositor said this, so what is relative to it is
            // worked out here.
            let position = (at - origin - place / scale).as_vec2();
            world.insert_resource(Mouse(Some((at * scale).as_vec2())));
            if !std::mem::replace(&mut toy.over, true) {
                say(world, CursorEntered { window });
            }
            if let Some(mut her) = world.get_mut::<Window>(window) {
                let her = her.bypass_change_detection();
                let delta = her.cursor_position().map(|before| position - before);
                her.set_physical_cursor_position(Some(position.as_dvec2() * scale));
                say(
                    world,
                    CursorMoved {
                        window,
                        position,
                        delta,
                    },
                );
            }
        }
        Told::Left => leave(world, toy, window),
        Told::Button(button, state) => {
            toy.dropped |= button == MouseButton::Left && !state.is_pressed();
            say(
                world,
                MouseButtonInput {
                    button,
                    state,
                    window,
                },
            );
        }
        Told::Key {
            code,
            key,
            text,
            state,
            repeat,
        } => say(
            world,
            KeyboardInput {
                key_code: code,
                logical_key: key,
                state,
                text: text.map(Into::into),
                repeat,
                window,
            },
        ),
        Told::Focused(focused) => {
            if let Some(mut her) = world.get_mut::<Window>(window)
                && her.focused != focused
            {
                her.focused = focused;
                say(world, WindowFocused { window, focused });
            }
        }
        Told::Screens(_)
        | Told::CanType(_)
        | Told::Reads(_)
        | Told::Called
        | Told::Talk(_)
        | Told::TalkIs(_)
        | Told::LetGo => {}
    }
}

/// Her surface is gone, and she is not drawn.
fn lose(world: &mut World, toy: &mut Toy, window: Entity) {
    toy.sheet = None;
    world.entity_mut(window).remove::<RawHandleWrapper>();
    leave(world, toy, window);
}

/// The mouse is no longer on her.
fn leave(world: &mut World, toy: &mut Toy, window: Entity) {
    if !std::mem::take(&mut toy.over) {
        return;
    }
    world.insert_resource(Mouse(None));
    if let Some(mut her) = world.get_mut::<Window>(window) {
        her.bypass_change_detection()
            .set_physical_cursor_position(None);
    }
    say(world, CursorLeft { window });
}

/// Her window's scale, and its place in physical pixels.
fn place_of(world: &World, window: Entity) -> Option<(f64, DVec2)> {
    let window = world.get::<Window>(window)?;
    let WindowPosition::At(place) = window.position else {
        return None;
    };
    Some((f64::from(window.scale_factor()), place.as_dvec2()))
}

/// Gives her window the surface `sheet`, which the compositor put at `place`.
fn place_her(world: &mut World, toy: &mut Toy, window: Entity, sheet: Arc<Sheet>, place: DVec2) {
    // On the surface before this one.
    leave(world, toy, window);
    let Ok(handle) = RawHandleWrapper::new(&WindowWrapper::new(sheet.clone())) else {
        return;
    };
    toy.at = sheet.origin + place + Vec2::from(WINDOW).as_dvec2() / 2.0;
    let scale = sheet.screen.scale;
    let [width, height] = WINDOW;
    let size = (Vec2::new(width, height) * scale).round().as_uvec2();
    if let Some(mut her) = world.get_mut::<Window>(window) {
        her.resolution.set_scale_factor(scale);
        her.resolution.set_physical_resolution(size.x, size.y);
        let place = (place * f64::from(scale)).round().as_ivec2();
        her.position = WindowPosition::At(place);
    }
    let mut monitors = world.query::<(Entity, &Monitor)>();
    let mut monitors = monitors.iter(world);
    let on = monitors.find(|(_, monitor)| monitor.name == sheet.screen.name);
    let on = on.map(|(monitor, _)| OnMonitor(monitor));
    let mut her = world.entity_mut(window);
    if let Some(on) = on {
        her.insert(on);
    }
    let first = !her.contains::<RawHandleWrapper>();
    her.insert(handle);
    if first {
        say(world, WindowCreated { window });
    }
    let scale_factor = f64::from(scale);
    say(
        world,
        WindowScaleFactorChanged {
            window,
            scale_factor,
        },
    );
    say(
        world,
        WindowResized {
            window,
            width,
            height,
        },
    );
    toy.sheet = Some(sheet);
    // The renderer takes it up in the frame after it let go of the one before.
    if let Some(wake) = world.get_resource::<Wake>() {
        wake.wake();
    }
}

/// A screen that this told Bevy of, where winit does not.
#[derive(Component)]
struct Ours;

/// Takes in the screens there are, and has her anew on hers when that changed.
fn screens_are(world: &mut World, toy: &mut Toy, screens: Vec<Screen>, her: Option<Entity>) {
    toy.screens = screens;
    toy.again = None;
    let mut ours = world.query_filtered::<Entity, With<Ours>>();
    for monitor in ours.iter(world).collect::<Vec<_>>() {
        // Else her window would go with it.
        world.entity_mut(monitor).remove::<HasWindows>();
        world.despawn(monitor);
    }
    let mut known = world.query::<&Monitor>();
    let known: Vec<Option<String>> = known.iter(world).map(|one| one.name.clone()).collect();
    for screen in &toy.screens {
        if known.contains(&screen.name) {
            continue;
        }
        let physical = |of: IVec2| (of.as_vec2() * screen.scale).round().as_ivec2();
        let UVec2 { x, y } = physical(screen.size).as_uvec2();
        let monitor = Monitor {
            name: screen.name.clone(),
            physical_width: x,
            physical_height: y,
            physical_position: physical(screen.at),
            refresh_rate_millihertz: None,
            scale_factor: f64::from(screen.scale),
            video_modes: Vec::new(),
        };
        let on = toy.sheet.as_ref();
        let on = on.is_some_and(|sheet| sheet.screen.number == screen.number);
        let monitor = world.spawn((Ours, monitor)).id();
        if let Some(her) = her.filter(|_| on) {
            world.entity_mut(her).insert(OnMonitor(monitor));
        }
    }
    let Some(sheet) = &toy.sheet else {
        // What was asked of the screens before may not be so any more.
        toy.coming = None;
        return;
    };
    let mut screens = toy.screens.iter();
    let now = screens.find(|screen| screen.number == sheet.screen.number);
    if let Some(now) = now.filter(|now| !now.is_as(&sheet.screen)).cloned() {
        toy.probe(Some(&now), None);
    }
}

fn line(shown: Option<&Shown>) -> bool {
    shown.is_some_and(|shown| shown.0.line)
}

/// Sees that she has a surface on the screen she was dropped on, the keyboard while the line is open,
/// and the mouse its shape.
fn tend(
    mut toy: ResMut<Toy>,
    her: Query<(&Window, Option<&CursorIcon>), With<FoxWindow>>,
    shown: Option<Res<Shown>>,
    mut mouse: ResMut<Mouse>,
    mut did: MessageWriter<Did>,
) {
    let toy = toy.bypass_change_detection();
    let Ok((window, icon)) = her.single() else {
        toy.quit();
        mouse.set_if_neq(Mouse(None));
        return;
    };
    let dropped = std::mem::take(&mut toy.dropped);
    if let Some(sheet) = toy.sheet.clone() {
        if dropped && let WindowPosition::At(place) = window.position {
            let place = sheet.origin + place.as_dvec2() / f64::from(window.scale_factor());
            let middle = place + Vec2::from(WINDOW).as_dvec2() / 2.0;
            let mut screens = toy.screens.iter();
            let on = screens.find(|screen| screen.has(middle)).cloned();
            // A tap, and a finger that only petted her, leave her where she was.
            if middle.distance(toy.at) > 2.0
                && let Some(on) = &on
                && let Some(name) = &on.name
            {
                toy.at = middle;
                toy.places.keep(name, on.size, middle - on.at.as_dvec2());
            }
            if let Some(on) = on.filter(|on| on.number != sheet.screen.number) {
                toy.probe(Some(&on), Some(place));
            }
        }
        if !line(shown.as_deref()) {
            toy.deaf = false;
        } else if !toy.can_type || toy.deaf {
            // Nothing can be written in it, and no key would close it.
            did.write(Did::Wrote(None));
        } else if toy.keyboard.is_none() {
            toy.keyboard = Some(toy.layers.keyboard());
        }
        let shape = match icon {
            Some(CursorIcon::System(SystemCursorIcon::Pointer)) => Shape::Pointer,
            Some(CursorIcon::System(SystemCursorIcon::Grab)) => Shape::Grab,
            Some(CursorIcon::System(SystemCursorIcon::Grabbing)) => Shape::Grabbing,
            Some(CursorIcon::System(SystemCursorIcon::Move)) => Shape::Move,
            Some(CursorIcon::System(SystemCursorIcon::Text)) => Shape::Text,
            _ => Shape::Default,
        };
        if toy.shape != Some(shape)
            && let Some((device, serial)) = &toy.cursor
        {
            device.set_shape(*serial, shape);
            toy.shape = Some(shape);
        }
    } else if toy.coming.is_none()
        && !toy.screens.is_empty()
        && toy.again.is_none_or(|again| again <= Instant::now())
    {
        let last = toy.places.last();
        let last = last.and_then(|last| {
            let mut screens = toy.screens.iter();
            screens.find(|screen| screen.name.as_deref() == Some(last))
        });
        toy.probe(last.cloned().as_ref(), None);
    }
    toy.layers.flush();
}

/// Tells the compositor where her window is, where it takes the mouse and whether it takes the keys.
///
/// Bevy's renderer commits the same surface as it presents. A commit between its own requests would
/// take up a picture with half of what belongs to it, which ends the connection where the driver uses
/// explicit sync. While Bevy extracts, the renderer rests, drawn side by side with the app or not. This
/// is also right after `Last`, so a change takes effect in its own frame, with or without a picture.
fn commit(
    toy: Extract<Option<Res<Toy>>>,
    her: Extract<Query<(RenderEntity, &Window, &Solid), With<RawHandleWrapper>>>,
    shown: Extract<Option<Res<Shown>>>,
    mut before: Local<Option<(WlSurface, Asks)>>,
    mut lost: Local<u32>,
    mut commands: Commands,
) {
    let Some(toy) = toy.as_ref() else {
        return;
    };
    let Some(sheet) = &toy.sheet else {
        *before = None;
        return;
    };
    let Ok((entity, window, solid)) = her.single() else {
        return;
    };
    let WindowPosition::At(place) = window.position else {
        return;
    };
    let last = before.take();
    if last.as_ref().is_some_and(|(on, _)| *on != sheet.surface) {
        // Bevy keeps to the first surface of a window as long as it has one.
        commands
            .entity(entity)
            .remove::<(ExtractedWindow, RawHandleWrapper, SurfaceData)>();
    }
    let last = last.filter(|(on, _)| *on == sheet.surface);
    let last = last.map(|(_, asks)| asks);
    let asks = Asks {
        place: (place.as_dvec2() / f64::from(window.scale_factor()))
            .round()
            .as_ivec2(),
        solid: solid.0.clone(),
        keys: toy.reads && line(shown.as_ref().map(|shown| &**shown)),
    };
    let anew = std::mem::replace(&mut *lost, toy.lost) != toy.lost && asks.keys;
    if anew {
        let none = Asks {
            keys: false,
            ..asks.clone()
        };
        toy.layers.commit(sheet, &none);
    }
    if anew || last.as_ref() != Some(&asks) {
        let had = last.is_some_and(|last| last.keys);
        if had != asks.keys {
            trace(&format!("asks for the keys: {}", asks.keys));
        }
        toy.layers.commit(sheet, &asks);
        if had && !asks.keys {
            toy.layers.let_go();
        }
        toy.layers.flush();
    }
    *before = Some((sheet.surface.clone(), asks));
}

#[cfg(test)]
mod tests;
