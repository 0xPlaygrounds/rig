//! The thread that sleeps until the compositor says something, and tells her window's systems.

use std::fs::File;
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::mpsc::Sender;
use std::thread;
use std::time::{Duration, Instant};

use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyCode, NativeKeyCode};
use bevy::input::mouse::MouseButton;
use bevy::log::warn;
use bevy::math::{DVec2, IVec2};
use bevy::winit::converters::convert_physical_key_code;
use rig_harness::prelude::Wake;
use wayland_client::backend::WaylandError;
use wayland_client::globals::{GlobalList, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer::WlBuffer,
    wl_callback::{self, WlCallback},
    wl_compositor::WlCompositor,
    wl_keyboard::{self, KeyState, WlKeyboard},
    wl_output::{self, Mode, Transform, WlOutput},
    wl_pointer::{self, WlPointer},
    wl_region::WlRegion,
    wl_registry::{self, WlRegistry},
    wl_seat::{self, Capability, WlSeat},
    wl_surface::{self, WlSurface},
    wl_touch::{self, WlTouch},
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1::WpCursorShapeDeviceV1,
    wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
};
use wayland_protocols::wp::relative_pointer::zv1::client::{
    zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1,
    zwp_relative_pointer_v1::{self, ZwpRelativePointerV1},
};
use wayland_protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3::ZwpTextInputManagerV3,
    zwp_text_input_v3::{self, ContentHint, ContentPurpose, ZwpTextInputV3},
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1,
    zxdg_output_v1::{self, ZxdgOutputV1},
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::ZwlrLayerShellV1,
    zwlr_layer_surface_v1::{self, ZwlrLayerSurfaceV1},
};
use winit::keyboard::PhysicalKey;
use winit::platform::scancode::PhysicalKeyExtScancode;

use super::kwin;
use super::layer::{Role, Screen, Spot};
use rig_basics::orchestrator::TalkKey;

use crate::linux::keys::Keys;
use crate::linux::shortcuts::{
    hyprland_global_shortcut_v1::{self, HyprlandGlobalShortcutV1},
    hyprland_global_shortcuts_manager_v1::HyprlandGlobalShortcutsManagerV1,
};
use crate::screen::{lock, text};

/// How long the compositor may take to give the keys to another window. If it never does, she lets go
/// of them all the same.
const BACK: Duration = Duration::from_millis(200);

/// What the compositor said. Places are among all screens, in logical pixels.
pub enum Told {
    Screens(Vec<Screen>),
    /// How much of a probe's screen bars leave free.
    Free(WlSurface, IVec2),
    /// The screen a probe is on.
    On(WlSurface, WlOutput),
    /// The surface may be drawn on.
    Placed(WlSurface),
    Closed(WlSurface),
    /// The mouse came, and this gives it a shape.
    Shapes(WpCursorShapeDeviceV1, u32),
    Moved(DVec2),
    Left,
    Button(MouseButton, ButtonState),
    /// Whether there is a keyboard at all.
    CanType(bool),
    /// Whether it is known what the keys of the keyboard mean.
    Reads(bool),
    Key {
        code: KeyCode,
        key: Key,
        text: Option<String>,
        state: ButtonState,
        repeat: bool,
    },
    Focused(bool),
    /// The keys are back where they were.
    LetGo,
    /// Her own key was pressed.
    Called,
    /// The key to talk went down or up.
    Talk(TalkKey),
    /// What the person calls that key.
    TalkIs(String),
    /// The compositor is gone.
    Over,
}

/// What a key of the person's is for.
pub enum Shortcut {
    Line,
    Talk,
}

/// What to do once the compositor did all that was asked of it before.
pub enum Ask {
    LetGo,
    End,
}

struct Output {
    screen: Screen,
    /// Its own pixels, and whether it stands on its side.
    mode: IVec2,
    turned: bool,
}

pub struct Listener {
    tell: Sender<Told>,
    /// Something was told since the app was last woken.
    told: bool,
    ended: bool,
    places: ZxdgOutputManagerV1,
    outputs: Vec<Output>,
    screens: Vec<Screen>,
    motions: ZwpRelativePointerManagerV1,
    mice: Option<WpCursorShapeManagerV1>,
    pointer: Option<(
        WlPointer,
        ZwpRelativePointerV1,
        Option<WpCursorShapeDeviceV1>,
    )>,
    /// The surface the mouse is on, and where that is.
    on: Option<WlSurface>,
    at: DVec2,
    pressed: Vec<MouseButton>,
    touch: Option<WlTouch>,
    /// The finger that is taken for the left button, and where the surface was as it came down.
    finger: Option<(i32, DVec2)>,
    /// KWin tells a finger's place from where her window is by then. Others, such as sway, tell it from
    /// where that was as the finger came down.
    kwin: bool,
    keys: Option<Keys>,
    /// The keys held, by Linux's code, as they were when they went down.
    held: Vec<(u32, KeyCode, Key)>,
    focused: bool,
    /// What the input method wrote, until it says that this is all.
    written: String,
    /// When she lets go of the keys at the latest.
    letting_go: Option<Instant>,
    /// How long until a held key repeats, and then how often.
    repeat: (Duration, Duration),
    /// The key that repeats, and when it types again.
    again: Option<(u32, Instant)>,
}

impl Listener {
    pub fn new(
        globals: &GlobalList,
        handle: &QueueHandle<Self>,
        mice: Option<WpCursorShapeManagerV1>,
        tell: Sender<Told>,
    ) -> Result<Self, String> {
        let mut listener = Self {
            tell,
            told: false,
            ended: false,
            places: globals.bind(handle, 2..=3, ()).map_err(text)?,
            outputs: Vec::new(),
            screens: Vec::new(),
            motions: globals.bind(handle, 1..=1, ()).map_err(text)?,
            mice,
            pointer: None,
            on: None,
            at: DVec2::ZERO,
            pressed: Vec::new(),
            touch: None,
            finger: None,
            kwin: false,
            keys: None,
            held: Vec::new(),
            focused: false,
            written: String::new(),
            letting_go: None,
            repeat: (Duration::from_millis(600), Duration::from_millis(40)),
            again: None,
        };
        for global in globals.contents().clone_list() {
            if global.interface == WlOutput::interface().name {
                listener.plugged(globals.registry(), global.name, global.version, handle);
            }
            listener.kwin |= global.interface.starts_with("org_kde_kwin_");
        }
        Ok(listener)
    }

    /// Hands on what the compositor says until it is told to end, waking the app for it.
    pub fn live(mut self, mut queue: EventQueue<Self>, wake: &Wake) {
        if self.kwin {
            self.follow_kwin(wake.clone());
        }
        while !self.ended {
            let went = self.step(&mut queue);
            if went.is_err() {
                self.say(Told::Over);
                self.ended = true;
            }
            if std::mem::take(&mut self.told) {
                wake.wake();
            }
        }
    }

    /// Hands on KWin's global shortcuts, which are no part of Wayland.
    fn follow_kwin(&self, wake: Wake) {
        let tell = self.tell.clone();
        let follow = move || {
            let called = |name| {
                tell.send(Told::TalkIs(name)).ok();
            };
            let said = kwin::follow(called, |key| {
                let heard = tell.send(Told::Talk(key)).is_ok();
                wake.wake();
                heard
            });
            if let Err(why) = said {
                warn!("no key to talk: {why}");
            }
        };
        let thread = thread::Builder::new().name("fox-keys".to_owned());
        if let Err(why) = thread.spawn(follow) {
            warn!("no key to talk: {why}");
        }
    }

    /// Takes in what came, or else waits for it.
    fn step(&mut self, queue: &mut EventQueue<Self>) -> Result<(), String> {
        let came = queue.dispatch_pending(self).map_err(text)?;
        self.on_time(Instant::now());
        if came > 0 || self.told || self.ended {
            return Ok(());
        }
        let_wait(queue.flush())?;
        let Some(reading) = queue.prepare_read() else {
            return Ok(());
        };
        let next = self.again.map(|(_, next)| next);
        let until = next.into_iter().chain(self.letting_go).min();
        let until = until.map(|until| until.saturating_duration_since(Instant::now()));
        // The graphics driver may read this connection too. Without anything there, reading waits for
        // it, so then this takes itself back.
        if wait(reading.connection_fd().as_raw_fd(), until)? {
            let_wait(reading.read().map(drop))?;
        }
        Ok(())
    }

    fn say(&mut self, told: Told) {
        self.ended |= self.tell.send(told).is_err();
        self.told = true;
    }

    /// Does what is due `now`.
    fn on_time(&mut self, now: Instant) {
        if let Some((key, next)) = self.again.filter(|(_, next)| *next <= now) {
            self.press(key, true);
            self.again = Some((key, next.max(now) + self.repeat.1));
        }
        if self
            .letting_go
            .is_some_and(|until| until <= now || !self.focused)
        {
            self.letting_go = None;
            self.blur();
            self.say(Told::LetGo);
        }
    }

    fn plugged(
        &mut self,
        registry: &WlRegistry,
        number: u32,
        version: u32,
        handle: &QueueHandle<Self>,
    ) {
        let output: WlOutput = registry.bind(number, version.min(4), handle, number);
        self.places.get_xdg_output(&output, handle, number);
        self.outputs.push(Output {
            screen: Screen {
                number,
                output,
                name: None,
                at: IVec2::ZERO,
                size: IVec2::ZERO,
                scale: 1.0,
            },
            mode: IVec2::ZERO,
            turned: false,
        });
    }

    fn output(&mut self, number: u32) -> Option<&mut Output> {
        let mut outputs = self.outputs.iter_mut();
        outputs.find(|output| output.screen.number == number)
    }

    /// Tells of the screens, if anything about them is new.
    fn tell_screens(&mut self) {
        let known = |output: &&Output| output.mode.x > 0 && output.screen.size.x > 0;
        let screens = self.outputs.iter().filter(known).map(|output| {
            let mode = if output.turned {
                output.mode.y
            } else {
                output.mode.x
            };
            // Compositors scale by whole 120ths, and round the size that comes of it.
            let scale = mode as f32 / output.screen.size.x as f32;
            Screen {
                scale: (scale * 120.0).round() / 120.0,
                ..output.screen.clone()
            }
        });
        let screens: Vec<Screen> = screens.collect();
        if screens != self.screens {
            self.screens.clone_from(&screens);
            self.say(Told::Screens(screens));
        }
    }

    /// The mouse is at `x` and `y` of the surface it is on.
    fn moved(&mut self, x: f64, y: f64) {
        if let Some(Spot(corner)) = self.on.as_ref().and_then(|on| on.data()) {
            self.at = *lock(corner) + DVec2::new(x, y);
            self.say(Told::Moved(self.at));
        }
    }

    /// The mouse is at `to` among all screens, or at the nearest place that is on one.
    fn go(&mut self, to: DVec2) {
        let nearest = self.screens.iter().map(|screen| screen.nearest(to));
        let nearest = nearest.min_by(|one, other| {
            let away = |place: &DVec2| place.distance_squared(to);
            away(one).total_cmp(&away(other))
        });
        self.at = nearest.unwrap_or(to);
        self.say(Told::Moved(self.at));
    }

    /// The mouse went elsewhere, or its surface did.
    fn leave(&mut self) {
        self.finger = None;
        if self.on.take().is_none() {
            return;
        }
        for button in std::mem::take(&mut self.pressed) {
            self.say(Told::Button(button, ButtonState::Released));
        }
        self.say(Told::Left);
    }

    /// Tells of a key that went down, or that types again while it is.
    fn press(&mut self, key: u32, repeat: bool) {
        let Some(keys) = &mut self.keys else {
            return;
        };
        let (name, text) = keys.read(key, !repeat);
        if !repeat && keys.repeats(key) && !self.repeat.1.is_zero() {
            self.again = Some((key, Instant::now() + self.repeat.0));
        }
        self.down(key, name, text, repeat);
    }

    fn down(&mut self, key: u32, name: Key, text: Option<String>, repeat: bool) {
        let code = convert_physical_key_code(PhysicalKey::from_scancode(key));
        if !repeat {
            // A modifier that was told of by its state already.
            if self.held.iter().any(|(held, ..)| *held == key) {
                return;
            }
            self.held.push((key, code, name.clone()));
        }
        self.say(Told::Key {
            code,
            key: name,
            text,
            state: ButtonState::Pressed,
            repeat,
        });
    }

    /// Tells of the keys that `are` no longer down. Those of which no press was told are nobody's.
    fn up(&mut self, are: impl Fn(u32, &Key) -> bool) {
        let up = self.held.extract_if(.., |(key, _, name)| are(*key, name));
        for (_, code, key) in up.collect::<Vec<_>>() {
            self.say(Told::Key {
                code,
                key,
                text: None,
                state: ButtonState::Released,
                repeat: false,
            });
        }
    }

    /// Makes the modifiers told of those that are held: the one of the shortcut that opened the line
    /// went down before the keys came here, and may come up elsewhere.
    fn match_modifiers(&mut self) {
        let Some(keys) = self.keys.as_ref().filter(|_| self.focused) else {
            return;
        };
        let names = [
            (Key::Shift, 42),
            (Key::Control, 29),
            (Key::Alt, 56),
            (Key::Super, 125),
        ];
        for ((name, key), is) in names.into_iter().zip(keys.modifiers()) {
            let told = self.held.iter().any(|(.., held)| *held == name);
            if is && !told {
                self.down(key, name, None, false);
            } else if told && !is {
                self.up(|_, held| *held == name);
            }
        }
    }

    /// The keys go elsewhere.
    fn blur(&mut self) {
        self.again = None;
        self.up(|_, _| true);
        if std::mem::take(&mut self.focused) {
            self.say(Told::Focused(false));
        }
    }
}

/// Having nothing to read, or no room to write yet, is no failure.
fn let_wait(done: Result<(), WaylandError>) -> Result<(), String> {
    match done {
        Err(WaylandError::Io(why)) if why.kind() == ErrorKind::WouldBlock => Ok(()),
        done => done.map_err(text),
    }
}

/// Sleeps until `end` has something to read, for at most `limit`; whether it has.
fn wait(end: i32, limit: Option<Duration>) -> Result<bool, String> {
    let mut end = libc::pollfd {
        fd: end,
        events: libc::POLLIN,
        revents: 0,
    };
    // Up to the next whole one, so as not to wake too early.
    let limit = limit.map_or(-1, |limit| {
        i32::try_from(limit.as_millis() + 1).unwrap_or(i32::MAX)
    });
    // SAFETY: it is given one, which lives through the call.
    let told = unsafe { libc::poll(&raw mut end, 1, limit) };
    let why = std::io::Error::last_os_error();
    if told < 0 && why.kind() != ErrorKind::Interrupted {
        return Err(why.to_string());
    }
    Ok(told > 0)
}

impl Dispatch<WlRegistry, GlobalListContents> for Listener {
    fn event(
        listener: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        handle: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } if interface == WlOutput::interface().name => {
                listener.plugged(registry, name, version, handle);
            }
            wl_registry::Event::GlobalRemove { name } => {
                listener
                    .outputs
                    .retain(|output| output.screen.number != name);
                listener.tell_screens();
            }
            _ => {}
        }
    }
}

impl Dispatch<WlOutput, u32> for Listener {
    fn event(
        listener: &mut Self,
        _: &WlOutput,
        event: wl_output::Event,
        number: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(output) = listener.output(*number) else {
            return;
        };
        match event {
            wl_output::Event::Geometry {
                transform: WEnum::Value(transform),
                ..
            } => {
                output.turned = matches!(
                    transform,
                    Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270
                );
            }
            wl_output::Event::Mode {
                flags: WEnum::Value(flags),
                width,
                height,
                ..
            } if flags.contains(Mode::Current) => output.mode = IVec2::new(width, height),
            wl_output::Event::Name { name } => output.screen.name = Some(name),
            wl_output::Event::Done => listener.tell_screens(),
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputV1, u32> for Listener {
    fn event(
        listener: &mut Self,
        _: &ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        number: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(output) = listener.output(*number) else {
            return;
        };
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => output.screen.at = IVec2::new(x, y),
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                output.screen.size = IVec2::new(width, height);
            }
            zxdg_output_v1::Event::Done => listener.tell_screens(),
            _ => {}
        }
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, Role> for Listener {
    fn event(
        listener: &mut Self,
        layer: &ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        role: &Role,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let surface = role.surface.clone();
        match event {
            zwlr_layer_surface_v1::Event::Configure {
                serial,
                width,
                height,
            } => {
                layer.ack_configure(serial);
                if role.pixel.is_some() {
                    surface.attach(role.pixel.as_ref(), 0, 0);
                    surface.commit();
                }
                listener.say(if role.probe {
                    Told::Free(surface, IVec2::new(width as i32, height as i32))
                } else {
                    Told::Placed(surface)
                });
            }
            zwlr_layer_surface_v1::Event::Closed => {
                if listener.on.as_ref() == Some(&surface) {
                    listener.leave();
                }
                if !role.probe {
                    listener.blur();
                }
                listener.say(Told::Closed(surface));
            }
            _ => {}
        }
    }
}

impl Dispatch<WlSurface, Spot> for Listener {
    fn event(
        listener: &mut Self,
        surface: &WlSurface,
        event: wl_surface::Event,
        _: &Spot,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_surface::Event::Enter { output } = event {
            listener.say(Told::On(surface.clone(), output));
        }
    }
}

impl Dispatch<WlSeat, ()> for Listener {
    fn event(
        listener: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        (): &(),
        _: &Connection,
        handle: &QueueHandle<Self>,
    ) {
        let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(has),
        } = event
        else {
            return;
        };
        if !has.contains(Capability::Pointer) {
            listener.leave();
            if let Some((pointer, motion, device)) = listener.pointer.take() {
                device.inspect(WpCursorShapeDeviceV1::destroy);
                motion.destroy();
                pointer.release();
            }
        } else if listener.pointer.is_none() {
            let pointer = seat.get_pointer(handle, ());
            let motion = listener.motions.get_relative_pointer(&pointer, handle, ());
            let mice = listener.mice.as_ref();
            let device = mice.map(|mice| mice.get_pointer(&pointer, handle, ()));
            listener.pointer = Some((pointer, motion, device));
        }
        if !has.contains(Capability::Touch) {
            if listener.finger.is_some() {
                listener.leave();
            }
            if let Some(touch) = listener.touch.take() {
                touch.release();
            }
        } else if listener.touch.is_none() {
            listener.touch = Some(seat.get_touch(handle, ()));
        }
        let can = has.contains(Capability::Keyboard);
        if !can {
            listener.keys = None;
            listener.blur();
        }
        listener.say(Told::CanType(can));
    }
}

impl Dispatch<WlPointer, ()> for Listener {
    fn event(
        listener: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                serial,
                surface,
                surface_x,
                surface_y,
            } => {
                listener.leave();
                listener.on = Some(surface);
                if let Some((.., Some(device))) = &listener.pointer {
                    listener.say(Told::Shapes(device.clone(), serial));
                }
                listener.moved(surface_x, surface_y);
            }
            // While a button is held her surface moves with the mouse. Compositors do not agree where
            // on it the mouse then is: sway tells it as if the surface stayed where it was. So what
            // counts then is how far the mouse went.
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } if listener.pressed.is_empty() => listener.moved(surface_x, surface_y),
            wl_pointer::Event::Button {
                button,
                state: WEnum::Value(state),
                ..
            } => {
                let button = match button {
                    272 => MouseButton::Left,
                    273 => MouseButton::Right,
                    274 => MouseButton::Middle,
                    _ => return,
                };
                let state = if state == wl_pointer::ButtonState::Pressed {
                    listener.pressed.push(button);
                    ButtonState::Pressed
                } else {
                    listener.pressed.retain(|pressed| *pressed != button);
                    ButtonState::Released
                };
                listener.say(Told::Button(button, state));
            }
            // The mouse may go as a finger comes down.
            wl_pointer::Event::Leave { .. } if listener.finger.is_none() => listener.leave(),
            _ => {}
        }
    }
}

impl Dispatch<ZwpRelativePointerV1, ()> for Listener {
    fn event(
        listener: &mut Self,
        _: &ZwpRelativePointerV1,
        event: zwp_relative_pointer_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let zwp_relative_pointer_v1::Event::RelativeMotion { dx, dy, .. } = event else {
            return;
        };
        if listener.pressed.is_empty() {
            return;
        }
        // The mouse stops at the screens' edges, but this goes on.
        listener.go(listener.at + DVec2::new(dx, dy));
    }
}

/// The first finger on her is the mouse with its left button held.
impl Dispatch<WlTouch, ()> for Listener {
    fn event(
        listener: &mut Self,
        _: &WlTouch,
        event: wl_touch::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let finger = listener.finger;
        match event {
            wl_touch::Event::Down {
                surface, id, x, y, ..
            } if finger.is_none() => {
                listener.leave();
                let Some(Spot(corner)) = surface.data() else {
                    return;
                };
                let corner = *lock(corner);
                listener.on = Some(surface);
                listener.finger = Some((id, corner));
                listener.go(corner + DVec2::new(x, y));
                listener.pressed.push(MouseButton::Left);
                listener.say(Told::Button(MouseButton::Left, ButtonState::Pressed));
            }
            wl_touch::Event::Motion { id, x, y, .. } => {
                let Some((_, came)) = finger.filter(|(finger, _)| *finger == id) else {
                    return;
                };
                let now = listener.on.as_ref().and_then(|on| on.data());
                let now = now.map(|Spot(corner)| *lock(corner));
                let corner = now.filter(|_| listener.kwin).unwrap_or(came);
                listener.go(corner + DVec2::new(x, y));
            }
            // The mouse stays where the finger was: a tap may be over before a frame saw where it is.
            wl_touch::Event::Up { id, .. } if finger.is_some_and(|(finger, _)| finger == id) => {
                listener.finger = None;
                listener.pressed.clear();
                listener.say(Told::Button(MouseButton::Left, ButtonState::Released));
            }
            wl_touch::Event::Cancel if finger.is_some() => listener.leave(),
            _ => {}
        }
    }
}

impl Dispatch<WlKeyboard, ()> for Listener {
    fn event(
        listener: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use wl_keyboard::Event as On;
        match event {
            On::Keymap { fd, size, .. } => {
                let mut map = vec![0; size as usize];
                let read = File::from(fd).read_exact_at(&mut map, 0);
                listener.keys = read.ok().and_then(|()| Keys::new(&map));
                let reads = listener.keys.is_some();
                if !reads {
                    listener.blur();
                }
                listener.say(Told::Reads(reads));
            }
            // The keys held already type nothing here, and which modifiers are held comes next.
            On::Enter { .. } => {
                listener.blur();
                listener.focused = true;
                listener.say(Told::Focused(true));
            }
            On::Leave { .. } => listener.blur(),
            On::Key {
                key,
                state: WEnum::Value(state),
                ..
            } => match state {
                KeyState::Pressed => {
                    // Whoever gets a key has the keys, also if that was never said.
                    if !std::mem::replace(&mut listener.focused, true) {
                        listener.say(Told::Focused(true));
                    }
                    listener.press(key, false);
                }
                KeyState::Released => {
                    listener.again.take_if(|(again, _)| *again == key);
                    listener.up(|held, _| held == key);
                }
                _ => {}
            },
            On::Modifiers {
                mods_depressed,
                mods_latched,
                mods_locked,
                group,
                ..
            } => {
                if let Some(keys) = &mut listener.keys {
                    keys.modify([mods_depressed, mods_latched, mods_locked, group]);
                }
                listener.match_modifiers();
            }
            On::RepeatInfo { rate, delay } => {
                let ms = |ms: i32| Duration::from_millis(ms.max(0) as u64);
                let every = 1_000_i32.checked_div(rate).unwrap_or(0);
                listener.repeat = (ms(delay), ms(every));
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwpTextInputV3, ()> for Listener {
    fn event(
        listener: &mut Self,
        input: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use zwp_text_input_v3::Event as On;
        match event {
            On::Enter { .. } => {
                // The line before may have closed between what was written and its end.
                listener.written.clear();
                input.enable();
                input.set_content_type(ContentHint::None, ContentPurpose::Normal);
                input.commit();
            }
            On::Leave { .. } => {
                listener.written.clear();
                input.disable();
                input.commit();
            }
            On::CommitString { text } => listener.written = text.unwrap_or_default(),
            // It comes as a key that types all of it.
            On::Done { .. } if !listener.written.is_empty() => {
                let text = std::mem::take(&mut listener.written);
                let code = KeyCode::Unidentified(NativeKeyCode::Unidentified);
                for state in [ButtonState::Pressed, ButtonState::Released] {
                    listener.say(Told::Key {
                        code,
                        key: Key::Character(text.as_str().into()),
                        text: state.is_pressed().then(|| text.clone()),
                        state,
                        repeat: false,
                    });
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<WlCallback, Ask> for Listener {
    fn event(
        listener: &mut Self,
        _: &WlCallback,
        _: wl_callback::Event,
        ask: &Ask,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match ask {
            Ask::LetGo => listener.letting_go = Some(Instant::now() + BACK),
            Ask::End => listener.ended = true,
        }
    }
}

impl Dispatch<HyprlandGlobalShortcutV1, Shortcut> for Listener {
    fn event(
        listener: &mut Self,
        _: &HyprlandGlobalShortcutV1,
        event: hyprland_global_shortcut_v1::Event,
        shortcut: &Shortcut,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use hyprland_global_shortcut_v1::Event;
        let now = Instant::now();
        listener.say(match (shortcut, event) {
            (Shortcut::Line, Event::Pressed { .. }) => Told::Called,
            (Shortcut::Talk, Event::Pressed { .. }) => Told::Talk(TalkKey::Down(now)),
            (Shortcut::Talk, Event::Released { .. }) => Told::Talk(TalkKey::Up(now)),
            _ => return,
        });
    }
}

delegate_noop!(Listener: ignore WlBuffer);
delegate_noop!(Listener: ignore WlCompositor);
delegate_noop!(Listener: ignore WlRegion);
delegate_noop!(Listener: ignore ZwlrLayerShellV1);
delegate_noop!(Listener: ignore ZxdgOutputManagerV1);
delegate_noop!(Listener: ignore ZwpRelativePointerManagerV1);
delegate_noop!(Listener: ignore WpCursorShapeManagerV1);
delegate_noop!(Listener: ignore WpCursorShapeDeviceV1);
delegate_noop!(Listener: ignore WpSinglePixelBufferManagerV1);
delegate_noop!(Listener: ignore WpViewporter);
delegate_noop!(Listener: ignore ZwpTextInputManagerV3);
delegate_noop!(Listener: ignore WpViewport);
delegate_noop!(Listener: ignore HyprlandGlobalShortcutsManagerV1);
