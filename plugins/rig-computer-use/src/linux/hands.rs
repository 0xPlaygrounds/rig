//! A mouse and a keyboard, through wlr's virtual pointer and the virtual keyboard protocol.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::time::Instant;

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::wl_keyboard::KeymapFormat;
use wayland_client::protocol::wl_pointer::{Axis, AxisSource, ButtonState};
use wayland_client::protocol::{wl_output::WlOutput, wl_registry::WlRegistry, wl_seat::WlSeat};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, delegate_noop};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
    zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
};

use super::connect;
use crate::input::{Button, Held, Stroke, pause, typed};
use crate::screen::text;

/// F13 to F24: keys no keyboard has, for the characters others lack.
const SPARE: u32 = 183;
const SPARES: usize = 12;

impl Button {
    fn code(self) -> u32 {
        match self {
            Self::Left => 272,
            Self::Right => 273,
            Self::Middle => 274,
        }
    }
}

/// Nothing is said to it that it must hear.
struct Deaf;

pub struct Hands {
    queue: EventQueue<Deaf>,
    mouse: ZwlrVirtualPointerV1,
    keyboard: ZwpVirtualKeyboardV1,
    /// The characters on the spare keys, in their order.
    extra: Vec<char>,
    keymap: PathBuf,
    begun: Instant,
}

impl Hands {
    /// Plugs them into the compositor at `socket`, or else the person's own. `keymap` is where to
    /// keep a file.
    pub fn connect(socket: Option<&Path>, keymap: PathBuf) -> Result<Self, String> {
        let (globals, queue) = connect::<Deaf>(socket)?;
        let handle = queue.handle();
        let seat: WlSeat = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let output: WlOutput = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let mice: ZwlrVirtualPointerManagerV1 = globals.bind(&handle, 1..=2, ()).map_err(text)?;
        let keyboards: ZwpVirtualKeyboardManagerV1 =
            globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let mouse = if mice.version() >= 2 {
            mice.create_virtual_pointer_with_output(Some(&seat), Some(&output), &handle, ())
        } else {
            mice.create_virtual_pointer(Some(&seat), &handle, ())
        };
        let mut hands = Self {
            mouse,
            keyboard: keyboards.create_virtual_keyboard(&seat, &handle, ()),
            queue,
            extra: Vec::new(),
            keymap,
            begun: Instant::now(),
        };
        hands.send_keymap()?;
        Ok(hands)
    }

    fn now(&self) -> u32 {
        self.begun.elapsed().as_millis() as u32
    }

    /// Waits until the compositor took all of it.
    fn sync(&mut self) -> Result<(), String> {
        let done = self.queue.roundtrip(&mut Deaf);
        done.map(drop)
            .map_err(|why| format!("the desktop is gone: {why}"))
    }

    fn send_keymap(&mut self) -> Result<(), String> {
        let map = keymap(&self.extra);
        // The compositor may still read the last one, so each is a file of its own.
        fs::remove_file(&self.keymap).ok();
        fs::write(&self.keymap, &map).map_err(|why| why.to_string())?;
        let file = File::options().read(true).write(true).open(&self.keymap);
        let file = file.map_err(|why| why.to_string())?;
        self.keyboard
            .keymap(KeymapFormat::XkbV1.into(), file.as_fd(), map.len() as u32);
        self.sync()
    }

    /// To a place in a picture of `size`.
    pub fn move_to(&mut self, [x, y]: [u32; 2], size: [u32; 2]) -> Result<(), String> {
        let [width, height] = size;
        self.mouse.motion_absolute(self.now(), x, y, width, height);
        self.mouse.frame();
        self.sync()
    }

    /// Presses `button`, for the `time`th time in a row.
    pub fn press(&mut self, button: Button, _time: u32) -> Result<(), String> {
        self.button(button, ButtonState::Pressed)
    }

    pub fn release(&mut self, button: Button, _time: u32) -> Result<(), String> {
        self.button(button, ButtonState::Released)
    }

    fn button(&mut self, button: Button, state: ButtonState) -> Result<(), String> {
        self.mouse.button(self.now(), button.code(), state);
        self.mouse.frame();
        self.sync()
    }

    /// One notch down, or up when `step` is -1.
    pub fn scroll(&mut self, step: i32) -> Result<(), String> {
        self.mouse.axis_source(AxisSource::Wheel);
        let distance = f64::from(step) * 15.0;
        self.mouse
            .axis_discrete(self.now(), Axis::VerticalScroll, distance, step);
        self.mouse.frame();
        self.sync()
    }

    pub fn hold(&mut self, Held { keys, modifiers }: &Held) -> Result<(), String> {
        // The compositor does not work these out from the keys, and a key means what they say as it
        // goes down.
        self.keyboard.modifiers(*modifiers, 0, 0, 0);
        for key in keys {
            self.keyboard.key(self.now(), *key, 1);
        }
        self.sync()
    }

    pub fn let_go(&mut self, Held { keys, .. }: &Held) -> Result<(), String> {
        for key in keys.iter().rev() {
            self.keyboard.key(self.now(), *key, 0);
        }
        self.keyboard.modifiers(0, 0, 0, 0);
        self.sync()
    }

    /// Presses the key that types `c`, which [`char_up`](Self::char_up) lets go of.
    pub fn char_down(&mut self, c: char) -> Result<Held, String> {
        let stroke = match typed(c) {
            Some(stroke) => stroke,
            None => Stroke {
                key: self.spare(c)?,
                held: 0,
            },
        };
        let held = Held::from(stroke);
        self.hold(&held)?;
        Ok(held)
    }

    pub fn char_up(&mut self, _: char, key: &Held) -> Result<(), String> {
        self.let_go(key)
    }

    /// The spare key that types `c`, putting it on one if need be.
    fn spare(&mut self, c: char) -> Result<u32, String> {
        let place = match self.extra.iter().position(|other| *other == c) {
            Some(place) => place,
            None => {
                // Time for programs to read what was typed with the old keymap, and to take the new.
                pause(30);
                if self.extra.len() == SPARES {
                    self.extra.clear();
                }
                self.extra.push(c);
                self.send_keymap()?;
                pause(30);
                self.extra.len() - 1
            }
        };
        Ok(SPARE + place as u32)
    }
}

/// A US keyboard with `extra` on its spare keys.
fn keymap(extra: &[char]) -> Vec<u8> {
    let mut spare = String::new();
    for (place, c) in extra.iter().enumerate() {
        let code = u32::from(*c);
        writeln!(
            spare,
            "replace key <FK{}> {{ [ U{code:04X} ] }};",
            place + 13
        )
        .ok();
    }
    let map = format!(
        "xkb_keymap {{\n\
         xkb_keycodes {{ include \"evdev+aliases(qwerty)\" }};\n\
         xkb_types {{ include \"complete\" }};\n\
         xkb_compat {{ include \"complete\" }};\n\
         xkb_symbols {{ include \"pc+us+inet(evdev)\"\n{spare}}};\n\
         }};\n\0"
    );
    map.into_bytes()
}

impl Dispatch<WlRegistry, GlobalListContents> for Deaf {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(Deaf: ignore WlSeat);
delegate_noop!(Deaf: ignore WlOutput);
delegate_noop!(Deaf: ignore ZwlrVirtualPointerManagerV1);
delegate_noop!(Deaf: ignore ZwlrVirtualPointerV1);
delegate_noop!(Deaf: ignore ZwpVirtualKeyboardManagerV1);
delegate_noop!(Deaf: ignore ZwpVirtualKeyboardV1);

#[cfg(test)]
mod tests;
