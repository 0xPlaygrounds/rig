//! The desktop's mouse and keyboard.
//!
//! One of each, plugged in before the first program starts and for as long as the desktop runs:
//! programs lose a keyboard that comes and goes, and without a mouse they never see a click.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::wl_keyboard::KeymapFormat;
use wayland_client::protocol::wl_pointer::{Axis, AxisSource, ButtonState};
use wayland_client::protocol::{wl_registry::WlRegistry, wl_seat::WlSeat};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, delegate_noop};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
    zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
};

use crate::desktop::{SIZE, connect};

/// A US keyboard's characters, by row: the first key's code, then plain and with Shift.
const ROWS: [(u32, &str, &str); 4] = [
    (2, "1234567890-=", "!@#$%^&*()_+"),
    (16, "qwertyuiop[]", "QWERTYUIOP{}"),
    (30, "asdfghjkl;'`", "ASDFGHJKL:\"~"),
    (43, "\\zxcvbnm,./", "|ZXCVBNM<>?"),
];
const NAMED: [(&str, u32); 34] = [
    ("escape", 1),
    ("esc", 1),
    ("backspace", 14),
    ("tab", 15),
    ("return", 28),
    ("enter", 28),
    ("space", 57),
    ("minus", 12),
    ("home", 102),
    ("up", 103),
    ("pageup", 104),
    ("page_up", 104),
    ("left", 105),
    ("right", 106),
    ("end", 107),
    ("down", 108),
    ("pagedown", 109),
    ("page_down", 109),
    ("insert", 110),
    ("delete", 111),
    ("menu", 127),
    ("f1", 59),
    ("f2", 60),
    ("f3", 61),
    ("f4", 62),
    ("f5", 63),
    ("f6", 64),
    ("f7", 65),
    ("f8", 66),
    ("f9", 67),
    ("f10", 68),
    ("f11", 87),
    ("f12", 88),
    ("plus", 13),
];
/// Each modifier's names, key and bit in the keymap.
const MODIFIERS: [(&[&str], u32, u32); 4] = [
    (&["shift"], 42, 1),
    (&["ctrl", "control"], 29, 4),
    (&["alt"], 56, 8),
    (&["super", "meta", "win"], 125, 64),
];
const SHIFT: u32 = 1;
/// F13 to F24: keys no keyboard has, for the characters the rows lack.
const SPARE: u32 = 183;
const SPARES: usize = 12;

/// A key and the modifiers held with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stroke {
    key: u32,
    held: u32,
}

/// The stroke that types `c`, if the keyboard has it.
fn typed(c: char) -> Option<Stroke> {
    let plain = |key| Some(Stroke { key, held: 0 });
    match c {
        '\n' => return plain(28),
        '\t' => return plain(15),
        ' ' => return plain(57),
        _ => {}
    }
    ROWS.iter().find_map(|&(first, plain, shifted)| {
        let at = |row: &str, held| {
            let place = row.chars().position(|other| other == c)?;
            Some(Stroke {
                key: first + place as u32,
                held,
            })
        };
        at(plain, 0).or_else(|| at(shifted, SHIFT))
    })
}

/// A chord such as `ctrl+l`, `Return` or `alt+F4`.
pub fn chord(text: &str) -> Result<Stroke, String> {
    let (held, key) = text
        .rsplit_once('+')
        .map_or((None, text), |(held, key)| (Some(held), key));
    let key = key.trim();
    let lower = key.to_lowercase();
    // With a modifier, `ctrl+L` means the key; alone, `L` is typed with Shift.
    let letters = if held.is_some() { &lower } else { key };
    let mut letters = letters.chars();
    let single = letters.next().filter(|_| letters.next().is_none());
    let named = NAMED.iter().find(|(name, _)| *name == lower);
    let mut stroke = match (named, single.and_then(typed)) {
        // The plus key is the equals key with Shift.
        (Some(("plus", key)), _) => Stroke {
            key: *key,
            held: SHIFT,
        },
        (Some((_, key)), _) => Stroke { key: *key, held: 0 },
        (None, Some(stroke)) => stroke,
        (None, None) => return Err(format!("there is no key `{key}` in `{text}`")),
    };
    for name in held.into_iter().flat_map(|held| held.split('+')) {
        let name = name.trim().to_lowercase();
        let found = MODIFIERS
            .iter()
            .find(|(names, ..)| names.contains(&name.as_str()));
        stroke.held |= found
            .ok_or_else(|| format!("there is no modifier `{name}` in `{text}`"))?
            .2;
    }
    Ok(stroke)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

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

pub struct Input {
    queue: EventQueue<Deaf>,
    mouse: ZwlrVirtualPointerV1,
    keyboard: ZwpVirtualKeyboardV1,
    /// The characters on the spare keys, in their order.
    extra: Vec<char>,
    keymap: PathBuf,
    begun: Instant,
}

fn pause(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}

impl Input {
    pub fn connect(socket: &Path, dir: &Path) -> Result<Self, String> {
        let text = |why: &dyn std::fmt::Display| why.to_string();
        let (globals, queue) = connect::<Deaf>(socket)?;
        let handle = queue.handle();
        let seat: WlSeat = globals.bind(&handle, 1..=1, ()).map_err(|why| text(&why))?;
        let mice: ZwlrVirtualPointerManagerV1 =
            globals.bind(&handle, 1..=1, ()).map_err(|why| text(&why))?;
        let keyboards: ZwpVirtualKeyboardManagerV1 =
            globals.bind(&handle, 1..=1, ()).map_err(|why| text(&why))?;
        let mut input = Self {
            mouse: mice.create_virtual_pointer(Some(&seat), &handle, ()),
            keyboard: keyboards.create_virtual_keyboard(&seat, &handle, ()),
            queue,
            extra: Vec::new(),
            keymap: dir.join("keymap"),
            begun: Instant::now(),
        };
        input.send_keymap()?;
        Ok(input)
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

    pub fn move_to(&mut self, [x, y]: [u32; 2]) -> Result<(), String> {
        let [width, height] = SIZE;
        self.mouse.motion_absolute(self.now(), x, y, width, height);
        self.mouse.frame();
        self.sync()
    }

    fn button(&mut self, button: Button, state: ButtonState) -> Result<(), String> {
        self.mouse.button(self.now(), button.code(), state);
        self.mouse.frame();
        self.sync()
    }

    pub fn click(&mut self, at: [u32; 2], button: Button, times: u32) -> Result<(), String> {
        self.move_to(at)?;
        for _ in 0..times {
            pause(20);
            self.button(button, ButtonState::Pressed)?;
            pause(20);
            self.button(button, ButtonState::Released)?;
        }
        Ok(())
    }

    /// Slowly out of what is dragged, for the program to notice, and with a rest at the end, for
    /// the one it lands on to accept it.
    pub fn drag(&mut self, from @ [x, y]: [u32; 2], [to_x, to_y]: [u32; 2]) -> Result<(), String> {
        const STEPS: u32 = 40;
        self.move_to(from)?;
        pause(50);
        self.button(Button::Left, ButtonState::Pressed)?;
        pause(100);
        let mut moved = Ok(());
        for step in 1..=STEPS {
            let along = |from: u32, to: u32| (from * (STEPS - step) + to * step) / STEPS;
            moved = self.move_to([along(x, to_x), along(y, to_y)]);
            pause(if step < 5 { 30 } else { 12 });
        }
        pause(200);
        // Never left down.
        self.button(Button::Left, ButtonState::Released)?;
        moved
    }

    /// Down by `notches`, or up when negative.
    pub fn scroll(&mut self, at: [u32; 2], notches: i32) -> Result<(), String> {
        self.move_to(at)?;
        for _ in 0..notches.unsigned_abs() {
            let step = notches.signum();
            self.mouse.axis_source(AxisSource::Wheel);
            let distance = f64::from(step) * 15.0;
            self.mouse
                .axis_discrete(self.now(), Axis::VerticalScroll, distance, step);
            self.mouse.frame();
            self.sync()?;
            pause(12);
        }
        Ok(())
    }

    pub fn press(&mut self, Stroke { key, held }: Stroke) -> Result<(), String> {
        let modifiers = || MODIFIERS.iter().filter(|(.., bit)| held & bit != 0);
        for (_, code, _) in modifiers() {
            self.keyboard.key(self.now(), *code, 1);
        }
        // The compositor does not work these out from the keys.
        self.keyboard.modifiers(held, 0, 0, 0);
        self.keyboard.key(self.now(), key, 1);
        self.keyboard.key(self.now(), key, 0);
        for (_, code, _) in modifiers() {
            self.keyboard.key(self.now(), *code, 0);
        }
        self.keyboard.modifiers(0, 0, 0, 0);
        self.sync()
    }

    pub fn type_text(&mut self, text: &str) -> Result<(), String> {
        for c in text.chars() {
            let stroke = match typed(c) {
                Some(stroke) => stroke,
                None => Stroke {
                    key: self.spare(c)?,
                    held: 0,
                },
            };
            self.press(stroke)?;
            pause(4);
        }
        Ok(())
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
delegate_noop!(Deaf: ignore ZwlrVirtualPointerManagerV1);
delegate_noop!(Deaf: ignore ZwlrVirtualPointerV1);
delegate_noop!(Deaf: ignore ZwpVirtualKeyboardManagerV1);
delegate_noop!(Deaf: ignore ZwpVirtualKeyboardV1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_are_read_as_people_write_them() {
        let stroke = |key, held| Ok(Stroke { key, held });
        assert_eq!(chord("ctrl+l"), stroke(38, 4));
        assert_eq!(chord("Return"), stroke(28, 0));
        assert_eq!(chord("Ctrl + Shift + T"), stroke(20, 5));
        assert_eq!(chord("alt+F4"), stroke(62, 8));
        assert_eq!(chord("ctrl+-"), stroke(12, 4));
        assert_eq!(chord("ctrl+plus"), stroke(13, 5));
        assert_eq!(chord("ctrl+L"), stroke(38, 4), "the key, not the capital");
        assert_eq!(chord("L"), stroke(38, 1));
        assert_eq!(chord("?"), stroke(53, 1));
        for wrong in ["", "ctrl+", "hyper+x", "nokey"] {
            assert!(chord(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn characters_no_keyboard_has_get_a_key() {
        assert_eq!(typed('平'), None);
        let map = String::from_utf8_lossy(&keymap(&['é', '平', '🦊'])).into_owned();
        for line in [
            "<FK13> { [ U00E9 ] }",
            "<FK14> { [ U5E73 ] }",
            "<FK15> { [ U1F98A ] }",
        ] {
            assert!(map.contains(line), "{map}");
        }
        assert!(map.ends_with('\0'));
    }
}
