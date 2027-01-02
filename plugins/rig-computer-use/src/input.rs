//! The desktop's mouse and keyboard.
//!
//! One of each, plugged in before the first program starts and for as long as the desktop runs:
//! programs lose a keyboard that comes and goes, and without a mouse they never see a click.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::person::Person;
use crate::system::Hands;

/// A US keyboard's characters, by row: the first key's code as Linux numbers
/// them, then plain and with Shift.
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
    (&["alt", "option"], 56, 8),
    (&["super", "meta", "win", "cmd", "command"], 125, 64),
];
const SHIFT: u32 = 1;

/// A key and the modifiers held with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stroke {
    pub key: u32,
    pub held: u32,
}

/// The stroke that types `c`, if the keyboard has it.
pub fn typed(c: char) -> Option<Stroke> {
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

/// Keys held down together: their codes, in the order they go down, and the modifiers among them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub keys: Vec<u32>,
    pub modifiers: u32,
}

impl Held {
    fn modifier(&mut self, bit: u32) {
        let before = self.modifiers;
        let codes = MODIFIERS.iter().filter(|(.., other)| bit & other != 0);
        for (_, code, bit) in codes.filter(|(.., other)| before & other == 0) {
            self.keys.push(*code);
            self.modifiers |= bit;
        }
    }
}

impl From<Stroke> for Held {
    fn from(stroke: Stroke) -> Self {
        let mut held = Self::default();
        held.modifier(stroke.held);
        held.keys.push(stroke.key);
        held
    }
}

/// Keys such as `ctrl+l`, `Return`, `ctrl` or `w+d`.
pub fn chord(text: &str) -> Result<Held, String> {
    // The last `+` of `ctrl++` is the key.
    let (rest, plus) = match text.strip_suffix('+') {
        Some(rest) if rest.is_empty() || rest.ends_with('+') => (rest.trim_end_matches('+'), true),
        _ => (text, false),
    };
    let mut names: Vec<&str> = rest.split('+').map(str::trim).collect();
    if plus {
        names.retain(|name| !name.is_empty());
        names.push("plus");
    }
    let alone = names.len() == 1;
    let mut held = Held::default();
    for name in names {
        let lower = name.to_lowercase();
        let modifier = MODIFIERS
            .iter()
            .find(|(names, ..)| names.contains(&lower.as_str()));
        if let Some((.., bit)) = modifier {
            held.modifier(*bit);
            continue;
        }
        // With others, `ctrl+L` means the key; alone, `L` is typed with Shift.
        let mut letters = if alone { name } else { &lower }.chars();
        let single = letters.next().filter(|_| letters.next().is_none());
        let named = NAMED.iter().find(|(name, _)| *name == lower);
        let stroke = match (named, single.and_then(typed)) {
            // The plus key is the equals key with Shift.
            (Some(("plus", key)), _) => Stroke {
                key: *key,
                held: SHIFT,
            },
            (Some((_, key)), _) => Stroke { key: *key, held: 0 },
            (None, Some(stroke)) => stroke,
            (None, None) => return Err(format!("there is no key `{name}` in `{text}`")),
        };
        held.modifier(stroke.held);
        held.keys.push(stroke.key);
    }
    Ok(held)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

pub struct Input {
    hands: Hands,
    /// The size of the picture that places are in.
    pub size: [u32; 2],
    /// Whoever sits there, if this is their computer: input ends when they touch theirs.
    person: Option<Arc<Person>>,
    /// Where the mouse is.
    pub at: [u32; 2],
    /// When it last did something.
    pub done: Instant,
}

pub fn pause(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}

impl Input {
    pub fn new(hands: Hands, size: [u32; 2], person: Option<Arc<Person>>) -> Self {
        Self {
            hands,
            size,
            person,
            at: [0, 0],
            done: Instant::now(),
        }
    }

    /// Another mouse and keyboard, for a picture of `size`.
    pub fn take_up(&mut self, hands: Hands, size: [u32; 2]) {
        (self.hands, self.size) = (hands, size);
    }

    /// Does `work`, all of it input, and says whether the person let it.
    pub fn acting<T>(
        &mut self,
        work: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let Some(person) = self.person.clone() else {
            let done = work(self);
            self.done = Instant::now();
            return done;
        };
        person.begin()?;
        let done = work(self);
        self.done = Instant::now();
        let let_be = person.rest();
        person.end();
        let_be.and(done)
    }

    /// Waits for `ms`, or until the person touches something.
    fn hold_on(&self, ms: u64) -> Result<(), String> {
        match &self.person {
            Some(person) => person.wait(Duration::from_millis(ms)),
            None => {
                pause(ms);
                Ok(())
            }
        }
    }

    pub fn move_to(&mut self, at: [u32; 2]) -> Result<(), String> {
        self.hands.move_to(at, self.size)?;
        self.at = at;
        Ok(())
    }

    pub fn click(&mut self, at: [u32; 2], button: Button, times: u32) -> Result<(), String> {
        self.move_to(at)?;
        for time in 1..=times {
            pause(20);
            self.hands.press(button, time)?;
            pause(20);
            self.hands.release(button, time)?;
        }
        Ok(())
    }

    /// Slowly out of what is dragged, for the program to notice, and with a rest at the end, for
    /// the one it lands on to accept it.
    pub fn drag(&mut self, from @ [x, y]: [u32; 2], [to_x, to_y]: [u32; 2]) -> Result<(), String> {
        const STEPS: u32 = 40;
        self.move_to(from)?;
        pause(50);
        self.hands.press(Button::Left, 1)?;
        pause(100);
        let mut moved = Ok(());
        for step in 1..=STEPS {
            let along = |from: u32, to: u32| (from * (STEPS - step) + to * step) / STEPS;
            moved = self.move_to([along(x, to_x), along(y, to_y)]);
            pause(if step < 5 { 30 } else { 12 });
        }
        pause(200);
        // Never left down.
        self.hands.release(Button::Left, 1)?;
        moved
    }

    /// Down here for a while, then over there, and up there after a moment.
    #[cfg(feature = "companion-trial")]
    pub fn slide(&mut self, from: [u32; 2], to: [u32; 2]) -> Result<(), String> {
        self.move_to(from)?;
        pause(50);
        self.hands.press(Button::Left, 1)?;
        pause(900);
        let moved = self.move_to(to);
        pause(700);
        self.hands.release(Button::Left, 1)?;
        moved
    }

    /// Down by `notches`, or up when negative.
    pub fn scroll(&mut self, at: [u32; 2], notches: i32) -> Result<(), String> {
        self.move_to(at)?;
        for _ in 0..notches.unsigned_abs() {
            self.hands.scroll(notches.signum())?;
            pause(12);
        }
        Ok(())
    }

    /// Does `work` with keys held down, and lets go of them however it went.
    pub fn holding<T>(
        &mut self,
        held: &Held,
        work: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let done = self.hands.hold(held).and_then(|()| work(self));
        self.hands.let_go(held)?;
        done
    }

    /// Presses keys for `ms`. A game that looks at the keys once a frame misses a shorter press
    /// than a frame.
    pub fn press(&mut self, held: &Held, ms: u64) -> Result<(), String> {
        self.holding(held, |input| input.hold_on(ms))
    }

    /// Types `text`, each key down for `ms`.
    pub fn type_text(&mut self, text: &str, ms: u64) -> Result<(), String> {
        for (typed_so_far, c) in text.chars().enumerate() {
            // Long text is typed in parts, for the person to be heard between them.
            if typed_so_far % 40 == 39
                && let Some(person) = &self.person
            {
                person.rest()?;
            }
            let key = self.hands.char_down(c)?;
            let waited = self.hold_on(ms);
            self.hands.char_up(c, &key)?;
            waited?;
            pause(4);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
