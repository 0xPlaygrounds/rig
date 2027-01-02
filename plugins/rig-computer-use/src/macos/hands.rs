//! A mouse and a keyboard: events posted as if they came from the hardware, each marked as an
//! agent's.

use objc2_core_foundation::{CFRetained, CGPoint, CGRect};
use objc2_core_graphics::{
    CGDisplayBounds, CGEvent, CGEventField, CGEventFlags, CGEventTapLocation, CGEventType,
    CGMouseButton, CGScrollEventUnit,
};

use super::{MARK, display};
use crate::desk::Area;
use crate::input::{Button, Held, Stroke, typed};

/// The Mac's code for each key of a US keyboard, by Linux's.
const KEYS: [(u32, u16); 78] = [
    (1, 53),
    (2, 18),
    (3, 19),
    (4, 20),
    (5, 21),
    (6, 23),
    (7, 22),
    (8, 26),
    (9, 28),
    (10, 25),
    (11, 29),
    (12, 27),
    (13, 24),
    (14, 51),
    (15, 48),
    (16, 12),
    (17, 13),
    (18, 14),
    (19, 15),
    (20, 17),
    (21, 16),
    (22, 32),
    (23, 34),
    (24, 31),
    (25, 35),
    (26, 33),
    (27, 30),
    (28, 36),
    (29, 59),
    (30, 0),
    (31, 1),
    (32, 2),
    (33, 3),
    (34, 5),
    (35, 4),
    (36, 38),
    (37, 40),
    (38, 37),
    (39, 41),
    (40, 39),
    (41, 50),
    (42, 56),
    (43, 42),
    (44, 6),
    (45, 7),
    (46, 8),
    (47, 9),
    (48, 11),
    (49, 45),
    (50, 46),
    (51, 43),
    (52, 47),
    (53, 44),
    (56, 58),
    (57, 49),
    (59, 122),
    (60, 120),
    (61, 99),
    (62, 118),
    (63, 96),
    (64, 97),
    (65, 98),
    (66, 100),
    (67, 101),
    (68, 109),
    (87, 103),
    (88, 111),
    (102, 115),
    (103, 126),
    (104, 116),
    (105, 123),
    (106, 124),
    (107, 119),
    (108, 125),
    (109, 121),
    (110, 114),
    (111, 117),
    (125, 55),
];
/// Each modifier's key, its bit in [`Held`] and its flag on an event.
const FLAGS: [(u32, u32, CGEventFlags); 4] = [
    (42, 1, CGEventFlags::MaskShift),
    (29, 4, CGEventFlags::MaskControl),
    (56, 8, CGEventFlags::MaskAlternate),
    (125, 64, CGEventFlags::MaskCommand),
];

pub struct Hands {
    at: CGPoint,
    /// Which mouse button is down.
    pressed: Option<Button>,
    /// The modifiers held down.
    flags: CGEventFlags,
    /// Whose they are.
    mark: i64,
}

impl Hands {
    pub fn new() -> Self {
        Self {
            at: CGPoint::ZERO,
            pressed: None,
            flags: CGEventFlags::empty(),
            mark: MARK,
        }
    }

    /// A person's.
    #[cfg(test)]
    pub fn theirs() -> Self {
        Self {
            mark: 0,
            ..Self::new()
        }
    }

    /// Sends `event` with the modifiers held.
    fn post(&self, event: Option<CFRetained<CGEvent>>) -> Result<(), String> {
        self.post_with(event, CGEventFlags::empty())
    }

    /// Sends `event` with the modifiers held and what `kind` says of its key, and nothing of what a
    /// new event has from those before it: after an arrow, whose events say Fn, Cmd+S would be
    /// Fn+Cmd+S, which saves nothing.
    fn post_with(
        &self,
        event: Option<CFRetained<CGEvent>>,
        kind: CGEventFlags,
    ) -> Result<(), String> {
        let event = event.ok_or("macOS made no event")?;
        let event = Some(&*event);
        CGEvent::set_flags(event, self.flags | kind);
        CGEvent::set_integer_value_field(event, CGEventField::EventSourceUserData, self.mark);
        CGEvent::post(CGEventTapLocation::HIDEventTap, event);
        Ok(())
    }

    /// To a place in a picture of `size`, which is of the main screen or else of an `area`.
    pub fn move_to(
        &mut self,
        at: [u32; 2],
        size: [u32; 2],
        area: Option<Area>,
    ) -> Result<(), String> {
        let [left, top, wide, high] = match area {
            Some(Area { screen }) => screen.map(f64::from),
            None => {
                let CGRect { origin, size } = CGDisplayBounds(display(0));
                [origin.x, origin.y, size.width, size.height]
            }
        };
        let [x, y] = at.map(f64::from);
        let [width, height] = size.map(|side| f64::from(side.max(1)));
        let to = CGPoint::new(left + x * wide / width, top + y * high / height);
        let (kind, button) = match self.pressed {
            None => (CGEventType::MouseMoved, CGMouseButton::Left),
            Some(Button::Left) => (CGEventType::LeftMouseDragged, CGMouseButton::Left),
            Some(Button::Right) => (CGEventType::RightMouseDragged, CGMouseButton::Right),
            Some(Button::Middle) => (CGEventType::OtherMouseDragged, CGMouseButton::Center),
        };
        let event = CGEvent::new_mouse_event(None, kind, to, button);
        // Games read how far it went.
        for (field, way) in [
            (CGEventField::MouseEventDeltaX, to.x - self.at.x),
            (CGEventField::MouseEventDeltaY, to.y - self.at.y),
        ] {
            CGEvent::set_integer_value_field(event.as_deref(), field, way as i64);
        }
        self.at = to;
        self.post(event)
    }

    fn button(&self, button: Button, down: bool, time: u32) -> Result<(), String> {
        let (kind, button) = match (button, down) {
            (Button::Left, true) => (CGEventType::LeftMouseDown, CGMouseButton::Left),
            (Button::Left, false) => (CGEventType::LeftMouseUp, CGMouseButton::Left),
            (Button::Right, true) => (CGEventType::RightMouseDown, CGMouseButton::Right),
            (Button::Right, false) => (CGEventType::RightMouseUp, CGMouseButton::Right),
            (Button::Middle, true) => (CGEventType::OtherMouseDown, CGMouseButton::Center),
            (Button::Middle, false) => (CGEventType::OtherMouseUp, CGMouseButton::Center),
        };
        let event = CGEvent::new_mouse_event(None, kind, self.at, button);
        let field = CGEventField::MouseEventClickState;
        CGEvent::set_integer_value_field(event.as_deref(), field, time.into());
        self.post(event)
    }

    /// Presses `button`, for the `time`th time in a row.
    pub fn press(&mut self, button: Button, time: u32) -> Result<(), String> {
        self.pressed = Some(button);
        self.button(button, true, time)
    }

    pub fn release(&mut self, button: Button, time: u32) -> Result<(), String> {
        self.pressed = None;
        self.button(button, false, time)
    }

    /// One notch down, or up when `step` is -1.
    pub fn scroll(&mut self, step: i32) -> Result<(), String> {
        let unit = CGScrollEventUnit::Line;
        self.post(CGEvent::new_scroll_wheel_event2(
            None,
            unit,
            1,
            step * -3,
            0,
            0,
        ))
    }

    fn key(&mut self, key: u32, down: bool, says: Option<char>) -> Result<(), String> {
        if let Some((.., flag)) = FLAGS.iter().find(|(code, ..)| *code == key) {
            self.flags.set(*flag, down);
        }
        let code = code(key).ok_or("a Mac has no such key")?;
        let event = CGEvent::new_keyboard_event(None, code, down);
        if let Some(says) = says {
            let mut units = [0; 2];
            let units = says.encode_utf16(&mut units);
            // SAFETY: the string is as long as said, and is copied.
            unsafe {
                CGEvent::keyboard_set_unicode_string(
                    event.as_deref(),
                    units.len() as _,
                    units.as_ptr(),
                );
            }
        }
        self.post_with(event, kind(key))
    }

    pub fn hold(&mut self, Held { keys, .. }: &Held) -> Result<(), String> {
        keys.iter().try_for_each(|key| self.key(*key, true, None))
    }

    /// Lets go of all of them, whichever of it fails.
    pub fn let_go(&mut self, Held { keys, .. }: &Held) -> Result<(), String> {
        let let_go = keys.iter().rev().map(|key| self.key(*key, false, None));
        let let_go: Vec<Result<(), String>> = let_go.collect();
        let_go.into_iter().collect()
    }

    /// Presses the key that types `c`, which [`char_up`](Self::char_up) lets go of. The event says
    /// what it types, so it does on any keyboard layout, and also what no key has.
    pub fn char_down(&mut self, c: char) -> Result<Held, String> {
        let stroke = typed(c).unwrap_or(Stroke { key: 30, held: 0 });
        let mut held = Held::from(stroke);
        held.keys.pop();
        self.hold(&held)?;
        self.key(stroke.key, true, says(c))?;
        held.keys.push(stroke.key);
        Ok(held)
    }

    pub fn char_up(&mut self, c: char, key: &Held) -> Result<(), String> {
        let mut held = key.clone();
        let up = held.keys.pop().map(|key| self.key(key, false, says(c)));
        self.let_go(&held)?;
        up.unwrap_or(Ok(()))
    }
}

/// What an event for `c` must say it types: Return and Tab are known by their keys.
fn says(c: char) -> Option<char> {
    (!matches!(c, '\n' | '\t')).then_some(c)
}

/// What a Mac's keyboard says of each press of `key`, by Linux's code.
fn kind(key: u32) -> CGEventFlags {
    match key {
        // The arrows.
        103 | 105 | 106 | 108 => CGEventFlags::MaskSecondaryFn | CGEventFlags::MaskNumericPad,
        // F1 to F12, and those between the letters and the number pad.
        59..=68 | 87 | 88 | 102..=111 => CGEventFlags::MaskSecondaryFn,
        _ => CGEventFlags::empty(),
    }
}

fn code(key: u32) -> Option<u16> {
    let found = KEYS.iter().find(|(linux, _)| *linux == key);
    found.map(|(_, mac)| *mac)
}

#[cfg(test)]
mod tests;
