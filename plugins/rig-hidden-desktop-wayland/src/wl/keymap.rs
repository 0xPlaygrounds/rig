//! Pure-Rust XKB keymap synthesizer and key-chord parser for `zwp_virtual_keyboard_v1`.
//!
//! One table of US QWERTY printable rows and one of named keys and modifiers drive both the
//! rendered XKB keymap and chord parsing. Any other Unicode scalar takes one of 65 dynamic
//! slots (evdev 183..=247, so XKB keycodes stay within 255) as a numeric keysym.

use std::fmt::Write as _;

use crate::error::DesktopError;

/// Shift modifier mask bit.
pub const MOD_SHIFT: u32 = 1 << 0;
/// Control modifier mask bit.
pub const MOD_CTRL: u32 = 1 << 2;
/// Alt (`Mod1`) modifier mask bit.
pub const MOD_ALT: u32 = 1 << 3;
/// Super (`Mod4`) modifier mask bit.
pub const MOD_SUPER: u32 = 1 << 6;

/// Number of dynamic Unicode slots.
pub const SLOTS: usize = 65;
const SLOT_START: u32 = 183;

/// Printable keys: each row's first evdev code, its unshifted characters, and its shifted ones.
const ROWS: &[(u32, &str, &str)] = &[
    (2, "1234567890-=", "!@#$%^&*()_+"),
    (16, "qwertyuiop[]", "QWERTYUIOP{}"),
    (30, "asdfghjkl;'`", "ASDFGHJKL:\"~"),
    (43, "\\zxcvbnm,./", "|ZXCVBNM<>?"),
];

/// Modifiers: mask, evdev code, XKB symbol, XKB modifier, and chord names.
const MODIFIERS: &[(u32, u32, &str, &str, &[&str])] = &[
    (MOD_SHIFT, 42, "Shift_L", "Shift", &["shift"]),
    (MOD_CTRL, 29, "Control_L", "Control", &["ctrl", "control"]),
    (MOD_ALT, 56, "Alt_L", "Mod1", &["alt", "mod1"]),
    (
        MOD_SUPER,
        125,
        "Super_L",
        "Mod4",
        &["super", "meta", "mod4", "win"],
    ),
];

/// Non-printable keys: evdev code, XKB symbols by level, and chord names.
const NAMED: &[(u32, &str, &[&str])] = &[
    (1, "Escape", &["escape", "esc"]),
    (14, "BackSpace", &["backspace", "bs"]),
    (15, "Tab, ISO_Left_Tab", &["tab"]),
    (28, "Return", &["return", "enter"]),
    (57, "space", &["space"]),
    (102, "Home", &["home"]),
    (103, "Up", &["up"]),
    (104, "Prior", &["page_up", "pageup", "prior"]),
    (105, "Left", &["left"]),
    (106, "Right", &["right"]),
    (107, "End", &["end"]),
    (108, "Down", &["down"]),
    (109, "Next", &["page_down", "pagedown", "next"]),
    (110, "Insert", &["insert", "ins"]),
    (111, "Delete", &["delete", "del"]),
    (59, "F1", &["f1"]),
    (60, "F2", &["f2"]),
    (61, "F3", &["f3"]),
    (62, "F4", &["f4"]),
    (63, "F5", &["f5"]),
    (64, "F6", &["f6"]),
    (65, "F7", &["f7"]),
    (66, "F8", &["f8"]),
    (67, "F9", &["f9"]),
    (68, "F10", &["f10"]),
    (87, "F11", &["f11"]),
    (88, "F12", &["f12"]),
];

/// Chord names for printable characters that `+` parsing cannot spell directly.
const ALIASES: &[(&str, char)] = &[("plus", '+'), ("minus", '-')];

/// One physical keystroke: evdev code plus depressed modifier bitmask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyStroke {
    /// Linux evdev keycode (Wayland adds 8 for XKB).
    pub evdev: u32,
    /// Depressed modifier mask (`MOD_SHIFT`, `MOD_CTRL`, `MOD_ALT`, `MOD_SUPER`).
    pub mods: u32,
}

/// The stroke typing `ch` with the fixed keys, if any.
fn char_stroke(ch: char) -> Option<KeyStroke> {
    let named = match ch {
        '\n' => Some(28),
        '\t' => Some(15),
        ' ' => Some(57),
        _ => None,
    };
    if let Some(evdev) = named {
        return Some(KeyStroke { evdev, mods: 0 });
    }
    ROWS.iter().find_map(|&(start, plain, shifted)| {
        let at = |row: &str, mods| {
            row.chars().position(|c| c == ch).map(|i| KeyStroke {
                evdev: start + i as u32,
                mods,
            })
        };
        at(plain, 0).or_else(|| at(shifted, MOD_SHIFT))
    })
}

/// The X keysym of a Unicode scalar.
fn keysym_value(ch: char) -> u32 {
    let cp = u32::from(ch);
    if (0x20..=0x7E).contains(&cp) || (0xA0..=0xFF).contains(&cp) {
        cp
    } else {
        0x0100_0000 + cp
    }
}

/// Formats a Unicode scalar as an XKB numeric keysym.
fn keysym(ch: char) -> String {
    let value = keysym_value(ch);
    if value <= 0xFF {
        format!("0x{value:04x}")
    } else {
        format!("0x{value:08x}")
    }
}

/// The evdev codes of the modifier keys in `mods`.
pub fn modifier_keys(mods: u32) -> impl DoubleEndedIterator<Item = u32> {
    MODIFIERS
        .iter()
        .filter(move |(mask, ..)| mods & mask != 0)
        .map(|&(_, evdev, ..)| evdev)
}

/// The printable rows for an X server: each row's first evdev code and its keysyms, two
/// (unshifted, shifted) a key.
pub fn row_keysyms() -> impl Iterator<Item = (u32, Vec<u32>)> {
    ROWS.iter().map(|&(start, plain, shifted)| {
        let keys = plain.chars().zip(shifted.chars());
        (
            start,
            keys.flat_map(|(p, s)| [keysym_value(p), keysym_value(s)])
                .collect(),
        )
    })
}

/// The active XKB keymap's dynamic Unicode slots.
pub struct KeymapState {
    slots: [Option<char>; SLOTS],
    dirty: bool,
}

impl KeymapState {
    /// Creates a keymap with empty slots, marked for its first upload.
    pub fn new() -> Self {
        Self {
            slots: [None; SLOTS],
            dirty: true,
        }
    }

    /// Validates `text` (converting CRLF to `\n` and refusing control characters other than
    /// `\n` and `\t`) before any keystroke is sent. A `secret`'s refusal never names the
    /// character, which would disclose part of the secret.
    pub fn validate_text(text: &str, secret: bool) -> Result<Vec<char>, DesktopError> {
        let mut out = Vec::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                continue;
            }
            let ch = if ch == '\r' { '\n' } else { ch };
            if ch.is_control() && ch != '\n' && ch != '\t' {
                if secret {
                    return Err(DesktopError::InvalidArgs(
                        "secret text holds an unsupported control character".to_owned(),
                    ));
                }
                return Err(DesktopError::InvalidArgs(format!(
                    "unsupported control character U+{:04X} in text; use `key` for control chords",
                    u32::from(ch)
                )));
            }
            out.push(ch);
        }
        Ok(out)
    }

    /// Plans the longest prefix of `chars` whose other-than-printable characters fit in the
    /// slots at once, rebinding slots that prefix does not use. Returns the prefix length,
    /// at least 1 for non-empty `chars`, and its strokes. Upload the keymap when
    /// [`needs_upload`](Self::needs_upload) before sending them.
    pub fn plan(&mut self, chars: &[char]) -> (usize, Vec<KeyStroke>) {
        let mut needed: Vec<char> = Vec::new();
        let mut len = 0;
        for &ch in chars {
            if char_stroke(ch).is_none() && !needed.contains(&ch) {
                if needed.len() == SLOTS {
                    break;
                }
                needed.push(ch);
            }
            len += 1;
        }
        for &ch in &needed {
            if self.slots.contains(&Some(ch)) {
                continue;
            }
            let free = self
                .slots
                .iter_mut()
                .find(|slot| slot.is_none_or(|old| !needed.contains(&old)));
            if let Some(slot) = free {
                *slot = Some(ch);
                self.dirty = true;
            }
        }
        let strokes = chars
            .iter()
            .take(len)
            .filter_map(|&ch| char_stroke(ch).or_else(|| self.slot_stroke(ch)))
            .collect();
        (len, strokes)
    }

    fn slot_stroke(&self, ch: char) -> Option<KeyStroke> {
        let index = self.slots.iter().position(|slot| *slot == Some(ch))?;
        Some(KeyStroke {
            evdev: SLOT_START + index as u32,
            mods: 0,
        })
    }

    /// The dynamic slots for an X server: the first one's evdev code and every slot's
    /// keysyms, two a key, zero when empty.
    pub fn slot_keysyms(&self) -> (u32, Vec<u32>) {
        let syms = self.slots.iter().flat_map(|slot| {
            let sym = slot.map_or(0, keysym_value);
            [sym, sym]
        });
        (SLOT_START, syms.collect())
    }

    /// Returns `true` when the keymap has changed since the last upload.
    pub fn needs_upload(&self) -> bool {
        self.dirty
    }

    /// Clears the dirty flag after uploading the keymap to the compositor.
    pub fn mark_uploaded(&mut self) {
        self.dirty = false;
    }

    /// Renders the complete NUL-terminated XKB keymap.
    pub fn render_xkb_keymap(&self) -> String {
        let mut keys: Vec<(u32, String)> = MODIFIERS
            .iter()
            .map(|&(_, evdev, sym, _, _)| (evdev, sym.to_owned()))
            .collect();
        for &(start, plain, shifted) in ROWS {
            for (i, (p, s)) in plain.chars().zip(shifted.chars()).enumerate() {
                keys.push((start + i as u32, format!("{}, {}", keysym(p), keysym(s))));
            }
        }
        keys.extend(
            NAMED
                .iter()
                .map(|&(evdev, syms, _)| (evdev, syms.to_owned())),
        );
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(ch) = slot {
                keys.push((SLOT_START + i as u32, keysym(*ch)));
            }
        }

        let mut s = String::with_capacity(8192);
        s.push_str("xkb_keymap {\nxkb_keycodes \"hd\" {\n  minimum = 8;\n  maximum = 255;\n");
        for (evdev, _) in &keys {
            let _ = writeln!(s, "  <K{evdev}> = {};", evdev + 8);
        }
        s.push_str(
            "};\n\
             xkb_types \"hd\" {\n\
             \x20 virtual_modifiers NumLock;\n\
             \x20 type \"ONE_LEVEL\" {\n\
             \x20   modifiers = none;\n\
             \x20   level_name[Level1] = \"Any\";\n\
             \x20 };\n\
             \x20 type \"TWO_LEVEL\" {\n\
             \x20   modifiers = Shift;\n\
             \x20   map[Shift] = Level2;\n\
             \x20   level_name[Level1] = \"Base\";\n\
             \x20   level_name[Level2] = \"Shift\";\n\
             \x20 };\n\
             };\n\
             xkb_compatibility \"hd\" {\n\
             \x20 interpret Any+AnyOf(all) {\n\
             \x20   action = SetMods(modifiers=modMapMods);\n\
             \x20 };\n\
             };\n\
             xkb_symbols \"hd\" {\n",
        );
        for (evdev, syms) in &keys {
            let kind = if syms.contains(',') {
                "type=\"TWO_LEVEL\", "
            } else {
                ""
            };
            let _ = writeln!(s, "  key <K{evdev}> {{ {kind}[ {syms} ] }};");
        }
        for &(_, evdev, _, modifier, _) in MODIFIERS {
            let _ = writeln!(s, "  modifier_map {modifier} {{ <K{evdev}> }};");
        }
        s.push_str("};\n};\n\0");
        s
    }
}

impl Default for KeymapState {
    fn default() -> Self {
        Self::new()
    }
}

/// Parses a key chord such as `"Return"`, `"ctrl+l"`, `"ctrl+shift+t"`, or `"shift+Tab"`.
pub fn parse_chord(chord: &str) -> Result<KeyStroke, DesktopError> {
    let invalid = |why: String| DesktopError::InvalidArgs(why);
    let mut parts: Vec<&str> = chord.trim().split('+').map(str::trim).collect();
    let key = parts
        .pop()
        .filter(|key| !key.is_empty())
        .ok_or_else(|| invalid(format!("empty key in chord `{chord}`")))?;
    let mut mods = 0;
    for part in parts {
        let lower = part.to_ascii_lowercase();
        let (mask, ..) = MODIFIERS
            .iter()
            .find(|(.., names)| names.contains(&lower.as_str()))
            .ok_or_else(|| invalid(format!("unknown modifier `{part}` in chord `{chord}`")))?;
        mods |= mask;
    }
    let stroke = key_stroke(key)
        .ok_or_else(|| invalid(format!("unknown key `{key}` in chord `{chord}`")))?;
    Ok(KeyStroke {
        evdev: stroke.evdev,
        mods: mods | stroke.mods,
    })
}

fn key_stroke(name: &str) -> Option<KeyStroke> {
    let mut chars = name.chars();
    if let (Some(ch), None) = (chars.next(), chars.next())
        && let Some(stroke) = char_stroke(ch)
    {
        return Some(stroke);
    }
    let lower = name.to_ascii_lowercase();
    let lower = lower.as_str();
    if let Some(&(evdev, ..)) = NAMED.iter().find(|(.., names)| names.contains(&lower)) {
        return Some(KeyStroke { evdev, mods: 0 });
    }
    ALIASES
        .iter()
        .find(|(alias, _)| *alias == lower)
        .and_then(|&(_, ch)| char_stroke(ch))
}
