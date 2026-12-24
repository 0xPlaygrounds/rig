//! Pure-Rust XKB keymap synthesizer and key-name table for `zwp_virtual_keyboard_v1`,
//! adapted from `rig-hidden-desktop-wayland` (MIT, same authors).
//!
//! One table of US QWERTY printable rows and one of named keys and modifiers drive both the
//! rendered XKB keymap and chord parsing. Any other Unicode scalar takes one of 65 dynamic
//! slots (evdev 183..=247, so XKB keycodes stay within 255) as a numeric keysym.

use std::fmt::Write as _;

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
    (MOD_SHIFT, 42, "Shift_L", "Shift", &["shift", "shift_l", "leftshift", "key_leftshift"]),
    (MOD_CTRL, 29, "Control_L", "Control", &["ctrl", "control", "control_l", "ctrl_l", "leftctrl", "key_leftctrl"]),
    (MOD_ALT, 56, "Alt_L", "Mod1", &["alt", "mod1", "alt_l", "leftalt", "key_leftalt"]),
    (
        MOD_SUPER,
        125,
        "Super_L",
        "Mod4",
        &["super", "meta", "mod4", "win", "logo", "super_l", "meta_l", "key_leftmeta"],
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

/// Formats a Unicode scalar as an XKB numeric keysym.
fn keysym(ch: char) -> String {
    let cp = u32::from(ch);
    if (0x20..=0x7E).contains(&cp) || (0xA0..=0xFF).contains(&cp) {
        format!("0x{cp:04x}")
    } else {
        format!("0x{:08x}", 0x0100_0000 + cp)
    }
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

    /// Validates `text` (CRLF becomes `\n`; other control characters are refused) before any
    /// keystroke is sent.
    pub fn validate_text(text: &str) -> Result<Vec<char>, String> {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        match normalized
            .chars()
            .find(|c| c.is_control() && !matches!(c, '\n' | '\t'))
        {
            Some(bad) => Err(format!(
                "unsupported control character U+{:04X} in text",
                u32::from(bad)
            )),
            None => Ok(normalized.chars().collect()),
        }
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
        // Keep every binding used in this run. The missing characters fit in the
        // remaining slots, which we only need to scan once.
        let previous = self.slots;
        let missing = needed
            .iter()
            .copied()
            .filter(|ch| !previous.contains(&Some(*ch)));
        let free = self
            .slots
            .iter_mut()
            .filter(|slot| slot.is_none_or(|old| !needed.contains(&old)));
        for (ch, slot) in missing.zip(free) {
            *slot = Some(ch);
            self.dirty = true;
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
        let mut s = String::with_capacity(8192);
        s.push_str("xkb_keymap {\nxkb_keycodes \"hd\" {\n  minimum = 8;\n  maximum = 255;\n");
        let mut symbols = String::with_capacity(4096);
        let mut key = |evdev: u32, syms: &str| {
            let _ = writeln!(s, "  <K{evdev}> = {};", evdev + 8);
            let kind = if syms.contains(',') {
                "type=\"TWO_LEVEL\", "
            } else {
                ""
            };
            let _ = writeln!(symbols, "  key <K{evdev}> {{ {kind}[ {syms} ] }};");
        };
        for &(_, evdev, sym, _, _) in MODIFIERS {
            key(evdev, sym);
        }
        for &(start, plain, shifted) in ROWS {
            for (i, (p, s)) in plain.chars().zip(shifted.chars()).enumerate() {
                key(start + i as u32, &format!("{}, {}", keysym(p), keysym(s)));
            }
        }
        for &(evdev, syms, _) in NAMED {
            key(evdev, syms);
        }
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(ch) = slot {
                key(SLOT_START + i as u32, &keysym(*ch));
            }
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
        s.push_str(&symbols);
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

/// A key list resolved to evdev codes in press order, the modifier mask they depress, and the
/// canonical names a policy judges (`Control_L` reads `ctrl`, `Enter` reads `return`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chord {
    /// Evdev codes, modifiers first.
    pub codes: Vec<u32>,
    /// Depressed modifier mask.
    pub mods: u32,
    /// Canonical lowercase names.
    pub names: Vec<String>,
}

/// Resolves key names. An element may itself be a chord (`"ctrl+l"`).
pub fn resolve_keys(keys: &[String]) -> Result<Chord, String> {
    let mut chord = Chord {
        codes: Vec::new(),
        mods: 0,
        names: Vec::new(),
    };
    let mut plain = Vec::new();
    let parts = keys.iter().flat_map(|key| match key.trim() {
        "+" => vec!["+"],
        key => key.split('+').map(str::trim).collect(),
    });
    for part in parts {
        let lower = part.to_ascii_lowercase();
        if let Some(&(mask, code, _, _, names)) = MODIFIERS
            .iter()
            .find(|(.., names)| names.contains(&lower.as_str()))
        {
            if chord.mods & mask == 0 {
                chord.mods |= mask;
                chord.codes.push(code);
                chord.names.push(names.first().copied().unwrap_or_default().to_owned());
            }
            continue;
        }
        let (stroke, name) = key_stroke(part).ok_or_else(|| format!("unknown key `{part}`"))?;
        if stroke.mods & MOD_SHIFT != 0 && chord.mods & MOD_SHIFT == 0 {
            chord.mods |= MOD_SHIFT;
            chord.codes.push(42);
            chord.names.push("shift".to_owned());
        }
        if !plain.contains(&stroke.evdev) {
            plain.push(stroke.evdev);
            chord.names.push(name);
        }
    }
    chord.codes.extend(plain);
    if chord.codes.is_empty() {
        return Err("no key given".to_owned());
    }
    Ok(chord)
}

fn key_stroke(name: &str) -> Option<(KeyStroke, String)> {
    let mut chars = name.chars();
    if let (Some(ch), None) = (chars.next(), chars.next())
        && let Some(stroke) = char_stroke(ch)
    {
        return Some((stroke, name.to_ascii_lowercase()));
    }
    let lower = name.to_ascii_lowercase();
    if let Some(&(evdev, _, names)) = NAMED
        .iter()
        .find(|(.., names)| names.contains(&lower.as_str()))
    {
        let name = names.first().copied().unwrap_or_default().to_owned();
        return Some((KeyStroke { evdev, mods: 0 }, name));
    }
    let &(_, ch) = ALIASES.iter().find(|(alias, _)| *alias == lower)?;
    Some((char_stroke(ch)?, lower))
}

/// The character `code` types, with or without Shift.
pub fn typed_char(code: u32, shift: bool) -> Option<char> {
    match code {
        28 => return Some('\n'),
        15 => return Some('\t'),
        57 => return Some(' '),
        _ => {}
    }
    ROWS.iter().find_map(|&(start, plain, shifted)| {
        let row = if shift { shifted } else { plain };
        row.chars().nth(code.checked_sub(start)? as usize)
    })
}

/// The mask a held evdev code contributes, for restoring modifiers as keys are released.
pub fn modifier_mask(code: u32) -> u32 {
    MODIFIERS
        .iter()
        .find(|&&(_, evdev, ..)| evdev == code)
        .map_or(0, |&(mask, ..)| mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[test]
    fn aliases_reach_the_policy_as_one_canonical_name() {
        for spelling in ["ctrl", "Control_L", "CONTROL", "KEY_LEFTCTRL"] {
            let chord = resolve_keys(&keys(&[spelling, "q"])).unwrap();
            assert_eq!(chord.names, ["ctrl", "q"], "{spelling}");
            assert_eq!(chord.codes, [29, 16]);
        }
        assert_eq!(resolve_keys(&keys(&["ctrl+Enter"])).unwrap().names, ["ctrl", "return"]);
        assert_eq!(resolve_keys(&keys(&["KEY_LEFTSHIFT"])).unwrap().codes, [42]);
        assert_eq!(resolve_keys(&keys(&["T"])).unwrap().mods, MOD_SHIFT);
        assert!(resolve_keys(&keys(&["hyper", "x"])).is_err());
        assert!(resolve_keys(&[]).is_err());
    }

    #[test]
    fn text_is_validated_and_planned_within_the_slots() {
        assert!(KeymapState::validate_text("a\u{1b}b").is_err());
        assert_eq!(KeymapState::validate_text("a\r\nb").unwrap(), ['a', '\n', 'b']);
        let mut map = KeymapState::new();
        let text: Vec<char> = (0x4E00u32..0x4E00 + 100).filter_map(char::from_u32).collect();
        let (len, strokes) = map.plan(&text);
        assert_eq!((len, strokes.len()), (SLOTS, SLOTS));
        assert!(strokes.iter().all(|s| s.evdev + 8 <= 255));
    }
}
