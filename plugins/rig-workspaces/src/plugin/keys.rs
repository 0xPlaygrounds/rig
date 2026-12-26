//! Encoding `crossterm` key and paste events into terminal byte sequences.

use rig_tui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

#[cfg(test)]
mod tests;

/// Terminal input modes that change how keys and pastes are encoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputModes {
    /// DECCKM application cursor mode (`CSI ? 1 h`).
    pub application_cursor: bool,
    /// Bracketed paste mode (`CSI ? 2004 h`).
    pub bracketed_paste: bool,
}

/// Encodes a `crossterm` key event into the bytes a terminal sends to its PTY.
///
/// Key release events return `None` because standard terminal streams only
/// carry key presses and repeats.
pub fn encode_key(event: &KeyEvent, modes: InputModes) -> Option<Vec<u8>> {
    if event.kind == KeyEventKind::Release {
        return None;
    }
    let mods = event.modifiers;
    let ctrl = mods.contains(KeyModifiers::CONTROL);
    let alt = mods.contains(KeyModifiers::ALT);
    let shift = mods.contains(KeyModifiers::SHIFT);

    match event.code {
        KeyCode::Char(ch) => encode_char(ch, ctrl, alt),
        KeyCode::Enter => Some(with_alt(alt, b"\r")),
        KeyCode::Tab => {
            if shift {
                Some(b"\x1b[Z".to_vec())
            } else {
                Some(with_alt(alt, b"\t"))
            }
        }
        KeyCode::BackTab => Some(b"\x1b[Z".to_vec()),
        KeyCode::Backspace => {
            let base: &[u8] = if ctrl { b"\x08" } else { b"\x7f" };
            Some(with_alt(alt, base))
        }
        KeyCode::Esc => Some(with_alt(alt, b"\x1b")),
        KeyCode::Up => Some(encode_cursor('A', mods, modes.application_cursor)),
        KeyCode::Down => Some(encode_cursor('B', mods, modes.application_cursor)),
        KeyCode::Right => Some(encode_cursor('C', mods, modes.application_cursor)),
        KeyCode::Left => Some(encode_cursor('D', mods, modes.application_cursor)),
        KeyCode::Home => Some(encode_cursor('H', mods, modes.application_cursor)),
        KeyCode::End => Some(encode_cursor('F', mods, modes.application_cursor)),
        KeyCode::Insert => Some(encode_tilde(2, mods)),
        KeyCode::Delete => Some(encode_tilde(3, mods)),
        KeyCode::PageUp => Some(encode_tilde(5, mods)),
        KeyCode::PageDown => Some(encode_tilde(6, mods)),
        KeyCode::F(n) => encode_function_key(n, mods),
        _ => None,
    }
}

const PASTE_START: &[u8] = b"\x1b[200~";
const PASTE_END: &[u8] = b"\x1b[201~";
pub(super) const PASTE_OVERHEAD: usize = PASTE_START.len() + PASTE_END.len();

/// Encodes pasted text, wrapping in bracketed paste markers when enabled.
pub fn encode_paste(text: &str, bracketed_paste: bool) -> Vec<u8> {
    if !bracketed_paste {
        return text.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(text.len().saturating_add(PASTE_OVERHEAD));
    out.extend_from_slice(PASTE_START);
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(PASTE_END);
    out
}

fn with_alt(alt: bool, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + usize::from(alt));
    if alt {
        out.push(0x1b);
    }
    out.extend_from_slice(bytes);
    out
}

fn encode_char(ch: char, ctrl: bool, alt: bool) -> Option<Vec<u8>> {
    if ctrl {
        let byte = ctrl_byte(ch)?;
        return Some(with_alt(alt, &[byte]));
    }
    let mut buf = [0u8; 4];
    let encoded = ch.encode_utf8(&mut buf);
    Some(with_alt(alt, encoded.as_bytes()))
}

fn ctrl_byte(ch: char) -> Option<u8> {
    match ch {
        'a'..='z' => Some((ch as u8) - b'a' + 1),
        'A'..='Z' => Some((ch as u8) - b'A' + 1),
        '@' | ' ' | '2' => Some(0x00),
        '[' | '3' => Some(0x1b),
        '\\' | '4' => Some(0x1c),
        ']' | '5' => Some(0x1d),
        '^' | '6' => Some(0x1e),
        '_' | '/' | '7' => Some(0x1f),
        '?' | '8' => Some(0x7f),
        _ => None,
    }
}

/// Xterm modifier parameter (`1 + shift(1) + alt(2) + ctrl(4)`), or `None` when
/// no modifiers are active.
fn xterm_modifier(mods: KeyModifiers) -> Option<u8> {
    let mut bits = 0u8;
    if mods.contains(KeyModifiers::SHIFT) {
        bits |= 1;
    }
    if mods.contains(KeyModifiers::ALT) {
        bits |= 2;
    }
    if mods.contains(KeyModifiers::CONTROL) {
        bits |= 4;
    }
    (bits != 0).then_some(bits + 1)
}

fn encode_cursor(final_byte: char, mods: KeyModifiers, app_cursor: bool) -> Vec<u8> {
    if let Some(param) = xterm_modifier(mods) {
        format!("\x1b[1;{param}{final_byte}").into_bytes()
    } else if app_cursor {
        format!("\x1bO{final_byte}").into_bytes()
    } else {
        format!("\x1b[{final_byte}").into_bytes()
    }
}

fn encode_tilde(code: u8, mods: KeyModifiers) -> Vec<u8> {
    if let Some(param) = xterm_modifier(mods) {
        format!("\x1b[{code};{param}~").into_bytes()
    } else {
        format!("\x1b[{code}~").into_bytes()
    }
}

fn encode_function_key(n: u8, mods: KeyModifiers) -> Option<Vec<u8>> {
    match n {
        1..=4 => {
            let final_byte = match n {
                1 => 'P',
                2 => 'Q',
                3 => 'R',
                _ => 'S',
            };
            if let Some(param) = xterm_modifier(mods) {
                Some(format!("\x1b[1;{param}{final_byte}").into_bytes())
            } else {
                Some(format!("\x1bO{final_byte}").into_bytes())
            }
        }
        5 => Some(encode_tilde(15, mods)),
        6 => Some(encode_tilde(17, mods)),
        7 => Some(encode_tilde(18, mods)),
        8 => Some(encode_tilde(19, mods)),
        9 => Some(encode_tilde(20, mods)),
        10 => Some(encode_tilde(21, mods)),
        11 => Some(encode_tilde(23, mods)),
        12 => Some(encode_tilde(24, mods)),
        _ => None,
    }
}
