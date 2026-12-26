//! What a key types on the person's keyboard layout, dead keys and Compose included, through the
//! system's libxkbcommon.

use std::ffi::{CString, c_char};

use bevy::input::keyboard::{Key, NativeKey};
use xkbcommon_dl::{
    XKB_MOD_NAME_ALT, XKB_MOD_NAME_CTRL, XKB_MOD_NAME_LOGO, XKB_MOD_NAME_SHIFT, XkbCommon,
    XkbCommonCompose, keysyms, xkb_compose_compile_flags::XKB_COMPOSE_COMPILE_NO_FLAGS,
    xkb_compose_feed_result as Feed, xkb_compose_state,
    xkb_compose_state_flags::XKB_COMPOSE_STATE_NO_FLAGS, xkb_compose_status as Status,
    xkb_context_flags::XKB_CONTEXT_NO_FLAGS, xkb_keymap,
    xkb_keymap_compile_flags::XKB_KEYMAP_COMPILE_NO_FLAGS,
    xkb_keymap_format::XKB_KEYMAP_FORMAT_TEXT_V1, xkb_state, xkb_state_component,
    xkbcommon_compose_option, xkbcommon_option,
};

/// A keyboard with the layout and the modifiers the compositor told of.
pub struct Keys {
    xkb: &'static XkbCommon,
    map: *mut xkb_keymap,
    state: *mut xkb_state,
    compose: Option<(&'static XkbCommonCompose, *mut xkb_compose_state)>,
}

// SAFETY: the library keeps nothing per thread, and only this value has its states.
unsafe impl Send for Keys {}

impl Keys {
    /// With the layout `keymap`, as a compositor gives it.
    pub fn new(keymap: &[u8]) -> Option<Self> {
        let xkb = xkbcommon_option()?;
        let text = keymap.split(|byte| *byte == 0).next()?;
        let keymap = CString::new(text).ok()?;
        let locale = ["LC_ALL", "LC_CTYPE", "LANG"].into_iter();
        let mut locale = locale.filter_map(|name| std::env::var(name).ok());
        let locale = locale.find(|locale| !locale.is_empty());
        let locale = CString::new(locale.unwrap_or_else(|| "C".to_owned())).ok()?;
        // SAFETY: the strings end with a zero and live through the calls. Each object made is checked,
        // and what it was made from is let go of after, which it keeps for itself.
        unsafe {
            let context = (xkb.xkb_context_new)(XKB_CONTEXT_NO_FLAGS);
            if context.is_null() {
                return None;
            }
            let map = (xkb.xkb_keymap_new_from_string)(
                context,
                keymap.as_ptr(),
                XKB_KEYMAP_FORMAT_TEXT_V1,
                XKB_KEYMAP_COMPILE_NO_FLAGS,
            );
            let mut state = std::ptr::null_mut();
            if !map.is_null() {
                state = (xkb.xkb_state_new)(map);
            }
            let compose = xkbcommon_compose_option().and_then(|compose| {
                let table = (compose.xkb_compose_table_new_from_locale)(
                    context,
                    locale.as_ptr(),
                    XKB_COMPOSE_COMPILE_NO_FLAGS,
                );
                if table.is_null() {
                    return None;
                }
                let state = (compose.xkb_compose_state_new)(table, XKB_COMPOSE_STATE_NO_FLAGS);
                (compose.xkb_compose_table_unref)(table);
                (!state.is_null()).then_some((compose, state))
            });
            (xkb.xkb_context_unref)(context);
            let keys = Self {
                xkb,
                map,
                state,
                compose,
            };
            (!state.is_null()).then_some(keys)
        }
    }

    /// The modifiers held, latched and locked, and the layout chosen.
    pub fn modify(&mut self, [held, latched, locked, layout]: [u32; 4]) {
        // SAFETY: the state is valid as long as this is.
        unsafe {
            (self.xkb.xkb_state_update_mask)(self.state, held, latched, locked, 0, 0, layout)
        };
    }

    /// Which of Shift, Control, Alt and Super are held down, in this order.
    pub fn modifiers(&self) -> [bool; 4] {
        let names = [
            XKB_MOD_NAME_SHIFT,
            XKB_MOD_NAME_CTRL,
            XKB_MOD_NAME_ALT,
            XKB_MOD_NAME_LOGO,
        ];
        // SAFETY: the state is valid as long as this is, and each name ends with a zero.
        names.map(|name| unsafe {
            let held = xkb_state_component::XKB_STATE_MODS_DEPRESSED;
            (self.xkb.xkb_state_mod_name_is_active)(self.state, name.as_ptr().cast(), held) > 0
        })
    }

    /// What `key`, by Linux's code, is on this layout, and the text it types, as winit gives both:
    /// Ctrl does not change the text. A dead key counts once it is `fresh`ly pressed.
    pub fn read(&mut self, key: u32, fresh: bool) -> (Key, Option<String>) {
        // SAFETY: the state is valid as long as this is, and any number may be asked for. X counts
        // from 8.
        let sym = unsafe { (self.xkb.xkb_state_key_get_one_sym)(self.state, key + 8) };
        let composed = if fresh {
            self.compose(sym)
        } else {
            Status::XKB_COMPOSE_NOTHING
        };
        let text = match (composed, self.compose) {
            (Status::XKB_COMPOSE_NOTHING, _) => told(|into, size| {
                // SAFETY: it writes at most `size` bytes.
                unsafe { (self.xkb.xkb_keysym_to_utf8)(sym, into, size) }
            }),
            (Status::XKB_COMPOSE_COMPOSED, Some((compose, state))) => told(|into, size| {
                // SAFETY: as above, and the state is valid as long as this is.
                unsafe { (compose.xkb_compose_state_get_utf8)(state, into, size) }
            }),
            _ => None,
        };
        // Space after an accent makes the accent alone, and is then no space.
        let made = composed == Status::XKB_COMPOSE_COMPOSED && text.is_some();
        let name = named(sym).filter(|_| !made);
        let key = name.unwrap_or_else(|| match &text {
            _ if composed == Status::XKB_COMPOSE_COMPOSING => Key::Dead(None),
            Some(text) => Key::Character(text.as_str().into()),
            None => Key::Unidentified(NativeKey::Xkb(sym)),
        });
        (key, text)
    }

    /// Takes `sym` into what dead keys and Compose put together.
    fn compose(&self, sym: u32) -> Status {
        let Some((compose, state)) = self.compose else {
            return Status::XKB_COMPOSE_NOTHING;
        };
        // SAFETY: the state is valid as long as this is.
        unsafe {
            if (compose.xkb_compose_state_feed)(state, sym) == Feed::XKB_COMPOSE_FEED_IGNORED {
                // A modifier, in the middle of it.
                return Status::XKB_COMPOSE_NOTHING;
            }
            (compose.xkb_compose_state_get_status)(state)
        }
    }

    /// Whether `key` types again and again while it is held.
    pub fn repeats(&self, key: u32) -> bool {
        // SAFETY: the keymap is valid as long as this is, and any number may be asked for.
        unsafe { (self.xkb.xkb_keymap_key_repeats)(self.map, key + 8) > 0 }
    }
}

/// The keys that have a name of their own, which are those a line knows.
fn named(sym: u32) -> Option<Key> {
    Some(match sym {
        keysyms::Return | keysyms::KP_Enter => Key::Enter,
        keysyms::Escape => Key::Escape,
        keysyms::BackSpace => Key::Backspace,
        keysyms::Delete | keysyms::KP_Delete => Key::Delete,
        keysyms::Insert | keysyms::KP_Insert => Key::Insert,
        keysyms::Tab | keysyms::ISO_Left_Tab => Key::Tab,
        keysyms::space => Key::Space,
        keysyms::Left | keysyms::KP_Left => Key::ArrowLeft,
        keysyms::Right | keysyms::KP_Right => Key::ArrowRight,
        keysyms::Up | keysyms::KP_Up => Key::ArrowUp,
        keysyms::Down | keysyms::KP_Down => Key::ArrowDown,
        keysyms::Home | keysyms::KP_Home => Key::Home,
        keysyms::End | keysyms::KP_End => Key::End,
        keysyms::Page_Up | keysyms::KP_Page_Up => Key::PageUp,
        keysyms::Page_Down | keysyms::KP_Page_Down => Key::PageDown,
        keysyms::Shift_L | keysyms::Shift_R => Key::Shift,
        keysyms::Control_L | keysyms::Control_R => Key::Control,
        keysyms::Alt_L | keysyms::Alt_R => Key::Alt,
        keysyms::Super_L | keysyms::Super_R => Key::Super,
        keysyms::ISO_Level3_Shift => Key::AltGraph,
        keysyms::Caps_Lock => Key::CapsLock,
        _ => return None,
    })
}

/// The text `tell` writes, which ends with a zero.
fn told(tell: impl FnOnce(*mut c_char, usize) -> i32) -> Option<String> {
    let mut bytes = [0_u8; 64];
    tell(bytes.as_mut_ptr().cast(), bytes.len());
    let text = bytes.split(|byte| *byte == 0).next()?;
    let text = String::from_utf8_lossy(text).into_owned();
    (!text.is_empty()).then_some(text)
}

impl Drop for Keys {
    fn drop(&mut self) {
        // SAFETY: each was made in `new`, and nothing else has them.
        unsafe {
            (self.xkb.xkb_state_unref)(self.state);
            (self.xkb.xkb_keymap_unref)(self.map);
            if let Some((compose, state)) = self.compose {
                (compose.xkb_compose_state_unref)(state);
            }
        }
    }
}

#[cfg(test)]
mod tests;
