//! What a key types on the person's keyboard layout, dead keys and Compose included, through the
//! system's libxkbcommon.

use std::ffi::{CString, c_char};

use rig_tui::Editor;
use xkbcommon_dl::{
    XKB_MOD_NAME_ALT, XKB_MOD_NAME_CTRL, XkbCommon, XkbCommonCompose, keysyms,
    xkb_compose_compile_flags::XKB_COMPOSE_COMPILE_NO_FLAGS, xkb_compose_state,
    xkb_compose_state_flags::XKB_COMPOSE_STATE_NO_FLAGS, xkb_compose_status as Status,
    xkb_context_flags::XKB_CONTEXT_NO_FLAGS, xkb_keymap_compile_flags::XKB_KEYMAP_COMPILE_NO_FLAGS,
    xkb_keymap_format::XKB_KEYMAP_FORMAT_TEXT_V1, xkb_state, xkb_state_component,
    xkbcommon_compose_option, xkbcommon_option,
};

/// A keyboard with the layout and the modifiers the compositor told of.
pub struct Keys {
    xkb: &'static XkbCommon,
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
                (xkb.xkb_keymap_unref)(map);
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

    /// Whether the modifier `name`, which ends with a zero, is held.
    fn holds(&self, name: &'static [u8]) -> bool {
        let effective = xkb_state_component::XKB_STATE_MODS_EFFECTIVE;
        // SAFETY: the state is valid as long as this is, and the name ends with a zero.
        unsafe {
            (self.xkb.xkb_state_mod_name_is_active)(self.state, name.as_ptr().cast(), effective) > 0
        }
    }

    /// Presses `key`, by Linux's code, which edits `line` as Rig's own input does. If it ends the
    /// line, whether that sends it.
    pub fn press(&mut self, key: u32, line: &mut Editor) -> Option<bool> {
        // X counts from 8.
        let key = key + 8;
        // SAFETY: the state is valid as long as this is, and any number may be asked for.
        let sym = unsafe { (self.xkb.xkb_state_key_get_one_sym)(self.state, key) };
        let (ctrl, alt) = (self.holds(XKB_MOD_NAME_CTRL), self.holds(XKB_MOD_NAME_ALT));
        match (sym, ctrl, alt) {
            (keysyms::Return | keysyms::KP_Enter, ..) => return Some(true),
            (keysyms::Escape, ..) => return Some(false),
            (keysyms::BackSpace, false, false) => line.backspace(),
            (keysyms::BackSpace, ..) | (keysyms::w, true, _) => line.delete_word_before(),
            (keysyms::Delete, false, false) => line.delete(),
            (keysyms::Delete, ..) | (keysyms::d, _, true) => line.delete_word_after(),
            (keysyms::Left, false, false) | (keysyms::b, true, _) => line.left(),
            (keysyms::Left, ..) | (keysyms::b, _, true) => line.word_left(),
            (keysyms::Right, false, false) | (keysyms::f, true, _) => line.right(),
            (keysyms::Right, ..) | (keysyms::f, _, true) => line.word_right(),
            (keysyms::Home, ..) | (keysyms::a, true, _) => line.home(),
            (keysyms::End, ..) | (keysyms::e, true, _) => line.end(),
            (keysyms::u, true, _) => line.delete_to_line_start(),
            (keysyms::k, true, _) => line.delete_to_line_end(),
            (_, false, false) => line.insert(&self.types(key, sym)),
            _ => {}
        }
        None
    }

    /// The text of a key, which may be none.
    fn types(&mut self, key: u32, sym: u32) -> String {
        if let Some((compose, state)) = self.compose {
            // SAFETY: as above.
            let status = unsafe {
                (compose.xkb_compose_state_feed)(state, sym);
                (compose.xkb_compose_state_get_status)(state)
            };
            match status {
                Status::XKB_COMPOSE_NOTHING => {}
                Status::XKB_COMPOSE_COMPOSED => {
                    return told(|into, size| {
                        // SAFETY: it writes at most `size` bytes.
                        unsafe { (compose.xkb_compose_state_get_utf8)(state, into, size) }
                    });
                }
                Status::XKB_COMPOSE_COMPOSING | Status::XKB_COMPOSE_CANCELLED => {
                    return String::new();
                }
            }
        }
        told(|into, size| {
            // SAFETY: it writes at most `size` bytes.
            unsafe { (self.xkb.xkb_state_key_get_utf8)(self.state, key, into, size) }
        })
    }
}

/// The text `tell` writes, but for control characters, such as Tab.
fn told(tell: impl FnOnce(*mut c_char, usize) -> i32) -> String {
    let mut bytes = [0_u8; 64];
    let long = tell(bytes.as_mut_ptr().cast(), bytes.len());
    let long = usize::try_from(long).unwrap_or_default();
    let text = String::from_utf8_lossy(bytes.get(..long).unwrap_or_default());
    text.chars().filter(|c| !c.is_control()).collect()
}

impl Drop for Keys {
    fn drop(&mut self) {
        // SAFETY: each was made in `new`, and nothing else has them.
        unsafe {
            (self.xkb.xkb_state_unref)(self.state);
            if let Some((compose, state)) = self.compose {
                (compose.xkb_compose_state_unref)(state);
            }
        }
    }
}

#[cfg(test)]
mod tests;
