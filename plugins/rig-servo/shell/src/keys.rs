//! winit's keys as Servo's. Both name keys as the UI Events standard does,
//! so most are found by their name.

use servo::{Code, Key, KeyState, KeyboardEvent, Location, Modifiers, NamedKey};
use winit::event::{ElementState, KeyEvent};
use winit::keyboard::{
    Key as Winit, KeyCode, KeyLocation, ModifiersState, NamedKey as WinitNamed, PhysicalKey,
};

pub fn event(event: &KeyEvent, held: ModifiersState) -> KeyboardEvent {
    let state = match event.state {
        ElementState::Pressed => KeyState::Down,
        ElementState::Released => KeyState::Up,
    };
    let key = match &event.logical_key {
        Winit::Character(text) => Key::Character(text.to_string()),
        Winit::Named(WinitNamed::Space) => Key::Character(" ".to_owned()),
        Winit::Named(WinitNamed::Super) => Key::Named(NamedKey::Meta),
        Winit::Named(named) => {
            let named = format!("{named:?}").parse();
            Key::Named(named.unwrap_or(NamedKey::Unidentified))
        }
        _ => Key::Named(NamedKey::Unidentified),
    };
    let code = match event.physical_key {
        PhysicalKey::Code(KeyCode::SuperLeft) => Code::MetaLeft,
        PhysicalKey::Code(KeyCode::SuperRight) => Code::MetaRight,
        PhysicalKey::Code(code) => format!("{code:?}").parse().unwrap_or(Code::Unidentified),
        PhysicalKey::Unidentified(_) => Code::Unidentified,
    };
    let location = match event.location {
        KeyLocation::Left => Location::Left,
        KeyLocation::Right => Location::Right,
        KeyLocation::Numpad => Location::Numpad,
        KeyLocation::Standard => Location::Standard,
    };
    KeyboardEvent::new_without_event(
        state,
        key,
        code,
        location,
        modifiers(held),
        event.repeat,
        false,
    )
}

pub fn modifiers(held: ModifiersState) -> Modifiers {
    let mut modifiers = Modifiers::empty();
    modifiers.set(Modifiers::CONTROL, held.control_key());
    modifiers.set(Modifiers::SHIFT, held.shift_key());
    modifiers.set(Modifiers::ALT, held.alt_key());
    modifiers.set(Modifiers::META, held.super_key());
    modifiers
}
