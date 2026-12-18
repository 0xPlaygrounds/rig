use super::*;
use bevy::input::ButtonState;
use bevy::input::keyboard::KeyCode as Physical;
use rig_harness::harness_protocol::Invocation;
use winit::keyboard::ModifiersState;

#[test]
fn another_front_cannot_take_the_window() {
    let mut app = App::new();
    app.insert_resource(Invoked {
        args: Invocation::parse(&["--window", "--chat"]).unwrap_or_default(),
        terminal: false,
    })
    .add_plugins(WindowPlugin)
    .add_front(Front::new("chat").on_flag("chat", "Chat"));
    assert!(!app.runs_front(crate::FRONT));
    assert!(!app.runs_front("chat"));
    assert!(!app.is_plugin_added::<bevy::winit::WinitPlugin>());
}

#[test]
fn a_burst_uses_each_keys_own_modifiers_and_kind() {
    let mut device = Device::default();
    let mut key = KeyboardInput {
        key_code: Physical::KeyG,
        logical_key: Key::Character("g".into()),
        state: ButtonState::Pressed,
        text: Some("\u{7}".into()),
        repeat: false,
        window: Entity::PLACEHOLDER,
    };
    let mut events = Vec::new();
    device.state = ModifiersState::CONTROL;
    device.key(&key, |event| events.push(event));
    key.state = ButtonState::Released;
    device.key(&key, |event| events.push(event));
    device.state = ModifiersState::empty();
    key.state = ButtonState::Pressed;
    key.repeat = true;
    key.logical_key = Key::PageUp;
    key.text = None;
    device.key(&key, |event| events.push(event));
    let expected = [
        (
            KeyCode::Char('g'),
            KeyModifiers::CONTROL,
            KeyEventKind::Press,
        ),
        (
            KeyCode::Char('g'),
            KeyModifiers::CONTROL,
            KeyEventKind::Release,
        ),
        (KeyCode::PageUp, KeyModifiers::NONE, KeyEventKind::Repeat),
    ];
    assert_eq!(
        events,
        expected.map(|(code, mods, kind)| Event::Key(KeyEvent::new_with_kind(code, mods, kind)))
    );
}

#[test]
fn a_held_binding_ends_once_on_key_up_or_focus_loss() {
    use crate::tests::{push, view_app};
    use crate::{AppKeyBindingsExt, KeyBinding, KeyInput, KeyPress, KeyPressed};
    #[derive(Resource, Default)]
    struct Heard(Vec<bool>);
    for blur in [false, true] {
        let (mut app, _) = view_app();
        app.init_resource::<Heard>().add_key_binding(
            KeyBinding::new(KeyPress::ctrl(' '), "Hold").with_releases(),
            |pressed: On<KeyPressed>, mut heard: ResMut<Heard>| heard.0.push(pressed.released),
        );
        let mut device = Device {
            state: ModifiersState::CONTROL,
            ..Default::default()
        };
        let mut key = KeyboardInput {
            key_code: Physical::Space,
            logical_key: Key::Space,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        };
        let mut send = |e| push(&mut app, KeyInput::Event(e));
        device.key(&key, &mut send);
        device.state = ModifiersState::empty();
        if blur {
            device.blur(&mut send);
        }
        key.state = ButtonState::Released;
        device.key(&key, &mut send);
        app.update();
        assert_eq!(app.world().resource::<Heard>().0, [false, true]);
    }
}
