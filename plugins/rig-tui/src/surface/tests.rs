use bevy::input::ButtonState;
use bevy::input::keyboard::KeyCode as Physical;
use crossterm::event::{KeyCode, KeyEventKind, KeyModifiers};

use super::*;
use crate::keys::{EditorKeys, InputAction, KeyBinding, KeyPress};
use crate::{Editor, KeyScope};

/// Two windows, the first of which has a surface and the keys.
fn app() -> (App, [Entity; 2], Entity) {
    let mut app = App::new();
    app.add_message::<KeyboardInput>()
        .add_message::<Ime>()
        .add_systems(PreUpdate, read);
    let windows = [true, false].map(|focused| {
        let window = Window {
            focused,
            ..Default::default()
        };
        app.world_mut().spawn(window).id()
    });
    let [hers, _] = windows;
    let surface = app.world_mut().spawn(TuiSurface { window: hers }).id();
    (app, windows, surface)
}

fn key(window: Entity, code: Physical, logical: Key, down: bool) -> KeyboardInput {
    let text = match &logical {
        Key::Character(text) if down => Some(text.clone()),
        _ => None,
    };
    KeyboardInput {
        key_code: code,
        logical_key: logical,
        state: if down {
            ButtonState::Pressed
        } else {
            ButtonState::Released
        },
        text,
        repeat: false,
        window,
    }
}

fn letter(window: Entity, letter: &str, down: bool) -> KeyboardInput {
    key(window, Physical::KeyW, Key::Character(letter.into()), down)
}

/// The keys heard in the next frame.
fn heard(app: &mut App, surface: Entity) -> Vec<(KeyCode, KeyModifiers, KeyEventKind)> {
    app.update();
    let events = app.world().get::<SurfaceEvents>(surface);
    let events = events.map(|events| events.0.clone()).unwrap_or_default();
    let keys = events.into_iter().filter_map(|event| event.as_key_event());
    keys.map(|key| (key.code, key.modifiers, key.kind))
        .collect()
}

#[test]
fn a_surface_hears_its_own_window_and_nothing_of_another() {
    let (mut app, [hers, other], surface) = app();
    app.world_mut().write_message(letter(other, "x", true));
    app.world_mut().write_message(letter(hers, "w", true));
    app.world_mut().write_message(letter(hers, "w", false));
    let (w, none) = (KeyCode::Char('w'), KeyModifiers::NONE);
    let expected = [
        (w, none, KeyEventKind::Press),
        (w, none, KeyEventKind::Release),
    ];
    assert_eq!(heard(&mut app, surface), expected);
    assert_eq!(heard(&mut app, surface), [], "once");
}

#[test]
fn what_was_held_as_the_keys_came_does_not_stay_down() {
    let (mut app, [hers, _], surface) = app();
    // Super called her, so only its release is told.
    let released = key(hers, Physical::SuperLeft, Key::Super, false);
    app.world_mut().write_message(released);
    app.world_mut().write_message(letter(hers, "w", true));
    let (w, none) = (KeyCode::Char('w'), KeyModifiers::NONE);
    assert_eq!(heard(&mut app, surface), [(w, none, KeyEventKind::Press)]);
    // Ctrl goes down, and its release goes to another window.
    let ctrl = key(hers, Physical::ControlLeft, Key::Control, true);
    app.world_mut().write_message(ctrl);
    app.update();
    if let Some(mut window) = app.world_mut().get_mut::<Window>(hers) {
        window.focused = false;
    }
    assert_eq!(heard(&mut app, surface), [(w, none, KeyEventKind::Release)]);
    if let Some(mut window) = app.world_mut().get_mut::<Window>(hers) {
        window.focused = true;
    }
    app.world_mut().write_message(letter(hers, "w", true));
    assert_eq!(heard(&mut app, surface), [(w, none, KeyEventKind::Press)]);
}

#[test]
fn the_persons_own_bindings_edit_a_line_and_the_rest_is_given_back() {
    use bevy_ecs::system::RunSystemOnce;
    let mut world = World::new();
    let bound = [
        (KeyPress::ctrl('w'), InputAction::DeleteWordBefore),
        // The person's own.
        (KeyPress::ctrl('x'), InputAction::LineStart),
        (KeyPress::key(KeyCode::Enter), InputAction::Send),
        (KeyPress::key(KeyCode::Up), InputAction::Up),
        (KeyPress::ctrl('j'), InputAction::NewLine),
    ];
    for (press, action) in bound {
        let binding = KeyBinding::new(press, "").in_scope(KeyScope::Input);
        world.spawn((binding, action));
    }
    let done = world.run_system_once(|keys: EditorKeys| {
        let mut line = Editor::default();
        let mut press = |code, held| {
            let event = Event::Key(crossterm::event::KeyEvent::new(code, held));
            (keys.edit(&mut line, &event), line.text().to_owned())
        };
        let (ctrl, none) = (KeyModifiers::CONTROL, KeyModifiers::NONE);
        press(KeyCode::Char('a'), none);
        press(KeyCode::Char(' '), none);
        press(KeyCode::Char('b'), none);
        assert_eq!(press(KeyCode::Char('w'), ctrl), (None, "a ".to_owned()));
        assert_eq!(press(KeyCode::Char('x'), ctrl).0, None);
        assert_eq!(press(KeyCode::Char('ç'), none).1, "ça ");
        for (code, held, action) in [
            (KeyCode::Enter, none, InputAction::Send),
            (KeyCode::Up, none, InputAction::Up),
            (KeyCode::Char('j'), ctrl, InputAction::NewLine),
        ] {
            assert_eq!(press(code, held), (Some(action), "ça ".to_owned()));
        }
        keys.edit(&mut line, &Event::Paste("two\nlines\n".to_owned()));
        assert_eq!(line.text(), "çtwo linesa ");
    });
    assert!(done.is_ok(), "{done:?}");
}
