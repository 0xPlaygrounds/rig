use bevy_ecs::entity_disabling::Disabled;
use bevy_ecs::system::RunSystemOnce;
use crossterm::event::KeyEventKind;

use super::*;
use crate::tests::{
    Delivered, data, key_events, need_ok, press, push, type_text, typed, view_app, view_app_with,
};
use crate::view::TuiView;
use crate::{CompletionSource, Placement, TuiPanel, TuiPlugin};
use ratatui::layout::Constraint;
use rig_ecs::commands::{AppCommandsExt, CommandArgs};
use rig_harness::pick::Picker;
use rig_harness::prelude::*;

/// What the test bindings heard: for each, whether it was a release.
#[derive(Resource, Default)]
struct Heard(Vec<bool>);

fn heard(pressed: On<KeyPressed>, mut heard: ResMut<Heard>) {
    heard.0.push(pressed.released);
}

fn heard_count(app: &App) -> usize {
    app.world().resource::<Heard>().0.len()
}

fn heard_app() -> App {
    let (mut app, _) = view_app();
    app.init_resource::<Heard>();
    app
}

#[test]
fn keys_read_as_they_are_written() {
    for written in [
        "ctrl+x ctrl+e",
        "alt+shift+left",
        "shift+tab",
        "f5",
        "ctrl+space",
        "A",
    ] {
        let keys: Result<Keys, String> = written.parse();
        assert_eq!(keys.map(|keys| keys.to_string()).as_deref(), Ok(written));
    }
    assert_eq!(
        "Ctrl+E".parse::<Keys>(),
        Ok(Keys::from(KeyPress::ctrl('E')))
    );
    assert_eq!(
        "shift+a".parse::<Keys>(),
        Ok(Keys::from(KeyPress::key(KeyCode::Char('A'))))
    );
    for wrong in ["hyper+x", "ctrl+bogus", "", "f99"] {
        assert!(wrong.parse::<Keys>().is_err(), "{wrong}");
    }
}

#[test]
fn a_global_binding_shadows_the_inputs_and_a_taken_key_stays_until_disabled() {
    let mut app = heard_app();
    let edit = || KeyBinding::new(KeyPress::ctrl('e'), "Edit in $EDITOR");
    // Ctrl+E is the input's end of the line: a global binding shadows it.
    let first = app.add_key_binding(edit(), heard);
    assert!(first.is_some());
    type_text(&mut app, "ab");
    press(&mut app, "ctrl+a ctrl+e x");
    assert_eq!((heard_count(&app), typed(&app)), (1, "xab".to_owned()));
    // A second global one is refused until the first is disabled.
    assert_eq!(app.add_key_binding(edit(), heard), None);
    if let Some(first) = first {
        app.world_mut().entity_mut(first).insert(Disabled);
    }
    assert!(app.add_key_binding(edit(), heard).is_some());
    press(&mut app, "ctrl+e");
    assert_eq!(heard_count(&app), 2);
}

/// The warnings the view shows.
fn warnings(app: &App) -> Vec<String> {
    let notices = app.world().resource::<crate::view::Notices>().numbered();
    let warnings = notices.filter(|(_, notice)| notice.level == NoticeLevel::Warn);
    warnings.map(|(_, notice)| notice.text.clone()).collect()
}

/// A plugin's binding of a taken key is refused with one warning in the
/// view, naming both bindings, and its other keys still work. With nothing
/// refused, or off the terminal view, nothing is said.
#[test]
fn a_refused_binding_is_told_once_and_the_plugins_other_keys_work() {
    let plugin = |app: &mut App| {
        app.init_resource::<Heard>();
        app.add_key_binding(KeyBinding::new(KeyPress::ctrl('o'), "Open"), heard);
        app.add_key_binding(KeyBinding::new(KeyPress::ctrl('o'), "Show output"), heard);
        app.add_key_binding(KeyBinding::new(KeyPress::ctrl('g'), "Go"), heard);
    };
    let (mut app, _) = view_app_with(plugin);
    app.update();
    let told = warnings(&app);
    assert_eq!(told.len(), 1, "{told:?}");
    let warning = told.first().map_or("", String::as_str);
    for named in ["`ctrl+o`", "Show output", "Open"] {
        assert!(warning.contains(named), "{named} in {warning}");
    }
    press(&mut app, "ctrl+g");
    assert_eq!(heard_count(&app), 1);

    let (app, _) = view_app();
    assert_eq!(warnings(&app), Vec::<String>::new());

    // Another front, such as `--print`, adds no view, and is not told.
    let mut printed = App::new();
    printed
        .insert_resource(Invoked::default())
        .add_plugins((AgentPlugin, TuiPlugin));
    plugin(&mut printed);
    printed.finish();
    // Only Startup, as a frame's `First` would swap its notices out of view.
    assert!(printed.world_mut().try_run_schedule(Startup).is_ok());
    let notices = printed.world().get_resource::<Messages<Notice>>();
    assert!(notices.is_some(), "notices can be sent");
    let mut notices = notices
        .into_iter()
        .flat_map(Messages::iter_current_update_messages);
    assert!(!notices.any(|notice| notice.text.contains("`ctrl+o`")));
}

/// Across reloads the view shows one warning for each refusal of the
/// build running, the copies the build before kept replaced. A build with
/// none keeps the earlier warnings as they were.
#[test]
fn each_build_shows_one_warning_per_refusal_across_reloads() {
    let session = rig_harness::rig_memory::MemoryStore::default();
    // (refusals of the build, warnings it shows)
    for (refusals, shown) in [(1, 1), (1, 1), (2, 2), (0, 2), (1, 1)] {
        let (mut app, _) = view_app_with(|app| {
            app.insert_resource(data(&session));
            app.add_key_binding(KeyBinding::new(KeyPress::ctrl('o'), "Open"), heard);
            for _ in 0..refusals {
                app.add_key_binding(KeyBinding::new(KeyPress::ctrl('o'), "Show output"), heard);
            }
        });
        app.update();
        assert_eq!(warnings(&app).len(), shown, "{:?}", warnings(&app));
        app.insert_resource(ExitReason::Reload);
        let kept = app.world_mut().run_system_once(crate::view::keep_notices);
        assert!(kept.is_ok());
    }
}

#[test]
fn a_binding_reads_and_edits_the_input_before_it_is_sent() {
    let (mut app, _) = view_app();
    // A template key: the draft is wrapped in a request for a review.
    app.add_key_binding(
        KeyBinding::new(KeyPress::alt('r'), "Ask for a review"),
        |_: On<KeyPressed>, mut input: Single<&mut crate::Editor, With<crate::MainEditor>>| {
            let draft = input.take();
            input.set(format!("Review this: {draft}"));
            input.set_cursor(0);
            input.insert("Please. ");
        },
    );
    type_text(&mut app, "the parser");
    press(&mut app, "alt+r");
    assert_eq!(typed(&app), "Please. Review this: the parser");
    press(&mut app, "enter");
    assert_eq!(
        app.world().resource::<Delivered>().0,
        ["Please. Review this: the parser"]
    );
}

/// A command bound to a key and refused, here because a turn runs, shows
/// why and leaves the input as it was: the user typed none of it.
#[test]
fn a_key_bound_command_refused_shows_why_and_leaves_the_input() {
    let (mut app, _) = view_app();
    app.add_command(
        "busy",
        "Refuses while a turn runs",
        |In(args): In<CommandArgs>, mut notices: MessageWriter<Notice>| {
            notices.write(Notice::turn_running(args.agent));
        },
    )
    .add_key_binding(
        KeyBinding::new(KeyPress::alt('b'), "Busy"),
        run_command("busy"),
    );
    press(&mut app, "alt+b");
    assert_eq!(typed(&app), "");
    let notices = app.world().resource::<crate::view::Notices>().numbered();
    let errors: Vec<String> = (notices.filter(|(_, notice)| notice.level == NoticeLevel::Error))
        .map(|(_, notice)| notice.text.clone())
        .collect();
    assert_eq!(errors, ["A turn is running; stop it first."]);
}

#[test]
fn a_sequence_waits_for_its_last_key() {
    let mut app = heard_app();
    let keys: Keys = need_ok!("ctrl+x ctrl+e".parse());
    app.add_key_binding(KeyBinding::new(keys, "Edit in $EDITOR"), heard);
    // Its start may not be bound alone.
    app.add_key_binding(KeyBinding::new(KeyPress::ctrl('x'), "Cut"), heard);
    press(&mut app, "ctrl+x");
    assert_eq!(heard_count(&app), 0);
    press(&mut app, "ctrl+e");
    assert_eq!(heard_count(&app), 1);
    // A sequence that goes wrong is dropped whole.
    press(&mut app, "ctrl+x a");
    assert_eq!((heard_count(&app), typed(&app)), (1, String::new()));
}

#[test]
fn a_focused_panel_takes_its_keys_and_esc_gives_them_back() {
    let mut app = heard_app();
    let panel = TuiPanel::new(Placement::Top(Constraint::Length(3)));
    let panel = app.world_mut().spawn(panel).id();
    // Up in the panel is no conflict with Up in the input.
    let up = KeyBinding::new(KeyPress::key(KeyCode::Up), "Select the file above");
    app.add_key_binding(up.in_scope(KeyScope::Panel(panel)), heard);
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    press(&mut app, "up x");
    assert_eq!((heard_count(&app), typed(&app)), (1, String::new()));
    press(&mut app, "esc x up");
    assert_eq!(app.world().resource::<KeyFocus>().0, None);
    assert_eq!((heard_count(&app), typed(&app)), (1, "x".to_owned()));
    // The keys come back to the input when the panel goes, too.
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    app.world_mut().entity_mut(panel).remove::<TuiPanel>();
    // At once, so nothing drawn before the next key says a panel has them.
    assert_eq!(app.world().resource::<KeyFocus>().0, None);
    // Up in the input went to the start of its line.
    press(&mut app, "end y");
    assert_eq!(typed(&app), "xy");
    // Only a panel takes the keys.
    let other = app.world_mut().spawn_empty().id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(other);
    press(&mut app, "z");
    assert_eq!(typed(&app), "xyz");
}

#[test]
fn a_held_key_is_heard_once_and_again_when_let_go() {
    let mut app = heard_app();
    let talk = KeyBinding::new(KeyPress::ctrl(' '), "Hold to talk").with_releases();
    app.add_key_binding(talk, heard);
    for kind in [
        KeyEventKind::Press,
        KeyEventKind::Repeat,
        KeyEventKind::Repeat,
        KeyEventKind::Release,
    ] {
        key_events(&mut app, "ctrl+space", kind);
    }
    assert_eq!(app.world().resource::<Heard>().0, [false, true]);
}

#[test]
fn a_plugins_binding_and_action_do_built_in_actions() {
    let (mut app, _) = view_app();
    let down = KeyBinding::new(KeyPress::ctrl('o'), "Down");
    app.world_mut().spawn((down, InputAction::Down));
    app.add_command("model", "Choose the model", |_: In<CommandArgs>| {});
    let models = CompletionSource::arg("model").candidate("a/one", "");
    app.world_mut().spawn(models.candidate("a/two", ""));
    let selected = |app: &App| {
        let view = app.world().resource::<TuiView>();
        view.completion.open().map(|completion| completion.selected)
    };
    // With a completion open, Down selects its next item.
    type_text(&mut app, "/model a/");
    assert_eq!(selected(&app), Some(0));
    // A filter sees it in the next frame, as the frame's keys start.
    app.update();
    let state = app.world().resource::<crate::InputContext>();
    let listed = state.completion().map(|open| (open.kind, open.items.len()));
    assert_eq!(listed, Some((crate::CompletionKind::Arg(0), 2)));
    press(&mut app, "ctrl+o");
    assert_eq!(selected(&app), Some(1));
    // Without one, it moves the cursor a line down.
    crate::tests::edit(&mut app, |input| input.set("ab\ncd"));
    crate::tests::edit(&mut app, |input| input.set_cursor(1));
    app.update();
    press(&mut app, "ctrl+o");
    assert_eq!(crate::tests::input(&app).cursor(), 4);
    // Put among the keys, it is done too.
    crate::tests::push(&mut app, crate::KeyInput::Action(InputAction::LineStart));
    app.update();
    assert_eq!(crate::tests::input(&app).cursor(), 3);
}

#[test]
fn an_empty_binding_is_refused_and_does_not_block_real_bindings() {
    let mut app = heard_app();
    let panel = app
        .world_mut()
        .spawn(TuiPanel::new(Placement::Top(Constraint::Length(3))))
        .id();
    let scope = KeyScope::Panel(panel);
    assert_eq!(
        app.add_key_binding(KeyBinding::new([], "empty").in_scope(scope), heard),
        None
    );
    assert!(
        app.add_key_binding(
            KeyBinding::new(KeyPress::ctrl('g'), "Go").in_scope(scope),
            heard
        )
        .is_some()
    );
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    press(&mut app, "ctrl+g");
    assert_eq!(heard_count(&app), 1);
}

fn sequence_with_picker() -> Option<(App, Entity)> {
    let mut app = heard_app();
    let keys: Keys = "ctrl+x ctrl+e".parse().ok()?;
    app.add_key_binding(KeyBinding::new(keys, "Edit in $EDITOR"), heard);
    press(&mut app, "ctrl+x");
    let sizes = Picker::new("Size").item("small", "").item("large", "");
    let picker = app.world_mut().spawn(sizes).id();
    app.update();
    Some((app, picker))
}

/// A key a picker takes ends a binding of several keys begun before the
/// picker opened: its next key, pressed once the picker is closed, does
/// not finish it.
#[test]
fn a_key_a_picker_takes_ends_a_sequence_begun_before_it() {
    let (mut app, _) = crate::tests::need!(sequence_with_picker());
    press(&mut app, "down esc");
    press(&mut app, "ctrl+e");
    assert_eq!(heard_count(&app), 0);
    press(&mut app, "ctrl+x ctrl+e");
    assert_eq!(heard_count(&app), 1);
}

/// A paste a picker takes ends such a binding as its keys do.
#[test]
fn a_paste_a_picker_takes_ends_a_sequence_begun_before_it() {
    use crossterm::event::Event;

    let (mut app, picker) = crate::tests::need!(sequence_with_picker());
    push(
        &mut app,
        crate::KeyInput::Event(Event::Paste("lar".to_owned())),
    );
    app.update();
    app.world_mut().entity_mut(picker).despawn();
    app.update();
    press(&mut app, "ctrl+e");
    assert_eq!(heard_count(&app), 0);
}

#[test]
fn editing_shortcuts_move_and_cut_at_the_cursor() {
    use crate::tests::{edit, input};

    let (mut app, _) = view_app();
    let draft = "one abcd two";
    for (aliases, text, cursor) in [
        ("home", draft, 0),
        ("ctrl+b", draft, 5),
        ("ctrl+f right", draft, 7),
        ("alt+b ctrl+left alt+left", draft, 4),
        ("alt+f ctrl+right alt+right", draft, 8),
        ("delete", "one abd two", 6),
        ("ctrl+w ctrl+backspace alt+backspace", "one cd two", 4),
        ("alt+d ctrl+delete alt+delete", "one ab two", 6),
        ("ctrl+u", "cd two", 0),
        ("ctrl+k", "one ab", 6),
        ("ctrl+j alt+enter", "one ab\ncd two", 7),
    ] {
        for key in aliases.split_whitespace() {
            edit(&mut app, |editor| {
                editor.set(draft);
                editor.set_cursor(6);
            });
            press(&mut app, key);
            assert_eq!(input(&app).text(), text, "{key}");
            assert_eq!(input(&app).cursor(), cursor, "{key}");
        }
    }
}

#[test]
fn page_keys_and_image_paste_resolve_in_the_input() {
    let (mut app, _) = view_app();
    let world = app.world_mut();
    let mut bindings = world.query::<(Entity, &KeyBinding)>();
    for (key, action) in [
        ("pageup", InputAction::PageUp),
        ("pagedown", InputAction::PageDown),
        ("ctrl+v", InputAction::PasteImage),
    ] {
        let keys: Keys = need_ok!(key.parse());
        let found = lookup(bindings.iter(world), keys.presses(), KeyScope::Input);
        let bound = match found {
            Found::Binding(entity) => world.get::<InputAction>(entity),
            _ => None,
        };
        assert_eq!(bound, Some(&action), "{key}");
    }
}

#[test]
fn alt_zero_refuses_the_inline_question_without_losing_the_draft() {
    use rig_ecs::stage::{ForAgent, Outcome};
    use rig_harness::ask::Ask;

    let (mut app, agent) = view_app();
    type_text(&mut app, "keep this");
    let question = Ask::yes_no("Save?").inline();
    let ask = app.world_mut().spawn((question, ForAgent(agent))).id();
    app.update();
    assert!(app.world().get::<Outcome>(ask).is_none());
    press(&mut app, "alt+0");
    let outcome = crate::tests::need!(app.world().get::<Outcome>(ask));
    assert!(outcome.0.is_err());
    assert_eq!(typed(&app), "keep this");
}

#[test]
fn pane_arrows_scroll_and_alt_arrows_select() {
    let (mut app, _) = view_app();
    let world = app.world_mut();
    let pane = world.spawn(crate::PaneKeys).id();
    let mut bindings = world.query::<(Entity, &KeyBinding)>();
    for (key, action) in [
        ("up", InputAction::ScrollUp),
        ("down", InputAction::ScrollDown),
        ("alt+up", InputAction::SelectUp),
        ("alt+down", InputAction::SelectDown),
    ] {
        let keys: Keys = need_ok!(key.parse());
        let found = lookup(bindings.iter(world), keys.presses(), KeyScope::Panel(pane));
        let bound = match found {
            Found::Binding(entity) => world.get::<InputAction>(entity),
            _ => None,
        };
        assert_eq!(bound, Some(&action), "{key}");
    }
}
