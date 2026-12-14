use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bevy_ecs::system::RunSystemOnce;
use crossterm::event::{Event, KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use rig_core::completion::Message;
use rig_ecs::prelude::*;

use super::super::editor::Editor;
use super::super::history::Sent;
use super::super::view::{self, TuiView};
use super::send;
use crate::pick::PickerInput;
use crate::tests::{
    Delivered as Accepted, input, main_view, press, push, type_text, typed, view_app,
};
use crate::{KeyInput, TuiTestScreen};
use rig_ecs::commands::{AppCommandsExt, CommandArgs};
use rig_harness::main_agent::ShownAgent;
use rig_harness::pick::Picker;
use rig_harness::prelude::Conversation;

use crate::selection::{ClickClock, MULTI_CLICK_WINDOW};
use std::time::{Duration, Instant};

fn advance_clock(app: &mut App) {
    let mut clock = app.world_mut().resource_mut::<ClickClock>();
    clock.0 =
        Some(clock.0.unwrap_or_else(Instant::now) + MULTI_CLICK_WINDOW + Duration::from_millis(1));
}

fn click(app: &mut App, column: u16, row: u16) {
    mouse(app, MouseEventKind::Down(MouseButton::Left), column, row);
    mouse(app, MouseEventKind::Up(MouseButton::Left), column, row);
    app.update();
}

fn last_copied(app: &App) -> Option<String> {
    let written = app.world().resource::<TuiTestScreen>().written();
    let (_, tail) = std::str::from_utf8(written)
        .ok()?
        .rsplit_once("\x1b]52;c;")?;
    let (payload, _) = tail.split_once('\x07')?;
    String::from_utf8(STANDARD.decode(payload).ok()?).ok()
}

/// A mouse event of `kind` at `column` and `row`, among the frame's input.
fn mouse(app: &mut App, kind: MouseEventKind, column: u16, row: u16) {
    let modifiers = KeyModifiers::NONE;
    let event = MouseEvent {
        kind,
        column,
        row,
        modifiers,
    };
    push(app, KeyInput::Event(Event::Mouse(event)));
}

/// An app with a screen and `questions` numbered messages in its
/// transcript, then three with characters two or three cells wide.
fn transcript_app(questions: usize) -> App {
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(60, 20));
    advance_clock(&mut app);
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        for index in 0..questions {
            conversation.push(Message::user(format!("question {index}")));
        }
        conversation.push(Message::user("界x"));
        conversation.push(Message::user("ｶﾞx"));
        conversation.push(Message::user("\u{17D8}x"));
    }
    app.update();
    app
}

#[test]
fn the_wheel_scrolls_the_transcript_or_moves_a_lists_choice() {
    let mut app = transcript_app(30);
    type_text(&mut app, "unsent draft");
    for (kind, scrolled) in [
        (MouseEventKind::ScrollUp, true),
        (MouseEventKind::ScrollDown, false),
    ] {
        mouse(&mut app, kind, 10, 5);
        app.update();
        assert_eq!(main_view(&app).top().is_some(), scrolled);
        assert_eq!(input(&app).text(), "unsent draft");
    }

    let (mut app, _) = view_app();
    app.add_command("model", "Choose the model", |_: In<CommandArgs>| {});
    app.add_command("pair", "Two arguments", |_: In<CommandArgs>| {});
    type_text(&mut app, "/");
    mouse(&mut app, MouseEventKind::ScrollDown, 10, 5);
    app.update();
    let completion = app.world().resource::<TuiView>().completion.open();
    assert_eq!(completion.map(|completion| completion.selected), Some(1));

    let picker = Picker::new("Size").item("small", "").item("large", "");
    let picker = app.world_mut().spawn(picker).id();
    app.update();
    mouse(&mut app, MouseEventKind::ScrollDown, 10, 5);
    app.update();
    let chosen = app.world().get::<PickerInput>(picker);
    assert_eq!(chosen.map(|choosing| choosing.selected), Some(1));
}

#[test]
fn wheel_does_not_hit_hidden_completion_when_a_panel_is_focused() {
    use crate::{KeyFocus, Placement, TranscriptPane, TranscriptSource, TuiPanel};
    use ratatui::layout::Constraint;

    let (mut app, _) = view_app();
    app.insert_resource(TuiTestScreen::new(60, 20))
        .add_command("model", "Choose the model", |_: In<CommandArgs>| {})
        .add_command("pair", "Two arguments", |_: In<CommandArgs>| {});
    let mut conv = rig_core::conversation::Conversation::default();
    (0..30).for_each(|i| {
        conv.push(Message::user(format!("side {i}")));
    });
    let panel = TuiPanel::new(Placement::Right(Constraint::Length(25)));
    let side = app
        .world_mut()
        .spawn((TranscriptPane::new(TranscriptSource::Value(conv)), panel))
        .id();
    app.update();
    type_text(&mut app, "/");
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(side);
    app.update();
    mouse(&mut app, MouseEventKind::ScrollUp, 40, 5);
    app.update();
    let open = app.world().resource::<TuiView>().completion.open();
    assert_eq!(open.map(|c| c.selected), Some(0));
    let view = app.world().get::<crate::TranscriptView>(side);
    assert!(view.is_some_and(|v| v.top().is_some()));
}

/// A drag copies the text it showed when the button came up, once, also
/// when a key comes in the same read, and a character two or three cells
/// wide it starts inside or crosses; a click copies nothing.
#[test]
fn a_drag_copies_the_text_under_it_and_a_click_copies_nothing() {
    let mut app = transcript_app(3);
    let rows = app.world().resource::<TuiTestScreen>().rows();
    let found = rows.iter().enumerate().find_map(|(row, text)| {
        let (before, _) = text.split_once("question 1")?;
        Some((
            u16::try_from(before.chars().count()).ok()?,
            u16::try_from(row).ok()?,
        ))
    });
    assert!(found.is_some(), "{rows:?}");
    let (column, row) = found.unwrap_or_default();
    let left = MouseButton::Left;

    mouse(&mut app, MouseEventKind::Down(left), column, row);
    mouse(&mut app, MouseEventKind::Up(left), column, row);
    app.update();
    assert_eq!(copy_count(&app), 0);
    advance_clock(&mut app);

    mouse(&mut app, MouseEventKind::Down(left), column, row);
    mouse(&mut app, MouseEventKind::Up(left), column + 2, row);
    app.update();
    assert_eq!(copy_count(&app), 1);
    assert_eq!(last_copied(&app).as_deref(), Some("que"));
    mouse(&mut app, MouseEventKind::Up(left), column + 4, row);
    app.update();
    assert_eq!(
        copy_count(&app),
        1,
        "a release with no press copies nothing"
    );

    mouse(&mut app, MouseEventKind::Down(left), column, row);
    mouse(&mut app, MouseEventKind::Drag(left), column + 4, row);
    mouse(&mut app, MouseEventKind::Up(left), column + 9, row);
    push(
        &mut app,
        KeyInput::Event(Event::Key(KeyCode::Char('x').into())),
    );
    app.update();
    assert_eq!(last_copied(&app).as_deref(), Some("question 1"));
    app.update();
    assert_eq!(input(&app).text(), "x");

    let wide = [("界", 1, 2), ("ｶﾞ", 0, 2), ("\u{17D8}", 2, 3)];
    for (symbol, from, to) in wide {
        let text = format!("{symbol}x");
        let buffer = app.world().resource::<TuiTestScreen>().buffer();
        let wide = buffer.area.positions().find(|at| {
            let cell = buffer.cell(*at);
            cell.is_some_and(|cell| cell.symbol() == symbol)
        });
        assert!(wide.is_some(), "{symbol}");
        let wide = wide.unwrap_or_default();
        mouse(&mut app, MouseEventKind::Down(left), wide.x + from, wide.y);
        mouse(&mut app, MouseEventKind::Up(left), wide.x + to, wide.y);
        app.update();
        assert_eq!(last_copied(&app), Some(text));
    }
}

/// The frame after a drag's release says how many lines it copied, until
/// the next click or key; a click, or a drag over blank cells, says
/// nothing, and blank rows a drag ends in are not counted.
#[test]
fn a_drag_says_how_many_lines_it_copied_until_the_next_click_or_key() {
    let mut app = transcript_app(3);
    let rows = |app: &App| app.world().resource::<TuiTestScreen>().rows();
    let says = |app: &App, text: &str| rows(app).iter().any(|row| row.contains(text));
    let left = MouseButton::Left;
    let release = |app: &mut App, column, row| {
        mouse(app, MouseEventKind::Up(left), column, row);
        app.update();
        app.update();
    };
    mouse(&mut app, MouseEventKind::Down(left), 2, 1);
    release(&mut app, 2, 1);
    assert!(!says(&app, "Copied"));
    advance_clock(&mut app);

    mouse(&mut app, MouseEventKind::Down(left), 2, 1);
    mouse(&mut app, MouseEventKind::Drag(left), 4, 2);
    release(&mut app, 6, 3);
    assert!(says(&app, "Copied 3 lines"), "{:?}", rows(&app));
    mouse(&mut app, MouseEventKind::Down(left), 2, 1);
    app.update();
    assert!(!says(&app, "Copied"));
    advance_clock(&mut app);

    mouse(&mut app, MouseEventKind::Down(left), 2, 1);
    release(&mut app, 6, 1);
    assert!(says(&app, "Copied 1 line"));
    press(&mut app, "left");
    assert!(!says(&app, "Copied"));

    let shown = rows(&app);
    let mut after_text = shown.iter().zip(shown.iter().skip(1));
    let blank =
        after_text.position(|(above, row)| !above.trim().is_empty() && row.trim().is_empty());
    let blank = u16::try_from(blank.unwrap_or_default().saturating_add(1)).unwrap_or_default();
    assert!(blank > 1, "{shown:?}");
    mouse(&mut app, MouseEventKind::Down(left), 40, 1);
    release(&mut app, 50, 1);
    assert!(!says(&app, "Copied"), "{:?}", rows(&app));
    mouse(&mut app, MouseEventKind::Down(left), 0, blank);
    release(&mut app, 50, blank);
    assert!(!says(&app, "Copied"), "{:?}", rows(&app));

    let text = blank.saturating_sub(1);
    mouse(&mut app, MouseEventKind::Down(left), 0, text);
    release(&mut app, 50, blank);
    assert!(says(&app, "Copied 1 line"), "{:?}", rows(&app));
}

/// The texts agents accepted.
#[derive(Resource, Default)]
struct Delivered(Vec<String>);

/// Types `text` in the view and presses Enter.
fn enter(app: &mut App, text: &str) {
    let text = text.to_owned();
    let sent = app.world_mut().run_system_once(
        move |mut view: ResMut<TuiView>,
              mut input: Single<&mut crate::Editor, With<crate::MainEditor>>,
              shown: Res<ShownAgent>,
              mut commands: Commands| {
            input.set(text.clone());
            send(&mut view, &mut input, None, shown.0, &mut commands, false);
        },
    );
    assert!(sent.is_ok());
    app.update();
}

#[test]
fn a_refused_command_comes_back_whole_and_enter_sends_it_as_a_message() {
    let mut app = App::new();
    app.add_plugins(AgentPlugin)
        .add_command(
            "quiet",
            "Refuses arguments",
            |In(args): In<CommandArgs>, mut notices: MessageWriter<Notice>| {
                if !args.args.is_empty() {
                    let why = format!("/quiet takes no arguments, not `{}`.", args.args);
                    notices.write(Notice::error(args.agent, why));
                }
            },
        )
        .add_message::<Sent>()
        .init_resource::<TuiView>()
        .init_resource::<view::Notices>()
        .init_resource::<ShownAgent>()
        .init_resource::<Delivered>()
        .add_observer(
            |accepted: On<Add<Started>>,
             messages: Query<&Incoming>,
             mut delivered: ResMut<Delivered>| {
                if let Ok(message) = messages.get(accepted.entity) {
                    delivered.0.push(message.text().to_owned());
                }
            },
        )
        .add_systems(
            Update,
            (view::collect_notices, view::recall_messages).after(AgentLoop),
        );
    app.world_mut()
        .spawn((Editor::default(), crate::MainEditor));
    app.update();
    let world = app.world_mut();
    let agent = world
        .query_filtered::<Entity, With<Agent>>()
        .single(world)
        .ok();
    world.insert_resource(ShownAgent(agent));
    let refused = [
        ("/quiet now", "/quiet takes no arguments, not `now`."),
        ("/gui still doesnt do anything", "Unknown command /gui."),
    ];
    for (typed, why) in refused {
        enter(&mut app, typed);
        let notices = app.world().resource::<view::Notices>();
        let input = crate::tests::input(&app);
        let shown: Vec<&str> = notices
            .numbered()
            .map(|(_, notice)| notice.text.as_str())
            .collect();
        assert_eq!(input.text(), typed);
        // The agent has no model, so nothing promises to send it to one.
        assert!(
            matches!(shown.as_slice(), [.., last] if last == &why),
            "{shown:?}"
        );
    }
    assert_eq!(
        app.world()
            .resource::<crate::view::Notices>()
            .numbered()
            .count(),
        refused.len()
    );
    enter(&mut app, "/gui still doesnt do anything");
    assert_eq!(
        app.world().resource::<Delivered>().0,
        ["/gui still doesnt do anything"]
    );
}

/// Only the refused line left unchanged goes to the model on the next
/// Enter: cleared with Ctrl+C and typed again, it is refused again.
#[test]
fn a_refused_command_typed_again_after_ctrl_c_is_refused_again() {
    let (mut app, _) = view_app();
    app.add_command("echo", "Echoes", |_: In<CommandArgs>| {});
    let delivered = |app: &App| app.world().resource::<Accepted>().0.clone();
    type_text(&mut app, "/zzzfoo");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "/zzzfoo");
    press(&mut app, "ctrl+c");
    assert_eq!(typed(&app), "");
    type_text(&mut app, "/zzzfoo");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "/zzzfoo");
    assert!(delivered(&app).is_empty(), "{:?}", delivered(&app));
    press(&mut app, "enter");
    assert_eq!(delivered(&app), ["/zzzfoo"]);
}

/// A refused command says Enter sends it to the model only for an agent
/// with a model connected.
#[test]
fn a_refused_command_names_the_model_only_when_one_is_connected() {
    let why = "Unknown command /zzzfoo.";
    assert_eq!(view::refused_notice(why, false), why);
    let said = "Unknown command /zzzfoo. Enter sends it to the model as it is.";
    assert_eq!(view::refused_notice(why, true), said);
}

#[test]
fn a_paste_goes_to_the_panel_with_the_keys_not_the_input() {
    use crate::tests::{push, typed, view_app};
    use crate::{KeyFocus, KeyInput, Placement, TuiPanel};
    use crossterm::event::Event;
    use ratatui::layout::Constraint;

    let (mut app, _) = view_app();
    let panel = TuiPanel::new(Placement::Top(Constraint::Length(3)));
    let panel = app.world_mut().spawn(panel).id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(panel);
    let paste = |app: &mut App| {
        push(app, KeyInput::Event(Event::Paste("cargo test".to_owned())));
        app.update();
    };
    paste(&mut app);
    assert_eq!(typed(&app), "");
    // Given back the keys, the input takes it.
    app.world_mut().resource_mut::<KeyFocus>().0 = None;
    paste(&mut app);
    assert_eq!(typed(&app), "cargo test");
}

/// Keys a modal filter turned into actions, one at a time, as vim's
/// normal mode would: `d` waits for its motion.
fn normal_mode(mut events: ResMut<crate::PendingInput>, mut deleting: Local<bool>) {
    use crate::{InputAction, KeyInput, KeyPress};
    use crossterm::event::{Event, KeyCode};
    let key = |item: &KeyInput| match item {
        KeyInput::Event(Event::Key(key)) => Some(KeyPress::of(key).code),
        _ => None,
    };
    let mut out = Vec::new();
    for item in std::mem::take(&mut events.0) {
        match (key(&item), std::mem::take(&mut *deleting)) {
            (Some(KeyCode::Esc), _) => {}
            (Some(KeyCode::Char('0')), _) => out.push(KeyInput::Action(InputAction::LineStart)),
            (Some(KeyCode::Char('d')), _) => *deleting = true,
            (Some(KeyCode::Char('w')), true) => {
                out.push(KeyInput::Action(InputAction::DeleteWordAfter));
            }
            _ => out.push(item),
        }
    }
    events.0 = out;
}

#[test]
fn a_filter_turns_the_frames_keys_into_actions_in_their_order() {
    use crate::tests::{press, type_text, typed, view_app};
    use crate::{InputSystems, TuiKeys};

    let (mut app, _) = view_app();
    type_text(&mut app, "hello world");
    app.add_systems(TuiKeys, normal_mode.in_set(InputSystems::Filter));
    // One frame: Esc is dropped, `0` goes to the start, `dw` deletes the
    // word; nothing is typed, and an Esc that reached the view would have
    // interrupted the agent instead.
    press(&mut app, "esc 0 d w");
    assert_eq!(typed(&app), " world");
    // Keys it leaves alone are the view's as before.
    press(&mut app, "x");
    assert_eq!(typed(&app), "x world");
}

/// The input as each key a filter saw found it.
#[derive(Resource, Default)]
struct Seen(Vec<String>);

/// Notes the input as the key being done finds it.
fn note_input(
    events: Res<crate::PendingInput>,
    input: Single<&Editor, With<crate::MainEditor>>,
    mut seen: ResMut<Seen>,
) {
    if !events.0.is_empty() {
        seen.0.push(input.text().to_owned());
    }
}

#[test]
fn a_filter_sees_each_key_with_the_input_the_keys_before_it_left() {
    use crate::tests::{press, view_app};
    use crate::{InputSystems, TuiKeys};

    let (mut app, _) = view_app();
    app.init_resource::<Seen>()
        .add_systems(TuiKeys, note_input.in_set(InputSystems::Filter));
    press(&mut app, "a b");
    assert_eq!(app.world().resource::<Seen>().0, ["", "a"]);
}

/// The searches `/` opened.
#[derive(Resource, Default)]
struct Searches(usize);

/// `/` on an empty input opens a search instead of a slash command.
fn slash_searches(
    mut events: ResMut<crate::PendingInput>,
    input: Single<&Editor, With<crate::MainEditor>>,
    mut searches: ResMut<Searches>,
) {
    use crate::KeyInput;
    use crossterm::event::{Event, KeyCode};
    let slash = |item: &KeyInput| matches!(item, KeyInput::Event(Event::Key(key)) if key.code == KeyCode::Char('/'));
    if input.is_empty() && events.0.first().is_some_and(slash) {
        events.0.remove(0);
        searches.0 += 1;
    }
}

#[test]
fn a_plugin_takes_slash_on_an_empty_input_and_leaves_it_typed_elsewhere() {
    use crate::tests::{press, typed, view_app};
    use crate::{InputSystems, TuiKeys};

    let (mut app, _) = view_app();
    app.init_resource::<Searches>()
        .add_systems(TuiKeys, slash_searches.in_set(InputSystems::Filter));
    press(&mut app, "/");
    assert_eq!(
        (app.world().resource::<Searches>().0, typed(&app)),
        (1, String::new())
    );
    // A key a frame, as a person types: past the start, `/` is typed.
    for key in ["a", "/", "b"] {
        press(&mut app, key);
    }
    assert_eq!(
        (app.world().resource::<Searches>().0, typed(&app)),
        (1, "a/b".to_owned())
    );
}

/// The times the transcript's `/` was pressed.
#[derive(Resource, Default)]
struct Searched(usize);

#[test]
fn the_transcript_has_the_keys_while_an_item_is_selected_until_typing() {
    use crate::tests::{press, typed, view_app};
    use crate::{
        AppKeyBindingsExt, CallItem, KeyBinding, KeyPress, KeyPressed, KeyScope, TranscriptItem,
    };
    use crossterm::event::KeyCode;

    let (mut app, _) = view_app();
    let slash = KeyBinding::new(KeyPress::key(KeyCode::Char('/')), "Search the transcript");
    let searched = |_: On<KeyPressed>, mut searched: ResMut<Searched>| searched.0 += 1;
    app.init_resource::<Searched>()
        .add_key_binding(slash.in_scope(KeyScope::Transcript), searched);
    let selected = |app: &App| crate::tests::main_view(app).selected.clone();
    let select = |app: &mut App| {
        let item = TranscriptItem::Call(CallItem::Streaming(0));
        crate::tests::steer(app, |view| view.selected = Some(item));
    };
    select(&mut app);
    press(&mut app, "/");
    assert_eq!(
        (app.world().resource::<Searched>().0, typed(&app)),
        (1, String::new())
    );
    // Typing ends the reading: then `/` is typed, a slash command.
    press(&mut app, "x /");
    assert_eq!(
        (app.world().resource::<Searched>().0, typed(&app)),
        (1, "x/".to_owned())
    );
    assert_eq!(selected(&app), None);
    // Esc on the transcript gives the keys back, and nothing else.
    select(&mut app);
    press(&mut app, "esc");
    assert_eq!((selected(&app), typed(&app)), (None, "x/".to_owned()));
}

#[test]
fn keys_type_into_the_editor_of_the_panel_that_has_them() {
    use ratatui::layout::Constraint;

    use crate::tests::{press, type_text, typed, view_app};
    use crate::{KeyFocus, Placement, TuiPanel};

    let (mut app, _) = view_app();
    let placement = Placement::Over {
        width: Constraint::Length(30),
        height: Constraint::Length(3),
    };
    let search = (Editor::default(), TuiPanel::new(placement));
    let search = app.world_mut().spawn(search).id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(search);
    type_text(&mut app, "flaky");
    let text = |app: &App| {
        app.world()
            .get::<Editor>(search)
            .map(|e| e.text().to_owned())
    };
    assert_eq!(text(&app).as_deref(), Some("flaky"));
    assert_eq!(typed(&app), "");
    // Esc gives the keys back to the main editor.
    press(&mut app, "esc");
    type_text(&mut app, "x");
    assert_eq!(
        (text(&app).as_deref(), typed(&app).as_str()),
        (Some("flaky"), "x")
    );
}

/// How many times the view asked to quit.
#[derive(Resource, Default)]
struct Quits(usize);

#[test]
fn ctrl_d_on_an_empty_input_quits_and_on_a_draft_does_nothing() {
    use crate::tests::{press, type_text, typed, view_app};
    use rig_harness::prelude::Exit;

    let (mut app, _) = view_app();
    app.init_resource::<Quits>()
        .add_observer(|_: On<Exit>, mut quits: ResMut<Quits>| quits.0 += 1);
    let quits = |app: &App| app.world().resource::<Quits>().0;
    type_text(&mut app, "draft");
    press(&mut app, "ctrl+d");
    assert_eq!((quits(&app), typed(&app).as_str()), (0, "draft"));
    press(&mut app, "ctrl+c ctrl+d");
    assert_eq!(quits(&app), 1);
}

/// Whether a completion list is open.
fn completing(app: &App) -> bool {
    app.world()
        .resource::<TuiView>()
        .completion
        .open()
        .is_some()
}

/// Pastes `text` into the input and runs a frame.
fn paste(app: &mut App, text: &str) {
    push(app, KeyInput::Event(Event::Paste(text.to_owned())));
    app.update();
}

/// A paste ending in a word that would complete, `@` alone or a partly
/// typed path, opens no list, so one Enter sends it as pasted.
#[test]
fn enter_after_a_paste_ending_in_a_path_word_sends_it() {
    use rig_harness::prelude::ProjectRoot;
    use std::time::{Duration, Instant};

    let root = crate::tests::scratch("paste-enter");
    std::fs::write(root.join("lib.rs"), "").ok();
    let (mut app, _) = view_app();
    app.insert_resource(ProjectRoot(root.clone()));
    let run_for = |app: &mut App, wait: Duration| {
        let started = Instant::now();
        while started.elapsed() < wait {
            app.update();
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    // Typed, `@l` lists the project's paths once they are walked.
    type_text(&mut app, "@l");
    let started = Instant::now();
    while !completing(&app) && started.elapsed() < Duration::from_secs(10) {
        run_for(&mut app, Duration::from_millis(5));
    }
    let listed = completing(&app);
    press(&mut app, "ctrl+c");
    for pasted in ["ping @lib", "look at @"] {
        paste(&mut app, pasted);
        run_for(&mut app, Duration::from_millis(200));
        assert!(!completing(&app));
        press(&mut app, "enter");
        assert_eq!(
            app.world()
                .resource::<Accepted>()
                .0
                .last()
                .map(String::as_str),
            Some(pasted)
        );
        press(&mut app, "ctrl+c");
    }
    std::fs::remove_dir_all(&root).ok();
    assert!(listed);
}

/// A pasted `/comp` opens no list of commands: Enter sends it as typed,
/// and it is refused as an unknown command rather than completed.
#[test]
fn enter_after_a_pasted_partial_command_does_not_complete_it() {
    let (mut app, _) = view_app();
    app.add_command("compact", "Compacts", |_: In<CommandArgs>| {});
    paste(&mut app, "/comp");
    assert!(!completing(&app));
    press(&mut app, "enter");
    assert_eq!(typed(&app), "/comp");
    // Typed by hand, the same word still opens the list, and so does a key
    // typed into a pasted one.
    press(&mut app, "ctrl+c");
    type_text(&mut app, "/comp");
    assert!(completing(&app));
    press(&mut app, "ctrl+c");
    paste(&mut app, "/com");
    type_text(&mut app, "p");
    press(&mut app, "tab");
    assert_eq!(typed(&app), "/compact ");
    // Esc, or any key that leaves the text as pasted, opens no list, even
    // with the cursor moved off the word and back.
    press(&mut app, "ctrl+c");
    paste(&mut app, "/comp");
    press(&mut app, "esc");
    press(&mut app, "down");
    press(&mut app, "ctrl+a");
    press(&mut app, "ctrl+e");
    assert!(!completing(&app));
    press(&mut app, "enter");
    assert_eq!(typed(&app), "/comp");
    // A list typed open after a paste and closed with Esc stays closed as
    // the word grows.
    press(&mut app, "ctrl+c");
    paste(&mut app, "/co");
    press(&mut app, "ctrl+a");
    press(&mut app, "ctrl+e");
    type_text(&mut app, "m");
    assert!(completing(&app));
    press(&mut app, "esc");
    type_text(&mut app, "p");
    assert!(!completing(&app));
}

/// Waiting inbox messages for `agent` (accepted and not yet answered), in
/// send order: `(mode, text)`.
fn waiting_inbox(app: &mut App, agent: Entity) -> Vec<(DeliveryMode, String)> {
    let world = app.world_mut();
    let mut query = world
        .query_filtered::<(&Effect, &Incoming, &ForAgent), (With<Started>, Without<Outcome>)>();
    let mut items: Vec<_> = query
        .iter(world)
        .filter(|(.., to)| to.0 == agent)
        .map(|(effect, message, _)| (effect.id(), message.mode, message.text().to_owned()))
        .collect();
    items.sort_by_key(|(id, ..)| *id);
    items
        .into_iter()
        .map(|(_, mode, text)| (mode, text))
        .collect()
}

/// Pressing Up on an empty input while a steering message is waiting pulls
/// that message back out of the inbox so editing and re-sending replaces it
/// instead of queuing a second steering message.
#[test]
fn up_recalls_waiting_steering_message_to_edit_instead_of_duplicating() {
    let (mut app, agent) = view_app();
    // Simulate a running turn so Enter steers into the inbox.
    app.world_mut().spawn(TurnOf(agent));
    app.update();

    type_text(&mut app, "first steer");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "");
    assert_eq!(
        waiting_inbox(&mut app, agent),
        [(DeliveryMode::Steer, "first steer".to_owned())]
    );

    // Up on empty input recalls the waiting message and removes it from the inbox.
    press(&mut app, "up");
    assert_eq!(typed(&app), "first steer");
    assert!(waiting_inbox(&mut app, agent).is_empty());

    // Editing and sending queues only the updated steering message.
    type_text(&mut app, " edited");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "");
    assert_eq!(
        waiting_inbox(&mut app, agent),
        [(DeliveryMode::Steer, "first steer edited".to_owned())]
    );
}

/// Up recalls waiting user Steer/Queue messages newest-first only when the
/// main input is empty, leaving Inform notes, non-user messages, and typed
/// drafts untouched, and falls back to prompt history once none remain.
#[test]
fn up_recalls_waiting_messages_newest_first_and_preserves_drafts_and_other_messages() {
    let (mut app, agent) = view_app();
    app.world_mut().spawn(TurnOf(agent));
    app.update();

    // Non-user steer and user Inform messages must not be recalled by Up.
    app.world_mut().trigger(
        Deliver::new(agent, "subagent note", DeliveryMode::Steer).with_author(Author::rig()),
    );
    app.world_mut()
        .trigger(Deliver::new(agent, "fyi note", DeliveryMode::Inform));
    app.update();

    type_text(&mut app, "steer one");
    press(&mut app, "enter");
    type_text(&mut app, "queue two");
    press(&mut app, "tab");
    assert_eq!(
        waiting_inbox(&mut app, agent),
        [
            (DeliveryMode::Steer, "subagent note".to_owned()),
            (DeliveryMode::Inform, "fyi note".to_owned()),
            (DeliveryMode::Steer, "steer one".to_owned()),
            (DeliveryMode::Queue, "queue two".to_owned()),
        ]
    );

    // A non-empty draft is not clobbered by Up.
    type_text(&mut app, "draft");
    press(&mut app, "up");
    assert_eq!(typed(&app), "draft");
    assert_eq!(waiting_inbox(&mut app, agent).len(), 4);

    // Clear draft, then Up pops newest ("queue two"), then ("steer one").
    press(&mut app, "ctrl+c");
    press(&mut app, "up");
    assert_eq!(typed(&app), "queue two");
    press(&mut app, "ctrl+c");
    press(&mut app, "up");
    assert_eq!(typed(&app), "steer one");
    assert_eq!(
        waiting_inbox(&mut app, agent),
        [
            (DeliveryMode::Steer, "subagent note".to_owned()),
            (DeliveryMode::Inform, "fyi note".to_owned()),
        ]
    );

    // With no waiting user Steer/Queue messages left, Up browses prompt history.
    press(&mut app, "ctrl+c");
    press(&mut app, "up");
    assert_eq!(typed(&app), "steer one");
}

/// What a filter saw before each key: the input's text, and what the open
/// completion list completes.
#[derive(Resource, Default)]
struct SeenLists(Vec<(String, Option<String>)>);

/// A key acts on the completion list for the text the keys before it in
/// its frame left, and a filter sees that list: Enter after another
/// character sends what is typed, not the item listed before it.
#[test]
fn a_key_acts_on_the_list_for_what_the_keys_before_it_typed() {
    use crate::{InputContext, InputSystems, PromptHistory, TuiKeys};

    let (mut app, _) = view_app();
    let see = |input: Single<&mut Editor, With<crate::MainEditor>>,
               state: Res<InputContext>,
               mut seen: ResMut<SeenLists>| {
        let query = state.completion().map(|open| open.query.clone());
        seen.0.push((input.text().to_owned(), query));
    };
    app.add_command("help", "Shows help", |_: In<CommandArgs>| {})
        .init_resource::<SeenLists>()
        .add_systems(TuiKeys, see.in_set(InputSystems::Filter));
    type_text(&mut app, "/he");
    let open = app.world().resource::<TuiView>().completion.open();
    let selected = open.and_then(|open| open.items.get(open.selected));
    assert_eq!(selected.map(|item| item.text.as_str()), Some("help"));
    press(&mut app, "x enter");
    let history = &app.world().resource::<PromptHistory>().entries;
    assert_eq!(history, &["/hex"]);
    let seen = &app.world().resource::<SeenLists>().0;
    assert_eq!(seen.last(), Some(&("/hex".to_owned(), None)), "{seen:?}");
    // A list still for the text is acted on in the frame it was typed in.
    press(&mut app, "ctrl+c");
    press(&mut app, "/ h e tab");
    assert_eq!(typed(&app), "/help ");
}

/// A question answered in the main input is answered there only: Enter in
/// another editor that has the keys sends that editor's text to the shown
/// agent and leaves the question, here another agent's, open.
#[test]
fn enter_in_another_editor_does_not_answer_the_question_in_the_main_input() {
    use ratatui::layout::Constraint;
    use rig_ecs::stage::{ForAgent, Outcome};
    use rig_harness::ask::Ask;
    use rig_harness::rig_ecs::spawn::spawn_root;

    use crate::{InputAction, KeyFocus, Placement, TuiPanel};

    let (mut app, _) = view_app();
    let placement = Placement::Over {
        width: Constraint::Length(30),
        height: Constraint::Length(3),
    };
    let search = (Editor::default(), TuiPanel::new(placement));
    let search = app.world_mut().spawn(search).id();
    let helper = spawn_root(app.world_mut(), Conversation::default()).id();
    let title = Ask::new("PR title").initial("Fix the parser");
    let ask = app.world_mut().spawn((title, ForAgent(helper))).id();
    app.update();
    assert_eq!(typed(&app), "Fix the parser");
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(search);
    type_text(&mut app, "flaky");
    push(&mut app, KeyInput::Action(InputAction::Send));
    app.update();
    let answered = |app: &App| app.world().get::<Outcome>(ask).is_some();
    assert!(!answered(&app));
    assert_eq!(typed(&app), "Fix the parser");
    assert_eq!(app.world().resource::<Accepted>().0, ["flaky"]);
    // With the keys back, Enter answers it from the editor that holds it.
    app.world_mut().resource_mut::<KeyFocus>().0 = None;
    press(&mut app, "enter");
    assert!(answered(&app));
}

/// A panel over the screen with an editor of its own.
fn search_panel(app: &mut App) -> Entity {
    use crate::{Placement, TuiPanel};
    use ratatui::layout::Constraint;

    let placement = Placement::Over {
        width: Constraint::Length(30),
        height: Constraint::Length(3),
    };
    let search = (Editor::default(), TuiPanel::new(placement));
    app.world_mut().spawn(search).id()
}

/// The keys a filter puts in place of one act as if typed one by one: each
/// on the list for what those before it typed.
#[test]
fn the_keys_a_filter_makes_of_one_complete_what_they_typed() {
    use crate::{InputSystems, PendingInput, TuiKeys};

    let (mut app, _) = view_app();
    let expand = |mut events: ResMut<PendingInput>| {
        let expands = |item: &KeyInput| matches!(item, KeyInput::Event(Event::Key(key)) if key.code == KeyCode::F(5));
        if events.0.first().is_some_and(expands) {
            let keys = "/he".chars().map(KeyCode::Char).chain([KeyCode::Tab]);
            let keys = keys.map(|code| KeyInput::Event(Event::Key(code.into())));
            events.0 = keys.collect();
        }
    };
    app.add_command("help", "Shows help", |_: In<CommandArgs>| {})
        .add_systems(TuiKeys, expand.in_set(InputSystems::Filter));
    push(&mut app, KeyInput::Event(Event::Key(KeyCode::F(5).into())));
    app.update();
    assert_eq!(typed(&app), "/help ");
}

/// The completion list is the main input's: a panel's editor that has the
/// keys and holds the same text neither completes from it nor closes it,
/// and a filter sees no list.
#[test]
fn a_panels_editor_does_not_act_on_the_main_inputs_list() {
    use crate::{InputAction, InputContext, KeyFocus};

    let (mut app, _) = view_app();
    app.add_command("help", "Shows help", |_: In<CommandArgs>| {});
    let search = search_panel(&mut app);
    type_text(&mut app, "/he");
    assert!(completing(&app));
    if let Some(mut editor) = app.world_mut().get_mut::<Editor>(search) {
        editor.set("/he");
    }
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(search);
    for action in [InputAction::Tab, InputAction::Stop] {
        push(&mut app, KeyInput::Action(action));
        app.update();
        let text = app.world().get::<Editor>(search).map(Editor::text);
        assert_eq!(text, Some("/he"), "{action:?}");
        assert!(completing(&app), "{action:?}");
        let state = app.world().resource::<InputContext>();
        assert!(state.completion().is_none(), "{action:?}");
    }
    app.world_mut().resource_mut::<KeyFocus>().0 = None;
    press(&mut app, "tab");
    assert_eq!(typed(&app), "/help ");
}

/// A question next in line when a picker is closed from a panel's editor
/// goes to the main input, where Enter answers it once the keys are back.
#[test]
fn a_question_after_a_picker_closed_from_a_panel_goes_to_the_main_input() {
    use rig_ecs::stage::{ForAgent, Outcome};
    use rig_harness::ask::Ask;
    use rig_harness::rig_ecs::spawn::spawn_root;

    use crate::KeyFocus;

    let (mut app, _) = view_app();
    let search = search_panel(&mut app);
    let helper = spawn_root(app.world_mut(), Conversation::default()).id();
    app.world_mut().spawn(Picker::new("Size").item("small", ""));
    app.update();
    let title = Ask::new("PR title").initial("Fix the parser");
    let ask = app.world_mut().spawn((title, ForAgent(helper))).id();
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(search);
    app.update();
    press(&mut app, "enter");
    let held = app.world().get::<Editor>(search);
    assert_eq!(held.and_then(Editor::answering), None);
    assert_eq!(input(&app).answering(), Some(ask));
    assert_eq!(typed(&app), "Fix the parser");
    press(&mut app, "esc");
    press(&mut app, "enter");
    assert!(app.world().get::<Outcome>(ask).is_some());
}

/// What the view told the user.
#[derive(Resource, Default)]
struct Told(Vec<String>);

/// Notes in [`Told`] what the view tells the user.
fn note_told(app: &mut App) {
    use rig_ecs::agent::Notice;

    let tell = |mut notices: MessageReader<Notice>, mut told: ResMut<Told>| {
        told.0
            .extend(notices.read().map(|notice| notice.text.clone()));
    };
    app.init_resource::<Told>().add_systems(Last, tell);
}

/// Types `text` in the panel editor `search`, which has the keys, then
/// sends it and, the agent busy, queues it: each time the editor keeps the
/// text as typed, the question `ask` stays open, nothing reaches the
/// agent and the user is told where to answer.
fn refused_from_the_panel(app: &mut App, search: Entity, ask: Entity, text: &str) {
    use rig_ecs::stage::Outcome;

    use crate::{InputAction, InputContext};

    type_text(app, text);
    assert_eq!(app.world().resource::<InputContext>().answering(), None);
    for (action, times) in [(InputAction::Send, 1), (InputAction::Tab, 2)] {
        push(app, KeyInput::Action(action));
        app.update();
        app.update();
        assert!(app.world().get::<Outcome>(ask).is_none(), "{action:?}");
        let held = app.world().get::<Editor>(search).map(Editor::text);
        assert_eq!(held, Some(text), "{action:?}");
        let told = &app.world().resource::<Told>().0;
        let told_where = told.iter().filter(|told| told.contains("main input"));
        assert_eq!(told_where.count(), times, "{action:?}: {told:?}");
    }
    assert!(app.world().resource::<Accepted>().0.is_empty());
}

/// The shown agent takes its next line as the answer to its question in
/// the main input, so a panel's editor neither sends nor, the agent busy,
/// queues while that question waits: it keeps its text and says where to
/// answer. The question is the keys' only while the main input has them.
#[test]
fn a_panels_send_waits_for_the_shown_agents_question_in_the_main_input() {
    use rig_ecs::stage::{ForAgent, Outcome};
    use rig_harness::ask::Ask;

    use crate::{InputContext, KeyFocus};

    let (mut app, agent) = view_app();
    note_told(&mut app);
    app.world_mut().spawn(TurnOf(agent));
    let search = search_panel(&mut app);
    let title = Ask::new("PR title").initial("Fix the parser");
    let ask = app.world_mut().spawn((title, ForAgent(agent))).id();
    app.update();
    let answering = app.world().resource::<InputContext>().answering();
    assert_eq!(answering, Some(ask));
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(search);
    refused_from_the_panel(&mut app, search, ask, "flaky");
    app.world_mut().resource_mut::<KeyFocus>().0 = None;
    press(&mut app, "enter");
    assert!(app.world().get::<Outcome>(ask).is_some());
}

/// A question shown beside the work that the user chose to answer in the
/// main input holds a panel's send too, and one that ends in `\` is
/// refused as typed, not given a new line.
#[test]
fn a_panels_send_waits_for_a_question_beside_the_work_taken_to_the_main_input() {
    use rig_ecs::stage::{ForAgent, Outcome};
    use rig_harness::ask::Ask;

    use crate::KeyFocus;

    let (mut app, agent) = view_app();
    note_told(&mut app);
    app.world_mut().spawn(TurnOf(agent));
    let search = search_panel(&mut app);
    let offer = Ask::yes_no("Save the rule?").free_text().inline();
    let ask = app.world_mut().spawn((offer, ForAgent(agent))).id();
    app.update();
    press(&mut app, "alt+3");
    assert_eq!(input(&app).answering(), Some(ask));
    app.world_mut().resource_mut::<KeyFocus>().0 = Some(search);
    refused_from_the_panel(&mut app, search, ask, "flaky\\");
    app.world_mut().resource_mut::<KeyFocus>().0 = None;
    type_text(&mut app, "only in Go");
    press(&mut app, "enter");
    assert!(app.world().get::<Outcome>(ask).is_some());
}

fn screen_position(app: &App, text: &str) -> Option<ratatui::layout::Position> {
    let buffer = app.world().resource::<TuiTestScreen>().buffer();
    let first = text.chars().next()?;
    let mut utf8 = [0; 4];
    let first: &str = first.encode_utf8(&mut utf8);
    buffer.area.positions().find(|at| {
        buffer.cell(*at).is_some_and(|cell| cell.symbol() == first)
            && text.chars().enumerate().all(|(i, c)| {
                let x = at.x.saturating_add(u16::try_from(i).unwrap_or(u16::MAX));
                buffer
                    .cell((x, at.y))
                    .is_some_and(|cell| cell.symbol().chars().eq([c]))
            })
    })
}

#[test]
fn clicks_in_a_titled_scrolled_pane_use_logical_rows_but_not_the_badge_or_popup() {
    use crate::{MainPane, TranscriptPane};
    const URL: &str = "https://en.wikipedia.org/wiki/Rust_(programming_language)";
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(32, 12));
    advance_clock(&mut app);
    app.add_command("model", "Choose model", |_: In<CommandArgs>| {});
    app.update();
    let world = app.world_mut();
    let mut panes = world.query_filtered::<&mut TranscriptPane, With<MainPane>>();
    for mut pane in panes.iter_mut(world) {
        pane.title = Some("Transcript".into());
    }
    if let Some(mut conv) = world.get_mut::<Conversation>(agent) {
        for n in 0..8 {
            conv.push(Message::user(format!("question {n}")));
        }
        conv.push(Message::assistant(format!("- 界 [label]({URL}).")));
        for n in 0..3 {
            conv.push(Message::user(format!("after {n}")));
        }
    }
    app.update();
    mouse(&mut app, MouseEventKind::ScrollUp, 0, 2);
    app.update();
    for cell in [0, 1] {
        let wide = screen_position(&app, "界");
        assert!(wide.is_some());
        let wide = wide.unwrap_or_default();
        advance_clock(&mut app);
        let before = copy_count(&app);
        click(&mut app, wide.x + cell, wide.y);
        click(&mut app, wide.x + cell, wide.y);
        assert_eq!(copy_count(&app), before + 1);
        assert_eq!(last_copied(&app).as_deref(), Some("界"));
    }
    for piece in ["https://", "Rust_("] {
        let link = screen_position(&app, piece);
        assert!(link.is_some());
        let link = link.unwrap_or_default();
        advance_clock(&mut app);
        let before = copy_count(&app);
        click(&mut app, link.x, link.y);
        click(&mut app, link.x, link.y);
        assert_eq!(copy_count(&app), before + 1);
        assert_eq!(last_copied(&app).as_deref(), Some(URL));
        click(&mut app, link.x, link.y);
        assert_eq!(copy_count(&app), before + 2);
        assert_eq!(last_copied(&app), Some(format!("• 界 label ({URL}).")));
        if piece == "Rust_(" {
            let blank = copy_count(&app);
            advance_clock(&mut app);
            click(&mut app, 0, link.y);
            click(&mut app, 0, link.y);
            assert_eq!(
                copy_count(&app),
                blank,
                "hanging indent is not part of the URL"
            );
        }
    }
    for (shown, word) in [("Transcript", "Transcript"), ("more below", "more")] {
        let at = screen_position(&app, shown);
        assert!(at.is_some());
        let at = at.unwrap_or_default();
        click(&mut app, at.x, at.y);
        click(&mut app, at.x, at.y);
        assert_eq!(last_copied(&app).as_deref(), Some(word));
    }
    let under = screen_position(&app, "after 0");
    type_text(&mut app, "/");
    let model = screen_position(&app, "model");
    assert!(under.is_some() && model.is_some());
    assert_eq!(under.map(|at| at.y), model.map(|at| at.y));
    let model = model.unwrap_or_default();
    click(&mut app, model.x, model.y);
    click(&mut app, model.x, model.y);
    assert_eq!(last_copied(&app).as_deref(), Some("/model"));
    let link = screen_position(&app, "https://").unwrap_or_default();
    advance_clock(&mut app);
    mouse(
        &mut app,
        MouseEventKind::Down(MouseButton::Left),
        link.x,
        link.y,
    );
    mouse(
        &mut app,
        MouseEventKind::Up(MouseButton::Left),
        model.x,
        model.y,
    );
    app.update();
    assert_eq!(last_copied(&app), Some(format!("{URL}).")));
}

fn copy_count(app: &App) -> usize {
    String::from_utf8_lossy(app.world().resource::<TuiTestScreen>().written())
        .matches("\x1b]52;")
        .count()
}

#[test]
fn a_backward_word_drag_keeps_the_whole_anchor_and_a_block_stops_at_blank_lines() {
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(48, 14));
    advance_clock(&mut app);
    if let Some(mut conv) = app.world_mut().get_mut::<Conversation>(agent) {
        conv.push(Message::assistant(
            "first paragraph\n\nalpha foo_bar omega  \nnext hard line\n\nlast paragraph",
        ));
    }
    app.update();
    let anchor = screen_position(&app, "omega");
    let head = screen_position(&app, "alpha");
    assert!(anchor.is_some() && head.is_some());
    let (anchor, head) = (anchor.unwrap_or_default(), head.unwrap_or_default());
    click(&mut app, anchor.x + 1, anchor.y);
    mouse(
        &mut app,
        MouseEventKind::Down(MouseButton::Left),
        anchor.x + 1,
        anchor.y,
    );
    mouse(
        &mut app,
        MouseEventKind::Up(MouseButton::Left),
        head.x + 1,
        head.y,
    );
    app.update();
    assert_eq!(last_copied(&app).as_deref(), Some("alpha foo_bar omega"));

    let before = copy_count(&app);
    click(&mut app, anchor.x + 1, anchor.y);
    assert_eq!(copy_count(&app), before, "the drag reset the streak");
    click(&mut app, anchor.x + 1, anchor.y);
    assert_eq!(last_copied(&app).as_deref(), Some("omega"));
    click(&mut app, anchor.x + 1, anchor.y);
    click(&mut app, anchor.x + 1, anchor.y);
    assert_eq!(
        last_copied(&app).as_deref(),
        Some("alpha foo_bar omega\nnext hard line")
    );
}

#[test]
fn released_highlight_does_not_move_when_streaming_scrolls_the_view() {
    use ratatui::style::Modifier;
    use rig_ecs::agent::{CallOf, Partial, TurnOf};
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(40, 10));
    advance_clock(&mut app);
    if let Some(mut conv) = app.world_mut().get_mut::<Conversation>(agent) {
        for n in 0..10 {
            conv.push(Message::user(format!("question {n}")));
        }
    }
    app.update();
    let at = screen_position(&app, "question 9");
    assert!(at.is_some());
    let at = at.unwrap_or_default();
    let reversed = |app: &App| {
        app.world()
            .resource::<TuiTestScreen>()
            .buffer()
            .cell(at)
            .is_some_and(|cell| cell.modifier.contains(Modifier::REVERSED))
    };
    click(&mut app, at.x, at.y);
    click(&mut app, at.x, at.y);
    assert!(reversed(&app));
    assert_eq!(last_copied(&app).as_deref(), Some("question"));
    let before = copy_count(&app);
    let turn = app.world_mut().spawn(TurnOf(agent)).id();
    let partial = Partial {
        text: "new output ".repeat(25),
        reasoning: String::new(),
        calls: Vec::new(),
    };
    app.world_mut().spawn((CallOf(turn), partial));
    app.update();
    assert!(screen_position(&app, "new output").is_some());
    assert!(!reversed(&app));
    assert_eq!(copy_count(&app), before);
}

#[test]
fn the_pickers_list_and_its_transcript_preview_each_own_their_text() {
    use rig_harness::pick::PickPreview;
    let (mut app, agent) = view_app();
    app.insert_resource(TuiTestScreen::new(70, 16));
    advance_clock(&mut app);
    if let Some(mut conv) = app.world_mut().get_mut::<Conversation>(agent) {
        for _ in 0..10 {
            conv.push(Message::user("hidden transcript ".repeat(3)));
        }
    }
    app.update();
    let picker = Picker::new("Select").item("choiceword", "");
    let conversation = rig_core::conversation::Conversation::from_messages([Message::assistant(
        "preview paragraph that wraps inside the picker column and stays one logical line",
    )]);
    app.world_mut().spawn((
        picker,
        PickPreview::Conversation {
            conversation,
            at: None,
        },
    ));
    app.update();
    app.update();
    let choice = screen_position(&app, "choiceword");
    assert!(choice.is_some());
    let choice = choice.unwrap_or_default();
    click(&mut app, choice.x, choice.y);
    click(&mut app, choice.x, choice.y);
    assert_eq!(last_copied(&app).as_deref(), Some("choiceword"));

    let preview = screen_position(&app, "preview paragraph");
    assert!(preview.is_some());
    let preview = preview.unwrap_or_default();
    click(&mut app, preview.x, preview.y);
    click(&mut app, preview.x, preview.y);
    assert_eq!(last_copied(&app).as_deref(), Some("preview"));
    click(&mut app, preview.x, preview.y);
    assert_eq!(
        last_copied(&app).as_deref(),
        Some("preview paragraph that wraps inside the picker column and stays one logical line")
    );
}

#[test]
fn keys_wheel_resize_paste_and_other_buttons_break_a_click_streak() {
    let mut app = transcript_app(3);
    let text = screen_position(&app, "question 1");
    assert!(text.is_some());
    let at = text.unwrap_or_default();
    click(&mut app, at.x, at.y);
    for event in [
        Event::Key(KeyCode::Left.into()),
        Event::Mouse(MouseEvent {
            kind: MouseEventKind::ScrollLeft,
            column: at.x,
            row: at.y,
            modifiers: KeyModifiers::NONE,
        }),
        Event::Resize(60, 20),
        Event::Paste("pasted".to_owned()),
        Event::Mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Right),
            column: at.x,
            row: at.y,
            modifiers: KeyModifiers::NONE,
        }),
        Event::Mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Middle),
            column: at.x,
            row: at.y,
            modifiers: KeyModifiers::NONE,
        }),
    ] {
        push(&mut app, KeyInput::Event(event));
        app.update();
        click(&mut app, at.x, at.y);
        assert_eq!(copy_count(&app), 0);
    }
    click(&mut app, at.x, at.y);
    assert_eq!(last_copied(&app).as_deref(), Some("question"));
}

#[test]
fn adjacent_click_jitter_cannot_walk_the_streak_anchor() {
    let mut app = transcript_app(3);
    let at = screen_position(&app, "question 1").unwrap_or_default();
    click(&mut app, at.x, at.y);
    click(&mut app, at.x + 1, at.y);
    assert_eq!(copy_count(&app), 1, "one column of jitter is allowed");
    click(&mut app, at.x + 2, at.y);
    assert_eq!(
        copy_count(&app),
        1,
        "two columns from the first press starts over"
    );
}

#[test]
fn an_overlay_opening_under_the_mouse_breaks_a_click_streak() {
    use crate::selection::{SelectUnit, Selection};
    use crate::{Placement, TuiPanel};
    use ratatui::layout::Constraint;

    let mut app = transcript_app(3);
    let at = screen_position(&app, "question 1").unwrap_or_default();
    click(&mut app, at.x, at.y);
    app.world_mut().spawn(TuiPanel::new(Placement::Over {
        width: Constraint::Length(60),
        height: Constraint::Length(20),
    }));
    app.update();
    assert!(screen_position(&app, "question 1").is_none());
    mouse(
        &mut app,
        MouseEventKind::Down(MouseButton::Left),
        at.x,
        at.y,
    );
    app.update();
    assert!(matches!(
        app.world().resource::<TuiView>().selection,
        Some(Selection::Dragging(drag)) if drag.unit == SelectUnit::Char
    ));
}
