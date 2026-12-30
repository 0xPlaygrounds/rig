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
    Delivered as Accepted, input, main_view, need, press, push, record_delivered, screen_rows,
    type_text, typed, view_app, view_screen,
};
use std::time::{Duration, Instant};

use rig_ecs::commands::{AppCommandsExt, CommandArgs};
use rig_ecs::stage::{ForAgent, Outcome, Resolution};
use rig_harness::ask::Ask;
use rig_harness::main_agent::ShownAgent;
use rig_harness::pick::Picker;
use rig_harness::prelude::Conversation;
use rig_harness::rig_ecs::spawn::spawn_root;

use crate::selection::{ClickClock, MULTI_CLICK_WINDOW};
use crate::{
    AppKeyBindingsExt, InputAction, InputBatch, InputContext, InputSystems, KeyBinding, KeyFocus,
    KeyInput, KeyPress, KeyPressed, PendingInput, Placement, TranscriptPane, TranscriptSource,
    TuiKeys, TuiPanel, TuiTestScreen, dispatch_input,
};
use ratatui::layout::Constraint;

fn set_focus(app: &mut App, focus: Option<Entity>) {
    app.world_mut().resource_mut::<KeyFocus>().0 = focus;
}

fn send_action(app: &mut App, action: InputAction) {
    push(app, KeyInput::Action(action));
    app.update();
}

fn spawn_ask(app: &mut App, agent: Entity, ask: Ask) -> Entity {
    let id = app.world_mut().spawn((ask, ForAgent(agent))).id();
    app.update();
    id
}

fn is_answered(app: &App, ask: Entity) -> bool {
    app.world().get::<Outcome>(ask).is_some()
}

fn accepted(app: &App) -> &[String] {
    &app.world().resource::<Accepted>().0
}

fn push_messages(app: &mut App, agent: Entity, messages: impl IntoIterator<Item = Message>) {
    if let Some(mut conv) = app.world_mut().get_mut::<Conversation>(agent) {
        for message in messages {
            conv.push(message);
        }
    }
    app.update();
}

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

fn double_click(app: &mut App, column: u16, row: u16) {
    click(app, column, row);
    click(app, column, row);
}

fn drag(app: &mut App, from: (u16, u16), to: (u16, u16)) {
    mouse(app, MouseEventKind::Down(MouseButton::Left), from.0, from.1);
    mouse(app, MouseEventKind::Up(MouseButton::Left), to.0, to.1);
    app.update();
}

fn screen_app(width: u16, height: u16) -> (App, Entity) {
    let (mut app, agent) = view_screen(width, height);
    advance_clock(&mut app);
    (app, agent)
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
    let (mut app, agent) = screen_app(60, 20);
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
fn the_wheel_does_not_scroll_the_transcript_behind_a_focused_cover() {
    let mut app = transcript_app(30);
    let cover = app.world_mut().spawn(TuiPanel::new(Placement::Cover)).id();
    set_focus(&mut app, Some(cover));
    app.update();
    mouse(&mut app, MouseEventKind::ScrollUp, 10, 5);
    app.update();
    app.world_mut().despawn(cover);
    app.update();
    assert!(main_view(&app).top().is_none());
    mouse(&mut app, MouseEventKind::ScrollUp, 10, 5);
    app.update();
    assert!(main_view(&app).top().is_some());
}

#[test]
fn wheel_does_not_hit_hidden_completion_when_a_panel_is_focused() {
    let (mut app, _) = view_screen(60, 20);
    app.add_command("model", "Choose the model", |_: In<CommandArgs>| {})
        .add_command("pair", "Two arguments", |_: In<CommandArgs>| {});
    let mut conv = Conversation::default();
    for i in 0..30 {
        conv.push(Message::user(format!("side {i}")));
    }
    let panel = TuiPanel::new(Placement::Right(Constraint::Length(25)));
    let side = app
        .world_mut()
        .spawn((TranscriptPane::new(TranscriptSource::Value(conv.0)), panel))
        .id();
    app.update();
    type_text(&mut app, "/");
    set_focus(&mut app, Some(side));
    app.update();
    mouse(&mut app, MouseEventKind::ScrollUp, 40, 5);
    app.update();
    assert_eq!(
        app.world()
            .resource::<TuiView>()
            .completion
            .open()
            .map(|c| c.selected),
        Some(0)
    );
    assert!(
        app.world()
            .get::<crate::TranscriptView>(side)
            .is_some_and(|v| v.top().is_some())
    );
}

/// A drag copies the text it showed when the button came up, once, also
/// when a key comes in the same read, and a character two or three cells
/// wide it starts inside or crosses; a click copies nothing.
#[test]
fn a_drag_copies_the_text_under_it_and_a_click_copies_nothing() {
    let mut app = transcript_app(3);
    let pos = need!(
        screen_position(&app, "question 1"),
        "{:?}",
        screen_rows(&app)
    );
    let (column, row) = (pos.x, pos.y);
    let left = MouseButton::Left;

    click(&mut app, column, row);
    assert_eq!(copy_count(&app), 0);
    advance_clock(&mut app);

    drag(&mut app, (column, row), (column + 2, row));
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
        let wide = need!(
            buffer
                .area
                .positions()
                .find(|at| { buffer.cell(*at).is_some_and(|cell| cell.symbol() == symbol) }),
            "{symbol}"
        );
        drag(&mut app, (wide.x + from, wide.y), (wide.x + to, wide.y));
        assert_eq!(last_copied(&app), Some(text));
    }
}

/// The frame after a drag's release says how many lines it copied, until
/// the next click or key; a click, or a drag over blank cells, says
/// nothing, and blank rows a drag ends in are not counted.
#[test]
fn a_drag_says_how_many_lines_it_copied_until_the_next_click_or_key() {
    let mut app = transcript_app(3);
    let rows = screen_rows;
    let says = |app: &App, text: &str| rows(app).iter().any(|row| row.contains(text));
    let left = MouseButton::Left;
    let span = |app: &mut App, from: (u16, u16), to: (u16, u16)| {
        mouse(app, MouseEventKind::Down(left), from.0, from.1);
        mouse(app, MouseEventKind::Up(left), to.0, to.1);
        app.update();
        app.update();
    };
    span(&mut app, (2, 1), (2, 1));
    assert!(!says(&app, "Copied"));
    advance_clock(&mut app);

    mouse(&mut app, MouseEventKind::Down(left), 2, 1);
    mouse(&mut app, MouseEventKind::Drag(left), 4, 2);
    mouse(&mut app, MouseEventKind::Up(left), 6, 3);
    app.update();
    app.update();
    assert!(says(&app, "Copied 3 lines"), "{:?}", rows(&app));
    mouse(&mut app, MouseEventKind::Down(left), 2, 1);
    app.update();
    assert!(!says(&app, "Copied"));
    advance_clock(&mut app);

    span(&mut app, (2, 1), (6, 1));
    assert!(says(&app, "Copied 1 line"));
    press(&mut app, "left");
    assert!(!says(&app, "Copied"));

    let shown = rows(&app);
    let mut after_text = shown.iter().zip(shown.iter().skip(1));
    let blank =
        after_text.position(|(above, row)| !above.trim().is_empty() && row.trim().is_empty());
    let blank = u16::try_from(blank.unwrap_or_default().saturating_add(1)).unwrap_or_default();
    assert!(blank > 1, "{shown:?}");
    span(&mut app, (40, 1), (50, 1));
    assert!(!says(&app, "Copied"), "{:?}", rows(&app));
    span(&mut app, (0, blank), (50, blank));
    assert!(!says(&app, "Copied"), "{:?}", rows(&app));

    let text = blank.saturating_sub(1);
    span(&mut app, (0, text), (50, blank));
    assert!(says(&app, "Copied 1 line"), "{:?}", rows(&app));
}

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
        .init_resource::<Accepted>()
        .add_observer(record_delivered)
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
        app.world().resource::<Accepted>().0,
        ["/gui still doesnt do anything"]
    );
}

/// Only the refused line left unchanged goes to the model on the next
/// Enter: cleared with Ctrl+C and typed again, it is refused again.
#[test]
fn a_refused_command_typed_again_after_ctrl_c_is_refused_again() {
    let (mut app, _) = view_app();
    app.add_command("echo", "Echoes", |_: In<CommandArgs>| {});
    type_text(&mut app, "/zzzfoo");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "/zzzfoo");
    press(&mut app, "ctrl+c");
    assert_eq!(typed(&app), "");
    type_text(&mut app, "/zzzfoo");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "/zzzfoo");
    assert!(accepted(&app).is_empty(), "{:?}", accepted(&app));
    press(&mut app, "enter");
    assert_eq!(accepted(&app), ["/zzzfoo"]);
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
    let (mut app, _) = view_app();
    let panel = app
        .world_mut()
        .spawn(TuiPanel::new(Placement::Top(Constraint::Length(3))))
        .id();
    set_focus(&mut app, Some(panel));
    paste(&mut app, "cargo test");
    assert_eq!(typed(&app), "");
    // Given back the keys, the input takes it.
    set_focus(&mut app, None);
    paste(&mut app, "cargo test");
    assert_eq!(typed(&app), "cargo test");
}

fn submit(text: &str) -> InputBatch {
    InputBatch::Paste {
        text: text.to_owned(),
        submit: true,
    }
}

#[test]
fn immediate_input_never_jumps_the_queue_or_spills_into_another_frame() {
    let (mut app, _) = view_app();
    let key = KeyPress::key(KeyCode::Char('x'));
    let too_many = InputBatch::Keys(vec![key; super::KEYS_PER_FRAME + 1]);
    assert!(dispatch_input(app.world_mut(), too_many).is_err());
    push(&mut app, KeyInput::Action(InputAction::Left));
    assert!(dispatch_input(app.world_mut(), submit("later")).is_err());
    app.world_mut().resource_mut::<super::FrameKeys>().used = super::KEYS_PER_FRAME - 2;
    super::run_keys(app.world_mut());
    assert!(dispatch_input(app.world_mut(), submit("too late")).is_err());
    assert_eq!(
        dispatch_input(app.world_mut(), InputBatch::Keys(vec![key])),
        Ok(())
    );
    assert_eq!(typed(&app), "x");
    app.update();
    assert_eq!(typed(&app), "x");
    assert!(accepted(&app).is_empty());
}

#[test]
fn immediate_input_cannot_cancel_a_pending_drag_copy() {
    let (mut app, _) = view_app();
    mouse(&mut app, MouseEventKind::Down(MouseButton::Left), 1, 1);
    mouse(&mut app, MouseEventKind::Up(MouseButton::Left), 3, 1);
    super::run_keys(app.world_mut());
    let key = KeyPress::key(KeyCode::Char('x'));
    assert!(dispatch_input(app.world_mut(), InputBatch::Keys(vec![key])).is_err());
    assert!(app.world().resource::<PendingInput>().0.is_empty());
    assert_eq!(typed(&app), "");
}

#[test]
fn immediate_keys_follow_the_panel_opened_by_the_first_key() {
    let (mut app, _) = view_app();
    let panel = search_panel(&mut app);
    let open = KeyPress::key(KeyCode::F(7));
    app.add_key_binding(
        KeyBinding::new(open, "Search"),
        move |_: On<KeyPressed>, mut focus: ResMut<KeyFocus>| {
            focus.0 = Some(panel);
        },
    );
    let keys = InputBatch::Keys(vec![open, KeyPress::key(KeyCode::Char('x'))]);
    assert_eq!(dispatch_input(app.world_mut(), keys), Ok(()));
    assert_eq!(
        app.world().get::<Editor>(panel).map(Editor::text),
        Some("x")
    );
    assert_eq!(typed(&app), "");
}

#[test]
fn even_a_paste_without_submit_is_bound_to_its_original_route() {
    for swallow in [false, true] {
        let (mut app, _) = view_app();
        let panel = search_panel(&mut app);
        let redirect = move |mut events: ResMut<PendingInput>, mut focus: ResMut<KeyFocus>| {
            if swallow {
                events.0.clear();
            } else {
                focus.0 = Some(panel);
            }
        };
        app.add_systems(TuiKeys, redirect.in_set(InputSystems::Filter));
        let paste = InputBatch::Paste {
            text: "private".into(),
            submit: false,
        };
        assert!(dispatch_input(app.world_mut(), paste).is_err());
        assert_eq!(app.world().get::<Editor>(panel).map(Editor::text), Some(""));
        assert!(app.world().resource::<PendingInput>().0.is_empty());
    }
}

#[test]
fn a_guarded_paste_rejects_an_expanded_replacement_before_dispatch() {
    let (mut app, _) = view_app();
    type_text(&mut app, "draft");
    let append_enter = |mut events: ResMut<PendingInput>| {
        if matches!(events.0.first(), Some(KeyInput::Event(Event::Paste(_)))) {
            events
                .0
                .push(KeyInput::Event(Event::Key(KeyCode::Enter.into())));
        }
    };
    app.add_systems(TuiKeys, append_enter.in_set(InputSystems::Filter));
    assert!(dispatch_input(app.world_mut(), submit("private")).is_err());
    assert!(app.world().resource::<PendingInput>().0.is_empty());
    app.update();
    assert_eq!(typed(&app), "draft");
    assert!(accepted(&app).is_empty());
}

#[test]
fn implicit_enter_does_not_follow_focus_changed_by_its_own_filter() {
    let (mut app, _) = view_app();
    let panel = search_panel(&mut app);
    set_focus(&mut app, Some(panel));
    type_text(&mut app, "unrelated");
    set_focus(&mut app, None);
    let redirect = move |events: Res<PendingInput>, mut focus: ResMut<KeyFocus>| {
        if matches!(events.0.first(), Some(KeyInput::Event(Event::Key(_)))) {
            focus.0 = Some(panel);
        }
    };
    app.add_systems(TuiKeys, redirect.in_set(InputSystems::Filter));
    assert!(dispatch_input(app.world_mut(), submit("draft")).is_err());
    app.update();
    assert_eq!(typed(&app), "draft");
    assert_eq!(
        app.world().get::<Editor>(panel).map(Editor::text),
        Some("unrelated")
    );
    assert!(accepted(&app).is_empty());
}

#[test]
fn a_release_goes_to_the_agent_that_received_the_press() {
    use crossterm::event::KeyEventKind;
    #[derive(Resource, Default)]
    struct Heard(Vec<(Option<Entity>, bool)>);
    let (mut app, agent) = view_app();
    let other = spawn_root(app.world_mut(), Conversation::default()).id();
    app.insert_resource(ShownAgent(Some(agent)))
        .init_resource::<Heard>()
        .add_key_binding(
            KeyBinding::new(KeyPress::ctrl(' '), "Talk").with_releases(),
            |key: On<KeyPressed>, mut heard: ResMut<Heard>| heard.0.push((key.agent, key.released)),
        );
    crate::tests::key_events(&mut app, "ctrl+space", KeyEventKind::Press);
    app.insert_resource(ShownAgent(Some(other)));
    crate::tests::key_events(&mut app, "ctrl+space", KeyEventKind::Release);
    assert_eq!(
        app.world().resource::<Heard>().0,
        [(Some(agent), false), (Some(agent), true)]
    );
}

#[test]
fn changing_agents_after_paste_stops_before_even_filtering_enter() {
    let (mut app, agent) = view_app();
    app.insert_resource(ShownAgent(Some(agent)));
    let other = spawn_root(app.world_mut(), Conversation::default()).id();
    let switch = move |mut shown: ResMut<ShownAgent>| shown.0 = Some(other);
    app.init_resource::<Seen>().add_systems(
        TuiKeys,
        (
            note_input.in_set(InputSystems::Filter),
            switch.after(InputSystems::Dispatch),
        ),
    );
    assert!(dispatch_input(app.world_mut(), submit("draft")).is_err());
    app.update();
    assert_eq!(app.world().resource::<Seen>().0.len(), 1);
    assert_eq!(typed(&app), "draft");
    assert!(accepted(&app).is_empty());
}

#[test]
fn a_filtered_picker_can_be_submitted_without_touching_the_draft() {
    let (mut app, _) = view_app();
    type_text(&mut app, "draft");
    let picker = Picker::new("Size").item("small", "").item("large", "");
    let picker = app.world_mut().spawn(picker).id();
    // No frame between opening the picker and submitting into it.
    assert_eq!(dispatch_input(app.world_mut(), submit("large")), Ok(()));
    assert!(app.world().get::<PickerInput>(picker).is_none());
    assert_eq!(typed(&app), "draft");
}

/// Keys a modal filter turned into actions, one at a time, as vim's
/// normal mode would: `d` waits for its motion.
fn normal_mode(mut events: ResMut<PendingInput>, mut deleting: Local<bool>) {
    use crate::KeyPress;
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

#[test]
fn a_picker_opened_by_a_filter_takes_the_rest_of_the_burst() {
    fn open(mut events: ResMut<PendingInput>, mut commands: Commands) {
        if matches!(events.0.first(), Some(KeyInput::Event(Event::Key(key))) if key.code == KeyCode::F(2))
        {
            events.0.clear();
            commands.spawn(Picker::new("Color").item("cobalt", "").item("red", ""));
        }
    }
    for frames in [&["f2 c o"][..], &["f2", "c o"][..]] {
        let (mut app, _) = view_app();
        type_text(&mut app, "draft");
        app.add_systems(TuiKeys, open.in_set(InputSystems::Filter));
        for keys in frames {
            press(&mut app, keys);
        }
        let picker = app
            .world()
            .resource::<InputContext>()
            .picking()
            .and_then(|entity| app.world().get::<PickerInput>(entity));
        assert_eq!(picker.map(|picker| picker.filter.as_str()), Some("co"));
        assert_eq!(typed(&app), "draft");
    }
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
    mut events: ResMut<PendingInput>,
    input: Single<&Editor, With<crate::MainEditor>>,
    mut searches: ResMut<Searches>,
) {
    let slash = |item: &KeyInput| matches!(item, KeyInput::Event(Event::Key(key)) if key.code == KeyCode::Char('/'));
    if input.is_empty() && events.0.first().is_some_and(slash) {
        events.0.remove(0);
        searches.0 += 1;
    }
}

#[test]
fn a_plugin_takes_slash_on_an_empty_input_and_leaves_it_typed_elsewhere() {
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
    use crate::{
        AppKeyBindingsExt, CallItem, KeyBinding, KeyPress, KeyPressed, KeyScope, TranscriptItem,
    };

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

    // A single replacement can leave the transcript before its last key.
    select(&mut app);
    app.add_systems(
        TuiKeys,
        (|mut events: ResMut<PendingInput>| {
            events.0 = ['x', '/']
                .map(|c| KeyInput::Event(Event::Key(KeyCode::Char(c).into())))
                .into();
        })
        .in_set(InputSystems::Filter),
    );
    press(&mut app, "f5");
    assert_eq!(typed(&app), "x/x/");
    assert_eq!(app.world().resource::<Searched>().0, 1);
}

#[test]
fn a_same_length_edit_ends_reading_but_the_next_key_can_select_again() {
    use crate::{CallItem, MainEditor, MainPane, TranscriptItem, TranscriptView};

    let (mut app, _) = view_app();
    type_text(&mut app, "a");
    let item = TranscriptItem::Call(CallItem::Streaming(0));
    crate::tests::steer(&mut app, |view| view.selected = Some(item.clone()));
    let edit = move |mut keys: ResMut<PendingInput>,
                     mut editor: Single<&mut Editor, With<MainEditor>>,
                     mut view: Single<&mut TranscriptView, With<MainPane>>| {
        if let Some(KeyInput::Event(Event::Key(key))) = keys.0.pop() {
            if key.code == KeyCode::F(5) {
                assert!(view.selected.is_some());
                editor.set("b");
            } else {
                assert!(view.selected.is_none());
                view.selected = Some(item.clone());
            }
        }
    };
    app.add_systems(TuiKeys, edit.in_set(InputSystems::Filter));
    let keys = [5, 6].map(|n| KeyPress::key(KeyCode::F(n)));
    assert!(dispatch_input(app.world_mut(), InputBatch::Keys(keys.into())).is_ok());
    assert_eq!(typed(&app), "b");
    assert!(main_view(&app).selected.is_some());
}

#[test]
fn keys_type_into_the_editor_of_the_panel_that_has_them() {
    let (mut app, _) = view_app();
    let search = search_panel(&mut app);
    set_focus(&mut app, Some(search));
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
    let (mut app, _) = view_app();
    let search = search_panel(&mut app);
    let helper = spawn_root(app.world_mut(), Conversation::default()).id();
    let ask = spawn_ask(
        &mut app,
        helper,
        Ask::new("PR title").initial("Fix the parser"),
    );
    assert_eq!(typed(&app), "Fix the parser");
    set_focus(&mut app, Some(search));
    type_text(&mut app, "flaky");
    send_action(&mut app, InputAction::Send);
    assert!(!is_answered(&app, ask));
    assert_eq!(typed(&app), "Fix the parser");
    assert_eq!(accepted(&app), ["flaky"]);
    // With the keys back, Enter answers it from the editor that holds it.
    set_focus(&mut app, None);
    press(&mut app, "enter");
    assert!(is_answered(&app, ask));
}

/// A panel over the screen with an editor of its own.
fn search_panel(app: &mut App) -> Entity {
    let placement = Placement::Over {
        width: Constraint::Length(30),
        height: Constraint::Length(3),
    };
    let search = (Editor::default(), TuiPanel::new(placement));
    app.world_mut().spawn(search).id()
}

#[test]
fn a_binding_leaves_fresh_input_after_the_whole_filter_replacement() {
    let (mut app, _) = view_app();
    let key = |code: KeyCode| KeyInput::Event(Event::Key(code.into()));
    let expand = move |mut events: ResMut<PendingInput>| {
        if events.0.first() == Some(&key(KeyCode::F(5))) {
            events.0 = [
                KeyCode::F(6),
                KeyCode::Char('b'),
                KeyCode::F(7),
                KeyCode::Char('c'),
            ]
            .map(key)
            .into();
        } else if let Some(KeyInput::Event(Event::Key(event))) = events.0.first_mut()
            && let KeyCode::Char(c) = event.code
        {
            event.code = KeyCode::Char(c.to_ascii_uppercase());
        }
    };
    app.add_systems(TuiKeys, expand.in_set(InputSystems::Filter));
    for (code, queued) in [(6, 'x'), (7, 'y')] {
        app.add_key_binding(
            KeyBinding::new(KeyPress::key(KeyCode::F(code)), "Queue a key"),
            move |_: On<KeyPressed>, mut events: ResMut<PendingInput>| {
                events.0.push(key(KeyCode::Char(queued)));
            },
        );
    }
    push(&mut app, key(KeyCode::F(5)));
    push(&mut app, key(KeyCode::Char('z')));
    app.update();
    // Only the fresh input and the following physical key go through the filter.
    assert_eq!(typed(&app), "bcXYZ");
}

/// The keys a filter puts in place of one act as if typed one by one: each
/// on the list for what those before it typed.
#[test]
fn the_keys_a_filter_makes_of_one_complete_what_they_typed() {
    let expand = |mut events: ResMut<PendingInput>| {
        let expands = |item: &KeyInput| matches!(item, KeyInput::Event(Event::Key(key)) if key.code == KeyCode::F(5));
        if events.0.first().is_some_and(expands) {
            let keys = "/he".chars().map(KeyCode::Char).chain([KeyCode::Tab]);
            let keys = keys.map(|code| KeyInput::Event(Event::Key(code.into())));
            events.0 = keys.collect();
        }
    };
    // Filter replacements are split before forwarding. Forwarders may
    // themselves insert multiple items for one dispatch.
    for late in [false, true] {
        let (mut app, _) = view_app();
        app.add_command("help", "Shows help", |_: In<CommandArgs>| {});
        if late {
            app.add_systems(TuiKeys, expand.in_set(crate::ForwardInput));
        } else {
            app.add_systems(TuiKeys, expand.in_set(InputSystems::Filter));
        }
        push(&mut app, KeyInput::Event(Event::Key(KeyCode::F(5).into())));
        app.update();
        assert_eq!(typed(&app), "/help ");
    }
}

/// The completion list is the main input's: a panel's editor that has the
/// keys and holds the same text neither completes from it nor closes it,
/// and a filter sees no list.
#[test]
fn a_panels_editor_does_not_act_on_the_main_inputs_list() {
    let (mut app, _) = view_app();
    app.add_command("help", "Shows help", |_: In<CommandArgs>| {});
    let search = search_panel(&mut app);
    type_text(&mut app, "/he");
    assert!(completing(&app));
    if let Some(mut editor) = app.world_mut().get_mut::<Editor>(search) {
        editor.set("/he");
    }
    set_focus(&mut app, Some(search));
    for action in [InputAction::Tab, InputAction::Stop] {
        send_action(&mut app, action);
        let text = app.world().get::<Editor>(search).map(Editor::text);
        assert_eq!(text, Some("/he"), "{action:?}");
        assert!(completing(&app), "{action:?}");
        let state = app.world().resource::<InputContext>();
        assert!(state.completion().is_none(), "{action:?}");
    }
    set_focus(&mut app, None);
    press(&mut app, "tab");
    assert_eq!(typed(&app), "/help ");
}

/// A question next in line when a picker is closed from a panel's editor
/// goes to the main input, where Enter answers it once the keys are back.
#[test]
fn a_question_after_a_picker_closed_from_a_panel_goes_to_the_main_input() {
    let (mut app, _) = view_app();
    let search = search_panel(&mut app);
    let helper = spawn_root(app.world_mut(), Conversation::default()).id();
    app.world_mut().spawn(Picker::new("Size").item("small", ""));
    app.update();
    let title = Ask::new("PR title").initial("Fix the parser");
    let ask = app.world_mut().spawn((title, ForAgent(helper))).id();
    set_focus(&mut app, Some(search));
    app.update();
    press(&mut app, "enter");
    let held = app.world().get::<Editor>(search);
    assert_eq!(held.and_then(Editor::answering), None);
    assert_eq!(input(&app).answering(), Some(ask));
    assert_eq!(typed(&app), "Fix the parser");
    press(&mut app, "esc");
    press(&mut app, "enter");
    assert!(is_answered(&app, ask));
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
    type_text(app, text);
    assert_eq!(app.world().resource::<InputContext>().answering(), None);
    for (action, times) in [(InputAction::Send, 1), (InputAction::Tab, 2)] {
        send_action(app, action);
        app.update();
        assert!(!is_answered(app, ask), "{action:?}");
        let held = app.world().get::<Editor>(search).map(Editor::text);
        assert_eq!(held, Some(text), "{action:?}");
        let told = &app.world().resource::<Told>().0;
        let told_where = told.iter().filter(|told| told.contains("main input"));
        assert_eq!(told_where.count(), times, "{action:?}: {told:?}");
    }
    assert!(accepted(app).is_empty());
}

/// The shown agent takes its next line as the answer to its question in
/// the main input, so a panel's editor neither sends nor, the agent busy,
/// queues while that question waits: it keeps its text and says where to
/// answer. The question is the keys' only while the main input has them.
#[test]
fn a_panels_send_waits_for_the_shown_agents_question_in_the_main_input() {
    let (mut app, agent) = view_app();
    note_told(&mut app);
    app.world_mut().spawn(TurnOf(agent));
    let search = search_panel(&mut app);
    let ask = spawn_ask(
        &mut app,
        agent,
        Ask::new("PR title").initial("Fix the parser"),
    );
    assert_eq!(
        app.world().resource::<InputContext>().answering(),
        Some(ask)
    );
    set_focus(&mut app, Some(search));
    refused_from_the_panel(&mut app, search, ask, "flaky");
    set_focus(&mut app, None);
    press(&mut app, "enter");
    assert!(is_answered(&app, ask));
}

#[test]
fn a_panels_send_still_waits_when_the_main_editor_is_missing() {
    let (mut app, agent) = view_app();
    note_told(&mut app);
    app.world_mut().spawn(TurnOf(agent));
    let search = search_panel(&mut app);
    let ask = spawn_ask(
        &mut app,
        agent,
        Ask::new("PR title").initial("Fix the parser"),
    );
    set_focus(&mut app, Some(search));
    let world = app.world_mut();
    let main = world
        .query_filtered::<Entity, With<crate::MainEditor>>()
        .single(world)
        .ok();
    let main = need!(main);
    app.world_mut().despawn(main);
    app.update();
    refused_from_the_panel(&mut app, search, ask, "flaky");
}

/// A question shown beside the work that the user chose to answer in the
/// main input holds a panel's send too, and one that ends in `\` is
/// refused as typed, not given a new line.
#[test]
fn a_panels_send_waits_for_a_question_beside_the_work_taken_to_the_main_input() {
    let (mut app, agent) = view_app();
    note_told(&mut app);
    app.world_mut().spawn(TurnOf(agent));
    let search = search_panel(&mut app);
    let ask = spawn_ask(
        &mut app,
        agent,
        Ask::yes_no("Save the rule?").free_text().inline(),
    );
    press(&mut app, "alt+3");
    assert_eq!(input(&app).answering(), Some(ask));
    set_focus(&mut app, Some(search));
    refused_from_the_panel(&mut app, search, ask, "flaky\\");
    set_focus(&mut app, None);
    type_text(&mut app, "only in Go");
    press(&mut app, "enter");
    assert!(is_answered(&app, ask));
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
    let (mut app, agent) = screen_app(32, 12);
    app.add_command("model", "Choose model", |_: In<CommandArgs>| {});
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
        let wide = need!(screen_position(&app, "界"));
        advance_clock(&mut app);
        let before = copy_count(&app);
        double_click(&mut app, wide.x + cell, wide.y);
        assert_eq!(copy_count(&app), before + 1);
        assert_eq!(last_copied(&app).as_deref(), Some("界"));
    }
    for piece in ["https://", "Rust_("] {
        let link = need!(screen_position(&app, piece));
        advance_clock(&mut app);
        let before = copy_count(&app);
        double_click(&mut app, link.x, link.y);
        assert_eq!(copy_count(&app), before + 1);
        assert_eq!(last_copied(&app).as_deref(), Some(URL));
        click(&mut app, link.x, link.y);
        assert_eq!(copy_count(&app), before + 2);
        assert_eq!(last_copied(&app), Some(format!("• 界 label ({URL}).")));
        if piece == "Rust_(" {
            let blank = copy_count(&app);
            advance_clock(&mut app);
            double_click(&mut app, 0, link.y);
            assert_eq!(
                copy_count(&app),
                blank,
                "hanging indent is not part of the URL"
            );
        }
    }
    for (shown, word) in [("Transcript", "Transcript"), ("more below", "more")] {
        let at = need!(screen_position(&app, shown));
        double_click(&mut app, at.x, at.y);
        assert_eq!(last_copied(&app).as_deref(), Some(word));
    }
    let under = need!(screen_position(&app, "after 0"));
    type_text(&mut app, "/");
    let model = need!(screen_position(&app, "model"));
    assert_eq!(under.y, model.y);
    double_click(&mut app, model.x, model.y);
    assert_eq!(last_copied(&app).as_deref(), Some("/model"));
    let link = need!(screen_position(&app, "https://"));
    advance_clock(&mut app);
    drag(&mut app, (link.x, link.y), (model.x, model.y));
    assert_eq!(last_copied(&app), Some(format!("{URL}).")));
}

fn copy_count(app: &App) -> usize {
    String::from_utf8_lossy(app.world().resource::<TuiTestScreen>().written())
        .matches("\x1b]52;")
        .count()
}

#[test]
fn a_backward_word_drag_keeps_the_whole_anchor_and_a_block_stops_at_blank_lines() {
    let (mut app, agent) = screen_app(48, 14);
    advance_clock(&mut app);
    push_messages(
        &mut app,
        agent,
        [Message::assistant(
            "first paragraph\n\nalpha foo_bar omega  \nnext hard line\n\nlast paragraph",
        )],
    );
    let anchor = need!(screen_position(&app, "omega"));
    let head = need!(screen_position(&app, "alpha"));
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
    let (mut app, agent) = screen_app(40, 10);
    push_messages(
        &mut app,
        agent,
        (0..10).map(|n| Message::user(format!("question {n}"))),
    );
    let at = need!(screen_position(&app, "question 9"));
    let reversed = |app: &App| {
        app.world()
            .resource::<TuiTestScreen>()
            .buffer()
            .cell(at)
            .is_some_and(|cell| cell.modifier.contains(Modifier::REVERSED))
    };
    double_click(&mut app, at.x, at.y);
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
    let (mut app, agent) = screen_app(70, 16);
    push_messages(
        &mut app,
        agent,
        (0..10).map(|_| Message::user("hidden transcript ".repeat(3))),
    );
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
    let choice = need!(screen_position(&app, "choiceword"));
    double_click(&mut app, choice.x, choice.y);
    assert_eq!(last_copied(&app).as_deref(), Some("choiceword"));

    let preview = need!(screen_position(&app, "preview paragraph"));
    double_click(&mut app, preview.x, preview.y);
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
    let at = need!(screen_position(&app, "question 1"));
    click(&mut app, at.x, at.y);
    let mouse_ev = |kind| {
        Event::Mouse(MouseEvent {
            kind,
            column: at.x,
            row: at.y,
            modifiers: KeyModifiers::NONE,
        })
    };
    for event in [
        Event::Key(KeyCode::Left.into()),
        mouse_ev(MouseEventKind::ScrollLeft),
        Event::Resize(60, 20),
        Event::Paste("pasted".to_owned()),
        mouse_ev(MouseEventKind::Down(MouseButton::Right)),
        mouse_ev(MouseEventKind::Down(MouseButton::Middle)),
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
fn a_drag_does_not_copy_the_transcript_revealed_when_a_cover_closes() {
    for release_in_same_frame in [false, true] {
        let mut app = transcript_app(3);
        let at = need!(
            screen_position(&app, "question 1"),
            "missing transcript row"
        );
        let cover = app.world_mut().spawn(TuiPanel::new(Placement::Cover)).id();
        app.update();
        assert!(screen_position(&app, "question 1").is_none());
        mouse(
            &mut app,
            MouseEventKind::Down(MouseButton::Left),
            at.x,
            at.y,
        );
        app.update();
        app.world_mut().despawn(cover);
        if !release_in_same_frame {
            app.update();
        }
        mouse(
            &mut app,
            MouseEventKind::Up(MouseButton::Left),
            at.x + 2,
            at.y,
        );
        app.update();
        assert_eq!(copy_count(&app), 0, "copied {:?}", last_copied(&app));
        drag(&mut app, (at.x, at.y), (at.x + 2, at.y));
        assert_eq!(last_copied(&app).as_deref(), Some("que"));
    }
}

#[test]
fn replacing_a_picker_cancels_a_drag_even_at_the_same_coordinates() {
    let mut app = transcript_app(3);
    let picker = |label| Picker::new("Workspaces").item(label, "");
    let first = app.world_mut().spawn(picker("alpha")).id();
    app.update();
    let at = need!(screen_position(&app, "alpha"));
    let left = MouseButton::Left;
    mouse(&mut app, MouseEventKind::Down(left), at.x, at.y);
    app.update();
    app.world_mut().despawn(first);
    app.world_mut().spawn(picker("bravo"));
    app.update();
    assert_eq!(screen_position(&app, "bravo"), Some(at));
    mouse(&mut app, MouseEventKind::Up(left), at.x + 2, at.y);
    app.update();
    assert_eq!(copy_count(&app), 0, "copied {:?}", last_copied(&app));
    drag(&mut app, (at.x, at.y), (at.x + 2, at.y));
    assert_eq!(last_copied(&app).as_deref(), Some("bra"));
}

#[test]
fn an_overlay_opening_under_the_mouse_breaks_a_click_streak() {
    use crate::selection::{SelectUnit, Selection};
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

#[test]
fn enter_and_esc_on_a_stale_in_input_question_never_send_or_stop() {
    use crate::PromptHistory;
    use rig_ecs::agent::StopTurn;
    use rig_ecs::stage::SupersededBy;

    #[derive(Resource, Default)]
    struct Stopped(usize);

    for (key, supersede) in [
        ("enter", false),
        ("enter", true),
        ("esc", false),
        ("esc", true),
    ] {
        let (mut app, agent) = view_app();
        app.init_resource::<Stopped>()
            .add_observer(|_: On<StopTurn>, mut stopped: ResMut<Stopped>| stopped.0 += 1);
        type_text(&mut app, "my draft");
        let old = spawn_ask(
            &mut app,
            agent,
            Ask::new("Title?").initial("Fix the parser"),
        );
        assert_eq!(typed(&app), "Fix the parser");
        if supersede {
            let next = app
                .world_mut()
                .spawn((Ask::new("Title?").initial("Updated"), ForAgent(agent)))
                .id();
            app.world_mut().entity_mut(old).insert(SupersededBy(next));
        } else {
            app.world_mut()
                .entity_mut(old)
                .insert(Outcome::answered(Resolution::custom("answered elsewhere")));
        }
        press(&mut app, key);
        assert!(
            accepted(&app).is_empty(),
            "{key}, supersede={supersede}: {:?}",
            accepted(&app)
        );
        assert!(
            app.world().resource::<PromptHistory>().entries.is_empty(),
            "{key}, supersede={supersede}"
        );
        assert_eq!(
            app.world().resource::<Stopped>().0,
            0,
            "{key}, supersede={supersede}"
        );
        if supersede {
            assert_eq!(typed(&app), "Updated", "{key}");
        } else {
            assert_eq!(typed(&app), "my draft", "{key}");
        }
    }
}
