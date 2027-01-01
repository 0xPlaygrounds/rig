use rig_harness::prelude::*;

use super::*;
use crate::TuiTestScreen;
use crate::tests::{input, line_of, press, push, screen_rows, type_text, typed, view_app};
use rig_core::completion::Message;
use rig_core::conversation::Conversation;
use rig_ecs::stage::SupersededBy;
use rig_harness::ask::Choice;
use rig_harness::pick::{Chosen, PickItem, PickPreview, Picked, Picker, Ticked};
use unicode_width::UnicodeWidthStr;

/// What the pickers reported, in order.
#[derive(Resource, Default)]
struct Reported(Vec<Option<Chosen>>);

fn report(picked: On<Picked>, mut reported: ResMut<Reported>) {
    reported.0.push(picked.chosen.clone());
}

/// The commands run, by line.
#[derive(Resource, Default)]
struct Ran(Vec<String>);

fn pick_app() -> (App, Entity) {
    let (mut app, agent) = view_app();
    app.init_resource::<Reported>()
        .init_resource::<Ran>()
        .init_resource::<Answered>()
        .add_observer(report)
        .add_observer(record_answers)
        .add_command(
            "note",
            "Notes its arguments",
            |In(args): In<CommandArgs>, mut ran: ResMut<Ran>| {
                ran.0.push(args.args);
            },
        );
    (app, agent)
}

fn pick_screen(width: u16, height: u16) -> (App, Entity) {
    let (mut app, agent) = pick_app();
    app.insert_resource(TuiTestScreen::new(width, height));
    (app, agent)
}

fn spawn_picker(app: &mut App, bundle: impl Bundle) -> Entity {
    let entity = app.world_mut().spawn(bundle).id();
    app.update();
    entity
}

fn spawn_ask(app: &mut App, agent: Entity, ask: Ask) -> Entity {
    spawn_picker(app, (ask, ForAgent(agent)))
}

fn insert(app: &mut App, entity: Entity, bundle: impl Bundle) {
    app.world_mut().entity_mut(entity).insert(bundle);
    app.update();
}

fn supersede(app: &mut App, agent: Entity, old: Entity, new: Ask) -> Entity {
    let new = app.world_mut().spawn((new, ForAgent(agent))).id();
    insert(app, old, SupersededBy(new));
    new
}

fn preview_msg(text: &str) -> PickPreview {
    PickPreview::Conversation {
        conversation: Conversation::from_messages([Message::user(text)]),
        at: None,
    }
}

fn ticked_of(app: &App, entity: Entity) -> Option<Ticked> {
    app.world().get::<Ticked>(entity).cloned()
}

fn detail_item<'a>(label: &'a str, detail: Option<&'a str>) -> Item<'a> {
    Item {
        id: "",
        label,
        detail,
        checked: false,
        more: None,
        parent: None,
    }
}

fn reported(app: &App) -> &[Option<Chosen>] {
    &app.world().resource::<Reported>().0
}

fn ran(app: &App) -> &[String] {
    &app.world().resource::<Ran>().0
}

fn answers(app: &App) -> &[(String, Option<Answer>)] {
    &app.world().resource::<Answered>().0
}

fn assert_answers(app: &App, expected: &[(&str, Option<Answer>)]) {
    let expected: Vec<(String, Option<Answer>)> = expected
        .iter()
        .map(|(title, answer)| ((*title).to_owned(), answer.clone()))
        .collect();
    assert_eq!(answers(app), expected);
}

fn screen_text(app: &App) -> String {
    screen_rows(app).join("\n")
}

/// The title of the picker or question shown.
fn shown(app: &mut App) -> Option<String> {
    let world = app.world_mut();
    let entity = world
        .query_filtered::<Entity, With<PickerInput>>()
        .single(world)
        .ok()?;
    let title = world
        .get::<Picker>(entity)
        .map(|picker| picker.title.clone());
    title.or_else(|| world.get::<Ask>(entity).map(|ask| ask.title.clone()))
}

#[test]
fn pickers_wait_their_turn_and_say_what_was_picked() {
    let (mut app, agent) = pick_app();
    let world = app.world_mut();
    let first = world
        .spawn(
            Picker::new("Size")
                .item("small", "note small")
                .item("large", "note large"),
        )
        .id();
    world.spawn(Picker::new("Branch").item("main", "").free_text());
    world.spawn(
        Picker::new("Model")
            .for_agent(agent)
            .item("fast", "note fast"),
    );
    app.update();
    assert_eq!(shown(&mut app).as_deref(), Some("Size"));
    // Keys go to the picker, not the input.
    press(&mut app, "down enter");
    assert!(app.world().get_entity(first).is_err());
    assert_eq!(ran(&app), ["large"]);
    assert_eq!(shown(&mut app).as_deref(), Some("Branch"));
    // Typed text that no item holds is the answer.
    type_text(&mut app, "feature");
    press(&mut app, "enter");
    assert_eq!(shown(&mut app).as_deref(), Some("Model"));
    press(&mut app, "esc");
    assert_eq!(shown(&mut app), None);
    assert_eq!(
        reported(&app),
        [Some(Chosen::item(1)), Some(Chosen::text("feature")), None]
    );
    assert_eq!(input(&app).text(), "");
}

#[test]
fn tab_ticks_several_items_and_enter_picks_them_in_list_order() {
    let (mut app, agent) = pick_app();
    let ticked = PickItem {
        checked: true,
        ..PickItem::new("b.log", "note b")
    };
    let mut picker = Picker::new("Delete which files?")
        .multiple()
        .item("a.tmp", "note a");
    picker.items.push(ticked);
    let picker = picker.item("c.tmp", "note c");
    spawn_picker(&mut app, picker);
    // b starts ticked: untick it, tick c, then go back up and tick a.
    press(&mut app, "down tab tab up up tab");
    assert_eq!(shown(&mut app).as_deref(), Some("Delete which files?"));
    press(&mut app, "enter");
    assert_eq!(reported(&app), [Some(Chosen::items([0, 2]))]);
    assert_eq!(ran(&app), ["a", "c"]);

    // With nothing ticked, Enter answers the selected choice.
    let checks = Ask::new("Which checks?")
        .choice("fmt", "fmt")
        .choice("test", "test")
        .multiple();
    spawn_ask(&mut app, agent, checks);
    press(&mut app, "down enter");
    assert_answers(&app, &[("Which checks?", Some(Answer::choice("test")))]);
}

#[test]
fn a_picker_filled_in_batches_keeps_what_is_typed_and_selected() {
    use rig_harness::pick::Highlighted;

    let (mut app, _) = pick_app();
    let batch = |items: &[&str]| {
        let picker = Picker::new("Files");
        items.iter().fold(picker, |picker, item| {
            picker.item(*item, format!("open {item}"))
        })
    };
    let picker = spawn_picker(&mut app, batch(&["a.rs", "b.rs", "c.md"]));
    type_text(&mut app, "rs");
    press(&mut app, "down");
    let highlighted = |app: &App| app.world().get::<Highlighted>(picker).copied();
    assert_eq!(highlighted(&app), Some(Highlighted(1)));
    // The next batch comes in, an item before the selected one among them.
    let more = batch(&["a.rs", "aa.rs", "b.rs", "c.md", "d.rs"]);
    insert(&mut app, picker, more);
    let state = app.world().get::<PickerInput>(picker);
    assert_eq!(state.map(|state| state.filter.as_str()), Some("rs"));
    assert_eq!(highlighted(&app), Some(Highlighted(2)));
    press(&mut app, "enter");
    assert_eq!(reported(&app), [Some(Chosen::item(2))]);
    // Despawned by its plugin, a picker closes without a report.
    let picker = spawn_picker(&mut app, Picker::new("Gone").item("x", ""));
    app.world_mut().despawn(picker);
    app.update();
    assert_eq!(shown(&mut app), None);
    type_text(&mut app, "hi");
    assert_eq!(input(&app).text(), "hi");
}

/// Each question answered, by title, with its answer: `None` for one
/// refused.
#[derive(Resource, Default)]
struct Answered(Vec<(String, Option<Answer>)>);

fn record_answers(
    answered: On<Insert<Outcome>>,
    asks: Query<(&Ask, &Outcome)>,
    mut log: ResMut<Answered>,
) {
    if let Ok((ask, outcome)) = asks.get(answered.entity) {
        log.0.push((ask.title.clone(), Answer::of(outcome)));
    }
}

#[test]
fn the_view_answers_the_questions_of_every_agent() {
    let (mut app, agent) = pick_app();
    let can_answer = app
        .world_mut()
        .run_system_cached_with(
            |In(agent): In<Entity>, answerers: Answerers| answerers.can_answer(Some(agent)),
            agent,
        )
        .unwrap_or(false);
    assert!(can_answer);
    let mut ask = |question: Ask| {
        app.world_mut().spawn((question, ForAgent(agent)));
    };
    ask(Ask::yes_no("Run it?"));
    ask(Ask::yes_no("Why not?").free_text());
    ask(Ask::yes_no("Really?"));
    app.update();
    assert_eq!(shown(&mut app).as_deref(), Some("Run it?"));
    press(&mut app, "down enter");
    type_text(&mut app, "too slow");
    // Esc refuses the last one.
    press(&mut app, "enter esc");
    assert_answers(
        &app,
        &[
            ("Run it?", Some(Answer::choice("no"))),
            ("Why not?", Some(Answer::text("too slow"))),
            ("Really?", None),
        ],
    );
    // An answer from elsewhere closes the question here.
    let elsewhere = spawn_ask(&mut app, agent, Ask::yes_no("Again?"));
    assert_eq!(shown(&mut app).as_deref(), Some("Again?"));
    insert(
        &mut app,
        elsewhere,
        Outcome::answered(Answer::choice("yes").outcome()),
    );
    assert_eq!(shown(&mut app), None);
}

#[test]
fn a_ticked_choice_goes_with_the_note_typed() {
    let (mut app, agent) = pick_app();
    let ask = Ask::new("Allow `rm`?")
        .choice("deny", "Deny")
        .choice("allow", "Allow")
        .free_text();
    spawn_ask(&mut app, agent, ask);
    // One choice only: ticking Allow unticks Deny.
    press(&mut app, "tab tab");
    type_text(&mut app, "just once");
    press(&mut app, "enter");
    assert_answers(
        &app,
        &[(
            "Allow `rm`?",
            Some(Answer::choice("allow").with_text("just once")),
        )],
    );
}

#[test]
fn a_long_detail_leaves_the_label_half_the_row() {
    let item = detail_item(
        "rig_basics::subagents::SubagentsPlugin",
        Some(
            "(rig-basics) Subagents: the task, message and wait tools, with which the agent starts other agents",
        ),
    );
    let column = detail_column(std::slice::from_ref(&item), 60);
    let row = item.line(60, column).to_string();
    assert_eq!(row.width(), 60, "{row}");
    assert!(
        row.starts_with("rig_basics::subagents::SubagentsPlugin  "),
        "{row}"
    );
    assert!(row.ends_with('…'), "{row}");
}

#[test]
fn a_long_label_is_shortened_beside_its_whole_detail() {
    let item = detail_item(
        "fix the flaky picker test in the terminal view · ~/code/rigs",
        Some("$0.42 · 3h ago"),
    );
    let column = detail_column(std::slice::from_ref(&item), 40);
    let row = item.line(40, column).to_string();
    assert_eq!(row.width(), 40, "{row}");
    assert!(row.ends_with(" $0.42 · 3h ago"), "{row}");
    assert!(row.starts_with("fix the flaky picker te…  "), "{row}");
    assert_eq!(detail_item("main", None).line(40, 0).to_string(), "main");
}

#[test]
fn details_start_at_one_column() {
    let item = |label, detail| detail_item(label, Some(detail));
    let items = [
        item("main", "the default branch"),
        item("日本語のラベル", "a wide label"),
        item("rig_basics::Plugin", "(rig-basics) The basics."),
    ];
    let starts = |width: usize| -> Vec<usize> {
        let column = detail_column(&items, width);
        let rows = items.iter().map(|item| item.line(width, column));
        let start = |row: Line<'static>| {
            let spans = row.spans.iter().rev().skip(1);
            spans.map(|span| span.content.width()).sum()
        };
        rows.map(start).collect()
    };
    // Two after the widest label.
    assert_eq!(starts(60), [20, 20, 20]);
    // A narrow row keeps a third for the details and cuts the labels.
    assert_eq!(starts(24), [16, 16, 16]);
    // A short detail, such as a session's folder and age, stays whole in
    // a narrow row; the label is cut.
    let session = [item(
        "Write a 40-line poem about rust",
        "…/pr7/work · 15m ago",
    )];
    let column = detail_column(&session, 28);
    let row: String = session
        .iter()
        .map(|item| item.line(28, column).to_string())
        .collect();
    assert!(row.ends_with("…/pr7/work · 15m ago"), "{row}");
    assert!(row.starts_with("Write…  …"), "{row}");
    // One session's long detail leaves the others theirs.
    let sessions = [
        item("Write a 40-line poem about rust", "…/pr7/work · 15m ago"),
        item("Say hi in two words", "…/a-very-long-folder/name · 3h ago"),
    ];
    let column = detail_column(&sessions, 28);
    let row = sessions
        .first()
        .map(|item| item.line(28, column).to_string());
    assert!(
        row.as_ref()
            .is_some_and(|row| row.ends_with("…/pr7/work · 15m ago")),
        "{row:?}"
    );
}

#[test]
fn the_whole_detail_shows_after_right() {
    let (mut app, _) = pick_screen(80, 24);
    let words: Vec<String> = (0..12).map(|n| format!("detail{n:02}")).collect();
    let detail = words.join(" ");
    assert_eq!(detail.len(), 107);
    let mut picker = Picker::new("Plugins").item("rig_basics::subagents::SubagentsPlugin", "");
    if let Some(item) = picker.items.last_mut() {
        item.detail = Some(detail);
    }
    spawn_picker(&mut app, picker);
    assert!(
        !screen_text(&app).contains("detail11"),
        "{}",
        screen_text(&app)
    );
    assert!(
        screen_text(&app).contains("→ shows more"),
        "{}",
        screen_text(&app)
    );
    press(&mut app, "right");
    let shown = screen_text(&app);
    assert!(words.iter().all(|word| shown.contains(word)), "{shown}");
}

#[test]
fn typing_lists_the_items_it_names_before_those_it_describes() {
    for (keys, selected) in [("enter", 1), ("down enter", 0)] {
        let (mut app, _) = pick_app();
        let mut picker = Picker::new("Plugins")
            .item("rig_plugins::inspect::InspectPlugin", "")
            .item("rig_basics::reload::ReloadPlugin", "");
        if let Some(item) = picker.items.first_mut() {
            item.detail = Some("[runs until the next reload] The inspect tool.".to_owned());
        }
        spawn_picker(&mut app, picker);
        type_text(&mut app, "reload");
        press(&mut app, keys);
        assert_eq!(reported(&app), [Some(Chosen::item(selected))]);
    }
}

#[test]
fn typing_finds_an_item_by_its_detail_or_full_text() {
    for filter in ["just now", "ancestor"] {
        let (mut app, _) = pick_app();
        let mut picker = Picker::new("Sessions")
            .item("another session", "")
            .item("fix the parser", "");
        if let Some(item) = picker.items.last_mut() {
            item.detail = Some("…/repo/work · just now".to_owned());
            item.more = Some("/ancestor/full/repo/work".to_owned());
        }
        spawn_picker(&mut app, picker);
        type_text(&mut app, filter);
        press(&mut app, "enter");
        assert_eq!(reported(&app), [Some(Chosen::item(1))], "{filter}");
    }
}

#[test]
fn a_whole_detail_offers_nothing_more() {
    let (mut app, _) = pick_screen(80, 24);
    let mut picker = Picker::new("Models").item("openai/gpt-5", "");
    if let Some(item) = picker.items.last_mut() {
        item.detail = Some("no key".to_owned());
    }
    spawn_picker(&mut app, picker);
    let screen = screen_text(&app);
    assert!(screen.contains("no key"), "{screen}");
    assert!(!screen.contains("→ shows more"), "{screen}");
}

#[test]
fn a_question_with_initial_text_is_answered_in_the_input_and_the_draft_comes_back() {
    let (mut app, agent) = pick_app();
    app.world_mut()
        .resource_mut::<crate::PromptHistory>()
        .entries = vec!["older".into()];
    type_text(&mut app, "half a thought");
    let title = Ask::new("PR title").initial("Fix the parser");
    app.world_mut().spawn((title, ForAgent(agent)));
    let body = Ask::new("PR body").initial("It loops.").multiline();
    app.world_mut().spawn((body, ForAgent(agent)));
    app.update();
    // The proposed answer is in the input, to edit; nothing is in front.
    assert_eq!(typed(&app), "Fix the parser");
    press(
        &mut app,
        "backspace backspace backspace backspace backspace backspace",
    );
    type_text(&mut app, "lexer");
    press(&mut app, "enter");
    // The next one takes the input; Shift+Enter adds a line, Up and Ctrl+P
    // stay in the answer, which is not a prompt, and Esc refuses: no
    // answer, nor one cleared, is kept as a prompt.
    assert_eq!(typed(&app), "It loops.");
    press(&mut app, "shift+enter");
    type_text(&mut app, "Fixed.");
    press(&mut app, "up up up ctrl+p");
    assert_eq!(typed(&app), "It loops.\nFixed.");
    press(&mut app, "ctrl+c");
    type_text(&mut app, "Fixed.");
    press(&mut app, "tab");
    type_text(&mut app, "!");
    press(&mut app, "esc");
    assert_eq!(typed(&app), "half a thought");
    let history = &app.world().resource::<crate::PromptHistory>().entries;
    assert_eq!(history, &["older"]);
    assert_answers(
        &app,
        &[
            ("PR title", Some(Answer::text("Fix the lexer"))),
            ("PR body", None),
        ],
    );
    // Nothing reached the agent.
    assert!(
        app.world()
            .resource::<crate::tests::Delivered>()
            .0
            .is_empty()
    );
}

/// A question taken away while answered in the input, never closed, takes
/// its answer with it and gives back the draft, which Ctrl+C keeps again.
#[test]
fn a_question_gone_from_the_input_gives_back_the_draft() {
    let (mut app, agent) = view_app();
    type_text(&mut app, "my draft");
    let ask = spawn_ask(
        &mut app,
        agent,
        Ask::new("PR title").initial("Fix the parser"),
    );
    assert_eq!(typed(&app), "Fix the parser");
    app.world_mut().despawn(ask);
    app.update();
    assert_eq!(typed(&app), "my draft");
    press(&mut app, "ctrl+c");
    let history = &app.world().resource::<crate::PromptHistory>().entries;
    assert_eq!(history, &["my draft"]);
}

/// A question asked while an earlier prompt is shown over the draft holds
/// the draft, which comes back when the question is refused.
#[test]
fn a_question_over_a_recalled_prompt_gives_back_the_draft() {
    let (mut app, agent) = view_app();
    app.world_mut()
        .resource_mut::<crate::PromptHistory>()
        .entries = vec!["older".into()];
    type_text(&mut app, "my draft");
    press(&mut app, "ctrl+a up");
    assert_eq!(typed(&app), "older");
    spawn_ask(
        &mut app,
        agent,
        Ask::new("PR title").initial("Fix the parser"),
    );
    press(&mut app, "esc");
    assert_eq!(typed(&app), "my draft");
    let history = &app.world().resource::<crate::PromptHistory>().entries;
    assert_eq!(history, &["older"]);
}

/// A message that comes back while a question is answered in the input
/// waits for the question, then goes before the draft.
#[test]
fn what_comes_back_during_a_question_in_the_input_waits_for_it() {
    let (mut app, agent) = view_app();
    type_text(&mut app, "half a thought");
    spawn_ask(
        &mut app,
        agent,
        Ask::new("PR title").initial("Fix the parser"),
    );
    app.world_mut().write_message(Recalled {
        agent,
        text: "deploy it".to_owned(),
        why: None,
    });
    app.update();
    assert_eq!(typed(&app), "Fix the parser");
    press(&mut app, "esc");
    app.update();
    assert_eq!(typed(&app), "deploy it\n\nhalf a thought");
}

#[test]
fn a_question_beside_the_work_leaves_the_keys_to_the_input() {
    let (mut app, agent) = pick_app();
    let offer = Ask::new("Save rule “tabs”?")
        .choice("save", "Save")
        .choice("no", "Dismiss")
        .free_text()
        .inline();
    spawn_ask(&mut app, agent, offer.clone());
    assert_eq!(shown(&mut app), None);
    type_text(&mut app, "go on");
    assert_eq!(typed(&app), "go on");
    press(&mut app, "alt+1");
    assert_answers(&app, &[("Save rule “tabs”?", Some(Answer::choice("save")))]);
    // Its keys are free again once none shows.
    press(&mut app, "alt+1");
    assert_eq!(answers(&app).len(), 1);
    // The choice after its choices answers it in the input.
    spawn_ask(&mut app, agent, offer);
    press(&mut app, "alt+3");
    assert_eq!(typed(&app), "");
    type_text(&mut app, "only in Go");
    press(&mut app, "enter");
    assert_eq!(typed(&app), "go on");
    let last = answers(&app).last().cloned();
    let text = Some(Answer::text("only in Go"));
    assert_eq!(last, Some(("Save rule “tabs”?".to_owned(), text)));
}

#[test]
fn the_item_highlighted_is_known_by_its_place_among_all_the_items() {
    use crate::InputContext;

    let (mut app, _) = view_app();
    let picker = Picker::new("Branch")
        .item("main", "")
        .item("jam", "")
        .item("jet", "");
    app.world_mut().spawn(picker);
    // Shown in one frame, noted at the start of the next.
    app.update();
    app.update();
    let selection = |app: &App| app.world().resource::<InputContext>().selection();
    assert_eq!(selection(&app), Some(0));
    press(&mut app, "down");
    assert_eq!(selection(&app), Some(1));
    // Typing `je` leaves `jet` alone, the third item of all.
    type_text(&mut app, "je");
    assert_eq!(selection(&app), Some(2));
}

/// A question's own keys: choices that start ticked, Space unticks one and
/// Enter answers exactly the ticked; `n` then Enter answers none; on the
/// typed-answer row a bound character types.
#[test]
fn a_questions_own_keys_tick_and_enter_answers_exactly_the_ticked() {
    let (mut app, agent) = pick_app();
    let keys = ChoiceKeys(vec![
        (KeyCode::Char(' '), ChoiceAction::Tick),
        (KeyCode::Char('a'), ChoiceAction::TickAll),
        (KeyCode::Char('n'), ChoiceAction::TickNone),
    ]);
    let ask = || {
        Ask::new("Approve these calls?")
            .multiple()
            .free_text()
            .with(Choice::new("0", "read a.rs").checked())
            .with(
                Choice::new("1", "write b.rs")
                    .checked()
                    .more("{\"path\":\"b.rs\"}"),
            )
    };
    spawn_picker(&mut app, (ask(), keys.clone(), ForAgent(agent)));
    press(&mut app, "space enter");
    spawn_picker(&mut app, (ask(), keys.clone(), ForAgent(agent)));
    press(&mut app, "n enter");
    spawn_picker(&mut app, (ask(), keys, ForAgent(agent)));
    // On the typed-answer row, `a` types; the ticks go with the note.
    press(&mut app, "down down");
    type_text(&mut app, "a");
    // Typing selects the first row the filter leaves; go back to the note.
    press(&mut app, "down enter");
    let none: [&str; 0] = [];
    assert_answers(
        &app,
        &[
            ("Approve these calls?", Some(Answer::choice("1"))),
            ("Approve these calls?", Some(Answer::choices(none))),
            (
                "Approve these calls?",
                Some(Answer::choices(["0", "1"]).with_text("a")),
            ),
        ],
    );
}

/// A question superseded while shown gives way to its successor, which
/// keeps the user's ticks by choice id and ticks a new choice as it says;
/// the old one is recorded as superseded.
#[test]
fn a_superseded_question_keeps_the_users_ticks() {
    use rig_core::effect::Disposition;
    use rig_ecs::stage::EffectRecorded;

    #[derive(Resource, Default)]
    struct Dispositions(Vec<Disposition>);

    let (mut app, agent) = pick_app();
    app.init_resource::<Dispositions>().add_systems(
        Last,
        |mut recorded: MessageReader<EffectRecorded>, mut seen: ResMut<Dispositions>| {
            let records = recorded.read().map(|record| record.0.disposition);
            seen.0.extend(records);
        },
    );
    let ask = Ask::new("Approve?")
        .multiple()
        .with(Choice::new("0", "read a.rs").checked())
        .with(Choice::new("1", "read b.rs").checked());
    let old = spawn_ask(&mut app, agent, ask.clone());
    // Untick the first, select the second.
    press(&mut app, "tab");
    let joined = ask.with(Choice::new("2", "write c.rs").checked());
    let new = supersede(&mut app, agent, old, joined);
    let world = app.world_mut();
    let shown = world
        .query_filtered::<Entity, With<PickerInput>>()
        .single(world);
    assert_eq!(shown.ok(), Some(new));
    press(&mut app, "enter");
    assert_answers(&app, &[("Approve?", Some(Answer::choices(["1", "2"])))]);
    let seen = &app.world().resource::<Dispositions>().0;
    assert!(seen.contains(&Disposition::Superseded), "{seen:?}");
}

#[test]
fn a_superseded_question_adding_a_checked_choice_answers_it_on_enter() {
    let (mut app, agent) = pick_app();
    let old_ask = Ask::new("Approve?")
        .multiple()
        .with(Choice::new("0", "read a.rs"))
        .with(Choice::new("1", "read b.rs"));
    let old = spawn_ask(&mut app, agent, old_ask.clone());
    let new_ask = old_ask.with(Choice::new("2", "write c.rs").checked());
    supersede(&mut app, agent, old, new_ask);
    press(&mut app, "enter");
    assert_answers(&app, &[("Approve?", Some(Answer::choices(["2"])))]);
}

#[test]
fn a_pickers_preview_is_drawn_beside_its_list() {
    let (mut app, _) = pick_screen(100, 30);
    let picker = Picker::new("Sessions").item("fix the parser", "resume a");
    let picker = spawn_picker(
        &mut app,
        (picker, preview_msg("why does the parser drop tabs?")),
    );
    app.update();
    let drawn = screen_text(&app);
    // In the right half of the picker's box, 90 columns from column 5.
    let row = drawn
        .lines()
        .find(|row| row.contains("why does the parser drop tabs?"));
    let column = row.and_then(|row| row.chars().position(|c| c == '›'));
    assert!(column.is_some_and(|column| column >= 50), "{drawn}");
    assert!(drawn.contains("fix the parser"), "{drawn}");
    insert(
        &mut app,
        picker,
        PickPreview::Text("a saved session".into()),
    );
    app.update();
    let drawn = screen_text(&app);
    assert!(drawn.contains("a saved session"), "{drawn}");
    assert!(!drawn.contains("why does the parser"), "{drawn}");
}

#[test]
fn a_previewing_picker_takes_the_screen_over_its_keys_row() {
    use crate::TuiFrame;

    let conversation = preview_msg("why does the parser drop tabs?");
    let text = PickPreview::Text("why does the parser drop tabs?".into());
    for (width, height) in [(60, 30), (140, 50)] {
        for preview in [conversation.clone(), text.clone()] {
            let (mut app, agent) = pick_screen(width, height);
            if let Some(mut behind) = app
                .world_mut()
                .get_mut::<rig_ecs::agent::Conversation>(agent)
            {
                behind.push(Message::user("text from the transcript behind"));
            }
            let picker = Picker::new("Sessions").item("fix the parser", "resume a");
            spawn_picker(&mut app, (picker, preview));
            app.update();
            let rows = screen_rows(&app);
            assert!(
                rows.iter().all(|row| !row.contains("from the transcript")),
                "{rows:#?}"
            );
            let keys = rows.last().map(String::as_str).unwrap_or_default();
            assert_eq!(
                keys.trim(),
                "type to filter, Enter picks, Esc closes",
                "{rows:#?}"
            );
            assert!(
                rows.iter().any(|row| row.contains("why does the parser")),
                "{rows:#?}"
            );
            let world = app.world_mut();
            let pane = world
                .query_filtered::<Entity, With<PreviewPane>>()
                .iter(world)
                .next();
            let area = pane.and_then(|pane| world.resource::<TuiFrame>().area(pane));
            assert!(
                area.is_none_or(|area| area.bottom() < height),
                "{area:?} {rows:#?}"
            );
        }
    }
}

#[test]
fn a_narrow_keys_row_leaves_out_its_first_keys() {
    let (mut app, _) = pick_screen(60, 30);
    let mut picker = Picker::new("Plugins").item("rig_basics::subagents::SubagentsPlugin", "");
    if let Some(item) = picker.items.last_mut() {
        item.more = Some("(rig-basics) Subagents: ".repeat(60));
    }
    spawn_picker(&mut app, (picker, PickPreview::Text("a plugin".into())));
    press(&mut app, "right");
    let rows = screen_rows(&app);
    let keys = rows.last().map(String::as_str).unwrap_or_default();
    assert_eq!(
        keys.trim(),
        "Shift+↑↓ scrolls, ← hides more, Enter picks, Esc closes",
        "{rows:#?}"
    );
}

#[test]
fn a_long_conversations_preview_lays_out_its_end_or_from_its_entry() {
    let said = |n: usize| format!("start {n} {}end {n}.", "word ".repeat(800));
    let whole = Conversation::from_messages((0..40).map(|n| match n % 2 {
        0 => Message::user(said(n)),
        _ => Message::assistant(said(n)),
    }));
    let ids: Vec<_> = whole.entries().map(|entry| entry.id).collect();
    let last = ids.last().copied();
    for (at, seen) in [
        (None, "end 39."),
        (ids.get(3).copied(), "start 3 "),
        (last, "start 39 "),
    ] {
        let (mut app, _) = pick_screen(100, 30);
        let picker = Picker::new("Sessions").item("a long session", "resume it");
        let preview = PickPreview::Conversation {
            conversation: whole.clone(),
            at,
        };
        spawn_picker(&mut app, (picker, preview));
        app.update();
        let world = app.world_mut();
        let mut panes = world.query_filtered::<&TranscriptPane, With<PreviewPane>>();
        let kept: Vec<_> = panes
            .single(world)
            .iter()
            .filter_map(|pane| match &pane.source {
                TranscriptSource::Value(shown) => Some(shown.entries().map(|entry| entry.id)),
                _ => None,
            })
            .flatten()
            .collect();
        // A run of the whole's entries, with their ids, and far from all.
        assert!(!kept.is_empty() && kept.len() < ids.len() / 2, "{kept:?}");
        assert!(ids.windows(kept.len()).any(|run| run == kept), "{kept:?}");
        // From an early entry the budget goes to the entries below it;
        // from the last, to those above it, which the pane shows too.
        match at {
            Some(at) if Some(at) == last => {
                assert_eq!(kept.last(), Some(&at));
                assert!(kept.len() > 1, "{kept:?}");
            }
            Some(at) => assert_eq!(kept.first(), Some(&at)),
            None => assert_eq!(kept.last(), last.as_ref()),
        }
        let drawn = screen_text(&app);
        assert!(drawn.contains(seen), "{drawn}");
    }
}

#[test]
fn a_previews_edges_keep_calls_with_their_results_and_stops() {
    use rig_core::completion::{AssistantContent, Message};
    use rig_core::conversation::{Aside, Author, Conversation, TurnEnd};
    use rig_core::message::{AssistantMessage, CallId, ToolName};

    let big = "word ".repeat(PREVIEW_BYTES / 4);
    let shell = ToolName::new("shell").ok();
    let call = |id: &str, args: &str| {
        let call = shell.clone().map(|shell| {
            AssistantContent::tool_call(id, shell, serde_json::json!({ "command": args }))
        });
        Message::Assistant(AssistantMessage::new(call.into_iter().collect()))
    };
    let result = |id: &str, text: &str| {
        let result = shell
            .clone()
            .map(|shell| Message::tool_result(CallId::from_wire(id), shell, text));
        result.unwrap_or_else(|| Message::user(text))
    };
    // An answered turn calls `c2` too, before the turn that is stopped.
    let mut whole = Conversation::from_messages([
        Message::user("earlier"),
        call("c2", &big),
        result("c2", "listed"),
        Message::assistant("an earlier answer"),
        Message::user("go"),
    ]);
    whole.open_turn();
    whole.extend([
        call("c1", &big),
        result("c1", "listed"),
        call("c2", "ls"),
        result("c2", &big),
        Message::user("the stop's own entry"),
    ]);
    let ids: Vec<_> = whole.entries().map(|entry| entry.id).collect();
    let id = |at: usize| ids.get(at).copied();
    let shown = |whole: &Conversation, at| {
        let shown = window(whole, at);
        let ids: Vec<_> = shown.entries().map(|entry| entry.id).collect();
        (ids, shown)
    };

    // From a big call, the window ends past its result.
    let (from_call, _) = shown(&whole, id(5));
    assert_eq!(from_call, ids.get(5..7).unwrap_or_default());

    // Once a stop drawn under a later entry answered the stopped turn's
    // `c2`, a window holding that call ends past the stop; one without
    // it does not, nor one holding the earlier turn's `c2`.
    let stopped = TurnEnd::Stopped {
        by: Some(StopCause::User),
        at: id(9),
        calls: id(7)
            .map(|reply| CallRef { reply, index: 0 })
            .into_iter()
            .collect(),
    };
    assert!(whole.end_turn(stopped));
    let (from_second, _) = shown(&whole, id(7));
    assert_eq!(from_second, ids.get(7..10).unwrap_or_default());
    let (from_call, _) = shown(&whole, id(5));
    assert_eq!(from_call, ids.get(5..7).unwrap_or_default());
    let (from_earlier, _) = shown(&whole, id(1));
    assert_eq!(from_earlier, ids.get(1..3).unwrap_or_default());

    // Back from the end, the big result takes the budget and its call
    // comes with it. The mark above that call moves to the top, one
    // further up is left out, and the turn's record stays.
    let mark = |after| Aside::new("test.mark", Author::rig(), serde_json::Value::Null).after(after);
    let gone = whole.add_aside(mark(id(0)));
    let above = whole.add_aside(mark(id(6)));
    let kept = whole.add_aside(mark(id(8)));
    let (from_end, end) = shown(&whole, None);
    assert_eq!(from_end, ids.get(7..).unwrap_or_default());
    assert!(end.aside(gone).is_none());
    assert_eq!(end.aside(above).map(|aside| aside.after), Some(None));
    assert!(end.aside(kept).is_some());
    assert_eq!(end.turns().count(), 1);

    // An image and a system message draw a row or nothing, so their bytes
    // leave the budget to what is drawn.
    let image =
        rig_core::message::UserContent::image_base64("A".repeat(4 * PREVIEW_BYTES), None, None);
    let drawn = Conversation::from_messages([
        Message::user("look at this"),
        Message::User {
            content: vec![image],
        },
        Message::assistant("a cat"),
        Message::System { content: big },
    ]);
    let (all, _) = shown(&drawn, None);
    assert_eq!(all.len(), 4, "{all:?}");
}

#[test]
fn a_preview_counts_what_its_messages_draw() {
    use rig_core::completion::{AssistantContent, Message};
    use rig_core::message::{AssistantMessage, CallId, ToolName, ToolResultContent, UserContent};

    let shell = ToolName::new("shell").ok();
    let json = serde_json::json!({ "lines": ["one", "two"] });
    let result = shell.clone().map(|shell| Message::User {
        content: vec![UserContent::tool_result(
            CallId::from_wire("c1"),
            shell,
            vec![
                ToolResultContent::json(json.clone()),
                ToolResultContent::text("done"),
            ],
        )],
    });
    let reply = Message::Assistant(AssistantMessage::new(vec![
        AssistantContent::reasoning("why"),
        AssistantContent::text("an answer"),
    ]));
    let image = Message::User {
        content: vec![UserContent::image_base64("A".repeat(1000), None, None)],
    };
    let system = Message::System {
        content: "a system prompt".into(),
    };
    let json_size = serde_json::to_string(&json).map_or(0, |json| json.len());
    assert_eq!(
        result.as_ref().map(drawn_size),
        Some(json_size + "done".len())
    );
    assert_eq!(drawn_size(&reply), "why".len() + "an answer".len());
    assert_eq!(drawn_size(&image), 0);
    assert_eq!(drawn_size(&system), 0);
}

#[test]
fn a_picker_filled_again_before_its_first_frame_keeps_the_item_it_opened_on() {
    let (mut app, _) = pick_app();
    let picker = |names: &[&str], selected: usize| Picker {
        selected,
        ..(names.iter()).fold(Picker::new("Model"), |picker, name| {
            picker.item(*name, format!("note {name}"))
        })
    };
    let entity = spawn_picker(&mut app, picker(&["a", "b", "c"], 2));
    // Its lines move, as the models' do once a sign-in's answer came.
    app.world_mut()
        .entity_mut(entity)
        .insert(picker(&["c", "a", "b"], 1));
    app.update();
    press(&mut app, "enter");
    assert_eq!(reported(&app), [Some(Chosen::item(0))]);
}

/// A picker that binds Enter to ticking: Enter ticks the highlighted row,
/// also with a filter typed, and never closes it; the ticks are mirrored as
/// [`Ticked`] and survive a filter that matches nothing; the keys row says
/// what Enter and Esc do; Esc closes it without a choice.
#[test]
fn a_picker_whose_enter_ticks_mirrors_the_ticks_and_esc_closes_it() {
    let (mut app, _) = pick_screen(80, 24);
    let picker = Picker::new("Plugins")
        .multiple()
        .item("Welcome", "")
        .item("Folded output", "")
        .item("Skills", "");
    let keys = ChoiceKeys(vec![(KeyCode::Enter, ChoiceAction::Tick)]);
    let entity = spawn_picker(&mut app, (picker, keys));
    // Enter twice unticks; a third time ticks again.
    press(&mut app, "enter enter enter");
    type_text(&mut app, "fold");
    press(&mut app, "enter");
    let rows = screen_rows(&app);
    assert!(
        rows.iter()
            .any(|row| row.contains("Enter ticks, Esc leaves"))
            && !rows.iter().any(|row| row.contains("Enter picks")),
        "{rows:#?}"
    );
    type_text(&mut app, "zzz");
    press(&mut app, "enter");
    app.update();
    assert_eq!(ticked_of(&app, entity), Some(Ticked(vec![0, 1])));
    assert_eq!(shown(&mut app).as_deref(), Some("Plugins"));
    let rows = screen_rows(&app);
    assert!(
        rows.iter()
            .any(|row| row.contains("Backspace edits, Esc leaves"))
            && !rows.iter().any(|row| row.contains("Enter")),
        "{rows:#?}"
    );
    press(&mut app, "esc");
    assert_eq!(shown(&mut app), None);
    assert_eq!(reported(&app), [None]);
}

/// A picker of several with a tree: `fruit` holding `apple` and `pear`,
/// `apple` ticked, then `water` at the top, ticked; Enter ticks.
fn tree() -> (Picker, ChoiceKeys) {
    let item = |label: &str, parent: Option<usize>, checked: bool| PickItem {
        parent,
        checked,
        ..PickItem::new(label, "")
    };
    let mut picker = Picker::new("Plugins").multiple();
    picker.items = vec![
        item("fruit", None, true),
        item("apple", Some(0), true),
        item("pear", Some(0), false),
        item("water", None, true),
    ];
    (
        picker,
        ChoiceKeys(vec![(KeyCode::Enter, ChoiceAction::Tick)]),
    )
}

#[test]
fn search_reveals_ancestors_without_opening_their_other_branches() {
    let (mut app, _) = pick_screen(80, 24);
    let (mut picker, _) = tree();
    picker.items.insert(
        2,
        PickItem {
            parent: Some(1),
            ..PickItem::new("gala", "")
        },
    );
    picker.items.insert(
        3,
        PickItem {
            parent: Some(2),
            ..PickItem::new("crimson", "")
        },
    );
    let entity = spawn_picker(&mut app, picker);
    // Finding the open apple branch reveals fruit and its own open subtree,
    // not pear, even though fruit too is open.
    press(&mut app, "right down right down right");
    type_text(&mut app, "apple");
    let rows = screen_text(&app);
    assert!(
        rows.contains("fruit") && rows.contains("gala") && rows.contains("crimson"),
        "{rows}"
    );
    assert!(!rows.contains("pear"), "{rows}");
    assert_eq!(
        app.world().get::<Highlighted>(entity),
        Some(&Highlighted(1))
    );
}

/// The screen row holding `text`, if one does.
fn row_with(app: &App, text: &str) -> Option<String> {
    screen_rows(app).into_iter().find(|row| row.contains(text))
}

fn assert_row(app: &App, text: &str, present: bool) {
    assert_eq!(
        row_with(app, text).is_some(),
        present,
        "{:#?}",
        screen_rows(app)
    );
}

#[test]
fn a_tree_opens_and_closes_with_right_and_left_and_a_mixed_branch_shows_it() {
    let (mut app, _) = pick_screen(80, 24);
    spawn_picker(&mut app, tree());
    // Branches start folded; a branch with some of its items ticked is mixed.
    assert_row(&app, "apple", false);
    let fruit = row_with(&app, "fruit").unwrap_or_default();
    assert!(fruit.contains("[~]"), "{fruit}");
    assert_row(&app, "→ opens", true);

    press(&mut app, "right");
    let apple = row_with(&app, "apple").unwrap_or_default();
    let pear = row_with(&app, "pear").unwrap_or_default();
    assert!(
        apple.contains("[x]") && pear.contains("[ ]"),
        "{apple}\n{pear}"
    );
    // Left on an item goes up to its branch; on an open branch it closes it.
    press(&mut app, "down down left left");
    assert_row(&app, "pear", false);
    assert_row(&app, "water", true);
    press(&mut app, "down right");
    assert_row(&app, "pear", false);
}

#[test]
fn enter_on_a_branch_switches_it_over_its_items() {
    let (mut app, _) = view_app();
    let entity = spawn_picker(&mut app, tree());
    let ticked = |app: &App| ticked_of(app, entity);
    // Mixed: Enter turns the branch off and leaves its items' own ticks.
    press(&mut app, "enter");
    assert_eq!(ticked(&app), Some(Ticked(vec![1, 3])));
    // Off: Enter turns it back on, with its items as they were.
    press(&mut app, "enter");
    assert_eq!(ticked(&app), Some(Ticked(vec![0, 1, 3])));
    // On with none of its items on: Enter turns every item on.
    press(&mut app, "right down enter up enter");
    assert_eq!(ticked(&app), Some(Ticked(vec![0, 1, 2, 3])));
    // All on: Enter turns the branch off.
    press(&mut app, "enter");
    assert_eq!(ticked(&app), Some(Ticked(vec![1, 2, 3])));
    // An item under a branch that is off changes only itself.
    press(&mut app, "down down enter");
    assert_eq!(ticked(&app), Some(Ticked(vec![1, 3])));
}

#[test]
fn typing_finds_items_in_folded_branches_and_shows_them_under_their_branch() {
    let (mut app, _) = pick_screen(80, 24);
    let entity = spawn_picker(&mut app, tree());
    type_text(&mut app, "pear");
    let rows = screen_rows(&app);
    let fruit = line_of(&rows, "fruit");
    let pear = line_of(&rows, "[ ] pear");
    assert!(
        fruit.is_some() && pear > fruit && line_of(&rows, "apple").is_none(),
        "{rows:#?}"
    );
    // The found item is the one selected and ticked.
    press(&mut app, "down enter");
    assert_eq!(ticked_of(&app, entity), Some(Ticked(vec![0, 1, 2, 3])));
}

#[test]
fn right_and_left_show_and_hide_more_in_a_picker_without_a_tree() {
    let (mut app, _) = pick_screen(80, 24);
    let mut picker = Picker::new("Model").item("gpt", "model gpt");
    if let Some(item) = picker.items.last_mut() {
        item.more = Some("a model of the provider openai".to_owned());
    }
    spawn_picker(&mut app, picker);
    assert_row(&app, "openai", false);
    press(&mut app, "right");
    assert_row(&app, "openai", true);
    press(&mut app, "left");
    assert_row(&app, "openai", false);
}

#[test]
fn an_unticked_branch_runs_none_of_its_items_commands_and_keeps_their_ticks() {
    let (mut app, _) = pick_app();
    let (mut picker, _) = tree();
    for item in &mut picker.items {
        item.command = format!("note {}", item.label);
    }
    spawn_picker(&mut app, picker);
    // Tab on the folded, mixed branch turns it off; Enter answers.
    press(&mut app, "tab enter");
    assert_eq!(reported(&app), [Some(Chosen::items([1, 3]))]);
    assert_eq!(ran(&app), ["water"]);
}

#[test]
fn typing_or_pasting_selects_the_first_item_found_not_the_branch_above_it() {
    for paste in [false, true] {
        let (mut app, _) = view_app();
        let entity = spawn_picker(&mut app, tree());
        // "r" finds the branch fruit and pear under it, and water: Enter ticks pear.
        if paste {
            push(
                &mut app,
                crate::KeyInput::Event(crossterm::event::Event::Paste("r".to_owned())),
            );
            app.update();
        } else {
            type_text(&mut app, "r");
        }
        press(&mut app, "enter");
        assert_eq!(
            ticked_of(&app, entity),
            Some(Ticked(vec![0, 1, 2, 3])),
            "pasted: {paste}"
        );
    }
}

/// A picker with a tree whose items run `note <label>`: `fruit` holding
/// `apple`, none ticked, of several when `multiple`.
fn noting_tree(app: &mut App, multiple: bool) {
    let mut picker = Picker::new("Fruit");
    if multiple {
        picker = picker.multiple();
    }
    picker.items = vec![
        PickItem::new("fruit", "note fruit"),
        PickItem {
            parent: Some(0),
            ..PickItem::new("apple", "note apple")
        },
    ];
    spawn_picker(app, picker);
}

#[test]
fn enter_on_an_item_under_a_branch_runs_its_command_in_a_picker_of_one() {
    let (mut app, _) = pick_app();
    noting_tree(&mut app, false);
    press(&mut app, "right down enter");
    assert_eq!(ran(&app), ["apple"]);
}

#[test]
fn enter_on_an_item_under_a_branch_runs_its_command_with_nothing_ticked() {
    let (mut app, _) = pick_app();
    noting_tree(&mut app, true);
    press(&mut app, "right down enter");
    assert_eq!(ran(&app), ["apple"]);
}

#[test]
fn a_picker_filled_again_keeps_the_row_selected_among_rows_of_one_label() {
    let (mut app, _) = view_app();
    let item = |parent: Option<usize>| PickItem {
        parent,
        checked: true,
        ..PickItem::new("rig-foo", "")
    };
    let mut picker = Picker::new("Plugins").multiple();
    picker.items = vec![item(None), item(Some(0)), item(None)];
    let keys = ChoiceKeys(vec![(KeyCode::Enter, ChoiceAction::Tick)]);
    let entity = spawn_picker(&mut app, (picker.clone(), keys));
    let refill = |app: &mut App, detail: &str| {
        let mut again = picker.clone();
        for item in &mut again.items {
            item.detail = Some(detail.to_owned());
        }
        app.world_mut().entity_mut(entity).insert(again);
        app.update();
    };
    // The branch's plugin, of the branch's label, ticked and filled again
    // as `/plugins` does, stays selected.
    press(&mut app, "right down enter");
    refill(&mut app, "- off");
    press(&mut app, "enter");
    refill(&mut app, "on");
    assert_eq!(ticked_of(&app, entity), Some(Ticked(vec![0, 1, 2])));
    assert_eq!(
        app.world().get::<Highlighted>(entity).copied(),
        Some(Highlighted(1))
    );
}

/// A picker filled again with an item more above the ticked ones keeps the
/// ticks and the open branch on their items, not on their places.
#[test]
fn a_picker_filled_again_keeps_its_ticks_and_open_branches_on_their_items() {
    let (mut app, _) = view_app();
    let filled = |first: &[&str]| {
        let item = |label: &str, parent: Option<usize>| PickItem {
            parent,
            ..PickItem::new(label, format!("run {label}"))
        };
        let mut picker = Picker::new("Plugins").multiple();
        picker.items = first.iter().map(|label| item(label, None)).collect();
        let fruit = picker.items.len();
        let under = [item("apple", Some(fruit)), item("pear", Some(fruit))];
        picker.items.push(item("fruit", None));
        picker.items.extend(under);
        picker
    };
    let picker = spawn_picker(&mut app, filled(&["water"]));
    // Open the branch and tick the pear under it.
    press(&mut app, "down right down down tab");
    let state = |app: &App| {
        let state = app.world().get::<PickerInput>(picker);
        state.map(|state| (state.ticked.clone(), state.open.clone()))
    };
    assert_eq!(state(&app), Some((vec![3], vec![1])));
    insert(&mut app, picker, filled(&["bread", "water"]));
    assert_eq!(state(&app), Some((vec![4], vec![2])));
    // An item gone takes its tick with it.
    let mut fewer = filled(&["water"]);
    fewer.items.pop();
    insert(&mut app, picker, fewer);
    assert_eq!(state(&app), Some((vec![], vec![1])));
}

/// A picker filled again finds each ticked item once: two alike keep two
/// ticks, items that share a command are told apart by their labels, and
/// a label never stands for the command of an item gone.
#[test]
fn a_picker_filled_again_finds_each_ticked_item_once() {
    let (mut app, _) = view_app();
    let filled = |items: &[(&str, &str)]| {
        let mut picker = Picker::new("Plugins").multiple();
        let items = items.iter();
        picker.items = (items.map(|(label, command)| PickItem::new(*label, *command))).collect();
        picker
    };
    let ticked = |app: &mut App, was: &[(&str, &str)], keys: &str, now: &[(&str, &str)]| {
        let picker = spawn_picker(app, filled(was));
        press(app, keys);
        insert(app, picker, filled(now));
        let state = app.world().get::<PickerInput>(picker);
        let ticked = state.map(|state| state.ticked.clone());
        app.world_mut().entity_mut(picker).despawn();
        app.update();
        ticked
    };
    let alike = [("x", ""), ("x", "")];
    let more = [("new", ""), ("x", ""), ("x", "")];
    assert_eq!(
        ticked(&mut app, &alike, "tab down tab", &more),
        Some(vec![1, 2])
    );
    assert_eq!(ticked(&mut app, &alike, "tab", &more), Some(vec![1]));
    let shared = [("first", "run"), ("second", "run")];
    let above = [("other", "walk"), ("first", "run"), ("second", "run")];
    assert_eq!(ticked(&mut app, &shared, "down tab", &above), Some(vec![2]));
    let renamed = [("other", "walk"), ("first", "run"), ("2nd", "run")];
    assert_eq!(
        ticked(&mut app, &shared, "down tab", &renamed),
        Some(vec![2])
    );
    let gone = [("x", "")];
    assert_eq!(ticked(&mut app, &[("a", "x")], "tab", &gone), Some(vec![]));
}

/// A question of choices only that takes the place of one answered in the
/// input, one shown beside the work too, is picked over the transcript
/// with Enter, and the input has the draft back.
#[test]
fn a_choice_question_taking_the_place_of_one_in_the_input_is_picked() {
    let which = Ask::new("Which?")
        .with(Choice::new("yes", "A"))
        .with(Choice::new("b", "B"));
    for new in [which, Ask::yes_no("Continue?").inline()] {
        let (mut app, agent) = pick_app();
        type_text(&mut app, "my draft");
        let old = spawn_ask(
            &mut app,
            agent,
            Ask::new("Title?").initial("Fix the parser"),
        );
        assert_eq!(typed(&app), "Fix the parser");
        let title = new.title.clone();
        let new = supersede(&mut app, agent, old, new);
        assert!(app.world().get::<PickerInput>(new).is_some(), "{title}");
        assert_eq!(input(&app).answering(), None, "{title}");
        assert_eq!(typed(&app), "my draft", "{title}");
        press(&mut app, "enter");
        let answer = Some(Answer::choice("yes".to_owned()));
        let answered = answers(&app).last().cloned();
        assert_eq!(answered, Some((title, answer)));
        assert_eq!(typed(&app), "my draft");
    }
}

/// A question answered in the input that takes the place of one picked
/// over the transcript takes the input with its own text, and Enter
/// answers it with that.
#[test]
fn a_question_in_the_input_taking_the_place_of_a_choice_question_takes_the_input() {
    let (mut app, agent) = pick_app();
    type_text(&mut app, "my draft");
    let old = spawn_ask(&mut app, agent, Ask::yes_no("Continue?"));
    let new = supersede(
        &mut app,
        agent,
        old,
        Ask::new("Title?").initial("Fix the parser"),
    );
    assert!(app.world().get::<PickerInput>(new).is_none());
    assert_eq!(input(&app).answering(), Some(new));
    assert_eq!(typed(&app), "Fix the parser");
    press(&mut app, "enter");
    let answer = Some(Answer::text("Fix the parser"));
    let answered = answers(&app).last().cloned();
    assert_eq!(answered, Some(("Title?".to_owned(), answer)));
    assert_eq!(typed(&app), "my draft");
}

/// Gives the answer of the question the main input answers to `editor`
/// instead.
fn hold_in(app: &mut App, editor: Entity, ask: Entity, initial: &str) {
    crate::tests::edit(app, Editor::drop_question);
    if let Some(mut editor) = app.world_mut().get_mut::<Editor>(editor) {
        editor.answer(ask, initial);
    }
}

/// A question in the input whose editor is gone, such as a closed panel's,
/// goes to the main input, which keeps its draft for when it is answered.
#[test]
fn a_question_whose_editor_is_gone_goes_to_the_main_input() {
    let (mut app, agent) = view_app();
    type_text(&mut app, "my draft");
    let panel = app.world_mut().spawn(Editor::default()).id();
    let ask = spawn_ask(
        &mut app,
        agent,
        Ask::new("Title?").initial("Fix the parser"),
    );
    hold_in(&mut app, panel, ask, "Fix the parser");
    app.update();
    assert_eq!(typed(&app), "my draft");
    app.world_mut().entity_mut(panel).despawn();
    app.update();
    assert_eq!(input(&app).answering(), Some(ask));
    assert_eq!(typed(&app), "Fix the parser");
    press(&mut app, "enter");
    assert!(app.world().get::<Outcome>(ask).is_some());
    assert_eq!(typed(&app), "my draft");
}

/// A question in a panel's editor that is answered elsewhere leaves that
/// editor with its own text, answering nothing.
#[test]
fn a_question_closed_elsewhere_leaves_no_editor_answering_it() {
    let (mut app, agent) = view_app();
    let mut search = Editor::default();
    search.set("my search");
    let panel = app.world_mut().spawn(search).id();
    let ask = spawn_ask(
        &mut app,
        agent,
        Ask::new("Title?").initial("Fix the parser"),
    );
    hold_in(&mut app, panel, ask, "Fix the parser");
    app.update();
    let held = |app: &App| {
        let editor = app.world().get::<Editor>(panel);
        editor.map(|editor| (editor.answering(), editor.text().to_owned()))
    };
    assert_eq!(held(&app), Some((Some(ask), "Fix the parser".to_owned())));
    insert(
        &mut app,
        ask,
        Outcome::answered(Resolution::custom("answered elsewhere")),
    );
    assert_eq!(held(&app), Some((None, "my search".to_owned())));
}

#[test]
fn r1_a_narrow_branch_picker_is_not_painted_over_by_its_conversation_preview() {
    let (mut app, _) = pick_screen(80, 30);
    let mut picker = Picker::new("Session branches").item("the current branch tip", "");
    picker.open_all = true;
    spawn_picker(&mut app, (picker, preview_msg("preview-only transcript")));
    app.update();
    let screen = screen_text(&app);
    assert!(screen.contains("the current branch tip"), "{screen}");
    assert!(!screen.contains("preview-only transcript"), "{screen}");
}

#[test]
fn background_question_waits_for_its_workspace_without_taking_typing() {
    let (mut app, first) = pick_app();
    let other = rig_harness::rig_ecs::spawn::spawn_root(app.world_mut(), ()).id();
    app.init_resource::<crate::AgentPositions>()
        .insert_resource(ShownAgent(Some(first)));
    app.update();
    spawn_ask(&mut app, other, Ask::yes_no("Publish?"));
    assert_eq!(shown(&mut app), None);
    type_text(&mut app, "not an answer");
    app.world_mut().trigger(crate::ShowAgent { entity: other });
    app.update();
    assert_eq!(shown(&mut app).as_deref(), Some("Publish?"));
    press(&mut app, "esc");
    app.world_mut().trigger(crate::ShowAgent { entity: first });
    app.update();
    assert_eq!(input(&app).text(), "not an answer");
}

#[test]
fn superseding_an_overlay_while_switching_workspaces_does_not_leak_picker_input() {
    let (mut app, first) = pick_app();
    let other = rig_harness::rig_ecs::spawn::spawn_root(app.world_mut(), ()).id();
    app.init_resource::<crate::AgentPositions>()
        .insert_resource(ShownAgent(Some(first)));
    app.update();
    let a = spawn_ask(&mut app, first, Ask::yes_no("First?"));
    let c = app
        .world_mut()
        .spawn((Ask::new("Second?").initial("draft"), ForAgent(other)))
        .id();
    app.update();
    let b = app
        .world_mut()
        .spawn((Ask::yes_no("Updated?"), ForAgent(first)))
        .id();
    app.world_mut().entity_mut(a).insert(SupersededBy(b));
    app.world_mut().trigger(crate::ShowAgent { entity: other });
    app.update();
    assert!(app.world().get::<PickerInput>(a).is_none());
    assert!(app.world().get::<PickerInput>(b).is_none());
    assert_eq!(input(&app).answering(), Some(c));
    assert_eq!(typed(&app), "draft");
    type_text(&mut app, "!");
    assert_eq!(typed(&app), "draft!");
}

fn interrupt_for_close(app: &mut App) {
    let close = app
        .world_mut()
        .spawn(Picker::new("Close?").item("Keep", ""))
        .id();
    app.world_mut()
        .resource_mut::<TuiView>()
        .queue
        .insert(0, close);
    app.update();
    assert!(app.world().get::<PickerInput>(close).is_some());
    press(app, "enter");
    app.update();
}

#[test]
fn closing_preserves_the_answer_in_progress() {
    let (mut app, agent) = pick_app();
    type_text(&mut app, "draft");
    spawn_ask(&mut app, agent, Ask::new("Title").initial("Fix"));
    type_text(&mut app, " this");
    press(&mut app, "left");
    interrupt_for_close(&mut app);
    type_text(&mut app, "!");
    assert_eq!(typed(&app), "Fix thi!s");
    press(&mut app, "esc");
    assert_eq!(typed(&app), "draft");
}

#[test]
fn closing_preserves_the_filtered_picker() {
    let (mut app, _) = pick_app();
    let picker = spawn_picker(
        &mut app,
        Picker::new("Files").item("a.rs", "").item("b.rs", ""),
    );
    type_text(&mut app, "rs");
    press(&mut app, "down");
    let before = app.world().get::<PickerInput>(picker).cloned();
    interrupt_for_close(&mut app);
    assert_eq!(app.world().get::<PickerInput>(picker), before.as_ref());
}
