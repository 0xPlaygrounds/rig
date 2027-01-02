use super::*;
use crate::multiplexer::menu::{Menu, Mode};
use rig_harness::rig_ecs::commands::run_chosen;
use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use rig_tui::ratatui::style::Modifier;
use rig_tui::{KeyInput, PendingInput};

fn labels(tabs: &[multiplexer::Tab]) -> Vec<(&str, bool)> {
    tabs.iter()
        .map(|tab| (tab.label.as_str(), tab.current))
        .collect()
}

#[test]
fn the_view_returns_to_the_last_agent_and_goes_where_it_is_needed() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let docs = create(world, "docs", 3)?;
    app.update();
    let world = app.world_mut();
    assert!(
        multiplexer::last(world).is_err(),
        "nowhere was shown before"
    );
    assert!(
        multiplexer::attention(world).is_err(),
        "nobody needs anything"
    );

    multiplexer::select(world, 3);
    app.update();
    assert_eq!(multiplexer::last(app.world_mut())?, main);
    app.update();
    assert_eq!(multiplexer::last(app.world_mut())?, docs);
    app.update();

    // A agent that finishes off screen is marked until it is looked at.
    call(
        app.world_mut(),
        "send_prompt",
        &json!({"agent":2,"text":"check build"}),
    );
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
    });
    app.update();
    let world = app.world_mut();
    assert!(world.get::<Unseen>(api).is_some());
    assert!(world.get::<Unseen>(docs).is_none());
    let bar = multiplexer::bar(world);
    assert!(bar.contains("2:api*") && bar.contains("[3:docs]"), "{bar}");

    // A question comes before a finished turn.
    let ask = world.spawn((Ask::yes_no("deploy?"), ForAgent(main))).id();
    assert_eq!(multiplexer::attention(world)?, main);
    world.despawn(ask);
    app.update();
    assert_eq!(multiplexer::attention(app.world_mut())?, api);
    app.update();
    let world = app.world_mut();
    assert!(world.get::<Unseen>(api).is_none(), "seen once shown");
    assert!(!multiplexer::bar(world).contains('*'));
    assert!(multiplexer::attention(world).is_err());

    // A closed agent is not returned to.
    multiplexer::select(world, 3);
    app.update();
    let closed = call(app.world_mut(), "close_agent", &json!({"agent": 2}));
    assert!(closed.starts_with("Closed"), "{closed}");
    assert!(multiplexer::last(app.world_mut()).is_err());
    assert_eq!(roster::selected(app.world()), Some(docs));
    Ok(())
}

#[test]
fn an_agent_and_its_sub_agents_are_moved_between_and_never_in_the_bar() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let spec = |name: &str| AgentSpec {
        name: name.into(),
        ..Default::default()
    };
    let lint = spawn(world, Origin::ChildOf(api), spec("lint")).map_err(|e| e.to_string())?;
    let test = spawn(world, Origin::ChildOf(api), spec("test")).map_err(|e| e.to_string())?;
    let deep = spawn(world, Origin::ChildOf(lint), spec("deep")).map_err(|e| e.to_string())?;

    // A agent with no sub-agent has no agents to move between.
    assert!(multiplexer::cycle_sub(world, true).is_err());

    // Each parent before the agents it spawned, in the order it spawned them.
    multiplexer::select(world, 2);
    assert_eq!(multiplexer::tree(world, api), [api, lint, deep, test]);
    for expected in [lint, deep, test, api] {
        assert_eq!(multiplexer::cycle_sub(world, true)?, expected);
        assert_eq!(world.resource::<ShownAgent>().0, Some(expected));
        assert_eq!(roster::selected(world), Some(api), "its agent stays");
    }
    assert_eq!(multiplexer::cycle_sub(world, false)?, test);

    // The bar never names a sub-agent, whichever is on screen and whoever
    // asks: its agent is the current one, and carries the question.
    let ask = world.spawn((Ask::yes_no("ship?"), ForAgent(deep))).id();
    let bar = multiplexer::bar_now(world);
    let shown = labels(&bar.tabs);
    assert_eq!(shown.len(), 2, "{shown:?}");
    assert_eq!(shown.first(), Some(&("1:main", false)));
    let (label, current) = shown.last().copied().unwrap_or_default();
    assert!(label.starts_with("2:api?q") && current, "{shown:?}");
    for agent in ["lint", "deep", "test", "idle"] {
        assert!(
            shown.iter().all(|(label, _)| !label.contains(agent)),
            "{shown:?}"
        );
    }
    world.despawn(ask);
    assert_eq!(roster::selected(world), Some(api));
    assert_ne!(roster::selected(world), Some(main));
    Ok(())
}

#[test]
fn the_command_sends_to_a_numbered_agent_without_moving_the_view() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    run_chosen(main, "agent send 2 check   the build").apply(world);
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
    });
    let world = app.world_mut();
    let said = tools::conversation(world, api);
    let first = said.first().map(|(_, text)| text.as_str());
    assert_eq!(first, Some("check   the build"), "{said:?}");
    assert_eq!(roster::selected(world), Some(main));
    assert!(tools::conversation(world, main).is_empty());

    // A number that is not a live agent sends nothing anywhere.
    run_chosen(main, "agent send 9 hello").apply(world);
    app.update();
    assert_eq!(tools::conversation(app.world_mut(), api).len(), 2);
    Ok(())
}

/// The terminal view with the agent controls, drawn to a test screen.
fn screen(width: u16, height: u16) -> App {
    let (mut app, _) = app_on(&MemoryStore::default());
    let model = Model::from_stream_turns([reply("received")]);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(Invoked::default())
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            rig_harness::pick::PickPlugin,
            rig_tui::TuiPlugin,
            rig_tui::status::StatusLinePlugin,
        ))
        .add_plugins(MultiplexerPlugin);
    install_bar(&mut app);
    spawn_root(
        app.world_mut(),
        (Name::new("main"), ModelChoice("test/model".into())),
    );
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(rig_tui::TuiTestScreen::new(width, height));
    app.update();
    app
}

/// The screen's rows after the frames that settle a change.
fn rows(app: &mut App) -> Vec<String> {
    app.update();
    app.update();
    app.world().resource::<rig_tui::TuiTestScreen>().rows()
}

/// The rows that show `label`.
fn rows_with(rows: &[String], label: &str) -> Vec<usize> {
    let found = rows
        .iter()
        .enumerate()
        .filter(|(_, row)| row.contains(label));
    found.map(|(at, _)| at).collect()
}

#[test]
fn the_bar_is_always_the_last_row_and_shows_only_top_level_agents() -> Result<(), String> {
    let mut app = screen(72, 20);
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    // One agent and nobody else: the bar is there all the same, and the
    // input's hints say which key lists the commands.
    assert_eq!(rows_with(&drawn, "1:main"), [last], "{drawn:?}");
    assert_eq!(rows_with(&drawn, "Ctrl+B commands").len(), 1, "{drawn:?}");

    let api = create(app.world_mut(), "api", 2)?;
    let drawn = rows(&mut app);
    // Both agents in the one row, in number order, and nowhere else.
    let bar = drawn.last().cloned().unwrap_or_default();
    let (first, second) = (bar.find("1:main"), bar.find("2:api"));
    assert!(first.zip(second).is_some_and(|(a, b)| a < b), "{bar:?}");
    assert_eq!(
        rows_with(&drawn, "2:api"),
        [last],
        "one row, none in the status line"
    );
    assert!(style_at(&app, last, "1:main").contains(Modifier::REVERSED));

    // A sub-agent on screen, and another that works: neither is in the bar,
    // which stays one row. Their agent is the highlighted one.
    let named = |name: &str| AgentSpec {
        name: name.into(),
        ..Default::default()
    };
    let world = app.world_mut();
    let child = spawn(world, Origin::ChildOf(api), named("reviewer")).map_err(|e| e.to_string())?;
    let busy = spawn(world, Origin::ChildOf(api), named("builder")).map_err(|e| e.to_string())?;
    world.spawn((Ask::yes_no("ok?"), ForAgent(busy)));
    multiplexer::select(world, 2);
    world.resource_mut::<ShownAgent>().0 = Some(child);
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    let bar = drawn.last().cloned().unwrap_or_default();
    for agent in ["reviewer", "builder", "idle", "\u{21b3}"] {
        assert!(!bar.contains(agent), "{agent}: {bar:?}");
    }
    assert_eq!(
        rows_with(&drawn, "1:main"),
        [last],
        "still one row: {drawn:?}"
    );
    assert!(
        bar.contains("2:api?q"),
        "its question is its agent's: {bar:?}"
    );
    let (here, there) = (
        style_at(&app, last, "2:api"),
        style_at(&app, last, "1:main"),
    );
    assert!(here.contains(Modifier::REVERSED) && !there.contains(Modifier::REVERSED));
    Ok(())
}

#[test]
fn the_bar_grows_to_a_second_row_only_when_one_does_not_hold_the_agents() -> Result<(), String> {
    let mut app = screen(72, 20);
    // Three fit one row.
    for number in 2..=3 {
        create(app.world_mut(), &format!("project-{number}"), number)?;
    }
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    assert_eq!(rows_with(&drawn, "project-"), [last], "{drawn:?}");
    // Eight do not: two rows hold them all, and no more than two.
    for number in 4..=8 {
        create(app.world_mut(), &format!("project-{number}"), number)?;
    }
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    assert_eq!(rows_with(&drawn, "project-"), [last - 1, last], "{drawn:?}");
    let both = format!(
        "{}{}",
        drawn.get(last - 1).cloned().unwrap_or_default(),
        bar_of(&drawn)
    );
    for number in 2..=8 {
        assert!(
            both.contains(&format!("{number}:project-{number}")),
            "{number}: {both:?}"
        );
    }
    assert!(both.contains("1:main") && !both.contains('\u{2039}') && !both.contains('\u{203a}'));

    // More than two rows hold: still two, with the one on screen among
    // them and a mark for what is left out on each side.
    for number in 9..=20 {
        create(app.world_mut(), &format!("project-{number}"), number)?;
    }
    for (number, before, after) in [(1, false, true), (10, true, true), (20, true, false)] {
        multiplexer::select(app.world_mut(), number);
        let drawn = rows(&mut app);
        let last = drawn.len().saturating_sub(1);
        assert_eq!(
            rows_with(&drawn, "project-"),
            [last - 1, last],
            "{number}: {drawn:?}"
        );
        let both = format!(
            "{}{}",
            drawn.get(last - 1).cloned().unwrap_or_default(),
            bar_of(&drawn)
        );
        let current = match number {
            1 => "1:main".to_owned(),
            _ => format!("{number}:project-{number}"),
        };
        assert!(both.contains(&current), "{number}: {both:?}");
        assert_eq!(both.contains('\u{2039}'), before, "{number}: {both:?}");
        assert_eq!(both.contains('\u{203a}'), after, "{number}: {both:?}");
    }
    // Back to few, back to one row.
    for number in (4..=20).rev() {
        multiplexer::select(app.world_mut(), 1);
        let closed = call(app.world_mut(), "close_agent", &json!({"agent": number}));
        assert!(closed.starts_with("Closed"), "{closed}");
    }
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    assert_eq!(rows_with(&drawn, "project-"), [last], "{drawn:?}");
    Ok(())
}

/// The last row of the screen.
fn bar_of(drawn: &[String]) -> String {
    drawn.last().cloned().unwrap_or_default()
}

#[test]
fn the_terminal_is_asked_to_notify_once_for_a_background_question() -> Result<(), String> {
    let mut app = screen(72, 20);
    let api = create(app.world_mut(), "api", 2)?;
    let asked = |app: &App| {
        let written = app.world().resource::<rig_tui::TuiTestScreen>().written();
        String::from_utf8_lossy(written)
            .matches("\u{1b}]9;")
            .count()
    };
    rows(&mut app);
    assert_eq!(asked(&app), 0);
    let ask = app
        .world_mut()
        .spawn((Ask::yes_no("deploy?"), ForAgent(api)))
        .id();
    rows(&mut app);
    rows(&mut app);
    assert_eq!(asked(&app), 1, "once, however many frames pass");
    // A question of the agent on screen needs no notification.
    app.world_mut().despawn(ask);
    let main = roster::resolve(app.world_mut(), Some(1))?;
    app.world_mut()
        .spawn((Ask::yes_no("here?"), ForAgent(main)));
    rows(&mut app);
    assert_eq!(asked(&app), 1);
    Ok(())
}

/// The modifiers of the first cell of `text` in row `row` of the screen.
fn style_at(app: &App, row: usize, text: &str) -> Modifier {
    let screen = app.world().resource::<rig_tui::TuiTestScreen>();
    let line = screen.rows().get(row).cloned().unwrap_or_default();
    let column = line
        .find(text)
        .map(|at| line.get(..at).map_or(0, |b| b.chars().count()));
    let at = column.and_then(|x| Some((u16::try_from(x).ok()?, u16::try_from(row).ok()?)));
    let cell = at.and_then(|at| screen.buffer().cell(at));
    cell.map_or(Modifier::empty(), |cell| cell.modifier)
}

/// Presses one key in a frame of the terminal view.
fn key(app: &mut App, code: KeyCode, modifiers: KeyModifiers) {
    let event = Event::Key(KeyEvent::new(code, modifiers));
    app.world_mut()
        .resource_mut::<PendingInput>()
        .0
        .push(KeyInput::Event(event));
    app.update();
}

fn prefix(app: &mut App) {
    key(app, KeyCode::Char('b'), KeyModifiers::CONTROL);
}

/// Presses the keys of `text`, a capital with Shift as a terminal sends it.
fn typed(app: &mut App, text: &str) {
    for c in text.chars() {
        let shift = match c.is_uppercase() {
            true => KeyModifiers::SHIFT,
            false => KeyModifiers::NONE,
        };
        key(app, KeyCode::Char(c), shift);
    }
}

fn mode(app: &App) -> Option<Mode> {
    app.world().resource::<Menu>().0.clone()
}

/// The keys the corner let through to the input, for the tests to count.
#[derive(Resource, Default)]
struct Passed(Vec<KeyCode>);

fn count_passed(events: Res<PendingInput>, mut passed: ResMut<Passed>) {
    if let Some(KeyInput::Event(Event::Key(key))) = events.0.first() {
        passed.0.push(key.code);
    }
}

#[test]
fn the_prefix_lists_every_command_in_the_corner_above_the_input() {
    let mut app = screen(72, 30);
    app.init_resource::<Passed>().add_systems(
        rig_tui::TuiKeys,
        count_passed
            .in_set(rig_tui::InputSystems::Filter)
            .after(menu::keys),
    );
    let before = rows(&mut app);
    assert!(rows_with(&before, "Commands").is_empty());
    prefix(&mut app);
    let drawn = rows(&mut app);
    // Every action is a row with its key, under its group's heading.
    for action in menu::ACTIONS {
        assert_eq!(
            rows_with(&drawn, action.label).len(),
            1,
            "{}: {drawn:?}",
            action.label
        );
    }
    for heading in ["Commands", "Agents", "Sub-agents", "Session"] {
        assert!(
            !rows_with(&drawn, heading).is_empty(),
            "{heading}: {drawn:?}"
        );
    }
    // In the bottom right corner: its rows end at the right edge, and the
    // last of them is the row over the input.
    let listed = rows_with(&drawn, "new agent");
    let row = listed
        .first()
        .and_then(|at| drawn.get(*at))
        .cloned()
        .unwrap_or_default();
    assert!(row.trim_end().ends_with("t  new agent"), "{row:?}");
    assert!(row.find("new agent").is_some_and(|at| at > 36), "{row:?}");
    let input = rows_with(&drawn, "Ctrl+B commands");
    let bottom = rows_with(&drawn, "reload rig");
    assert!(
        bottom
            .first()
            .zip(input.first())
            .is_some_and(|(list, input)| list < input)
    );
    // What cannot be done now is dim, and what can is not.
    let at = |label: &str| rows_with(&drawn, label).first().copied().unwrap_or(0);
    assert!(style_at(&app, at("next agent"), "next agent").contains(Modifier::DIM));
    assert!(!style_at(&app, at("new agent"), "new agent").contains(Modifier::DIM));
    // The first action is the selected one.
    assert!(style_at(&app, at("previous agent"), "previous agent").contains(Modifier::REVERSED));

    // The prefix was the corner's; a key that is no command changes nothing
    // and is not the input's either.
    key(&mut app, KeyCode::Char('z'), KeyModifiers::NONE);
    assert_eq!(mode(&app), Some(Mode::Column { selected: 0 }));
    assert!(app.world().resource::<Passed>().0.is_empty());
    // The prefix again closes it and is the key itself, for the input.
    prefix(&mut app);
    assert_eq!(mode(&app), None);
    assert_eq!(app.world().resource::<Passed>().0, [KeyCode::Char('b')]);
    let drawn = rows(&mut app);
    assert!(rows_with(&drawn, "Commands").is_empty(), "{drawn:?}");
    // Esc closes it too, and is not the input's.
    prefix(&mut app);
    key(&mut app, KeyCode::Esc, KeyModifiers::NONE);
    assert_eq!(mode(&app), None);
    assert_eq!(app.world().resource::<Passed>().0.len(), 1);
}

#[test]
fn a_command_that_cannot_be_done_says_why_in_the_bar_until_the_next_key() {
    let mut app = screen(90, 30);
    prefix(&mut app);
    typed(&mut app, "]");
    assert_eq!(mode(&app), None);
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(bar.contains("There is only one agent"), "{bar:?}");
    // Any key takes the word away, and still does what it does.
    typed(&mut app, "h");
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(!bar.contains("only one agent"), "{bar:?}");
}

#[test]
fn the_corner_asks_for_a_name_and_a_choice_and_closes_at_once() -> Result<(), String> {
    let mut app = screen(90, 30);
    let main = roster::resolve(app.world_mut(), Some(1))?;

    // w asks for a name; typing goes to the prompt, not to a command.
    prefix(&mut app);
    typed(&mut app, "t");
    typed(&mut app, "apx");
    key(&mut app, KeyCode::Backspace, KeyModifiers::NONE);
    typed(&mut app, "i");
    let drawn = rows(&mut app);
    assert_eq!(rows_with(&drawn, "New agent").len(), 1, "{drawn:?}");
    assert_eq!(rows_with(&drawn, "api\u{258f}").len(), 1, "{drawn:?}");
    assert_eq!(multiplexer::roots(app.world_mut()).len(), 1, "not made yet");
    key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
    let api = roster::resolve(app.world_mut(), Some(2))?;
    assert_eq!(roster::selected(app.world()), Some(api), "made and shown");
    assert_eq!(mode(&app), None);

    // r renames the agent on screen.
    prefix(&mut app);
    typed(&mut app, "r");
    typed(&mut app, "billing");
    key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
    let named = app.world().get::<Name>(api).map(Name::to_string);
    assert_eq!(named.as_deref(), Some("billing"));

    // T lists the agents as /agents does; the one on screen is selected,
    // and Enter shows the one moved to.
    prefix(&mut app);
    typed(&mut app, "T");
    let drawn = rows(&mut app);
    for agent in ["1:main ", "2:billing "] {
        assert_eq!(rows_with(&drawn, agent).len(), 2, "{drawn:?}");
    }
    key(&mut app, KeyCode::Up, KeyModifiers::NONE);
    key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
    app.update();
    assert_eq!(roster::selected(app.world()), Some(main));

    // Tab and Shift+Tab move between the agent and its sub-agents: a
    // sub-agent is on screen and the bar still shows agents.
    let spec = AgentSpec {
        name: "reviewer".into(),
        ..Default::default()
    };
    let child = spawn(app.world_mut(), Origin::ChildOf(main), spec).map_err(|e| e.to_string())?;
    prefix(&mut app);
    key(&mut app, KeyCode::Tab, KeyModifiers::NONE);
    assert_eq!(app.world().resource::<ShownAgent>().0, Some(child));
    assert_eq!(roster::selected(app.world()), Some(main));
    prefix(&mut app);
    key(&mut app, KeyCode::BackTab, KeyModifiers::SHIFT);
    assert_eq!(app.world().resource::<ShownAgent>().0, Some(main));

    // x closes the agent on screen, and nothing asks first.
    prefix(&mut app);
    typed(&mut app, "]");
    assert_eq!(roster::selected(app.world()), Some(api));
    prefix(&mut app);
    typed(&mut app, "x");
    assert_eq!(mode(&app), None);
    assert_eq!(multiplexer::roots(app.world_mut()).len(), 1);
    assert_eq!(roster::selected(app.world()), Some(main));
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(bar.contains("Closed agent 2"), "{bar:?}");
    // The last agent is not closed.
    prefix(&mut app);
    typed(&mut app, "x");
    assert_eq!(mode(&app), None);
    assert_eq!(multiplexer::roots(app.world_mut()).len(), 1);
    Ok(())
}

#[test]
fn a_corner_too_tall_for_the_screen_keeps_the_selected_row_and_marks_the_rest() {
    let mut app = screen(72, 12);
    prefix(&mut app);
    let drawn = rows(&mut app);
    assert_eq!(rows_with(&drawn, "\u{25bc}").len(), 1, "{drawn:?}");
    assert!(rows_with(&drawn, "\u{25b2}").is_empty(), "{drawn:?}");
    assert_eq!(rows_with(&drawn, "previous agent").len(), 1, "{drawn:?}");
    key(&mut app, KeyCode::End, KeyModifiers::NONE);
    let drawn = rows(&mut app);
    assert_eq!(rows_with(&drawn, "\u{25b2}").len(), 1, "{drawn:?}");
    assert_eq!(rows_with(&drawn, "reload rig").len(), 1, "{drawn:?}");
    // The same rule without a screen: every height keeps the selected row.
    let lines: Vec<_> = (0..30)
        .map(|n| (format!("row {n}"), menu::Look::Hint))
        .collect();
    for height in 1..12 {
        for selected in [1, 15, 29] {
            let fitted = menu::fit(lines.clone(), Some(selected), height);
            assert!(fitted.len() <= height, "{height}: {fitted:?}");
            let wanted = format!("row {selected}");
            assert!(
                fitted.iter().any(|(text, _)| *text == wanted),
                "{height} {selected}"
            );
        }
    }
}

#[test]
fn every_action_alone_is_a_word_of_the_command() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    // The table has no key or word twice.
    for (at, action) in menu::ACTIONS.iter().enumerate() {
        for other in menu::ACTIONS.iter().skip(at + 1) {
            assert_ne!(action.id, other.id);
            assert_ne!(action.key, other.key);
        }
        assert!(menu::usage().contains(action.id), "{}", action.id);
    }
    // A word that moves the view moves it, with no terminal view at all.
    run_chosen(main, "agent next").apply(world);
    assert_eq!(roster::selected(world), Some(api));
    run_chosen(main, "agent last").apply(world);
    app.update();
    let world = app.world_mut();
    run_chosen(main, "agent prev").apply(world);
    assert_eq!(roster::selected(world), Some(main));
    run_chosen(main, "agent close").apply(world);
    assert_eq!(multiplexer::roots(world).len(), 1);
    assert_eq!(roster::selected(world), Some(api));
    Ok(())
}

#[test]
fn the_command_prefix_is_one_key_and_a_sequence_is_refused() {
    let started = |prefix: &str| {
        let (mut app, _) = app_on(&MemoryStore::default());
        let settings = Settings::from_toml(&format!("[multiplexer]\nprefix = '{prefix}'"));
        app.insert_resource(settings).add_plugins((
            AgentPlugin,
            CommandPlugin,
            rig_tui::TuiPlugin,
            MultiplexerPlugin,
        ));
        install_bar(&mut app);
        let world = app.world_mut();
        let said: Vec<String> = world
            .resource_mut::<Messages<Notice>>()
            .drain()
            .map(|notice| notice.text)
            .collect();
        (
            world.resource::<rig_tui::CommandPrefix>().0,
            said.join("\n"),
        )
    };
    let (prefix, _) = started("shift+tab");
    assert!(prefix.is_some() && prefix == "shift+tab".parse().ok());
    let (prefix, said) = started("ctrl+x ctrl+e");
    assert_eq!(prefix, None);
    assert!(said.contains("multiplexer.prefix"), "{said}");
}

#[test]
fn the_prefix_routes_each_shortcut_to_its_action() {
    use crate::multiplexer::menu::{Asks, Does, named};

    assert_eq!(multiplexer::Keys::default().close, "f9");
    for (id, key, action) in [
        ("prev", "[", Does::Agent { forward: false }),
        ("last", "backspace", Does::Last),
        ("attention", "a", Does::Attention),
        ("send", "s", Does::Ask(Asks::Send)),
        ("ws-prev", "{", Does::Command("workspace prev")),
        ("ws-next", "}", Does::Command("workspace next")),
        ("agents", "A", Does::Command("agents --all")),
        ("model", "m", Does::Command("model")),
        ("reload", "R", Does::Command("reload")),
    ] {
        assert_eq!(
            named(id).map(|a| (a.key, a.does)),
            Some((key, action)),
            "{id}"
        );
    }
}
