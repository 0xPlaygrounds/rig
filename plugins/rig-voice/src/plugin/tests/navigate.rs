use super::*;
use crate::menu::{self, Menu, Mode};
use crate::workspaces::{self, Unseen};
use rig_harness::rig_ecs::commands::run_chosen;
use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use rig_tui::ratatui::style::Modifier;
use rig_tui::{KeyInput, PendingInput};

fn labels(tabs: &[workspaces::Tab]) -> Vec<(&str, bool)> {
    tabs.iter()
        .map(|tab| (tab.label.as_str(), tab.current))
        .collect()
}

#[test]
fn the_view_returns_to_the_last_workspace_and_goes_where_it_is_needed() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let docs = create(world, "docs", 3)?;
    app.update();
    let world = app.world_mut();
    assert!(workspaces::last(world).is_err(), "nowhere was shown before");
    assert!(
        workspaces::attention(world).is_err(),
        "nobody needs anything"
    );

    workspaces::select(world, 3);
    app.update();
    assert_eq!(workspaces::last(app.world_mut())?, main);
    app.update();
    assert_eq!(workspaces::last(app.world_mut())?, docs);
    app.update();

    // A workspace that finishes off screen is marked until it is looked at.
    tools::call(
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
    let bar = workspaces::bar(world);
    assert!(bar.contains("2:api*") && bar.contains("[3:docs]"), "{bar}");

    // A question comes before a finished turn.
    let ask = world.spawn((Ask::yes_no("deploy?"), ForAgent(main))).id();
    assert_eq!(workspaces::attention(world)?, main);
    world.despawn(ask);
    app.update();
    assert_eq!(workspaces::attention(app.world_mut())?, api);
    app.update();
    let world = app.world_mut();
    assert!(world.get::<Unseen>(api).is_none(), "seen once shown");
    assert!(!workspaces::bar(world).contains('*'));
    assert!(workspaces::attention(world).is_err());

    // A closed workspace is not returned to.
    workspaces::select(world, 3);
    app.update();
    let closed = tools::call(app.world_mut(), "close_agent", &json!({"agent": 2}));
    assert!(closed.starts_with("Closed"), "{closed}");
    assert!(workspaces::last(app.world_mut()).is_err());
    assert_eq!(roster::selected(app.world()), Some(docs));
    Ok(())
}

#[test]
fn the_agents_of_a_workspace_are_its_tabs() -> Result<(), String> {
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

    // A workspace with no sub-agent has no tabs to move between: the bar
    // shows it alone.
    assert!(workspaces::cycle_tab(world, true).is_err());
    assert_eq!(labels(&workspaces::bar_now(world).tabs), [("1:main", true)]);

    // Each parent before the agents it spawned, in the order it spawned them.
    workspaces::select(world, 2);
    assert_eq!(workspaces::tree(world, api), [api, lint, deep, test]);
    for expected in [lint, deep, test, api] {
        assert_eq!(workspaces::cycle_tab(world, true)?, expected);
        assert_eq!(world.resource::<ShownAgent>().0, Some(expected));
        assert_eq!(roster::selected(world), Some(api), "the workspace stays");
    }
    assert_eq!(workspaces::cycle_tab(world, false)?, test);

    // The bar shows the workspace, the agent on screen and who asks; the
    // idle rest is counted, and the other workspace is on the right.
    let ask = world.spawn((Ask::yes_no("ship?"), ForAgent(deep))).id();
    let bar = workspaces::bar_now(world);
    let shown = labels(&bar.tabs);
    assert_eq!(shown.first(), Some(&("2:api", false)));
    assert!(shown.iter().any(|(label, _)| label.starts_with("deep?q")));
    assert!(shown.contains(&("test", true)), "{shown:?}");
    assert_eq!(shown.last(), Some(&("+1 idle", false)));
    assert_eq!(bar.others, ("1:main".to_owned(), "1".to_owned()));
    world.despawn(ask);
    assert_eq!(roster::selected(world), Some(api));
    assert_ne!(roster::selected(world), Some(main));
    Ok(())
}

#[test]
fn the_command_sends_to_a_numbered_workspace_without_moving_the_view() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    run_chosen(main, "orchestrator send 2 check   the build").apply(world);
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
    });
    let world = app.world_mut();
    let said = tools::conversation(world, api);
    let first = said.first().map(|(_, text)| text.as_str());
    assert_eq!(first, Some("check   the build"), "{said:?}");
    assert_eq!(roster::selected(world), Some(main));
    assert!(tools::conversation(world, main).is_empty());

    // A number that is not a live workspace sends nothing anywhere.
    run_chosen(main, "orchestrator send 9 hello").apply(world);
    app.update();
    assert_eq!(tools::conversation(app.world_mut(), api).len(), 2);
    Ok(())
}

/// The terminal view with the workspace controls, drawn to a test screen.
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
        .init_resource::<Live>()
        .init_resource::<VoiceLog>()
        .init_resource::<workspaces::Keys>();
    roster::install(&mut app);
    workspaces::install(&mut app);
    workspaces::install_bar(&mut app);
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
fn the_bar_is_always_the_last_row_under_the_input() -> Result<(), String> {
    let mut app = screen(72, 20);
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    // One workspace and nobody else: the bar is there all the same, and the
    // input's hints say which key lists the commands.
    assert_eq!(rows_with(&drawn, "1:main"), [last], "{drawn:?}");
    assert_eq!(rows_with(&drawn, "Ctrl+B commands").len(), 1, "{drawn:?}");

    let api = create(app.world_mut(), "api", 2)?;
    let drawn = rows(&mut app);
    // The workspace on screen on the left, the other after the rule.
    let bar = drawn.last().cloned().unwrap_or_default();
    let (left, right) = bar.split_once('\u{2502}').unwrap_or_default();
    assert!(
        left.contains("1:main") && right.contains("2:api"),
        "{bar:?}"
    );
    assert_eq!(
        rows_with(&drawn, "2:api"),
        [last],
        "nothing of it in the status line"
    );

    // A sub-agent on screen is a tab of the same row, after its workspace.
    let spec = AgentSpec {
        name: "reviewer".into(),
        ..Default::default()
    };
    let child = spawn(app.world_mut(), Origin::ChildOf(api), spec).map_err(|e| e.to_string())?;
    workspaces::select(app.world_mut(), 2);
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(child);
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    let (left, right) = bar.split_once('\u{2502}').unwrap_or_default();
    let (workspace, tab) = (left.find("2:api"), left.find("reviewer"));
    assert!(workspace.zip(tab).is_some_and(|(w, t)| w < t), "{bar:?}");
    assert!(right.contains("1:main"), "{bar:?}");
    assert_eq!(rows_with(&drawn, "reviewer"), [last], "{drawn:?}");
    // The tab on screen is the reversed one.
    let (reversed, plain) = (
        style_at(&app, last, "reviewer"),
        style_at(&app, last, "2:api"),
    );
    assert!(reversed.contains(Modifier::REVERSED) && !plain.contains(Modifier::REVERSED));
    Ok(())
}

#[test]
fn a_narrow_bar_keeps_the_workspace_on_screen_and_shortens_the_rest() -> Result<(), String> {
    let mut app = screen(40, 20);
    for number in 2..=9 {
        create(app.world_mut(), &format!("workspace-{number}"), number)?;
    }
    for number in [1, 5, 9] {
        workspaces::select(app.world_mut(), number);
        let drawn = rows(&mut app);
        let bar = drawn.last().cloned().unwrap_or_default();
        let current = match number {
            1 => "1:main".to_owned(),
            _ => format!("{number}:workspace-{number}"),
        };
        let (left, right) = bar.split_once('\u{2502}').unwrap_or_default();
        assert!(left.contains(&current), "{number}: {bar:?}");
        // The others by number alone: their names do not fit.
        let others: Vec<String> = (1..=9)
            .filter(|n| *n != number)
            .map(|n| n.to_string())
            .collect();
        assert_eq!(
            right.split_whitespace().collect::<Vec<_>>(),
            others,
            "{bar:?}"
        );
    }
    // Sub-agents that ask do not fit either: the row keeps those around the
    // one on screen and marks the cut.
    let top = roster::resolve(app.world_mut(), Some(9))?;
    let mut asking = Vec::new();
    for n in 0..8 {
        let spec = AgentSpec {
            name: format!("helper-{n}"),
            ..Default::default()
        };
        let child =
            spawn(app.world_mut(), Origin::ChildOf(top), spec).map_err(|e| e.to_string())?;
        app.world_mut().spawn((Ask::yes_no("ok?"), ForAgent(child)));
        asking.push(child);
    }
    app.world_mut().resource_mut::<ShownAgent>().0 = asking.last().copied();
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(
        bar.contains("helper-7") && bar.contains('\u{2039}'),
        "{bar:?}"
    );
    Ok(())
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
    // A question of the workspace on screen needs no notification.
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
    for heading in ["Commands", "Agents", "Workspaces", "Session"] {
        assert!(
            !rows_with(&drawn, heading).is_empty(),
            "{heading}: {drawn:?}"
        );
    }
    // In the bottom right corner: its rows end at the right edge, and the
    // last of them is the row over the input.
    let listed = rows_with(&drawn, "new workspace");
    let row = listed
        .first()
        .and_then(|at| drawn.get(*at))
        .cloned()
        .unwrap_or_default();
    assert!(row.trim_end().ends_with("w  new workspace"), "{row:?}");
    assert!(
        row.find("new workspace").is_some_and(|at| at > 36),
        "{row:?}"
    );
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
    assert!(style_at(&app, at("next workspace"), "next workspace").contains(Modifier::DIM));
    assert!(!style_at(&app, at("new workspace"), "new workspace").contains(Modifier::DIM));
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
    typed(&mut app, "}");
    assert_eq!(mode(&app), None);
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(bar.contains("There is only one workspace"), "{bar:?}");
    // Any key takes the word away, and still does what it does.
    typed(&mut app, "h");
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(!bar.contains("only one workspace"), "{bar:?}");
}

#[test]
fn the_corner_asks_for_a_name_a_choice_and_a_yes() -> Result<(), String> {
    let mut app = screen(90, 30);
    let main = roster::resolve(app.world_mut(), Some(1))?;

    // w asks for a name; typing goes to the prompt, not to a command.
    prefix(&mut app);
    typed(&mut app, "w");
    typed(&mut app, "apx");
    key(&mut app, KeyCode::Backspace, KeyModifiers::NONE);
    typed(&mut app, "i");
    let drawn = rows(&mut app);
    assert_eq!(rows_with(&drawn, "New workspace").len(), 1, "{drawn:?}");
    assert_eq!(rows_with(&drawn, "api\u{258f}").len(), 1, "{drawn:?}");
    assert_eq!(workspaces::roots(app.world_mut()).len(), 1, "not made yet");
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

    // W lists the workspaces; the one on screen is selected, and Enter
    // shows the one moved to.
    prefix(&mut app);
    typed(&mut app, "W");
    let drawn = rows(&mut app);
    assert_eq!(
        rows_with(&drawn, "\u{203a} 2:billing").len(),
        1,
        "{drawn:?}"
    );
    assert_eq!(rows_with(&drawn, "  1:main").len(), 1, "{drawn:?}");
    key(&mut app, KeyCode::Up, KeyModifiers::NONE);
    key(&mut app, KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(roster::selected(app.world()), Some(main));

    // x asks before it closes; n keeps the workspace.
    prefix(&mut app);
    typed(&mut app, "}");
    assert_eq!(roster::selected(app.world()), Some(api));
    prefix(&mut app);
    typed(&mut app, "x");
    let drawn = rows(&mut app);
    assert_eq!(
        rows_with(&drawn, "Close workspace 2 (billing)?").len(),
        1,
        "{drawn:?}"
    );
    typed(&mut app, "n");
    assert_eq!(workspaces::roots(app.world_mut()).len(), 2);
    prefix(&mut app);
    typed(&mut app, "xy");
    assert_eq!(workspaces::roots(app.world_mut()).len(), 1);
    assert_eq!(roster::selected(app.world()), Some(main));
    let drawn = rows(&mut app);
    let bar = drawn.last().cloned().unwrap_or_default();
    assert!(bar.contains("Closed agent 2"), "{bar:?}");
    // The last workspace is not closed.
    prefix(&mut app);
    typed(&mut app, "x");
    assert_eq!(mode(&app), None);
    assert_eq!(workspaces::roots(app.world_mut()).len(), 1);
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
        .map(|n| (format!("row {n}"), menu::Look::Plain))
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
    run_chosen(main, "orchestrator next").apply(world);
    assert_eq!(roster::selected(world), Some(api));
    run_chosen(main, "orchestrator last").apply(world);
    app.update();
    let world = app.world_mut();
    run_chosen(main, "orchestrator prev").apply(world);
    assert_eq!(roster::selected(world), Some(main));
    // One that asks first has nowhere to ask here: nothing happens.
    run_chosen(main, "orchestrator close").apply(world);
    assert_eq!(workspaces::roots(world).len(), 2);
    Ok(())
}
