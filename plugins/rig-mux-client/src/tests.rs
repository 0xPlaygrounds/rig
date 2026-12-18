use super::*;
use rig_harness::rig_core::message::Message;
use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent};
use rig_tui::{KeyInput, PendingInput, TuiTestScreen};

fn model(name: &str) -> Tab {
    let route = Route {
        name: name.into(),
        environment: name.into(),
        directory: "/workspace".into(),
        launcher: String::new(),
        remote: None,
    };
    let mut tab = Tab::empty(route);
    tab.state.shown = Some("same-id".into());
    tab.state.agents.push(rig_mux::wire::AgentState {
        id: "same-id".into(),
        name: "main".into(),
        model: None,
        parent: None,
        revision: 1,
        len: 1,
        busy: true,
        calls: Vec::new(),
        partial: None,
    });
    let text = (1..=18)
        .map(|i| {
            if i == 12 {
                format!("distinct {name}")
            } else {
                format!("shared line {i}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    tab.history.insert(
        "same-id".into(),
        History {
            revision: 1,
            start: 0,
            entries: vec![Entry::new(Message::user(text))],
            dirty: true,
        },
    );
    tab
}

fn press(app: &mut App, keys: impl IntoIterator<Item = KeyCode>) {
    app.world_mut().resource_mut::<PendingInput>().0.extend(
        keys.into_iter()
            .map(|key| KeyInput::Event(Event::Key(KeyEvent::from(key)))),
    );
    app.update();
}

#[test]
fn switching_cached_sessions_in_a_key_burst_needs_no_owner() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    app.world_mut().resource_mut::<Workspace>().tabs = vec![model("left"), model("east")];
    app.update();
    let screen = |app: &App| app.world().resource::<TuiTestScreen>().rows().join("\n");
    assert!(screen(&app).contains("distinct left"));
    press(
        &mut app,
        [KeyCode::Char('a'), KeyCode::F(7), KeyCode::Char('b')],
    );
    assert!(screen(&app).contains("distinct east"));
    assert_eq!(capture(app.world_mut()).draft, "b");
    press(&mut app, [KeyCode::F(6)]);
    assert_eq!(capture(app.world_mut()).draft, "a");
    assert!(!screen(&app).contains("distinct east"));
    assert!(!app.is_plugin_added::<AgentPlugin>());
}

#[test]
fn a_submit_then_switch_stays_addressed_and_a_lost_receipt_is_queried_not_resent() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut first = model("left");
    let mut second = model("east");
    let (left, _left_events, requests) = link::channels();
    let (east, _east_events, other) = link::channels();
    let runtime = Uuid::new_v4();
    first.link = Some(left);
    first.runtime = Some(runtime);
    second.link = Some(east);
    second.runtime = Some(Uuid::new_v4());
    app.world_mut().resource_mut::<Workspace>().tabs = vec![first, second];
    app.update();
    press(
        &mut app,
        [
            KeyCode::Char('x'),
            KeyCode::Enter,
            KeyCode::F(7),
            KeyCode::Char('y'),
        ],
    );
    assert!(other.is_empty());
    assert!(
        !app.world()
            .resource::<rig_tui::PromptHistory>()
            .entries
            .iter()
            .any(|s| s == "x")
    );
    let sent = requests.try_recv();
    assert!(
        matches!(&sent,Ok(Request::Act{runtime:target,intent:Intent::Submit{text,..},..}) if *target==runtime && text=="x")
    );
    assert!(requests.is_empty());
    let Ok(Request::Act { id, .. }) = sent else {
        return;
    };
    let (next, events, reconnected) = link::channels();
    if let Some(tab) = app.world_mut().resource_mut::<Workspace>().tabs.first_mut() {
        tab.link = Some(next);
    }
    assert!(
        events
            .try_send(link::Event::Update(Record::Welcome {
                version: 1,
                session: "id".into(),
                runtime: Uuid::new_v4(),
                capabilities: vec!["receipts".into()]
            }))
            .is_ok()
    );
    app.update();
    assert!(matches!(reconnected.try_recv(),Ok(Request::Status(found)) if found==id));
    assert!(reconnected.is_empty());
    assert_eq!(capture(app.world_mut()).draft, "y");
}

#[test]
fn cycling_away_from_a_question_cannot_send_an_answer_to_another_agent() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut first = model("left");
    let mut second = model("east");
    let (left, _left_events, requests) = link::channels();
    let (east, _east_events, other) = link::channels();
    first.link = Some(left);
    first.runtime = Some(Uuid::new_v4());
    second.link = Some(east);
    second.runtime = Some(Uuid::new_v4());
    let token = Uuid::new_v4();
    first.state.choices.push(rig_mux::wire::ChoiceList {
        token,
        title: "Review".into(),
        body: String::new(),
        items: vec![],
        selected: 0,
        multiple: false,
        open_all: false,
        free_text: true,
        secret: true,
        ..Default::default()
    });
    app.world_mut().resource_mut::<Workspace>().tabs = vec![first, second];
    app.update();
    press(
        &mut app,
        [KeyCode::Char('x'), KeyCode::F(7), KeyCode::Char('b')],
    );
    assert_eq!(capture(app.world_mut()).draft, "b");
    assert!(requests.is_empty() && other.is_empty());
    press(
        &mut app,
        [KeyCode::F(6), KeyCode::Char('y'), KeyCode::Enter],
    );
    assert!(
        matches!(requests.try_recv(),Ok(Request::Act{intent:Intent::Pick{token:t,answer:Some((_,Some(value)))},..}) if t==token && value=="y")
    );
    assert!(other.is_empty());
}

#[test]
fn a_saved_window_is_refetched_once_per_revision_and_stale_pages_are_ignored() {
    let mut tab = model("local");
    let (link, events, requests) = link::channels();
    tab.link = Some(link);
    let id = "same-id";
    tab.windows.insert(id.into(), PAGE);
    let page = |revision, requested| {
        let start = if requested { PAGE } else { WINDOW };
        let entries = vec![Entry::new(Message::user(format!("page {revision}")))];
        link::Event::Update(Record::History {
            agent: id.into(),
            revision,
            start,
            entries,
            requested,
        })
    };
    let wake = Wake::default();
    for revision in [2, 3] {
        for _ in 0..2 {
            assert!(events.try_send(page(revision, false)).is_ok());
        }
        tab.receive(&wake);
        assert!(
            matches!(requests.try_recv(), Ok(Request::Older{from: Some(PAGE),before, revision:r,..}) if r==revision && before==PAGE+WINDOW)
        );
        assert!(requests.is_empty());
    }
    for revision in [2, 3, 3, 2] {
        assert!(events.try_send(page(revision, true)).is_ok());
    }
    tab.receive(&wake);
    assert!(tab.fetching.is_empty());
    assert!(
        tab.history
            .get(id)
            .is_some_and(|h| h.start == PAGE && h.revision == 3 && h.entries.len() == 1)
    );
}

#[test]
fn an_offline_submit_and_switch_in_one_burst_preserves_the_outgoing_draft() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    app.world_mut().resource_mut::<Workspace>().tabs = vec![model("left"), model("east")];
    app.update();
    press(
        &mut app,
        [
            KeyCode::Char('a'),
            KeyCode::Enter,
            KeyCode::F(7),
            KeyCode::Char('b'),
        ],
    );
    assert_eq!(capture(app.world_mut()).draft, "b");
    press(&mut app, [KeyCode::F(6)]);
    assert_eq!(capture(app.world_mut()).draft, "a");
}

#[test]
fn bound_commands_use_the_owners_delivery_path() {
    use rig_tui::crossterm::event::KeyModifiers;
    use rig_tui::{AppKeyBindingsExt, KeyBinding, KeyPress, run_command};
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.add_key_binding(
        KeyBinding::new(KeyPress::alt('k'), "Compact"),
        run_command("compact"),
    );
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut tab = model("local");
    let (link, _events, requests) = link::channels();
    tab.link = Some(link);
    tab.runtime = Some(Uuid::new_v4());
    tab.state
        .commands
        .push(("/compact".into(), "Compact".into(), false));
    app.world_mut().resource_mut::<Workspace>().tabs.push(tab);
    app.update();
    app.world_mut()
        .resource_mut::<PendingInput>()
        .0
        .push(KeyInput::Event(Event::Key(KeyEvent::new(
            KeyCode::Char('k'),
            KeyModifiers::ALT,
        ))));
    app.update();
    assert!(
        matches!(requests.try_recv(), Ok(Request::Act{intent:Intent::Command{line,agent},..}) if line=="compact" && agent=="same-id")
    );
    assert!(requests.is_empty());
}

#[test]
fn retrying_a_disconnected_command_does_not_turn_it_into_a_prompt() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    app.world_mut()
        .resource_mut::<Workspace>()
        .tabs
        .push(model("local"));
    app.update();
    press(
        &mut app,
        "/reload".chars().map(KeyCode::Char).chain([KeyCode::Enter]),
    );
    assert_eq!(capture(app.world_mut()).draft, "/reload");
    let (link, _events, requests) = link::channels();
    if let Some(tab) = app.world_mut().resource_mut::<Workspace>().current() {
        tab.link = Some(link);
        tab.runtime = Some(Uuid::new_v4());
    }
    press(&mut app, [KeyCode::Enter]);
    assert!(
        matches!(requests.try_recv(), Ok(Request::Act{intent:Intent::Submit{text,literal:false,..},..}) if text=="/reload")
    );
}

#[test]
fn paste_immediately_after_switch_uses_the_destination_policy() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut remote = model("east");
    remote.route.remote = Some(link::Remote {
        ssh: "east".into(),
        environment: "east".into(),
        directory: "/project".into(),
        launcher: "/bin/rig".into(),
        home: "/home/test".into(),
        source: None,
    });
    app.world_mut().resource_mut::<Workspace>().tabs = vec![model("local"), remote];
    app.update();
    let path = std::env::temp_dir().join(format!("rig-mux-{}.png", Uuid::new_v4()));
    assert!(std::fs::write(&path, b"png").is_ok());
    let text = path.to_string_lossy().into_owned();
    app.world_mut().resource_mut::<PendingInput>().0.extend([
        KeyInput::Event(Event::Key(KeyEvent::from(KeyCode::F(7)))),
        KeyInput::Event(Event::Paste(text.clone())),
    ]);
    app.update();
    std::fs::remove_file(path).ok();
    assert_eq!(capture(app.world_mut()).draft, text);
}

fn editing_answer() -> (
    App,
    Uuid,
    crossbeam_channel::Sender<link::Event>,
    crossbeam_channel::Receiver<Request>,
) {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut tab = model("local");
    let (link, events, requests) = link::channels();
    tab.history.clear();
    tab.link = Some(link);
    tab.runtime = Some(Uuid::new_v4());
    app.world_mut().resource_mut::<Workspace>().tabs.push(tab);
    app.update();
    press(&mut app, [KeyCode::Char('x')]);
    let token = Uuid::new_v4();
    if let Some(tab) = app.world_mut().resource_mut::<Workspace>().current() {
        tab.state.choices.push(rig_mux::wire::ChoiceList {
            token,
            title: "Title?".into(),
            free_text: true,
            question: Some(rig_mux::wire::Question {
                initial: Some("suggestion".into()),
                multiline: true,
                inline: false,
            }),
            ..Default::default()
        });
        tab.changed = true;
    }
    app.update();
    assert_eq!(capture(app.world_mut()).draft, "x");
    assert_eq!(app.world_mut().query::<&Ask>().iter(app.world()).count(), 0);
    (app, token, events, requests)
}

#[test]
fn enter_for_a_withdrawn_question_cannot_submit_its_answer_or_the_draft() {
    let (mut app, _, _events, requests) = editing_answer();
    if let Some(tab) = app.world_mut().resource_mut::<Workspace>().current() {
        tab.state.choices.clear();
        tab.changed = true;
    }
    press(&mut app, [KeyCode::Enter]);
    assert!(requests.is_empty());
    assert_eq!(capture(app.world_mut()).draft, "x");
}

#[test]
fn an_attached_question_uses_the_real_answer_editor_even_when_history_arrives_late() {
    let (mut app, token, events, requests) = editing_answer();
    assert!(
        events
            .try_send(link::Event::Update(Record::History {
                agent: "same-id".into(),
                revision: 1,
                start: 0,
                requested: false,
                entries: vec![Entry::new(Message::user("earlier"))]
            }))
            .is_ok()
    );
    press(&mut app, [KeyCode::Char('!'), KeyCode::Enter]);
    assert!(
        matches!(requests.try_recv(), Ok(Request::Act{intent:Intent::Pick{token:t,answer:Some((_,Some(text)))},..}) if t==token && text=="suggestion!")
    );
    assert_eq!(capture(app.world_mut()).draft, "x");
}

#[test]
fn displaying_a_multiple_choice_never_writes_the_initial_ticks_back() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut tab = model("left");
    let (link, _events, requests) = link::channels();
    tab.link = Some(link);
    tab.runtime = Some(Uuid::new_v4());
    tab.state.choices.push(rig_mux::wire::ChoiceList {
        token: Uuid::new_v4(),
        title: "Visibility".into(),
        multiple: true,
        enter_ticks: true,
        items: vec![rig_mux::wire::Item {
            label: "Status".into(),
            detail: None,
            more: None,
            checked: true,
            parent: None,
        }],
        ..Default::default()
    });
    app.world_mut().resource_mut::<Workspace>().tabs = vec![tab, model("right")];
    app.update();
    press(&mut app, [KeyCode::F(7)]);
    press(&mut app, [KeyCode::F(6)]);
    assert!(requests.try_iter().all(|request| !matches!(
        request,
        Request::Look {
            ticked: Some(_),
            ..
        }
    )));
    press(&mut app, [KeyCode::Enter, KeyCode::Esc]);
    let mut edits = requests
        .try_iter()
        .filter(|request| !matches!(request, Request::Look { ticked: None, .. }));
    assert!(matches!(edits.next(),Some(Request::Look{ticked:Some(ticks),..}) if ticks.is_empty()));
    assert!(matches!(
        edits.next(),
        Some(Request::Act {
            intent: Intent::Pick { answer: None, .. },
            ..
        })
    ));
    assert!(edits.next().is_none());
}

#[test]
fn withdrawing_a_secret_overlay_cannot_retarget_a_paste_and_enter() {
    let mut app = App::new();
    app.init_resource::<Wake>();
    configure(&mut app, false);
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(TuiTestScreen::new(90, 25));
    let mut tab = model("local");
    let (link, _events, requests) = link::channels();
    tab.link = Some(link);
    tab.runtime = Some(Uuid::new_v4());
    app.world_mut().resource_mut::<Workspace>().tabs.push(tab);
    app.update();
    press(&mut app, [KeyCode::Char('x')]);
    if let Some(tab) = app.world_mut().resource_mut::<Workspace>().current() {
        tab.state.choices.push(rig_mux::wire::ChoiceList {
            token: Uuid::new_v4(),
            title: "Hidden".into(),
            free_text: true,
            secret: true,
            ..Default::default()
        });
        tab.changed = true;
    }
    app.update();
    if let Some(tab) = app.world_mut().resource_mut::<Workspace>().current() {
        tab.state.choices.clear();
        tab.changed = true;
    }
    app.world_mut().resource_mut::<PendingInput>().0.extend([
        KeyInput::Event(Event::Paste("dummy".into())),
        KeyInput::Event(Event::Key(KeyCode::Enter.into())),
    ]);
    app.update();
    assert!(requests.is_empty());
    assert_eq!(capture(app.world_mut()).draft, "x");
    assert!(
        !app.world()
            .resource::<rig_tui::PromptHistory>()
            .entries
            .iter()
            .any(|line| line.contains("dummy"))
    );
    press(&mut app, [KeyCode::Char('y')]);
    assert_eq!(capture(app.world_mut()).draft, "xy");
}
