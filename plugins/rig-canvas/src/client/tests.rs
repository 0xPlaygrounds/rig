//! Contract tests for the client core: addressing, revisions, outcomes, panes, keys.

#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use std::path::PathBuf;

use rig_session_protocol::{Agent, Block, Command, CommandArgs, Item, Op, Role, State};

use super::draft::{DraftError, Recipient};
use super::link::{Event, FakeLink, Outcome, SessionInfo};
use super::ops::{Action, CATALOG, KeySeq, Keyed};
use super::panes::{Axis, Buffer, Dir, Panes};
use super::{Client, CommandLine, Mode, SendError};

fn info(id: &str) -> SessionInfo {
    SessionInfo {
        id: id.to_owned(),
        label: format!("{id}-label"),
        project: PathBuf::from("/p"),
        host: "local".to_owned(),
        attachable: true,
    }
}

fn agent(id: &str, name: &str, main: bool) -> Agent {
    Agent {
        id: id.to_owned(),
        name: name.to_owned(),
        parent: None,
        main,
        working: false,
        turn: Some(format!("{id}-turn")),
        model: None,
        queued: Vec::new(),
        items: vec![Item {
            id: format!("{id}-i1"),
            role: Role::Assistant,
            author: None,
            made: 0,
            blocks: vec![Block::Text {
                text: format!("hello from {name}"),
            }],
            stopped: false,
            truncated: false,
        }],
        earlier: 0,
        live: None,
    }
}

fn state(agents: Vec<Agent>) -> State {
    State {
        agents,
        agents_omitted: 0,
        operations: Vec::new(),
        commands: vec![Command {
            name: "model".to_owned(),
            help: "Choose a model".to_owned(),
            args: CommandArgs::Text,
        }],
        pickers: Vec::new(),
        notices: Vec::new(),
    }
}

/// A client attached to `ids`, each welcomed and given a main agent `main`
/// and a `reviewer`.
fn attached(ids: &[&str]) -> (Client, Vec<FakeLink>) {
    let mut client = Client::default();
    let mut links = Vec::new();
    for id in ids {
        let link = FakeLink::default();
        link.push(Event::Welcome {
            session: (*id).to_owned(),
            incarnation: "inc1".to_owned(),
        });
        link.push(Event::State {
            incarnation: "inc1".to_owned(),
            seq: 1,
            state: state(vec![
                agent("main", "main", true),
                agent("rev", "reviewer", false),
            ]),
        });
        client.attach(info(id), Box::new(link.clone()));
        links.push(link);
    }
    assert!(client.poll());
    (client, links)
}

#[test]
fn draft_goes_to_its_recipient_not_the_focused_pane() {
    let (mut client, links) = attached(&["a", "b"]);
    assert!(client.switch_session("a"));
    let id = client.draft_for_focus().expect("draft");
    let rev = client
        .drafts
        .set_text(id, 0, "/model is literal")
        .expect("edit");
    client.cycle_session(1);
    assert_eq!(client.active().map(|s| s.info.id.as_str()), Some("b"));
    client.send_draft(id, rev).expect("sent");
    assert!(links[1].sent().is_empty(), "focused session got nothing");
    let sent = links[0].sent();
    assert_eq!(sent.len(), 1);
    assert!(matches!(
        &sent[0].1,
        Op::Message { agent, text, literal: true, .. } if agent == "main" && text == "/model is literal"
    ));
    assert!(client.drafts.get(id).is_none(), "sent draft is consumed");
}

#[test]
fn stale_edit_is_refused_and_keeps_newer_text() {
    let mut drafts = super::draft::Drafts::default();
    let id = drafts.create(
        Recipient {
            session: "s".into(),
            agent: "a".into(),
        },
        None,
    );
    let r1 = drafts.set_text(id, 0, "fix the cache").expect("edit");
    let r2 = drafts
        .set_text(id, r1, "fix the texture cache")
        .expect("keyboard");
    let late = drafts.set_text(id, r1, "late speech");
    assert_eq!(
        late,
        Err(DraftError::Stale {
            expected: r1,
            actual: r2
        })
    );
    assert_eq!(
        drafts.get(id).map(|d| d.text.as_str()),
        Some("fix the texture cache")
    );
}

#[test]
fn stale_connection_sends_nothing_and_keeps_the_draft() {
    let (mut client, links) = attached(&["a"]);
    links[0].push(Event::Stale {
        reason: "gone".into(),
    });
    client.poll();
    let id = client.draft_for_focus().expect("draft");
    let rev = client.drafts.set_text(id, 0, "hi").expect("edit");
    assert!(matches!(
        client.send_draft(id, rev),
        Err(SendError::Stale(_))
    ));
    assert!(links[0].sent().is_empty());
    assert_eq!(client.drafts.get(id).map(|d| d.text.as_str()), Some("hi"));
}

#[test]
fn owner_restart_makes_pending_requests_unknown_never_resent() {
    let (mut client, links) = attached(&["a"]);
    let id = client.draft_for_focus().expect("draft");
    let rev = client.drafts.set_text(id, 0, "do it").expect("edit");
    let request = client.send_draft(id, rev).expect("sent");
    links[0].push(Event::Welcome {
        session: "a".into(),
        incarnation: "inc2".into(),
    });
    client.poll();
    assert_eq!(client.outcome(&request), Some(&Outcome::Unknown));
    assert_eq!(links[0].sent().len(), 1, "no replay after restart");
}

#[test]
fn final_outcomes_survive_a_restart_and_refusals_are_noted() {
    let (mut client, links) = attached(&["a"]);
    let request = match client.command_line(":model nope").expect("owner command") {
        CommandLine::Owner(id) => id,
        other => panic!("expected owner command, got {other:?}"),
    };
    links[0].push(Event::Outcome {
        request: request.clone(),
        result: Outcome::Refused("no such model".into()),
    });
    links[0].push(Event::Welcome {
        session: "a".into(),
        incarnation: "inc2".into(),
    });
    client.poll();
    assert_eq!(
        client.outcome(&request),
        Some(&Outcome::Refused("no such model".into()))
    );
    assert!(client.notes.iter().any(|n| n.contains("no such model")));
}

#[test]
fn command_line_resolves_client_ops_then_owner_commands_then_refuses() {
    let (mut client, links) = attached(&["a"]);
    assert_eq!(
        client.command_line(":split-right").expect("client op"),
        CommandLine::Client(Action::Split(Axis::Columns), String::new())
    );
    assert!(links[0].sent().is_empty());
    assert!(matches!(
        client.command_line(":model x/y"),
        Ok(CommandLine::Owner(_))
    ));
    assert!(matches!(
        &links[0].sent()[0].1,
        Op::Command { line, .. } if line == "model x/y"
    ));
    assert_eq!(
        client.command_line(":nonsense"),
        Err(SendError::UnknownCommand("nonsense".into()))
    );
    assert_eq!(links[0].sent().len(), 1);
}

#[test]
fn stop_names_the_running_turn() {
    let (mut client, links) = attached(&["a"]);
    assert!(client.show_agent("rev"));
    client.stop_focused().expect("stop");
    assert!(matches!(
        &links[0].sent()[0].1,
        Op::Stop { agent, turn: Some(turn) } if agent == "rev" && turn == "rev-turn"
    ));
}

#[test]
fn older_state_is_ignored_and_newer_replaces() {
    let (mut client, links) = attached(&["a"]);
    links[0].push(Event::State {
        incarnation: "inc1".into(),
        seq: 5,
        state: state(vec![agent("main", "five", true)]),
    });
    links[0].push(Event::State {
        incarnation: "inc1".into(),
        seq: 3,
        state: state(vec![agent("main", "three", true)]),
    });
    client.poll();
    let name = client
        .active()
        .and_then(|s| s.agent("main"))
        .map(|a| a.name.clone());
    assert_eq!(name.as_deref(), Some("five"));
}

#[test]
fn detach_forgets_everything_of_the_session() {
    let (mut client, _links) = attached(&["a", "b"]);
    assert!(client.switch_session("a"));
    let id = client.draft_for_focus().expect("draft");
    client.drafts.set_text(id, 0, "secret plan").expect("edit");
    client.stop_focused().expect("request");
    let dropped = client.detach("a");
    assert_eq!(dropped, 1);
    assert!(client.slot("a").is_none());
    assert!(client.drafts.iter().all(|d| d.recipient.session != "a"));
    assert!(client.requests.iter().all(|r| r.session != "a"));
    let panes = client.panes.as_ref().expect("panes");
    assert!(panes.panes().iter().all(|p| !matches!(
        &p.buffer,
        Buffer::Transcript { session, .. } if session == "a"
    )));
}

#[test]
fn panes_split_focus_close_and_jump() {
    let t = |a: &str| Buffer::Transcript {
        session: "s".into(),
        agent: a.into(),
    };
    let mut panes = Panes::new(t("main"));
    let first = panes.focus();
    let right = panes.split(Axis::Columns);
    assert_eq!(panes.focus(), right);
    assert_eq!(panes.focused().map(|p| p.buffer.clone()), Some(t("main")));
    let below = panes.split(Axis::Rows);
    assert!(panes.move_focus(Dir::Up));
    assert_eq!(panes.focus(), right);
    assert!(panes.move_focus(Dir::Left));
    assert_eq!(panes.focus(), first);
    assert!(!panes.move_focus(Dir::Left));
    assert!(panes.move_focus(Dir::Right));
    panes.move_point(-4, 20);
    panes.visit(t("rev"));
    assert!(panes.jump_back());
    assert_eq!(panes.focused().map(|p| p.buffer.clone()), Some(t("main")));
    assert!(panes.jump_forward());
    assert_eq!(panes.focused().map(|p| p.buffer.clone()), Some(t("rev")));
    // Independent views of one buffer keep their own point.
    assert_eq!(panes.pane(first).map(|p| p.cursor), Some(None));
    let unit = super::panes::Area {
        x: 0.0,
        y: 0.0,
        w: 1.0,
        h: 1.0,
    };
    let total: f32 = panes.layout(unit).iter().map(|(_, a)| a.w * a.h).sum();
    assert!((total - 1.0).abs() < 1e-5, "panes tile the window");
    let _ = below;
    assert!(panes.close());
    assert!(panes.close());
    assert!(!panes.close(), "the last pane stays");
}

#[test]
fn every_binding_dispatches_its_own_action_and_prefixes_list_continuations() {
    for entry in CATALOG {
        for binding in entry.keys {
            let mut seq = KeySeq::default();
            let mut last = Keyed::Unbound;
            for key in binding.split(' ') {
                last = seq.feed(key);
            }
            assert_eq!(last, Keyed::Run(entry.action), "{binding}");
        }
    }
    let mut seq = KeySeq::default();
    match seq.feed("SPC") {
        Keyed::Pending(next) => {
            assert!(next.iter().any(|(k, _)| k == "w"));
            assert!(next.iter().any(|(k, _)| k == "SPC"));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(seq.feed("z"), Keyed::Unbound);
    assert_eq!(seq.typed(), "");
}

#[test]
fn catalog_names_and_keys_are_unique() {
    let mut names: Vec<_> = CATALOG.iter().map(|e| e.name).collect();
    let mut keys: Vec<_> = CATALOG
        .iter()
        .flat_map(|e| e.keys.iter().copied())
        .collect();
    let (n, k) = (names.len(), keys.len());
    names.sort_unstable();
    names.dedup();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!((names.len(), keys.len()), (n, k));
    // No binding is a strict prefix of another, so none shadows one.
    for a in &keys {
        for b in &keys {
            assert!(
                a == b || !b.starts_with(&format!("{a} ")),
                "{a} shadows {b}"
            );
        }
    }
}

#[test]
fn projection_shows_items_and_live_tail() {
    let mut a = agent("main", "main", true);
    a.live = Some(rig_session_protocol::Live {
        blocks: vec![Block::Text {
            text: "streaming…".into(),
        }],
        calls: Vec::new(),
        truncated: false,
    });
    let text: Vec<String> = super::project::agent_lines(&a)
        .iter()
        .map(|l| l.to_string())
        .collect();
    let hello = text.iter().position(|l| l.contains("hello from main"));
    let live = text.iter().position(|l| l.contains("streaming…"));
    assert!(hello.is_some() && live.is_some() && hello < live);
}

// ---- keyboard, pickers, prompts ----

use rig_tui::Editor;
use rig_tui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::keys::{ClientUi, Effect};
use super::picker::{Accepted, PickSource, score};
use super::prompt::complete;

fn press(ui: &mut ClientUi, client: &mut Client, editor: &mut Editor, keys: &str) -> Vec<Effect> {
    keys.chars()
        .map(|c| {
            let code = match c {
                '\x1b' => KeyCode::Esc,
                '\n' => KeyCode::Enter,
                '\t' => KeyCode::Tab,
                '\x08' => KeyCode::Backspace,
                c => KeyCode::Char(c),
            };
            ui.key(&KeyEvent::new(code, KeyModifiers::NONE), client, editor)
        })
        .collect()
}

fn ctrl(ui: &mut ClientUi, client: &mut Client, editor: &mut Editor, c: char) -> Effect {
    ui.key(
        &KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL),
        client,
        editor,
    )
}

fn owner_question(id: &str, revision: u64, multiple: bool) -> rig_session_protocol::Picker {
    let item = |label: &str, parent: Option<usize>| rig_session_protocol::PickerItem {
        label: label.into(),
        detail: None,
        more: None,
        checked: false,
        parent,
    };
    rig_session_protocol::Picker {
        id: id.into(),
        revision,
        agent: Some("main".into()),
        title: "Model".into(),
        body: String::new(),
        items: vec![
            item("alpha", None),
            item("beta", Some(0)),
            item("gamma", None),
        ],
        selected: 0,
        free_text: false,
        multiple,
        secret: false,
        truncated: false,
    }
}

fn with_question(link: &FakeLink, revision: u64, multiple: bool, seq: u64) {
    let mut st = state(vec![
        agent("main", "main", true),
        agent("rev", "reviewer", false),
    ]);
    st.pickers = vec![owner_question("q1", revision, multiple)];
    link.push(Event::State {
        incarnation: "inc1".into(),
        seq,
        state: st,
    });
}

#[test]
fn typing_then_enter_sends_literal_slash_text_and_leaves_no_history() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    // Insert mode: printable keys belong to the real editor.
    assert_eq!(
        press(&mut ui, &mut client, &mut editor, "x"),
        vec![Effect::Pass]
    );
    editor.insert("/model gpt");
    assert_eq!(
        press(&mut ui, &mut client, &mut editor, "\n"),
        vec![Effect::Handled]
    );
    let sent = links[0].sent();
    assert!(matches!(&sent[0].1, Op::Message { text, literal: true, .. } if text == "/model gpt"));
    assert!(editor.text().is_empty());
    assert!(client.drafts.iter().next().is_none());
}

#[test]
fn normal_mode_edits_undo_and_redo_the_bound_draft() {
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    editor.insert("fix stale_tex cache");
    press(&mut ui, &mut client, &mut editor, "\x1b");
    assert_eq!(client.mode, Mode::Normal);
    // Point into `stale_tex`, change the inner word.
    press(&mut ui, &mut client, &mut editor, "0w");
    press(&mut ui, &mut client, &mut editor, "ciw");
    assert_eq!(client.mode, Mode::Insert);
    editor.insert("stale_texture");
    press(&mut ui, &mut client, &mut editor, "\x1b");
    assert_eq!(editor.text(), "fix stale_texture cache");
    let id = ui.bound.map(|(id, _)| id).expect("bound");
    assert_eq!(
        client.drafts.get(id).map(|d| d.text.as_str()),
        Some("fix stale_texture cache")
    );
    // One change (ciw plus its typing) is one undo step, as in Vim.
    press(&mut ui, &mut client, &mut editor, "u");
    assert_eq!(editor.text(), "fix stale_tex cache");
    press(&mut ui, &mut client, &mut editor, "u");
    assert_eq!(editor.text(), "fix stale_tex cache");
    ctrl(&mut ui, &mut client, &mut editor, 'r');
    assert_eq!(editor.text(), "fix stale_texture cache");
    press(&mut ui, &mut client, &mut editor, "dd");
    assert_eq!(editor.text(), "");
    assert_eq!(client.drafts.get(id).map(|d| d.text.as_str()), Some(""));
}

#[test]
fn colon_completes_and_runs_client_and_owner_commands() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b:spl\t");
    assert_eq!(
        ui.completions,
        vec!["split-below".to_owned(), "split-right".to_owned()]
    );
    press(&mut ui, &mut client, &mut editor, "r\t\n");
    assert_eq!(client.panes.as_ref().map(|p| p.panes().len()), Some(2));
    press(&mut ui, &mut client, &mut editor, ":mod\tx/y\n");
    assert!(matches!(&links[0].sent()[0].1, Op::Command { line, .. } if line == "model x/y"));
    let (common, all) = complete("se", ["session", "session-next", "send"]);
    assert_eq!((common.as_str(), all.len()), ("se", 3));
}

#[test]
fn search_moves_the_point_and_visual_yank_copies_exact_lines() {
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b/hello\n");
    let lines = super::keys::focused_lines(&client);
    let point = client
        .panes
        .as_ref()
        .and_then(|p| p.focused())
        .and_then(|p| p.cursor);
    assert!(
        point
            .and_then(|p| lines.get(p))
            .is_some_and(|l| l.contains("hello from main"))
    );
    let effects = press(&mut ui, &mut client, &mut editor, "vjy");
    let Some(Effect::Copy(text)) = effects.last() else {
        panic!("{effects:?}");
    };
    let p = point.expect("point");
    assert_eq!(text, &lines[p..=p + 1].join("\n"));
    assert_eq!(
        ui.register.as_ref().and_then(|r| r.session.as_deref()),
        Some("a")
    );
}

#[test]
fn put_refuses_a_quote_from_another_session() {
    let (mut client, _links) = attached(&["a", "b"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    client.switch_session("a");
    press(&mut ui, &mut client, &mut editor, "\x1bGky");
    client.switch_session("b");
    press(&mut ui, &mut client, &mut editor, "p");
    assert!(editor.text().is_empty());
    client.switch_session("a");
    press(&mut ui, &mut client, &mut editor, "p");
    assert!(!editor.text().is_empty());
    // Detaching drops the register holding its text.
    ui.forget_session("a", &client);
    assert!(ui.register.is_none());
}

#[test]
fn owner_question_answers_by_id_and_revision_and_esc_closes_it() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    with_question(&links[0], 3, false, 2);
    client.poll();
    ui.sync_owner_picker(&client);
    assert!(matches!(
        ui.picker.as_ref().map(|p| &p.source),
        Some(PickSource::Owner { picker, revision: 3, .. }) if picker == "q1"
    ));
    press(&mut ui, &mut client, &mut editor, "gam\n");
    assert!(matches!(
        &links[0].sent()[0].1,
        Op::Pick { picker, revision: 3, items, text: None } if picker == "q1" && items == &vec![2]
    ));
    // Answered at revision 3: not reopened; a new revision reopens it.
    ui.sync_owner_picker(&client);
    assert!(ui.picker.is_none());
    with_question(&links[0], 4, false, 3);
    client.poll();
    ui.sync_owner_picker(&client);
    press(&mut ui, &mut client, &mut editor, "\x1b");
    assert!(matches!(
        &links[0].sent()[1].1,
        Op::ClosePicker { picker, revision: 4 } if picker == "q1"
    ));
}

#[test]
fn a_changed_question_is_never_answered_with_the_old_view() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    with_question(&links[0], 1, false, 2);
    client.poll();
    ui.sync_owner_picker(&client);
    // The owner changes the question; the client has not refreshed yet.
    with_question(&links[0], 2, false, 3);
    client.poll();
    press(&mut ui, &mut client, &mut editor, "\n");
    assert!(links[0].sent().is_empty());
    assert!(client.notes.iter().any(|n| n.contains("changed")));
}

#[test]
fn multi_pick_respects_parents_and_sends_positions() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    with_question(&links[0], 1, true, 2);
    client.poll();
    ui.sync_owner_picker(&client);
    // beta (child of alpha) cannot be ticked while alpha is not.
    ui.key(
        &KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
        &mut client,
        &mut editor,
    );
    press(&mut ui, &mut client, &mut editor, "\t");
    let picker = ui.picker.as_ref().expect("open");
    assert!(!picker.items[1].checked);
    ui.key(
        &KeyEvent::new(KeyCode::Up, KeyModifiers::NONE),
        &mut client,
        &mut editor,
    );
    press(&mut ui, &mut client, &mut editor, "\t");
    ui.key(
        &KeyEvent::new(KeyCode::Down, KeyModifiers::NONE),
        &mut client,
        &mut editor,
    );
    press(&mut ui, &mut client, &mut editor, "\t");
    // Unticking alpha unticks beta.
    ui.key(
        &KeyEvent::new(KeyCode::Up, KeyModifiers::NONE),
        &mut client,
        &mut editor,
    );
    press(&mut ui, &mut client, &mut editor, "\t\t");
    let picker = ui.picker.as_ref().expect("open");
    assert!(picker.items[0].checked && !picker.items[1].checked);
    assert!(matches!(picker.accept(), Accepted::Owner { ref items, .. } if items == &vec![0]));
}

#[test]
fn fuzzy_picker_keeps_snapshot_order_for_ties_and_switches_by_identity() {
    assert!(score("srv", "session-reviewer").is_some());
    assert!(score("zz", "session").is_none());
    assert!(score("ses", "session") > score("ses", "a-sxexs"));
    let (mut client, _links) = attached(&["a", "b"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b ss");
    let labels: Vec<_> = ui
        .picker
        .as_ref()
        .expect("open")
        .shown()
        .into_iter()
        .collect();
    assert_eq!(labels, vec![0, 1]);
    press(&mut ui, &mut client, &mut editor, "b-l\n");
    assert_eq!(client.active().map(|s| s.info.id.as_str()), Some("b"));
    press(&mut ui, &mut client, &mut editor, " aarev\n");
    assert_eq!(
        client.focused_agent().map(|r| r.agent),
        Some("rev".to_owned())
    );
}

#[test]
fn ctrl_c_and_focus_loss_are_never_swallowed() {
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b ");
    assert!(!ui.which_key.is_empty());
    ui.focus_lost();
    assert!(ui.which_key.is_empty() && ui.keys.typed().is_empty());
    assert_eq!(ctrl(&mut ui, &mut client, &mut editor, 'c'), Effect::Pass);
}

#[test]
fn collisions_require_scope_and_cannot_fall_through_to_another_host() {
    let (mut client, links) = attached(&["a", "b"]);
    let mut a = state(vec![agent("main", "main", true)]);
    a.commands.push(Command {
        name: "new".into(),
        help: "Remote new".into(),
        args: CommandArgs::Text,
    });
    links[0].push(Event::State {
        incarnation: "inc1".into(),
        seq: 2,
        state: a,
    });
    client.poll();
    client.switch_session("a");
    assert!(client.command_line(":new foo").is_err());
    assert!(matches!(
        client.command_line(":client:new foo"),
        Ok(CommandLine::Client(Action::New, _))
    ));
    assert!(links[0].sent().is_empty());
    assert!(matches!(
        client.command_line(":owner:new foo"),
        Ok(CommandLine::Owner(_))
    ));
    assert!(matches!(&links[0].sent()[0].1, Op::Command {line,..} if line=="new foo"));
    client.switch_session("b");
    assert!(client.command_line(":owner:new foo").is_err());
    assert!(client.command_line(":client:model foo").is_err());
    assert!(links[1].sent().is_empty());
}

#[test]
fn typed_palette_binds_arguments_before_focus_or_owner_changes() {
    for case in ["unchanged", "focus", "reload", "removed"] {
        let (mut client, links) = attached(&["a", "b"]);
        client.switch_session("a");
        let mut published = state(vec![agent("main", "main", true)]);
        published.operations.push(rig_session_protocol::Operation {
            scope: "test".into(),
            name: "capacity".into(),
            help: "Available CPUs".into(),
            revision: 5,
            params: serde_json::json!({"properties":{"label":{"type":"string"}}}),
            result: serde_json::Value::Null,
            unavailable: None,
        });
        links[0].push(Event::State {
            incarnation: "inc1".into(),
            seq: 2,
            state: published.clone(),
        });
        client.poll();
        let mut ui = ClientUi::default();
        let mut editor = Editor::default();
        press(&mut ui, &mut client, &mut editor, "\x1b  capacity\n");
        assert!(ui.prompt.is_some());
        match case {
            "focus" => {
                client.switch_session("b");
            }
            "reload" => links[0].push(Event::Welcome {
                session: "a".into(),
                incarnation: "inc2".into(),
            }),
            "removed" => {
                published.operations.clear();
                links[0].push(Event::State {
                    incarnation: "inc1".into(),
                    seq: 3,
                    state: published,
                });
            }
            _ => {}
        }
        client.poll();
        press(&mut ui, &mut client, &mut editor, "example\n");
        assert!(links[1].sent().is_empty());
        if case == "unchanged" {
            assert!(
                matches!(links[0].sent().as_slice(), [(_,Op::Invoke{scope,name,revision:5,params,..})] if scope=="test" && name=="capacity" && params==&serde_json::json!({"label":"example"}))
            );
        } else {
            assert!(links[0].sent().is_empty(), "{case}");
        }
    }
}

#[test]
fn scoped_outcome_cannot_cross_sessions_with_the_same_request_id() {
    let (mut client, links) = attached(&["a", "b"]);
    for session in ["a", "b"] {
        client.switch_session(session);
        client.command_line(":owner:model").expect("owner command");
    }
    let id = links[1].sent()[0].0.clone();
    assert_eq!(id, links[0].sent()[0].0);
    assert!(client.outcome(&id).is_none());
    links[1].push(Event::Outcome {
        request: id,
        result: Outcome::Completed,
    });
    client.poll();
    assert_eq!(client.requests[0].outcome, Outcome::Accepted);
    assert_eq!(client.requests[1].outcome, Outcome::Completed);
}

#[test]
fn scoped_outcome_rail_follows_focus_not_last_arrival() {
    let (mut client, links) = attached(&["a", "b"]);
    client.switch_session("a");
    client.command_line(":owner:model").expect("owner command");
    links[0].push(Event::Outcome {
        request: links[0].sent()[0].0.clone(),
        result: Outcome::Returned(serde_json::json!({"fallback": "only-a"})),
    });
    client.poll();
    let ui = ClientUi::default();
    assert!(super::plugin::rail_text(&client, &ui).contains("only-a"));
    client.switch_session("b");
    assert!(!super::plugin::rail_text(&client, &ui).contains("only-a"));
}

#[test]
fn detach_warns_before_discarding_even_a_background_draft() {
    let (mut client, _) = attached(&["a", "b"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    client.switch_session("a");
    let draft = client.draft_for_focus().expect("draft");
    client.drafts.set_text(draft, 0, "keep me").expect("edit");
    client.show_agent("rev");
    ui.command("client:detach", &mut client, &mut editor);
    assert!(client.slot("a").is_some(), "detached without warning");
    assert_eq!(client.drafts.get(draft).expect("preserved").text, "keep me");
    assert!(client.notes.iter().any(|n| n.contains("unsent")));
    ui.command("client:detach discard", &mut client, &mut editor);
    assert!(client.slot("a").is_none());
    assert!(client.drafts.get(draft).is_none());
    assert!(client.slot("b").is_some());
}

#[test]
fn desktop_key_watches_the_focused_agent_without_sending_input() {
    let (mut client, links) = attached(&["a", "b"]);
    client.switch_session("a");
    assert!(client.show_agent("rev"));
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b ad");
    let pane = client
        .panes
        .as_ref()
        .and_then(Panes::focused)
        .expect("pane");
    assert!(
        matches!(&pane.buffer, Buffer::Desktop { session, agent } if session == "a" && agent == "rev")
    );
    assert!(links.iter().all(|link| link.sent().is_empty()));
}

#[test]
fn required_arguments_from_leader_keys_wait_for_explicit_submission() {
    let (mut client, _) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b sc");
    assert!(ui.prompt.is_some(), "connect should collect an address");
    press(&mut ui, &mut client, &mut editor, "host-a\x1b");
    assert!(client.jobs.is_empty());
    press(&mut ui, &mut client, &mut editor, " schost-b\n");
    assert!(
        matches!(client.jobs.as_slice(), [super::Job::Connect { address }] if address == "host-b")
    );
    press(&mut ui, &mut client, &mut editor, " vmgemini");
    assert!(client.voice.is_empty());
    press(&mut ui, &mut client, &mut editor, "\n");
    assert!(
        matches!(client.voice.as_slice(), [super::VoiceOp::Provider(name)] if name == "gemini")
    );
    assert!(editor.text().is_empty());
}

#[test]
fn customized_sequences_drive_dispatch_and_which_key_from_the_same_map() {
    use super::ops::Bindings;
    let mut seq = KeySeq::default();
    seq.bindings = serde_json::from_value(serde_json::json!({
        "session-next": ["g T"], "session-prev": ["g t"], "desktop": ["z d"]
    }))
    .expect("swap and remap");
    assert!(matches!(seq.feed("g"), Keyed::Pending(_)));
    assert_eq!(seq.feed("T"), Keyed::Run(Action::SessionNext));
    assert!(
        matches!(seq.feed("z"), Keyed::Pending(next) if next.iter().any(|(k, help)| k == "d" && help.contains("desktop")))
    );
    assert_eq!(seq.feed("d"), Keyed::Run(Action::Desktop));
    let (mut client, _) = attached(&["a"]);
    let mut ui = ClientUi {
        keys: seq,
        ..Default::default()
    };
    ui.run(
        Action::CommandSearch,
        "",
        &mut client,
        &mut Editor::default(),
    );
    let picker = ui.picker.expect("command palette");
    assert!(picker.items.iter().any(|item| {
        item.label == "client:desktop"
            && item
                .detail
                .as_ref()
                .is_some_and(|help| help.contains("z d"))
    }));
    for bad in [
        serde_json::json!({"desktop":["g"]}),
        serde_json::json!({"desktop":["g t"]}),
        serde_json::json!({"desktop":["Esc"]}),
        serde_json::json!({"absent":["z"]}),
    ] {
        assert!(serde_json::from_value::<Bindings>(bad).is_err());
    }
}

#[test]
fn worker_model_shortcut_targets_the_focused_agent_not_the_voice_provider() {
    let (mut client, links) = attached(&["a", "b"]);
    client.switch_session("a");
    assert!(client.show_agent("rev"));
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b mm");
    let sent = links[0].sent();
    assert_eq!(sent.len(), 1);
    assert!(matches!(&sent[0].1, Op::Command {agent, line} if agent == "rev" && line == "model"));
    assert!(client.voice.is_empty() && links[1].sent().is_empty());
    press(&mut ui, &mut client, &mut editor, " dd");
    let pane = client
        .panes
        .as_ref()
        .and_then(Panes::focused)
        .expect("pane");
    assert!(
        matches!(&pane.buffer, Buffer::Desktop { session, agent } if session == "a" && agent == "rev")
    );
}

#[test]
fn voice_history_shortcuts_do_not_send_text_or_toggle_the_mic() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b rm rr");
    assert_eq!(
        client.voice,
        [super::VoiceOp::MarkSpeech, super::VoiceOp::RecentSpeech]
    );
    assert!(!client.voice.contains(&super::VoiceOp::Toggle));
    assert!(links[0].sent().is_empty());
    assert!(editor.text().is_empty());
}

// ── Agents overview ─────────────────────────────────────────────────────

use super::overview::{self, Row};
use rig_session_protocol::{CallStatus, Live, LiveCall};

fn child(id: &str, name: &str, parent: &str) -> Agent {
    Agent {
        parent: Some(parent.to_owned()),
        ..agent(id, name, false)
    }
}

fn working(mut a: Agent, live: Option<Live>) -> Agent {
    a.working = true;
    a.live = live;
    a
}

fn set_state(client: &mut Client, link: &FakeLink, seq: u64, agents: Vec<Agent>) {
    link.push(Event::State {
        incarnation: "inc1".to_owned(),
        seq,
        state: state(agents),
    });
    client.poll();
}

fn overview_pane(client: &Client) -> Option<super::panes::PaneId> {
    client.panes.as_ref()?.showing(&Buffer::Sessions)
}

fn focus_overview(client: &mut Client) {
    let id = overview_pane(client).expect("overview pane");
    client.panes.as_mut().expect("panes").focus_pane(id);
}

fn point_at(client: &mut Client, row: &Row) {
    let rows = overview::rows(client);
    let at = rows.iter().position(|r| r == row).expect("row shown");
    client.panes.as_mut().expect("panes").set_point(Some(at));
}

fn agent_row(session: &str, agent: &str) -> Row {
    let rows_any = |depth| Row::Agent {
        to: Recipient {
            session: session.to_owned(),
            agent: agent.to_owned(),
        },
        depth,
    };
    rows_any(0)
}

#[test]
fn overview_lists_every_agent_once_grouped_and_nested_and_follows_state() {
    let (mut client, links) = attached(&["a", "b"]);
    set_state(
        &mut client,
        &links[0],
        2,
        vec![
            agent("main", "main", true),
            child("w1", "worker", "main"),
            child("w2", "subworker", "w1"),
            agent("rev", "reviewer", false),
            // A parent the owner did not send: shown as a root.
            child("orphan", "orphan", "gone"),
        ],
    );
    let rows = overview::rows(&client);
    // Sessions in attach order; each session's rows follow its header.
    let headers: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| matches!(r, Row::Session(_)))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(headers.len(), 2);
    assert_eq!(rows[headers[0]], Row::Session("a".into()));
    assert_eq!(rows[headers[1]], Row::Session("b".into()));
    for (i, row) in rows.iter().enumerate() {
        let header = headers.iter().rev().find(|h| **h <= i).expect("header");
        assert_eq!(
            row.session(),
            rows[*header].session(),
            "row {i} in its group"
        );
    }
    // Every agent of every session exactly once.
    for slot in client.slots() {
        for a in &slot.state.as_ref().expect("state").agents {
            let to = Recipient {
                session: slot.info.id.clone(),
                agent: a.id.clone(),
            };
            assert_eq!(
                rows.iter().filter(|r| r.recipient() == Some(&to)).count(),
                1
            );
        }
    }
    // A child is below its parent, one level deeper, before the next root.
    let depth_of = |id: &str| {
        rows.iter()
            .position(|r| matches!(r, Row::Agent { to, .. } if to.session == "a" && to.agent == id))
            .map(|i| {
                (
                    i,
                    match &rows[i] {
                        Row::Agent { depth, .. } => *depth,
                        _ => 99,
                    },
                )
            })
            .expect("shown")
    };
    let (main_at, main_d) = depth_of("main");
    let (w1_at, w1_d) = depth_of("w1");
    let (w2_at, w2_d) = depth_of("w2");
    let (rev_at, rev_d) = depth_of("rev");
    assert!(main_at < w1_at && w1_at < w2_at && w2_at < rev_at);
    assert_eq!((main_d, w1_d, w2_d, rev_d), (0, 1, 2, 0));
    assert_eq!(depth_of("orphan").1, 0);
    // A new state is reflected at once, and the lines match the rows.
    set_state(
        &mut client,
        &links[1],
        2,
        vec![agent("main", "main", true), agent("new", "newcomer", false)],
    );
    let rows = overview::rows(&client);
    assert!(rows.contains(&agent_row("b", "new")));
    assert!(!rows.contains(&agent_row("b", "rev")), "gone agents leave");
    assert_eq!(overview::lines(&client, 0).len(), rows.len());
}

#[test]
fn a_parent_cycle_still_lists_each_agent_once() {
    let (mut client, links) = attached(&["a"]);
    set_state(
        &mut client,
        &links[0],
        2,
        vec![child("x", "x", "y"), child("y", "y", "x")],
    );
    let agents = overview::rows(&client)
        .iter()
        .filter(|r| r.recipient().is_some())
        .count();
    assert_eq!(agents, 2);
}

#[test]
fn several_sessions_offer_the_overview_once_and_a_single_session_never() {
    let (client, _links) = attached(&["a"]);
    assert_eq!(overview_pane(&client), None, "no dashboard for one session");
    assert_eq!(client.panes.as_ref().map(|p| p.panes().len()), Some(1));

    let (mut client, _links) = attached(&["a", "b"]);
    let panes = client.panes.as_ref().expect("panes");
    assert_eq!(panes.panes().len(), 2);
    assert!(overview_pane(&client).is_some());
    // Typing still goes to an agent: focus is on the transcript.
    assert!(matches!(
        panes.focused().map(|p| &p.buffer),
        Some(Buffer::Transcript { .. })
    ));
    // Closing it is respected: a later attach does not reopen it.
    focus_overview(&mut client);
    client.panes.as_mut().expect("panes").close();
    let link = FakeLink::default();
    client.attach(info("c"), Box::new(link.clone()));
    set_state(&mut client, &link, 1, vec![agent("main", "main", true)]);
    assert_eq!(overview_pane(&client), None);
}

#[test]
fn enter_on_a_row_shows_that_sessions_agent_and_ctrl_o_returns() {
    let (mut client, links) = attached(&["a", "b"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b");
    // Close the offered split; then the overview alone in one pane.
    focus_overview(&mut client);
    client.panes.as_mut().expect("panes").close();
    client
        .panes
        .as_mut()
        .expect("panes")
        .visit(Buffer::Sessions);
    assert_eq!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| &p.buffer),
        Some(&Buffer::Sessions)
    );
    // Same agent id in both sessions: the row's session decides.
    point_at(&mut client, &agent_row("a", "rev"));
    assert_eq!(
        client.focused_agent(),
        Some(Recipient {
            session: "a".into(),
            agent: "rev".into()
        })
    );
    press(&mut ui, &mut client, &mut editor, "\n");
    assert_eq!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| &p.buffer),
        Some(&Buffer::Transcript {
            session: "a".into(),
            agent: "rev".into()
        })
    );
    assert_eq!(client.active().map(|s| s.info.id.as_str()), Some("a"));
    assert!(
        links.iter().all(|l| l.sent().is_empty()),
        "opening sends nothing"
    );
    ctrl(&mut ui, &mut client, &mut editor, 'o');
    assert_eq!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| &p.buffer),
        Some(&Buffer::Sessions)
    );
}

#[test]
fn enter_in_a_side_overview_opens_in_the_pane_to_its_right() {
    let (mut client, _links) = attached(&["a", "b"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b");
    focus_overview(&mut client);
    let overview = overview_pane(&client).expect("overview");
    point_at(&mut client, &agent_row("a", "main"));
    press(&mut ui, &mut client, &mut editor, "d");
    let panes = client.panes.as_ref().expect("panes");
    assert_ne!(panes.focus(), overview, "focus moved to the target pane");
    assert_eq!(
        panes.focused().map(|p| &p.buffer),
        Some(&Buffer::Desktop {
            session: "a".into(),
            agent: "main".into()
        })
    );
    assert_eq!(
        panes.pane(overview).map(|p| &p.buffer),
        Some(&Buffer::Sessions),
        "the overview stays"
    );
}

#[test]
fn overview_stop_needs_a_second_x_and_names_the_turn_seen() {
    let (mut client, links) = attached(&["a", "b"]);
    set_state(
        &mut client,
        &links[0],
        2,
        vec![
            agent("main", "main", true),
            working(agent("rev", "reviewer", false), None),
        ],
    );
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b");
    focus_overview(&mut client);
    point_at(&mut client, &agent_row("a", "rev"));
    // x then another key: nothing is stopped.
    press(&mut ui, &mut client, &mut editor, "x");
    assert!(ui.confirm_stop.is_some());
    press(&mut ui, &mut client, &mut editor, "\x1b");
    assert!(ui.confirm_stop.is_none());
    assert!(links.iter().all(|l| l.sent().is_empty()));
    // x on one agent, x on another: no stop either.
    press(&mut ui, &mut client, &mut editor, "x");
    point_at(&mut client, &agent_row("a", "main"));
    press(&mut ui, &mut client, &mut editor, "x");
    assert!(links.iter().all(|l| l.sent().is_empty()));
    // An idle agent is not offered a stop.
    press(&mut ui, &mut client, &mut editor, "x");
    assert!(ui.confirm_stop.is_none());
    // x x on the working agent stops exactly that turn in that session.
    point_at(&mut client, &agent_row("a", "rev"));
    press(&mut ui, &mut client, &mut editor, "xx");
    assert!(links[1].sent().is_empty(), "no cross-session stop");
    let sent = links[0].sent();
    assert_eq!(sent.len(), 1);
    assert!(matches!(
        &sent[0].1,
        Op::Stop { agent, turn: Some(turn) } if agent == "rev" && turn == "rev-turn"
    ));
}

#[test]
fn overview_point_stays_on_its_agent_when_rows_above_change() {
    let (mut client, links) = attached(&["a", "b"]);
    focus_overview(&mut client);
    point_at(&mut client, &agent_row("b", "rev"));
    set_state(
        &mut client,
        &links[0],
        2,
        vec![
            agent("main", "main", true),
            child("w1", "w1", "main"),
            child("w2", "w2", "main"),
            agent("rev", "reviewer", false),
        ],
    );
    assert_eq!(client.overview_row(), Some(agent_row("b", "rev")));
    // The selected agent goes: the point falls back to its session.
    set_state(&mut client, &links[1], 2, vec![agent("main", "main", true)]);
    assert_eq!(client.overview_row(), Some(Row::Session("b".into())));
    // The overview is not replaced by a transcript when states arrive.
    assert_eq!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| &p.buffer),
        Some(&Buffer::Sessions)
    );
}

#[test]
fn doing_now_names_the_running_tool_and_its_target() {
    let call = Block::ToolCall {
        id: "c1".into(),
        name: "shell".into(),
        arguments: r#"{"command":"cargo test -p rig-canvas","timeout":60}"#.into(),
        status: CallStatus::Running,
        output: None,
    };
    let live = Live {
        blocks: vec![
            Block::Text {
                text: "Running the tests.".into(),
            },
            call,
        ],
        calls: vec![LiveCall {
            id: "c1".into(),
            name: "shell".into(),
            status: CallStatus::Running,
            progress: Some("Compiling rig-canvas\n   Compiling foo".into()),
        }],
        truncated: false,
    };
    let a = working(agent("w", "worker", false), Some(live));
    let (now, _) = overview::doing(&a);
    assert!(
        now.contains("shell") && now.contains("cargo test -p rig-canvas"),
        "{now}"
    );
    assert!(now.contains("Compiling foo"), "latest progress line: {now}");
    assert!(!now.contains('\n'));
    assert!(now.chars().count() <= 100);
    // Idle: the newest item's last text line.
    let idle = agent("i", "idle", false);
    assert_eq!(overview::doing(&idle).0, "hello from idle");
}

#[test]
fn argument_summary_survives_cut_and_odd_json() {
    for args in [
        "",
        "{",
        r#"{"path":"/a/b.rs""#,
        "[1,2]",
        "null",
        r#"{"x":{"y":1}}"#,
        "{}",
    ] {
        let s = overview::summarize_args(args);
        assert!(
            !s.contains('\n') && s.chars().count() <= 120,
            "{args:?} → {s:?}"
        );
    }
    assert_eq!(
        overview::summarize_args(r#"{"path":"src/lib.rs","content":"x"}"#),
        "src/lib.rs"
    );
    assert_eq!(
        overview::summarize_args(r#"{"command":["ls","-la"]}"#),
        "ls -la"
    );
}

#[test]
fn overview_marks_questions_and_unsent_drafts_per_agent() {
    let (mut client, links) = attached(&["a", "b"]);
    let mut q = owner_question("q1", 1, false);
    q.agent = Some("rev".into());
    links[0].push(Event::State {
        incarnation: "inc1".into(),
        seq: 2,
        state: State {
            pickers: vec![q],
            ..state(vec![
                agent("main", "main", true),
                agent("rev", "reviewer", false),
            ])
        },
    });
    client.poll();
    let draft = client.drafts.create(
        Recipient {
            session: "b".into(),
            agent: "main".into(),
        },
        None,
    );
    client.drafts.set_text(draft, 0, "unsent").expect("edit");
    let rows = overview::rows(&client);
    let lines = overview::lines(&client, 0);
    let line = |row: Row| lines[rows.iter().position(|r| *r == row).expect("row")].to_string();
    assert!(line(agent_row("a", "rev")).contains("question"));
    assert!(!line(agent_row("a", "main")).contains("question"));
    assert!(
        !line(agent_row("b", "rev")).contains("question"),
        "no cross-session leak"
    );
    assert!(line(agent_row("b", "main")).contains("draft"));
    assert!(
        !line(agent_row("a", "main")).contains("draft"),
        "no cross-session leak"
    );
}

#[test]
fn transcript_calls_show_tool_target_status_and_failure_tail() {
    let mut a = agent("w", "worker", false);
    let output: String = (1..=20).map(|n| format!("line {n}\n")).collect();
    a.items.push(Item {
        id: "i2".into(),
        role: Role::Assistant,
        author: None,
        made: 0,
        blocks: vec![
            Block::ToolCall {
                id: "c1".into(),
                name: "read".into(),
                arguments: r#"{"path":"src/main.rs"}"#.into(),
                status: CallStatus::Done,
                output: Some(output.clone()),
            },
            Block::ToolCall {
                id: "c2".into(),
                name: "shell".into(),
                arguments: r#"{"command":"cargo build"}"#.into(),
                status: CallStatus::Failed,
                output: Some(output),
            },
        ],
        stopped: false,
        truncated: false,
    });
    let text: Vec<String> = super::project::agent_lines(&a)
        .iter()
        .map(ToString::to_string)
        .collect();
    let read = text.iter().find(|l| l.contains("read")).expect("read call");
    assert!(
        read.contains("src/main.rs") && read.contains("ok"),
        "{read}"
    );
    let shell = text
        .iter()
        .find(|l| l.contains("cargo build"))
        .expect("shell call");
    assert!(shell.contains("failed"), "{shell}");
    // A failure shows its last line, where the error is.
    let at = text.iter().position(|l| l == shell).expect("pos");
    assert!(text[at..].iter().any(|l| l.contains("line 20")));
}

#[test]
fn live_calls_take_their_live_status_and_are_not_listed_twice() {
    let live = Live {
        blocks: vec![Block::ToolCall {
            id: "c1".into(),
            name: "grep".into(),
            arguments: r#"{"pattern":"TODO"}"#.into(),
            status: CallStatus::Waiting,
            output: None,
        }],
        calls: vec![LiveCall {
            id: "c1".into(),
            name: "grep".into(),
            status: CallStatus::Running,
            progress: None,
        }],
        truncated: false,
    };
    let a = working(agent("w", "worker", false), Some(live));
    let text: Vec<String> = super::project::agent_lines(&a)
        .iter()
        .map(ToString::to_string)
        .collect();
    let calls: Vec<&String> = text.iter().filter(|l| l.contains("grep")).collect();
    assert_eq!(calls.len(), 1, "{text:?}");
    assert!(calls[0].contains("running") && calls[0].contains("TODO"));
}

#[test]
fn transcript_rows_wrap_to_the_pane_and_the_point_counts_them() {
    let (mut client, links) = attached(&["a"]);
    let long = "word ".repeat(200);
    let mut main = agent("main", "main", true);
    main.items[0].blocks = vec![Block::Text {
        text: format!("# Title\n\n{long}"),
    }];
    set_state(&mut client, &links[0], 2, vec![main]);
    let panes = client.panes.as_mut().expect("panes");
    let id = panes.focus();
    panes.pane_mut_by_id(id).expect("pane").width = 40;
    let pane = client
        .panes
        .as_ref()
        .and_then(|p| p.focused())
        .expect("pane")
        .clone();
    let lines = super::keys::pane_lines(&client, &pane);
    assert!(lines.iter().all(|l| l.width() <= 40));
    assert!(lines.len() > 20, "the long paragraph wrapped");
    assert!(
        lines.iter().all(|l| !l.to_string().starts_with('#')),
        "heading rendered"
    );
    assert_eq!(super::keys::focused_lines(&client).len(), lines.len());
}

#[test]
fn ctrl_chords_jump_scroll_and_redo() {
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b");
    let start = client
        .panes
        .as_ref()
        .and_then(|p| p.focused())
        .map(|p| p.buffer.clone());
    assert!(client.show_agent("rev"));
    assert_eq!(
        ctrl(&mut ui, &mut client, &mut editor, 'o'),
        Effect::Handled
    );
    assert_eq!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| p.buffer.clone()),
        start
    );
    ctrl(&mut ui, &mut client, &mut editor, 'i');
    assert_eq!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| p.buffer.clone()),
        Some(Buffer::Transcript {
            session: "a".into(),
            agent: "rev".into()
        })
    );
    // Half pages move the point up and back to following the end.
    ctrl(&mut ui, &mut client, &mut editor, 'u');
    assert!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .is_some_and(|p| p.cursor.is_some())
    );
    ctrl(&mut ui, &mut client, &mut editor, 'd');
    ctrl(&mut ui, &mut client, &mut editor, 'd');
    assert!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .is_some_and(|p| p.cursor.is_none())
    );
    // Redo restores an undone draft edit.
    press(&mut ui, &mut client, &mut editor, "ihi\x1b");
    editor.set("hi".to_owned());
    press(&mut ui, &mut client, &mut editor, "A");
    editor.set("hi there".to_owned());
    press(&mut ui, &mut client, &mut editor, "\x1bu");
    assert_eq!(editor.text(), "hi");
    ctrl(&mut ui, &mut client, &mut editor, 'r');
    assert_eq!(editor.text(), "hi there");
}

#[test]
fn a_committed_call_that_runs_shows_once_with_its_live_status() {
    let mut a = agent("w", "worker", false);
    a.items.push(Item {
        id: "i2".into(),
        role: Role::Assistant,
        author: None,
        made: 0,
        blocks: vec![Block::ToolCall {
            id: "c9".into(),
            name: "shell".into(),
            arguments: r#"{"command":"sleep 40"}"#.into(),
            status: CallStatus::Waiting,
            output: None,
        }],
        stopped: false,
        truncated: false,
    });
    let a = working(
        a,
        Some(Live {
            blocks: Vec::new(),
            calls: vec![LiveCall {
                id: "c9".into(),
                name: "shell".into(),
                status: CallStatus::Running,
                progress: None,
            }],
            truncated: false,
        }),
    );
    let text: Vec<String> = super::project::agent_lines(&a)
        .iter()
        .map(ToString::to_string)
        .collect();
    let calls: Vec<&String> = text.iter().filter(|l| l.contains("shell")).collect();
    assert_eq!(calls.len(), 1, "{text:?}");
    assert!(calls[0].contains("running") && calls[0].contains("sleep 40"));
    let (now, _) = overview::doing(&a);
    assert!(now.contains("sleep 40"), "{now}");
}

#[test]
fn dd_on_empty_line_keeps_following_line_intact() {
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();

    // Empty first line followed by "Zebra": dd on line 1 removes only the blank line.
    editor.set("\nZebra");
    editor.set_cursor(0);
    press(&mut ui, &mut client, &mut editor, "\x1bdd");
    assert_eq!(editor.text(), "Zebra");
    assert_eq!(editor.cursor(), 0);
    let id = ui.bound.map(|(id, _)| id).expect("bound");
    assert_eq!(
        client.drafts.get(id).map(|d| d.text.as_str()),
        Some("Zebra")
    );

    // Empty middle line: dd removes only that line and puts cursor at the next line.
    editor.set("alpha\n\nZebra");
    editor.set_cursor("alpha\n".len());
    press(&mut ui, &mut client, &mut editor, "dd");
    assert_eq!(editor.text(), "alpha\nZebra");
    assert_eq!(editor.cursor(), "alpha\n".len());

    // Non-empty first line: dd removes it and its newline.
    editor.set("alpha\nZebra");
    editor.set_cursor(2);
    press(&mut ui, &mut client, &mut editor, "dd");
    assert_eq!(editor.text(), "Zebra");
    assert_eq!(editor.cursor(), 0);

    // Last line: dd removes the line and the preceding newline.
    editor.set("alpha\nZebra");
    editor.set_cursor("alpha\nZe".len());
    press(&mut ui, &mut client, &mut editor, "dd");
    assert_eq!(editor.text(), "alpha");
    assert_eq!(editor.cursor(), 0);

    // Trailing empty last line: dd removes the preceding newline.
    editor.set("alpha\n");
    editor.set_cursor("alpha\n".len());
    press(&mut ui, &mut client, &mut editor, "dd");
    assert_eq!(editor.text(), "alpha");
    assert_eq!(editor.cursor(), 0);

    // Empty draft: dd is a no-op.
    editor.set("");
    editor.set_cursor(0);
    press(&mut ui, &mut client, &mut editor, "dd");
    assert_eq!(editor.text(), "");
    assert_eq!(editor.cursor(), 0);
}

#[test]
fn overview_opens_on_the_focused_panes_recipient_even_from_a_draft() {
    // A draft pane: the point starts on the draft's recipient, not the header.
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    assert!(client.show_agent("rev"));
    press(&mut ui, &mut client, &mut editor, "\x1b");
    ui.command("client:draft-new color", &mut client, &mut editor);
    assert!(matches!(
        client
            .panes
            .as_ref()
            .and_then(|p| p.focused())
            .map(|p| &p.buffer),
        Some(Buffer::Draft(_))
    ));
    press(&mut ui, &mut client, &mut editor, " ao");
    assert_eq!(client.overview_row(), Some(agent_row("a", "rev")));

    // A focused pane that is not the first: its agent wins over the first pane's.
    let (mut client, _links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    press(&mut ui, &mut client, &mut editor, "\x1b");
    client.panes.as_mut().expect("panes").split(Axis::Columns);
    assert!(client.show_agent("rev"));
    ui.command("client:draft-new color", &mut client, &mut editor);
    press(&mut ui, &mut client, &mut editor, " ao");
    assert_eq!(client.overview_row(), Some(agent_row("a", "rev")));
}

#[test]
fn typing_slash_in_an_empty_editor_runs_the_advertised_owner_command() {
    let (mut client, links) = attached(&["a"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    let mut owner = state(vec![agent("main", "main", true)]);
    owner.commands.push(Command {
        name: "login".into(),
        help: "Sign in".into(),
        args: CommandArgs::Text,
    });
    links[0].push(Event::State {
        incarnation: "inc1".into(),
        seq: 2,
        state: owner,
    });
    client.poll();
    press(&mut ui, &mut client, &mut editor, "/login xai\n");
    assert!(
        matches!(links[0].sent().as_slice(), [(_, Op::Command { agent, line })] if agent == "main" && line == "login xai")
    );
    assert!(editor.is_empty() && client.drafts.iter().next().is_none());
}

#[test]
fn a_typed_slash_command_cannot_follow_focus_or_run_pasted_or_quoted_text() {
    let (mut client, links) = attached(&["a", "b"]);
    let mut ui = ClientUi::default();
    let mut editor = Editor::default();
    client.switch_session("a");
    press(&mut ui, &mut client, &mut editor, "/model");
    client.switch_session("b");
    press(&mut ui, &mut client, &mut editor, "\n");
    assert!(links.iter().all(|link| link.sent().is_empty()));
    assert!(ui.prompt.is_none());
    press(&mut ui, &mut client, &mut editor, "/etc/");
    assert_eq!(editor.text(), "/etc/");
    assert!(ui.prompt.is_none());
    editor.set("quoted ");
    assert_eq!(
        press(&mut ui, &mut client, &mut editor, "/"),
        vec![Effect::Pass]
    );
}
