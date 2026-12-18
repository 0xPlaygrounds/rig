use bevy_ecs::system::RunSystemOnce;
use rig_harness::prelude::*;
use rig_harness::rig_memory::MemoryStore;

use super::*;
use crate::tests::{data, line_of, need, press, push, say, transcript, type_text, view_app};
use crate::{KeyInput, PathCompletion, crossterm::event::Event};

fn assert_order(lines: &[String], expected: &[&str]) {
    let at: Vec<Option<usize>> = expected.iter().map(|text| line_of(lines, text)).collect();
    assert!(at.iter().all(Option::is_some), "{lines:#?}");
    assert!(at.is_sorted(), "{lines:#?}");
}

fn view_on(session: &MemoryStore) -> (App, Entity) {
    let (mut app, agent) = view_app();
    app.insert_resource(data(session));
    (app, agent)
}

fn notify(app: &mut App, notice: Notice) {
    app.world_mut().write_message(notice);
    app.update();
}

#[test]
fn a_notice_stays_before_what_an_edit_adds_to_the_message_it_followed() {
    use rig_core::completion::Message;
    use rig_core::message::UserContent;
    let (mut app, agent) = view_app();
    let note = Deliver::new(agent, "first", DeliveryMode::Inform);
    app.world_mut().trigger(note);
    app.update();
    notify(&mut app, Notice::info(agent, "Interrupted."));
    // A plugin's edit adds a second text to the message, which keeps its id.
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent)
        && let Some(mut entry) = conversation.entry(0)
        && let Message::User { content } = std::sync::Arc::make_mut(&mut entry.message)
    {
        content.push(UserContent::text("second"));
        conversation.splice(..1, [entry], Author::plugin("test"));
    }
    app.update();
    let messages = app
        .world()
        .get::<Conversation>(agent)
        .map(|c| c.messages().len());
    assert_eq!(messages, Some(1));
    let lines = transcript(&mut app, agent);
    assert_order(&lines, &["first", "Interrupted.", "second"]);

    // A compaction that takes the message out keeps the notice in it.
    let world = app.world_mut();
    if let Some(mut conversation) = world.get_mut::<Conversation>(agent) {
        let taken: Vec<_> = conversation.entry(0).into_iter().collect();
        let compaction = Author::plugin("compaction");
        let summary = rig_core::conversation::Entry::new(Message::user("the summary"));
        let spliced = conversation.splice(..1, [summary.by(compaction.clone())], compaction);
        if let Some(summary) = spliced.changed.first() {
            let replaced = crate::Replaced([(*summary, taken)].into());
            world.entity_mut(agent).insert(replaced);
        }
    }
    app.update();
    let lines = transcript(&mut app, agent);
    assert_order(&lines, &["first", "Interrupted.", "second", "the summary"]);
}

#[test]
fn notices_are_kept_for_the_build_a_reload_starts_and_for_no_other_run() {
    let session = MemoryStore::default();
    let build = || {
        let (mut app, agent) = view_on(&session);
        app.world_mut()
            .entity_mut(agent)
            .insert(AgentId("a1".to_owned()));
        assert!(app.world_mut().run_system_once(load_notices).is_ok());
        (app, agent)
    };
    let shown =
        |app: &mut App, agent: Entity, text: &str| line_of(&transcript(app, agent), text).is_some();
    // A run that quits keeps nothing for the next run, nor for a fork,
    // which copies the session's files.
    let (mut app, agent) = build();
    notify(&mut app, Notice::warn(agent, "Shown in the run that quit."));
    app.insert_resource(ExitReason::Quit);
    assert!(app.world_mut().run_system_once(keep_notices).is_ok());
    drop(app);
    let (mut app, agent) = build();
    assert!(!shown(&mut app, agent, "Shown in the run that quit."));
    // A reload keeps them for its build, once.
    notify(&mut app, Notice::warn(agent, "Kept across a reload."));
    app.insert_resource(ExitReason::Reload);
    assert!(app.world_mut().run_system_once(keep_notices).is_ok());
    drop(app);
    let (mut app, agent) = build();
    assert!(shown(&mut app, agent, "Kept across a reload."));
    drop(app);
    let (mut app, agent) = build();
    assert!(!shown(&mut app, agent, "Kept across a reload."));
}

#[test]
fn a_notice_sent_as_a_reload_exits_is_kept_for_its_build() {
    let session = MemoryStore::default();
    let (mut app, _) = view_app();
    // As the session log reports a failed write, at the end of the frame.
    let fail = |mut notices: MessageWriter<Notice>| {
        notices.write(Notice::error(None, "The session is no longer saved: full"));
    };
    app.insert_resource(data(&session))
        .insert_resource(ExitReason::Reload)
        .add_systems(
            rig_ecs::Persist,
            fail.in_set(rig_ecs::WriteLogs)
                .run_if(on_message::<AppExit>),
        );
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    let (mut app, _) = view_on(&session);
    assert!(app.world_mut().run_system_once(load_notices).is_ok());
    let notices = &app.world().resource::<Notices>().shown;
    let texts: Vec<&str> = notices.iter().map(|notice| notice.text.as_str()).collect();
    assert_eq!(texts, ["The session is no longer saved: full"]);
}

#[test]
fn what_was_typed_and_not_sent_is_kept_across_a_reload() {
    let session = MemoryStore::default();
    let (mut app, _) = view_on(&session);
    app.insert_resource(ExitReason::Reload);
    // The draft, not the earlier prompt shown over it, is kept.
    let typed = "/tools draft";
    crate::tests::edit(&mut app, |input| {
        input.set(typed);
        input.set_cursor(0);
        input.up(&["an earlier prompt".to_owned()]);
    });
    assert!(app.world_mut().run_system_once(keep_draft).is_ok());
    drop(app);
    let (mut app, _) = view_on(&session);
    assert!(app.world_mut().run_system_once(load_draft).is_ok());
    assert_eq!(crate::tests::input(&app).text(), typed);
    // Once: the build after this one starts empty.
    let (mut app, _) = view_on(&session);
    assert!(app.world_mut().run_system_once(load_draft).is_ok());
    assert!(crate::tests::input(&app).is_empty());
}

#[test]
fn a_notice_says_which_transcript_draws_it_and_where() {
    use rig_core::completion::Message;
    let (mut app, agent) = view_app();
    let id = AgentId("a1".to_owned());
    app.world_mut().entity_mut(agent).insert(id.clone());
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(agent);
    say(&mut app, agent, Message::user("question"));
    say(&mut app, agent, Message::assistant("answer"));
    // About every agent: drawn where the shown agent was.
    notify(
        &mut app,
        Notice::info(Option::<Entity>::None, "Every agent."),
    );
    say(&mut app, agent, Message::user("next"));
    let world = app.world();
    let notice = world.resource::<crate::view::Notices>().shown.first();
    let conversation = world.get::<Conversation>(agent);
    let written = notice.and_then(|notice| notice.at.as_ref());
    assert_eq!(written.map(|at| &at.agent), Some(&id));
    let shown = conversation.map(|conversation| ShownEntries::new(conversation, None));
    let slot = |id: &AgentId| notice?.slot(id, conversation?, shown.as_ref()?);
    assert_eq!(slot(&id), Some(TranscriptSlot::After(1)));
    assert_eq!(slot(&AgentId("a2".to_owned())), None);
}

#[test]
fn a_notice_about_an_agent_gone_before_it_is_read_is_drawn_in_no_other_transcript() {
    use rig_core::completion::Message;
    let (mut app, agent) = view_app();
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(agent);
    say(&mut app, agent, Message::user("question"));
    // A helper whose model call fails retires in the same pass.
    let helper = spawn_root(app.world_mut(), ()).id();
    app.update();
    app.world_mut().write_message(Notice::error(
        helper,
        "Your last message was taken out of the conversation; send it again.",
    ));
    app.world_mut().despawn(helper);
    app.update();
    let lines = transcript(&mut app, agent);
    assert!(line_of(&lines, "send it again").is_none(), "{lines:#?}");
    assert!(line_of(&lines, "question").is_some(), "{lines:#?}");
}

#[test]
fn a_notice_is_an_item_a_plugin_scrolls_to() {
    let (mut app, agent) = view_app();
    let pane = crate::tests::main_pane(app.world());
    let question = |index: usize| rig_core::completion::Message::user(format!("question {index}"));
    for index in 0..10 {
        say(&mut app, agent, question(index));
    }
    notify(&mut app, Notice::warn(agent, "Rate limited."));
    for index in 10..30 {
        say(&mut app, agent, question(index));
    }
    let notices = app.world().resource::<crate::view::Notices>().shown.len();
    assert_eq!(notices, 1);
    let item = TranscriptItem::Notice(0);
    app.world_mut().trigger(ScrollTo {
        pane,
        item: Some(item.clone()),
        row: ItemRow::Top(0),
    });
    let lines = crate::tests::on_screen(&mut app, agent, 5);
    assert_eq!(lines.first().map(String::as_str), Some("Rate limited."));
    let top = crate::tests::main_view(&app).top().cloned();
    assert_eq!(top, Some((item, 0)));
}

#[test]
fn a_notice_keeps_its_name_once_older_ones_are_dropped() {
    let (mut app, agent) = view_app();
    let pane = crate::tests::main_pane(app.world());
    say(
        &mut app,
        agent,
        rig_core::completion::Message::user("question"),
    );
    let notice =
        |app: &mut App, index: usize| notify(app, Notice::info(agent, format!("notice {index}")));
    let scroll_to = |app: &mut App, item: TranscriptItem| {
        let row = ItemRow::Top(0);
        app.world_mut().trigger(ScrollTo {
            pane,
            item: Some(item),
            row,
        });
        crate::tests::on_screen(app, agent, 5).first().cloned()
    };
    (0..KEPT_NOTICES).for_each(|index| notice(&mut app, index));
    let shown = scroll_to(&mut app, TranscriptItem::Notice(KEPT_NOTICES / 2));
    assert_eq!(shown.as_deref(), Some("notice 100"));
    let top = crate::tests::main_view(&app).top().cloned();
    // The oldest goes; the item named at the top still names that notice.
    notice(&mut app, KEPT_NOTICES);
    let item = top.map(|(item, _)| item);
    assert_eq!(item.and_then(|item| scroll_to(&mut app, item)), shown);
}

/// A transcript of notes of `said`, laid out at 12 columns.
fn laid_out_narrow(said: &[&str]) -> Option<DrawnTranscript> {
    let (mut app, agent) = view_app();
    for text in said {
        let note = Deliver::new(agent, *text, DeliveryMode::Inform);
        app.world_mut().trigger(note);
        app.update();
    }
    let lay_out = move |world: &mut World| {
        crate::TranscriptLayout::lay_out(world, &TranscriptView::default(), agent, 12)
    };
    app.world_mut().run_system_once(lay_out).ok().flatten()
}

#[test]
fn rows_a_line_wrapped_into_rejoin_into_it() {
    let said = [
        "alpha beta  gamma delta epsilon zeta",
        "abcdefghijklmnopqrstuvwxyz",
    ];
    let drawn = need!(laid_out_narrow(&said));
    let rows: Vec<&str> = drawn.rows().iter().map(|row| row.text.as_str()).collect();
    assert!(
        !rows.iter().any(|row| row.contains("gamma delta")),
        "{rows:#?}"
    );
    let lines: Vec<DrawnLine> = drawn.lines().collect();
    for text in said {
        let line = need!(
            lines.iter().find(|line| line.text.ends_with(text)),
            "{text} not rejoined: {lines:#?}"
        );
        assert_eq!(line.text, format!("› {text}"));
        assert!(line.rows.len() > 1, "{rows:#?}");
        let continued = drawn.rows().get(line.rows.clone()).unwrap_or_default();
        let continues = continued.iter().map(|row| row.continues.is_some());
        assert!(
            continues.skip(1).all(|continues| continues),
            "{continued:#?}"
        );
    }
    let total: usize = lines.iter().map(|line| line.rows.len()).sum();
    assert_eq!(total, drawn.rows().len());
}

#[test]
fn a_line_says_where_each_of_its_rows_starts_in_it() {
    let drawn = need!(laid_out_narrow(&["alpha beta  gamma delta epsilon zeta"]));
    let line = need!(
        drawn.lines().find(|line| line.text.contains("gamma")),
        "{drawn:#?}"
    );
    assert_eq!(line.starts.len(), line.rows.len());
    for (row, start) in line.rows.clone().zip(&line.starts) {
        let drawn_row = drawn.rows().get(row).map(|row| row.text.trim_start());
        let from = line.text.get(*start..).unwrap_or_default();
        assert!(
            drawn_row.is_some_and(|text| from.starts_with(text)),
            "{row}: {line:#?}"
        );
        assert_eq!(line.row_at(*start), row);
    }
    let gamma = line.text.find("gamma").unwrap_or_default();
    let row = drawn.rows().get(line.row_at(gamma));
    assert!(
        row.is_some_and(|row| row.text.contains("gamma")),
        "{line:#?}"
    );
    // The blanks a wrap dropped end the row before.
    let blank = line.text.find("  ").unwrap_or_default();
    assert_eq!(line.row_at(blank + 1), line.row_at(blank));
}

#[test]
fn what_comes_back_to_an_agent_not_shown_waits_until_it_is() {
    let (mut app, _) = view_app();
    let other = spawn_root(app.world_mut(), ()).id();
    for text in ["deploy it", "then tag it"] {
        let text = text.to_owned();
        app.world_mut().write_message(Recalled {
            agent: other,
            text,
            why: None,
        });
        app.update();
    }
    assert_eq!(crate::tests::input(&app).text(), "");
    crate::tests::edit(&mut app, |input| input.set("draft"));
    app.world_mut().insert_resource(ShownAgent(Some(other)));
    app.update();
    let back = "deploy it\n\nthen tag it\n\ndraft";
    assert_eq!(crate::tests::input(&app).text(), back);
}

#[test]
fn a_saved_notice_level_reads_only_from_a_word() {
    let read = |level: serde_json::Value| {
        let saved = serde_json::json!({ "agent": null, "at": null, "level": level, "text": "t" });
        serde_json::from_value::<ShownNotice>(saved)
            .ok()
            .map(|notice| notice.level)
    };
    assert_eq!(read("warn".into()), Some(NoticeLevel::Warn));
    assert_eq!(read("debug".into()), Some(NoticeLevel::Info));
    assert_eq!(read(serde_json::json!({ "warn": null })), None);
}

#[test]
fn switching_agents_preserves_after_paste_and_dismissed_completion() {
    use crate::KeyInput;

    use crossterm::event::Event;

    let (mut app, first) = view_app();
    let other = spawn_root(app.world_mut(), ()).id();
    app.add_command(
        "compact",
        "Compact the conversation",
        |_: In<CommandArgs>| {},
    );

    let completion_open = |app: &App| {
        app.world()
            .resource::<TuiView>()
            .completion
            .open()
            .is_some()
    };
    // Pasting `/comp` enters `AfterPaste`; switching agents must not clear it.
    push(&mut app, KeyInput::Event(Event::Paste("/comp".to_owned())));
    app.update();
    assert!(!completion_open(&app));
    app.world_mut().trigger(ShowAgent { entity: other });
    app.update();
    press(&mut app, "left");
    assert!(!completion_open(&app));

    // Dismissing with Esc enters `DismissedAt`; switching agents must keep it dismissed while editing the token.
    press(&mut app, "ctrl+c");
    type_text(&mut app, "/comp");
    assert!(completion_open(&app));
    press(&mut app, "esc");
    assert!(!completion_open(&app));
    app.world_mut().trigger(ShowAgent { entity: first });
    app.update();
    type_text(&mut app, "a");
    assert!(!completion_open(&app));
}

#[test]
fn view_state_isolates_tabs_without_leaking_prompts_history_notices_or_completion() {
    let (mut app, agent) = view_app();
    app.add_command(
        "compact",
        "Compact the conversation",
        |_: In<CommandArgs>| {},
    );

    // Tab A: seed history, type a draft, browse Up so Editor enters Browsing
    // mode, open completion on another prompt, record a notice, refused text,
    // and transcript selection.
    app.world_mut()
        .resource_mut::<PromptHistory>()
        .seed(["tab a old".to_owned()]);
    type_text(&mut app, "tab a draft");
    press(&mut app, "ctrl+a up");
    assert_eq!(crate::tests::input(&app).text(), "tab a old");

    app.world_mut()
        .write_message(Notice::info(Some(agent), "tab a notice"));
    app.world_mut().resource_mut::<TuiView>().refused = Some("/bad".to_owned());
    {
        let mut q = app
            .world_mut()
            .query_filtered::<&mut TranscriptView, With<MainPane>>();
        if let Ok(mut pane) = q.single_mut(app.world_mut()) {
            pane.selected = Some(TranscriptItem::Notice(0));
        }
    }

    // Capture Tab A and switch to a fresh Tab B.
    let tab_a = ViewState::capture(app.world_mut());
    assert_eq!(tab_a.draft, "tab a draft");
    assert_eq!(tab_a.selected, Some(TranscriptItem::Notice(0)));

    // Serialized handoff keeps draft/cursor/selected/top only—never notices,
    // prompt history, refused text, or raw Entity IDs.
    let encoded = serde_json::to_string(&tab_a).unwrap_or_default();
    assert!(encoded.contains("tab a draft"));
    assert!(!encoded.contains("tab a old"));
    assert!(!encoded.contains("tab a notice"));
    assert!(!encoded.contains("/bad"));
    let decoded: ViewState = serde_json::from_str(&encoded).unwrap_or_default();
    assert_eq!(decoded.draft, tab_a.draft);
    assert_eq!(decoded.cursor, tab_a.cursor);
    assert_eq!(decoded.selected, tab_a.selected);
    assert_eq!(decoded.top, tab_a.top);

    ViewState::default().apply(app.world_mut());
    // Open completion on Tab A would also be cleared; run a frame so
    // `history::record` executes and verify Tab A's draft/browsed prompt did
    // NOT leak into Tab B's history.
    app.update();
    assert_eq!(crate::tests::input(&app).text(), "");
    assert!(
        app.world().resource::<PromptHistory>().entries.is_empty(),
        "tab switch must not leak outgoing editor draft or history into new tab"
    );
    assert!(app.world().resource::<Notices>().shown.is_empty());
    assert_eq!(app.world().resource::<TuiView>().refused, None);
    assert!(
        app.world()
            .resource::<TuiView>()
            .completion
            .open()
            .is_none()
    );

    // Tab B: open completion popup, type own draft, record own history/notice.
    type_text(&mut app, "/comp");
    assert!(
        app.world()
            .resource::<TuiView>()
            .completion
            .open()
            .is_some()
    );
    app.world_mut()
        .resource_mut::<PromptHistory>()
        .seed(["tab b prompt".to_owned()]);
    app.world_mut()
        .write_message(Notice::warn(Some(agent), "tab b notice"));
    let tab_b = ViewState::capture(app.world_mut());
    assert_eq!(tab_b.draft, "/comp");

    // Switch back to Tab A: completion resets cleanly, Tab A's draft/history/
    // notices/refused/selection return without Tab B leaking in.
    tab_a.apply(app.world_mut());
    app.update();
    assert_eq!(crate::tests::input(&app).text(), "tab a draft");
    assert!(
        app.world()
            .resource::<TuiView>()
            .completion
            .open()
            .is_none(),
        "switching tabs must close previous tab's completion popup"
    );
    assert_eq!(
        app.world().resource::<PromptHistory>().entries,
        vec!["tab a old".to_owned()]
    );
    assert_eq!(app.world().resource::<Notices>().shown.len(), 1);
    assert_eq!(
        app.world()
            .resource::<Notices>()
            .shown
            .first()
            .map(|n| n.text.as_str()),
        Some("tab a notice")
    );
    assert_eq!(
        app.world().resource::<TuiView>().refused.as_deref(),
        Some("/bad")
    );
}

#[test]
fn view_state_never_captures_question_answer_input() {
    let (mut app, _) = view_app();
    type_text(&mut app, "my real draft");
    let ask_entity = app.world_mut().spawn_empty().id();
    {
        let mut q = app
            .world_mut()
            .query_filtered::<&mut Editor, With<MainEditor>>();
        if let Ok(mut editor) = q.single_mut(app.world_mut()) {
            editor.answer(ask_entity, "sensitive answer");
        }
    }
    let captured = ViewState::capture(app.world_mut());
    assert_eq!(captured.draft, "my real draft");
    assert_eq!(captured.cursor, "my real draft".len());
}

#[test]
fn path_completion_supplied_never_walks_local_fs_and_completes_agent_paths() {
    let (mut app, _) = view_app();
    // Simulate an attached unconnected tab: no ShownAgent, PathCompletion::loading().
    app.world_mut().resource_mut::<ShownAgent>().0 = None;
    app.insert_resource(PathCompletion::loading());

    type_text(&mut app, "@rem");
    assert!(
        app.world()
            .resource::<crate::complete::FileIndex>()
            .root()
            .is_none(),
        "PathCompletion::loading must never start a local filesystem watch or walk"
    );
    assert!(
        app.world()
            .resource::<TuiView>()
            .completion
            .open()
            .is_none()
    );

    // Inject agent-supplied paths: completion updates immediately without local FS access.
    app.insert_resource(PathCompletion::supplied([
        "remote/lib.rs".to_owned(),
        "remote/main.rs".to_owned(),
    ]));
    app.update();
    assert!(
        app.world()
            .resource::<crate::complete::FileIndex>()
            .root()
            .is_none(),
        "PathCompletion::supplied must never touch the local filesystem"
    );
    let open = app.world().resource::<TuiView>().completion.open().cloned();
    assert!(open.is_some(), "supplied paths should open @ completion");
    if let Some(list) = open {
        let texts: Vec<&str> = list.items.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, vec!["remote/lib.rs", "remote/main.rs"]);
    }
}

#[test]
fn local_attachments_disabled_skips_dropped_image_path_probing() {
    let (mut app, _) = view_app();
    let img = std::env::temp_dir().join(format!("rig-tui-remote-paste-{}.png", std::process::id()));
    assert!(std::fs::write(&img, b"png").is_ok());
    let pasted = img.to_string_lossy().into_owned();

    // Remote session: LocalAttachments(false) pastes raw text instead of `@path`.
    app.insert_resource(LocalAttachments(false));
    app.update();
    push(&mut app, KeyInput::Event(Event::Paste(pasted.clone())));
    app.update();
    assert_eq!(crate::tests::input(&app).text(), pasted);

    // Local session: LocalAttachments(true) converts dropped image file into `@path `.
    app.insert_resource(LocalAttachments(true));
    ViewState::default().apply(app.world_mut());
    app.update();
    push(&mut app, KeyInput::Event(Event::Paste(pasted.clone())));
    app.update();
    assert!(
        crate::tests::input(&app).text().starts_with('@'),
        "local session should still attach dropped image files as @path, got {:?}",
        crate::tests::input(&app).text()
    );

    let _ = std::fs::remove_file(&img);
}
