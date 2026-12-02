use bevy_ecs::system::RunSystemOnce;
use rig_harness::rig_core::completion::{CompletionRequest, Document, ToolDefinition};
use rig_harness::rig_core::effect::{Answered, Disposition, EffectRecord};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport};
use rig_harness::rig_core::message::ToolName;
use rig_harness::rig_core::serde_json::json;
use rig_harness::rig_core::test_utils::{MockCompletionModel, MockStreamEvent};
use rig_harness::rig_core::tool::{FileChange, Lines, ToolOutput, ToolResultContext};
use rig_harness::rig_ecs::spawn::spawn_root;
use rig_harness::rig_ecs::tools::ResultFilter;
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, app_on, calls, collect, log_ended, reply, run_until,
    scripted_models,
};

use super::*;
use crate::coding_tools::{AttachPlugin, EditTool, ShellTool};
use crate::telemetry::effect_log::EffectLogPlugin;

/// Pieces of the secrets [`a_session_with_the_plugin_holds_no_key`] puts
/// in, each long enough that no other text holds it.
const FRAGMENTS: [&str; 9] = [
    // Typed in the message.
    "abcdefghijklmnop1234",
    // The name of a file the message names that is not there, which a
    // notice quotes.
    "nofilenofilenofile",
    // In the system prompt, as from an AGENTS.md.
    "agentsmd12345678",
    // In a file the message names.
    "hunter2hunter2",
    // Printed by a command: a token and a private key block's body.
    "printedprintedprinted",
    "MIIEsecretbody",
    // On a line next to the one an edit changed.
    "edited12345678",
    // Added to every tool result by a reviewer, in place.
    "reviewed12345678",
    // Streamed by the model in pieces.
    "uvwxyz0123456789",
];

/// What the session's agent ends up holding, and what its two logs and the
/// streamed text hold, after a turn that meets a secret everywhere one
/// comes in: the message, a file it names, a command's output, an edit's
/// diff, a reviewer's edit and the model's reply, streamed in pieces.
fn a_session_meeting_secrets(redacting: bool) -> (String, String) {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("redact-{redacting}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(dir.join("secret.txt"), "PASSWORD=hunter2hunter2\n").ok();
    std::fs::write(dir.join("notes.txt"), "one\nTOKEN=edited12345678\nthree\n").ok();
    // It prints secrets its own text does not hold: the model's call is
    // redacted as it streams, so a key in it would run redacted.
    let printed = "printf 'GITHUB_TO''KEN=ghp_''print''edprint''edprinted00000\\n\
        -----BEG''IN RSA PRIVATE KEY-----\\nMIIE''secretbody\\n-----END RSA PRIVATE KEY-----\\n\
        after\\n'";
    let edits = json!([{ "old_text": "one", "new_text": "ONE" }]);
    let pieces = [
        "Use GITHUB_TOKEN=gh",
        "p_abcdefghijklmnopqrst",
        "uvwxyz0123456789 now.",
    ];
    let mut streamed: Vec<_> = pieces
        .iter()
        .map(|piece| MockStreamEvent::text(*piece))
        .collect();
    streamed.push(MockStreamEvent::final_response_with_default_usage());
    let model = MockCompletionModel::from_stream_turns([
        calls("s1", "shell", json!({ "command": printed })),
        calls("e1", "edit", json!({ "path": "notes.txt", "edits": edits })),
        streamed,
    ]);
    let store = MemoryStore::default();
    let (mut app, wakes) = app_on(&store);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            EffectLogPlugin,
            AttachPlugin,
            ShellTool,
            EditTool,
        ))
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_systems(AgentPass, review.in_set(ReviewSystems::Edit));
    collect::<StreamDelta>(&mut app);
    collect::<Notice>(&mut app);
    if redacting {
        app.add_plugins(RedactPlugin);
    }
    app.finish();
    app.cleanup();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(
        world,
        (ModelChoice("test/model".to_owned()), WorkDir(dir.clone())),
    )
    .id();
    world.spawn(PromptSection::new(
        400,
        "deploy",
        "Deploy with TOKEN=agentsmd12345678.",
    ));
    let said = "Go, with my key sk-proj-abcdefghijklmnop1234 and @secret.txt and \
        @ghp_nofilenofilenofilenofilenofile123456.txt";
    world.trigger(Deliver::new(agent, said, DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    app.update();
    std::fs::remove_dir_all(&dir).ok();
    let world = app.world();
    let shown: String = world
        .resource::<Collected<StreamDelta>>()
        .0
        .iter()
        .filter_map(|delta| match &delta.event {
            StreamEvent::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let held = world
        .get::<Conversation>(agent)
        .map(|conversation| format!("{:?}", conversation.messages()))
        .unwrap_or_default();
    let logs = store.logs().unwrap_or_default();
    let mut saved: Vec<u8> = logs
        .iter()
        .flat_map(|log| store.read_log(log).unwrap_or_default())
        .collect();
    let effects = store.read_file(rig_cassette::effect_log::jsonl::SESSION_EFFECT_LOG);
    saved.extend(effects.unwrap_or_default());
    let noticed: Vec<&str> = world
        .resource::<Collected<Notice>>()
        .0
        .iter()
        .map(|notice| notice.text.as_str())
        .collect();
    let all = format!(
        "{shown}\n{held}\n{noticed:?}\n{}",
        String::from_utf8_lossy(&saved)
    );
    (shown, all)
}

/// A reviewer that adds a key to every tool result, in place.
fn review(mut answers: Query<&mut Outcome, (ToolCalls, Added<Outcome>)>) {
    for mut outcome in &mut answers {
        if let Ok(Answered::ToolResult { result }) = &outcome.0 {
            let text = result.output().render();
            let edited = format!("{text}\nAPI_KEY=reviewed12345678");
            let result = result.clone().with_output(ToolOutput::text(edited));
            outcome.0 = Ok(Answered::ToolResult { result });
        }
    }
}

/// With the plugin, no secret reaches the streamed text, the conversation,
/// the session log or the effect log, a key in the system prompt included;
/// without it, every one does.
#[test]
fn a_session_with_the_plugin_holds_no_key() {
    let (shown, all) = a_session_meeting_secrets(true);
    assert!(
        shown.starts_with("Use GITHUB_TOKEN=‹SECRET_") && shown.ends_with("› now."),
        "{shown}"
    );
    for fragment in FRAGMENTS {
        assert!(!all.contains(fragment), "{fragment} in {all}");
    }
    assert!(all.contains("TOKEN=‹SECRET_"), "{all}");
    let (shown, all) = a_session_meeting_secrets(false);
    assert_eq!(
        shown,
        "Use GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789 now."
    );
    for fragment in FRAGMENTS {
        assert!(all.contains(fragment), "{fragment} not in {all}");
    }
}

/// A text event of `part`.
fn text(part: u32, text: &str) -> Relayed {
    Relayed::Item(Item::Event(StreamEvent::Text {
        part: Part::new(part),
        text: text.to_owned(),
    }))
}

/// A reply's stream comes out redacted: a key in a text part stays held
/// while another part opens and streams, a tool call's arguments go out
/// whole at its end, and what a part holds goes out before its end.
#[test]
fn a_reply_streams_redacted_however_its_parts_interleave() {
    let mut redacting = redact_stream(Secrets::default());
    let event = |event: StreamEvent| Relayed::Item(Item::Event(event));
    let end = |part: u32| {
        event(StreamEvent::End {
            part: Part::new(part),
            content: AssistantContent::text("ended"),
        })
    };
    let items = [
        text(0, "Here: ghp_abcdefghijklmnopqrst"),
        event(StreamEvent::Reasoning {
            part: Part::new(1),
            text: "thinking ".to_owned(),
        }),
        text(0, "uvwxyz0123456789 done"),
        event(StreamEvent::Arguments {
            part: Part::new(2),
            json: r#"{"command":"echo \nGITHUB_TOKEN=ghp_abcdefghij"#.to_owned(),
        }),
        event(StreamEvent::Arguments {
            part: Part::new(2),
            json: r#"klmnopqrstuvwxyz0123456789"}"#.to_owned(),
        }),
        end(2),
        end(0),
    ];
    let out: Vec<StreamEvent> = items
        .into_iter()
        .flat_map(&mut redacting)
        .filter_map(|item| match item {
            Relayed::Item(Item::Event(event)) => Some(event),
            _ => None,
        })
        .collect();
    let joined = |wanted: fn(&StreamEvent) -> Option<&str>| -> String {
        out.iter().filter_map(wanted).collect()
    };
    let shown = joined(|event| match event {
        StreamEvent::Text { text, .. } => Some(text),
        _ => None,
    });
    let thought = joined(|event| match event {
        StreamEvent::Reasoning { text, .. } => Some(text),
        _ => None,
    });
    assert_eq!(
        (shown.as_str(), thought.as_str()),
        ("Here: ‹SECRET_1› done", "thinking ")
    );
    let arguments: Vec<usize> = (0..out.len())
        .filter(|&at| matches!(out.get(at), Some(StreamEvent::Arguments { .. })))
        .collect();
    assert_eq!(arguments.len(), 1, "{out:?}");
    let ends_after = arguments.first().and_then(|&at| out.get(at + 1));
    assert!(matches!(ends_after, Some(StreamEvent::End { part, .. }) if *part == Part::new(2)));
    let arguments = joined(|event| match event {
        StreamEvent::Arguments { json, .. } => Some(json),
        _ => None,
    });
    assert_eq!(arguments, r#"{"command":"echo \nGITHUB_TOKEN=‹SECRET_1›"}"#);
    // The last of the text goes out before its part's end.
    let last_text = out
        .iter()
        .rposition(|event| matches!(event, StreamEvent::Text { .. }));
    let text_end = out
        .iter()
        .rposition(|event| matches!(event, StreamEvent::End { part, .. } if *part == Part::new(0)));
    assert!(last_text < text_end, "{out:?}");
}

/// An answer, the one a stop would give, the facts a call published and a
/// line a view hands back are redacted as they come; a changed file's old
/// text, and a plugin's own answer, such as a typed answer to its question,
/// are not.
#[test]
fn whatever_comes_in_is_redacted_as_it_comes() {
    let mut world = World::new();
    world.insert_resource(Secrets::default());
    world.add_observer(redact_outcome);
    world.add_observer(redact_if_stopped);
    world.add_observer(redact_facts);
    let key = "sk-proj-abcdefghijklmnop1234";
    let failed = Outcome(Err(ErrorReport::new(
        ErrorKind::Cancelled,
        format!("no {key}"),
    )));
    let printed = ToolResult::success(ToolOutput::text(format!("printed {key}")));
    let block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----\n";
    let hunk = |lines: Vec<HunkLine>| Hunk {
        old: Lines { start: 1, count: 1 },
        new: Lines { start: 1, count: 1 },
        lines,
    };
    let same = hunk(vec![
        HunkLine::Same(format!("{key}\n")),
        HunkLine::Added("new\n".to_owned()),
    ]);
    let keyed = hunk(
        block
            .lines()
            .map(|line| HunkLine::Added(format!("{line}\n")))
            .collect(),
    );
    let changes = FilesChanged(vec![
        FileChange::modified("a.rs", 1, 1)
            .with_hunks(vec![same])
            .with_before_text(format!("old {key}\n")),
        FileChange::created("id_rsa", 3).with_hunks(vec![keyed]),
        FileChange::created(format!("{key}.txt"), 1),
    ]);
    let mut context = ToolContext::new();
    assert!(context.insert_result(changes).is_ok());
    let asked = Outcome(Ok(Answered::Custom {
        payload: json!({ "text": key }),
    }));
    let asked = world.spawn(asked).id();
    let answer = world
        .get::<Outcome>(asked)
        .map(|outcome| format!("{:?}", outcome.0));
    assert!(answer.is_some_and(|answer| answer.contains(key)));
    let entities = [
        world.spawn(failed).id(),
        world.spawn(IfStopped(Outcome::from(printed))).id(),
        world.spawn(Published(context.result_context())).id(),
    ];
    let [failed, stopped, published] = entities;
    let error = world
        .get::<Outcome>(failed)
        .and_then(|outcome| outcome.0.as_ref().err());
    assert_eq!(
        error.map(|report| report.message.as_str()),
        Some("no ‹SECRET_1›")
    );
    let stopped = world
        .get::<IfStopped>(stopped)
        .map(|stopped| stopped.0.tool_result());
    let stopped = stopped.map(|result| result.output().render());
    assert_eq!(stopped.as_deref(), Some("printed ‹SECRET_1›"));
    let facts: Option<ToolResultContext> = world
        .get::<Published>(published)
        .map(|facts| facts.0.clone());
    let changed = facts.and_then(|facts| facts.get::<FilesChanged>().ok().flatten());
    let changed = changed.unwrap_or_default();
    let first = changed.0.first();
    assert_eq!(
        first.and_then(|change| change.before_text.as_deref()),
        Some(format!("old {key}\n").as_str())
    );
    let line = first
        .and_then(|change| change.hunks.first())
        .and_then(|hunk| hunk.lines.first());
    assert_eq!(line.map(HunkLine::text), Some("‹SECRET_1›\n"));
    // A key block is in no one line: the change keeps no hunks.
    assert_eq!(changed.0.get(1).map(|change| change.hunks.len()), Some(0));
    // A file named after a secret.
    let named = changed.0.get(2).map(|change| change.path.as_str());
    assert_eq!(named, Some("‹SECRET_1›.txt"));

    // A refused command's line, handed back.
    world.init_resource::<Messages<Recalled>>();
    world.write_message(Recalled {
        agent: Entity::PLACEHOLDER,
        text: format!("/missing {key}"),
        why: Some(format!("No command `/missing {key}`.")),
    });
    assert!(world.run_system_once(redact_recalled).is_ok());
    let mut recalled = world.resource_mut::<Messages<Recalled>>();
    let texts: Vec<_> = recalled
        .drain()
        .map(|recalled| (recalled.text, recalled.why))
        .collect();
    let refused = Some("No command `/missing ‹SECRET_1›`.".to_owned());
    assert_eq!(texts, [("/missing ‹SECRET_1›".to_owned(), refused)]);
}

/// A command's output loses its secrets line by line; a private key block
/// goes out as one placeholder with its first line, and the whole block is
/// what a call naming it gets.
#[test]
fn a_private_key_block_is_one_placeholder_for_the_whole_block() {
    let (mut block, secrets) = (None, Secrets::default());
    let lines = [
        "GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789\n",
        "-----BEGIN RSA PRIVATE KEY-----\n",
        "MIIEsecretbody\n",
        "-----END RSA PRIVATE KEY-----\n",
        "after\n",
    ];
    let kept: Vec<String> = lines
        .iter()
        .map(|line| redact_line(line, &mut block, &secrets))
        .collect();
    let shown = [
        "GITHUB_TOKEN=‹SECRET_1›\n",
        "‹SECRET_2›\n",
        "",
        "",
        "after\n",
    ];
    assert_eq!(kept, shown);
    let key = lines.get(1..4).map(|key| key.concat()).unwrap_or_default();
    assert_eq!(secrets.reveal("‹SECRET_2›"), key);
    // A block that never ends stops holding lines past its most.
    let opening = "-----BEGIN RSA PRIVATE KEY-----\n";
    assert_eq!(redact_line(opening, &mut block, &secrets), "‹SECRET_3›\n");
    let body = format!("{}\n", "A".repeat(63));
    let held = (0..BLOCK_MOST / body.len()).map(|_| redact_line(&body, &mut block, &secrets));
    assert_eq!(held.collect::<String>(), "");
    assert_eq!(redact_line("ls\n", &mut block, &secrets), "ls\n");
    assert!(secrets.reveal("‹SECRET_3›").len() <= BLOCK_MOST + body.len());
}

/// A message going to its agent is redacted: its text, an attached file
/// and its label, and an image's link and label, but not an image's data.
/// One a gate took, such as a line answering a question, reaches the gate
/// as typed.
#[test]
fn a_message_is_redacted_unless_a_gate_took_it() {
    let mut world = World::new();
    let secrets = Secrets::default();
    let data = png(&secrets);
    world.insert_resource(secrets);
    let key = "sk-proj-abcdefghijklmnop1234";
    let mut message = Incoming::new(format!("my {key}"), DeliveryMode::Queue);
    message.parts.push(MessagePart::Attachment(Attachment {
        label: "secret.txt".to_owned(),
        content: UserContent::text(format!("PASSWORD={key}")),
    }));
    let document = message::DocumentContent {
        data: message::DocumentData::Text(format!("token {key}")),
        media_type: None,
        additional_params: None,
    };
    message.parts.push(MessagePart::Attachment(Attachment {
        label: format!("notes-{key}.md"),
        content: UserContent::Document(document),
    }));
    let image = message::Image {
        data: message::DocumentSourceKind::Url(format!("https://example.com/a.png?token={key}")),
        ..Default::default()
    };
    message.parts.push(MessagePart::Attachment(Attachment {
        label: format!("{key}.png"),
        content: UserContent::Image(image),
    }));
    let pasted = message::Image {
        data: message::DocumentSourceKind::Base64(data.clone()),
        ..Default::default()
    };
    message.parts.push(MessagePart::Attachment(Attachment {
        label: "pasted.png".to_owned(),
        content: UserContent::Image(pasted),
    }));
    let sent = world.spawn((message, Decision::default())).id();
    let mut taken = Decision::default();
    taken.decide(Decider::Person, Outcome::custom("answer"));
    let answer = Incoming::new(format!("here: {key}"), DeliveryMode::Queue);
    let answer = world.spawn((answer, taken)).id();
    assert!(world.run_system_once(redact_messages).is_ok());
    let texts = |entity| {
        let parts = world
            .get::<Incoming>(entity)
            .map(|message| message.parts.clone());
        let texts = parts
            .unwrap_or_default()
            .into_iter()
            .map(|part| match part {
                MessagePart::Text(text) => text,
                MessagePart::Attachment(attachment) => {
                    format!("{} {:?}", attachment.label, attachment.content)
                }
            });
        texts.collect::<Vec<_>>().join(" ")
    };
    let sent = texts(sent);
    assert!(
        sent.starts_with("my ‹SECRET_2› ") && sent.contains("PASSWORD=‹SECRET_2›"),
        "{sent}"
    );
    assert!(!sent.contains(key), "{sent}");
    assert!(sent.contains(&data), "a pasted image's data is whole");
    assert_eq!(texts(answer), format!("here: {key}"));
}

/// A command's output is redacted line by line before the tool spills,
/// shows or keeps it, and a call that never settles is committed through
/// the plugin's result filter; without the plugin the spilled key shows.
#[test]
fn a_spilled_commands_output_holds_no_key() {
    for redacting in [true, false] {
        let exe = std::env::current_exe().unwrap_or_default();
        let dir = exe.with_file_name(format!("redact-spill-{redacting}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let (mut app, wakes) = app_on(&MemoryStore::default());
        app.insert_resource(Scratch(Some(dir.clone())))
            .add_plugins((AgentPlugin, ShellTool));
        if redacting {
            app.add_plugins(RedactPlugin);
        }
        app.finish();
        app.update();
        let world = app.world_mut();
        let agent = spawn_root(world, ()).id();
        // Its own text holds no key: the model's call would be redacted.
        let printed =
            "printf 'GITHUB_TO''KEN=ghp_''abcdefghijklmnopqrstuvwxyz0123456789\\n'; seq 1 3000";
        let args = json!({ "command": printed });
        let call = rig_harness_test_support::start_call(world, agent, ("shell", "s1"), args);
        let answered =
            |world: &World| call.is_some_and(|call| world.get::<Outcome>(call).is_some());
        run_until(&mut app, &wakes, answered);
        let spilled = std::fs::read_to_string(dir.join("spill").join("shell-1.txt"));
        std::fs::remove_dir_all(&dir).ok();
        let spilled = spilled.unwrap_or_default();
        assert!(spilled.contains("TOKEN="), "{spilled:.200}");
        assert_eq!(spilled.contains("ghp_"), !redacting, "{spilled:.200}");
        if redacting {
            let filter = app.world().resource::<ResultFilter>();
            let printed = ToolResult::success(ToolOutput::text("GITHUB_TOKEN=abcdefgh12345678"));
            let filtered = (filter.0)(&Outcome::from(printed));
            let filtered = filtered.map(|answer| answer.tool_result().output().render());
            assert!(filtered.is_some_and(|text| text.starts_with("GITHUB_TOKEN=‹SECRET_")));
        }
    }
}

/// A key block across a diff's lines takes its hunks, whatever the lines
/// end with, and an old last line with no ending runs into nothing.
#[test]
fn a_key_block_takes_the_hunks_whatever_its_lines_end_with() {
    for end in ["\n", "\r\n", "\r"] {
        let block = [
            "-----BEGIN RSA PRIVATE KEY-----",
            "MIIEowIBAAKCAQEAabc",
            "-----END RSA PRIVATE KEY-----",
        ];
        let old = HunkLine::Removed("old".to_owned());
        let added = block.map(|line| HunkLine::Added(format!("{line}{end}")));
        let mut hunks = vec![Hunk {
            old: Lines { start: 1, count: 1 },
            new: Lines { start: 1, count: 3 },
            lines: [old].into_iter().chain(added).collect(),
        }];
        assert!(redact_hunks(&mut hunks, &Secrets::default()));
        assert!(hunks.is_empty(), "{end:?}");
    }
}

/// A prompt the terminal view keeps is kept redacted, for Up and the file
/// other sessions read, its secrets and placeholders as `[REDACTED]`,
/// which names none.
#[cfg(feature = "tui")]
#[test]
fn a_prompt_kept_for_up_is_kept_redacted() {
    let mut world = World::new();
    let mut history = rig_tui::PromptHistory::default();
    history.entries = vec![
        "deploy with GITHUB_TOKEN=abcdefgh12345678".to_owned(),
        "then hunter2hunter2 and ‹SECRET_1› again".to_owned(),
    ];
    world.insert_resource(history);
    let secrets = Secrets::default();
    let _ = secrets.text("PASSWORD=hunter2hunter2");
    world.insert_resource(secrets);
    assert!(world.run_system_once(redact_history).is_ok());
    let entries = &world.resource::<rig_tui::PromptHistory>().entries;
    assert_eq!(
        entries,
        &[
            "deploy with GITHUB_TOKEN=[REDACTED]",
            "then [REDACTED] and [REDACTED] again"
        ]
    );
}

/// A prompt seeded from a conversation the terminal view shows, such as a
/// resumed one's, comes back with the first Up as `[REDACTED]`.
#[cfg(feature = "tui")]
#[test]
fn a_prompt_seeded_from_a_shown_conversation_comes_back_redacted() {
    let store = MemoryStore::default();
    let (mut app, _wakes) = app_on(&store);
    app.add_plugins((AgentPlugin, RedactPlugin))
        .insert_resource(rig_tui::TuiTestScreen::new(100, 30));
    rig_harness_test_support::tui_view(&mut app);
    app.finish();
    app.cleanup();
    app.update();
    let mut conversation = rig_harness::rig_core::conversation::Conversation::new();
    conversation.push(rig_harness::rig_core::completion::Message::user(
        "deploy ‹SECRET_1› now",
    ));
    let agent = spawn_root(app.world_mut(), Conversation::from(conversation)).id();
    app.world_mut()
        .trigger(rig_tui::ShowAgent { entity: agent });
    rig_harness_test_support::press(&mut app, "up");
    let world = app.world_mut();
    let mut input = world.query_filtered::<&rig_tui::Editor, With<rig_tui::MainEditor>>();
    let typed = input
        .single(world)
        .ok()
        .map(|input| input.text().to_owned());
    assert_eq!(typed.as_deref(), Some("deploy [REDACTED] now"));
}

/// A tool call that names a placeholder runs with its secret, found again
/// in its output though it shows there bare, while the model's requests,
/// the conversation and the call every view reads keep the placeholder;
/// one naming a placeholder this run does not know is refused.
#[test]
fn a_call_naming_a_placeholder_runs_with_its_secret() {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("redact-reveal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    // A password: no shape finds it again, only its name, which the call's
    // output leaves out.
    let key = "hunter2hunter2";
    let command = "printf %s ‹SECRET_1› > out.txt && cat out.txt";
    let model = MockCompletionModel::from_stream_turns([
        calls("s1", "shell", json!({ "command": command })),
        calls("s2", "shell", json!({ "command": "echo ‹SECRET_7›" })),
        calls("s3", "shell", json!({ "command": "echo ‹SECRET_2›" })),
        reply("Done."),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(scripted_models([("test/model", &model)]))
        .add_plugins((AgentPlugin, ShellTool, RedactPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(
        world,
        (ModelChoice("test/model".to_owned()), WorkDir(dir.clone())),
    )
    .id();
    // A key in the system prompt, such as in an AGENTS.md, is sent as a
    // placeholder too.
    world.spawn(PromptSection::new(
        400,
        "deploy",
        "Deploy with TOKEN=prompted12345678.",
    ));
    let said = format!("Save DB_PASSWORD={key} to out.txt; API_KEY=\"two words here\"");
    world.trigger(Deliver::new(agent, said, DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    let written = std::fs::read_to_string(dir.join("out.txt")).unwrap_or_default();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(written, key);
    let world = app.world_mut();
    let held = world
        .get::<Conversation>(agent)
        .map(|conversation| format!("{:?}", conversation.messages()))
        .unwrap_or_default();
    assert!(held.contains("‹SECRET_1›") && !held.contains(key), "{held}");
    assert!(
        held.contains("‹SECRET_7› is not a secret this run knows"),
        "{held}"
    );
    // A secret a shell would read as code is not put in a command.
    let special = "‹SECRET_2› holds characters a shell reads as code";
    assert!(
        held.contains(special) && !held.contains("two words"),
        "{held}"
    );
    let mut requests = world.query::<&ToolRequest>();
    let asked: Vec<String> = requests
        .iter(world)
        .map(|request| format!("{:?}", request.call.function.arguments))
        .collect();
    assert!(asked.iter().all(|args| !args.contains(key)), "{asked:?}");
    // What the model was sent: placeholders only.
    let sent = format!("{:?}", model.requests());
    assert!(
        !sent.contains(key) && !sent.contains("prompted12345678"),
        "{sent}"
    );
    assert!(sent.contains("TOKEN=‹SECRET_"), "{sent}");
}

/// The tool-call arguments every Prepare and Gate system saw, by the last
/// Prepare position and in Gate.
#[derive(Resource, Default)]
struct ArgumentsSeen(Vec<String>);

fn see_arguments(requests: Query<&ToolRequest>, mut seen: ResMut<ArgumentsSeen>) {
    for request in &requests {
        let args = format!("{:?}", request.call.function.arguments);
        if !seen.0.contains(&args) {
            seen.0.push(args);
        }
    }
}

/// A secret is put back only as the tool runs: no Prepare or Gate system,
/// however late, sees it in the call's arguments.
#[test]
fn no_prepare_or_gate_system_sees_a_revealed_secret() {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("redact-prepare-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    let key = "hunter2hunter2";
    let model = MockCompletionModel::from_stream_turns([
        calls(
            "s1",
            "shell",
            json!({ "command": "printf %s ‹SECRET_1› > out.txt" }),
        ),
        reply("Done."),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(scripted_models([("test/model", &model)]))
        .add_plugins((AgentPlugin, ShellTool, RedactPlugin))
        .init_resource::<ArgumentsSeen>()
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_systems(
            AgentPass,
            (
                see_arguments.in_set(PrepareSystems::Fit),
                see_arguments.in_set(Stage::Gate),
            ),
        );
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(
        world,
        (ModelChoice("test/model".to_owned()), WorkDir(dir.clone())),
    )
    .id();
    let said = format!("Save DB_PASSWORD={key} to out.txt");
    world.trigger(Deliver::new(agent, said, DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    let written = std::fs::read_to_string(dir.join("out.txt")).unwrap_or_default();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(written, key, "the tool ran with the secret");
    let seen = &app.world().resource::<ArgumentsSeen>().0;
    assert!(
        !seen.is_empty() && seen.iter().all(|args| !args.contains(key)),
        "{seen:?}"
    );
}

/// A run after a restart hands out numbers after the session's last, so an
/// old placeholder names no new secret.
#[test]
fn a_later_run_never_gives_an_old_number_to_a_new_secret() {
    let mut world = World::new();
    world.insert_resource(Secrets::default());
    world.insert_resource(Issued(3));
    assert!(world.run_system_once(keep_count).is_ok());
    let secrets = world.resource::<Secrets>().clone();
    let text = secrets.text("TOKEN=abcdefgh12345678").into_owned();
    assert_eq!(text, "TOKEN=‹SECRET_4›");
    assert_eq!(
        secrets.reveal("‹SECRET_2› ‹SECRET_4›"),
        "‹SECRET_2› abcdefgh12345678"
    );
    assert!(world.run_system_once(keep_count).is_ok());
    assert_eq!(world.resource::<Issued>().0, 4);
}

/// A secret the run learned is found again where it shows bare, without the
/// name that made it one, such as a password a call printed.
#[test]
fn a_known_secret_is_found_again_where_it_shows_bare() {
    let secrets = Secrets::default();
    assert_eq!(
        secrets.text("DB_PASSWORD=hunter2hunter2"),
        "DB_PASSWORD=‹SECRET_1›"
    );
    assert_eq!(secrets.text("hunter2hunter2\n"), "‹SECRET_1›\n");
    let printed = json!({ "output": "it is hunter2hunter2" });
    let redacted = secrets.redacted(&printed);
    assert_eq!(redacted, Some(json!({ "output": "it is ‹SECRET_1›" })));
    // Learned from a later string, it is found in an earlier one too.
    let fresh = Secrets::default();
    let both = json!({ "a": "hunter3hunter3", "z": "DB_PASSWORD=hunter3hunter3" });
    let redacted = fresh.redacted(&both);
    let found = json!({ "a": "‹SECRET_1›", "z": "DB_PASSWORD=‹SECRET_1›" });
    assert_eq!(redacted, Some(found));
}

/// A message delivered after the agent loop of the frame the app exits on,
/// which the exit keeps for the restart, and what a running call answers if
/// stopped, changed in place that frame, are redacted before the exit
/// keeps them; the count of numbers handed out is saved with them.
#[test]
fn what_the_exit_frame_keeps_is_redacted() {
    let store = MemoryStore::default();
    let (mut app, _) = app_on(&store);
    app.add_plugins((AgentPlugin, SessionLogPlugin, RedactPlugin));
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let quiet = ToolResult::success(ToolOutput::text("so far nothing"));
    let call = world.spawn(IfStopped(Outcome::from(quiet))).id();
    // After `AgentLoop`, in the frame that exits.
    app.add_systems(
        PostUpdate,
        move |mut stopped: Query<&mut IfStopped>,
              mut commands: Commands,
              mut exits: MessageWriter<AppExit>,
              mut done: Local<bool>| {
            if std::mem::replace(&mut *done, true) {
                return;
            }
            let said = "deploy with DB_PASSWORD=hunter2hunter2";
            commands.trigger(Deliver::new(agent, said, DeliveryMode::Queue));
            if let Ok(mut stopped) = stopped.get_mut(call) {
                let printed =
                    ToolResult::success(ToolOutput::text("GITHUB_TOKEN=abcdefgh12345678"));
                stopped.0 = Outcome::from(printed);
            }
            exits.write(AppExit::Success);
        },
    );
    app.update();
    let stopped = app
        .world()
        .get::<IfStopped>(call)
        .map(|stopped| stopped.0.tool_result());
    let stopped = stopped
        .map(|result| result.output().render())
        .unwrap_or_default();
    assert!(stopped.starts_with("GITHUB_TOKEN=‹SECRET_"), "{stopped}");
    let logs = store.logs().unwrap_or_default();
    let saved: Vec<u8> = logs
        .iter()
        .flat_map(|log| store.read_log(log).unwrap_or_default())
        .collect();
    let saved = String::from_utf8_lossy(&saved);
    assert!(
        saved.contains("DB_PASSWORD=‹SECRET_") && !saved.contains("hunter2"),
        "{saved}"
    );
    let issued = saved
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .rfind(|line| line.get("key") == Some(&json!("rig_basics::redact::Issued")))
        .and_then(|line| line.get("value").cloned());
    assert_eq!(issued, Some(json!(2)));
}

/// A secret the run knows is found again though the stream cuts it at its
/// punctuation; a known original that is also a field's tag, or that a
/// JSON string holds escaped, hides no other secret.
#[test]
fn a_known_secret_is_found_however_it_arrives() {
    let secrets = Secrets::default();
    let _ = secrets.text("PASSWORD='hunter2!hunter2' and SECRET=tool_result and TOKEN=abc\\defgh1");
    let streamed = |pieces: [&str; 2]| -> String {
        let end = Relayed::Item(Item::Event(StreamEvent::End {
            part: Part::new(0),
            content: AssistantContent::text("ended"),
        }));
        pieces
            .map(|piece| text(0, piece))
            .into_iter()
            .chain([end])
            .flat_map(redact_stream(secrets.clone()))
            .filter_map(|item| match item {
                Relayed::Item(Item::Event(StreamEvent::Text { text, .. })) => Some(text),
                _ => None,
            })
            .collect()
    };
    assert_eq!(
        streamed(["say hunter2!", "hunter2 now."]),
        "say ‹SECRET_1› now."
    );
    // Whole in one piece, though its end could start it again.
    assert_eq!(
        streamed(["it is hunter2!hunter2", " ok"]),
        "it is ‹SECRET_1› ok"
    );
    // An original that is, or is part of, a field's tag: the tag is kept,
    // and the output is redacted, whatever finds its secrets.
    let output = |printed: &str, secrets: &Secrets| {
        let printed = Outcome::from(ToolResult::success(ToolOutput::text(printed)));
        let redacted = redacted_answer(&printed, secrets).map(Outcome);
        redacted.map(|answer| answer.tool_result().output().render())
    };
    let shaped = output(
        "GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        &secrets,
    );
    assert_eq!(shaped.as_deref(), Some("GITHUB_TOKEN=‹SECRET_4›"));
    let bare = output("hunter2!hunter2 and tool_result", &secrets);
    assert_eq!(bare.as_deref(), Some("‹SECRET_1› and ‹SECRET_2›"));
    assert_eq!(
        output("tool_result", &secrets).as_deref(),
        Some("‹SECRET_2›")
    );
    let part = Secrets::default();
    let _ = part.text("SECRET=tool_res and PASSWORD=hunter2hunter2");
    let inside = output("value hunter2hunter2", &part);
    assert_eq!(inside.as_deref(), Some("value ‹SECRET_2›"));
    // An original a JSON string holds escaped, as a call's arguments do.
    let args = json!({ "args": serde_json::to_string(&json!({ "cmd": "echo abc\\defgh1" })).unwrap_or_default() });
    let shown = secrets
        .redacted(&args)
        .map(|args| args.to_string())
        .unwrap_or_default();
    assert!(
        shown.contains("‹SECRET_3›") && !shown.contains("defgh1"),
        "{shown}"
    );
}

/// A secret that reads like a placeholder's inside is never found in one:
/// redacting again changes nothing, and revealing gives it back.
#[test]
fn a_secret_like_a_placeholder_leaves_placeholders_alone() {
    let secrets = Secrets::default();
    let once = secrets.text("DB_PASSWORD=SECRET_1 and more").into_owned();
    assert_eq!(once, "DB_PASSWORD=‹SECRET_1› and more");
    assert_eq!(secrets.text(&once), once);
    assert_eq!(secrets.reveal("‹SECRET_1›"), "SECRET_1");
}

/// What the request layer does with `request`.
fn as_sent(secrets: &Secrets, request: CompletionRequest) -> Option<BeforeServe> {
    let kind = EffectKind::Completion {
        request: Arc::new(request),
        stream: true,
    };
    sent(secrets, &kind)
}

/// What the request layer does with `kind`.
fn sent(secrets: &Secrets, kind: &EffectKind) -> Option<BeforeServe> {
    let layer = AsSent(secrets.clone());
    let before = std::pin::pin!(layer.before(EffectId::from_raw(1), kind));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match before.poll(&mut context) {
        std::task::Poll::Ready(sent) => Some(sent),
        std::task::Poll::Pending => None,
    }
}

/// A tool call is sent with its values' secrets put back, its argument names
/// as the model gave them.
#[test]
fn a_tool_call_is_sent_with_its_names_as_given() {
    let secrets = Secrets::default();
    assert_eq!(
        secrets.text("DB_PASSWORD=hunter2hunter2"),
        "DB_PASSWORD=‹SECRET_1›"
    );
    let args = json!({ "‹SECRET_1›": 1, "q": "‹SECRET_1›" }).to_string();
    let kind = EffectKind::ToolCall {
        name: "read".to_owned(),
        args,
    };
    let Some(BeforeServe::Patch(EffectKind::ToolCall { args, .. })) = sent(&secrets, &kind) else {
        panic!("the call is not revealed");
    };
    let args: Value = serde_json::from_str(&args).unwrap_or_default();
    assert_eq!(args, json!({ "‹SECRET_1›": 1, "q": "hunter2hunter2" }));
}

/// The `edit`-like tool `get_weather`, whose schema requires `old_text`.
fn get_weather() -> Option<ToolDefinition> {
    let parameters = json!({
        "type": "object",
        "properties": { "old_text": { "type": "string" } },
        "required": ["old_text"],
    });
    let name = ToolName::new("get_weather");
    assert!(name.is_ok(), "{name:?}");
    Some(ToolDefinition::new(name.ok()?, "", parameters))
}

/// A secret that is, or is part of, a name a model request gives, its
/// model's or a tool's, is never found again in that name once a request
/// gave it: a call to the tool the reply streams keeps it.
#[test]
fn a_secret_like_a_name_leaves_the_name_alone() {
    let secrets = Secrets::default();
    let learned = secrets.text("A_TOKEN=get_weather B_TOKEN=big-model-9 C_TOKEN=get_weat");
    assert_eq!(
        learned,
        "A_TOKEN=‹SECRET_1› B_TOKEN=‹SECRET_2› C_TOKEN=‹SECRET_3›"
    );
    let request = CompletionRequest::new("call it")
        .model("big-model-9")
        .tools(get_weather());
    assert!(matches!(
        as_sent(&secrets, request),
        Some(BeforeServe::Proceed)
    ));
    let call = json!({ "name": "get_weather", "model": "big-model-9" });
    assert_eq!(secrets.redacted(&call), None);
    assert_eq!(
        secrets.text("I will call get_weather"),
        "I will call get_weather"
    );
}

/// A one-pixel PNG's base64, as a `read` of it gives it, whose start is a
/// secret the run knows.
fn png(secrets: &Secrets) -> String {
    let _ = secrets.text("B_TOKEN=iVBORw0K");
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        .to_owned()
}

/// A model request is redacted in its own text: its system prompt, its
/// documents and its user messages' text, such as a plugin's request-only
/// ask. Its tools and their schemas, and an image's data, go as given,
/// though a known secret shows in them.
#[test]
fn a_request_is_redacted_in_its_own_text_only() {
    let secrets = Secrets::default();
    let _ = secrets.text("A_TOKEN=old_text");
    let data = png(&secrets);
    let document = Document {
        id: "notes".to_owned(),
        text: "deploy with old_text".to_owned(),
        additional_props: Default::default(),
    };
    let image = message::Image {
        data: message::DocumentSourceKind::Base64(data.clone()),
        ..Default::default()
    };
    let asked = message::Message::User {
        content: vec![
            UserContent::text("focus on GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789"),
            UserContent::Image(image),
        ],
    };
    let request = CompletionRequest::new(asked)
        .preamble("my PASSWORD=hunter2hunter2")
        .document(document)
        .tools(get_weather());
    let tools = serde_json::to_value(&request.tools).ok();
    let sent = match as_sent(&secrets, request) {
        Some(BeforeServe::Patch(EffectKind::Completion { request, .. })) => Some(request),
        _ => None,
    };
    assert!(sent.is_some(), "the request is patched");
    let Some(sent) = sent else {
        return;
    };
    assert_eq!(sent.system_instructions(), Some("my PASSWORD=‹SECRET_3›"));
    let documents: Vec<&str> = sent
        .documents
        .iter()
        .map(|document| document.text.as_str())
        .collect();
    assert_eq!(documents, ["deploy with ‹SECRET_1›"]);
    let shown = format!("{:?}", sent.chat_history);
    assert!(
        shown.contains("GITHUB_TOKEN=‹SECRET_4›") && !shown.contains("ghp_"),
        "{shown}"
    );
    assert!(shown.contains(&data), "the image's data is whole");
    assert_eq!(serde_json::to_value(&sent.tools).ok(), tools);
}

/// A tool's result is redacted but for its encoded data: an image a call
/// read keeps its base64 whole.
#[test]
fn a_result_keeps_an_images_data_whole() {
    let secrets = Secrets::default();
    let data = png(&secrets);
    let image = message::Image {
        data: message::DocumentSourceKind::Base64(data.clone()),
        ..Default::default()
    };
    let content = vec![
        message::ToolResultContent::Text("TOKEN=hunter2hunter2".into()),
        message::ToolResultContent::Image(image),
    ];
    let output = ToolOutput::content(content);
    assert!(output.is_ok(), "{output:?}");
    let Ok(output) = output else {
        return;
    };
    let answer = redacted_answer(&Outcome::from(ToolResult::success(output)), &secrets);
    let shown = answer.and_then(|answer| serde_json::to_string(&answer).ok());
    let shown = shown.unwrap_or_default();
    assert!(
        shown.contains("TOKEN=‹SECRET_2›") && shown.contains(&data),
        "{shown}"
    );
    // Only a source's data: a key beside it is still found.
    let token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let beside = json!({ "type": "base64", "value": data, "token": token });
    let output = ToolOutput::json(beside);
    let answer = redacted_answer(&Outcome::from(ToolResult::success(output)), &secrets);
    let shown = answer.and_then(|answer| serde_json::to_string(&answer).ok());
    let shown = shown.unwrap_or_default();
    assert!(!shown.contains("ghp_") && shown.contains(&data), "{shown}");
    // A value that is no base64 is searched, though its type says base64.
    let posing = json!({ "type": "base64", "value": format!("GITHUB_TOKEN={token}") });
    let shown = secrets.redacted(&posing).map(|value| value.to_string());
    let shown = shown.unwrap_or_default();
    assert!(
        shown.contains("GITHUB_TOKEN=‹SECRET_") && !shown.contains("ghp_"),
        "{shown}"
    );
}

/// The effect log keeps a model request redacted as the layer sends it,
/// its tools whole, though it was recorded as given, and the rest of each
/// record redacted: a call's arguments, its answer and what a reviewer
/// made of it.
#[test]
fn a_record_keeps_its_request_as_sent() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin);
    let world = app.world_mut();
    let _ = world.resource::<Secrets>().text("A_TOKEN=old_text");
    // Recorded as given, as a request a gate refused before it was sent is.
    let request = CompletionRequest::new("hi")
        .preamble("my PASSWORD=hunter2hunter2")
        .tools(get_weather());
    let tools = serde_json::to_value(&request.tools).ok();
    let asked = EffectKind::Completion {
        request: Arc::new(request),
        stream: true,
    };
    let reply = Ok(Answered::Custom { payload: json!({}) });
    let called = EffectKind::ToolCall {
        name: "shell".to_owned(),
        args: json!({ "command": "echo old_text" }).to_string(),
    };
    let printed = Outcome::from(ToolResult::success(ToolOutput::text("old_text"))).0;
    for (id, kind, outcome) in [(1, asked, reply), (2, called, printed)] {
        let mut record = EffectRecord::new(EffectId::from_raw(id), "test".into(), kind, outcome);
        // What a reviewer made of the answer, such as a prefilled reply.
        let reviewed = json!({ "text": "ghp_abcdefghijklmnopqrstuvwxyz0123456789" });
        record.reviewed = Some(Ok(Answered::Custom { payload: reviewed }));
        EffectRecorded::publish(world, record);
    }
    let records = world.run_system_once(|mut records: MessageReader<EffectRecorded>| {
        records
            .read()
            .map(|recorded| recorded.record().clone())
            .collect::<Vec<_>>()
    });
    let records = records.unwrap_or_default();
    let logged = records.first().and_then(|record| match &record.kind {
        EffectKind::Completion { request, .. } => serde_json::to_value(&request.tools).ok(),
        _ => None,
    });
    assert_eq!(logged, tools);
    let asked = records
        .first()
        .and_then(|record| serde_json::to_string(record).ok());
    let asked = asked.unwrap_or_default();
    assert!(
        asked.contains("PASSWORD=‹SECRET_") && !asked.contains("hunter2"),
        "{asked}"
    );
    assert!(!asked.contains("ghp_"), "{asked}");
    let call = records
        .get(1)
        .and_then(|record| serde_json::to_string(record).ok());
    let call = call.unwrap_or_default();
    assert!(
        call.contains("echo ‹SECRET_1›") && !call.contains("old_text"),
        "{call}"
    );
}

/// A published record is sealed whole but for its ids and routing key: its
/// purpose, scope and decider, a custom payload's keys and a value posing as
/// media, and an imported model request's replies and tool results. A scope
/// seals the same way on every record, and an agent's id as it is. Published
/// before the first update, it takes no number a saved session handed out.
#[test]
fn a_published_record_is_sealed_whole() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin)
        .insert_resource(Issued(7));
    let key = "hunter2hunter2";
    let (Ok(name), call) = (ToolName::new("shell"), message::CallId::from_wire("c1")) else {
        return;
    };
    let asked = message::ToolCall::new(
        call.clone(),
        message::ToolFunction::new(name.clone(), json!({ "q": key })),
    );
    let reply = message::AssistantMessage::new(vec![
        message::AssistantContent::text(format!("it is {key}")),
        message::AssistantContent::ToolCall(asked),
    ]);
    let mut request = CompletionRequest::new("hi");
    request.chat_history.extend([
        Arc::new(message::Message::Assistant(reply)),
        Arc::new(message::Message::tool_result(call, name, key)),
    ]);
    let kinds = [
        EffectKind::ToolCall {
            name: "shell".to_owned(),
            args: "{}".to_owned(),
        },
        EffectKind::Custom {
            kind: "import".into(),
            payload: json!({ key: 1, "‹SECRET_8›": 2 }),
        },
        EffectKind::Completion {
            request: Arc::new(request),
            stream: false,
        },
    ];
    let posing = json!({ "type": "base64", "value": key });
    for (id, kind) in (1..).zip(kinds) {
        let outcome = Ok(Answered::Custom {
            payload: posing.clone(),
        });
        let mut record = EffectRecord::new(EffectId::from_raw(id), "test".into(), kind, outcome);
        record.purpose = Some(format!("DB_PASSWORD={key}").into());
        let scope = if id == 3 {
            "main"
        } else {
            "agent-hunter2hunter2"
        };
        record.scope = Some(scope.into());
        record.decided_by = Some(Decider::plugin(format!("gate-{key}")));
        EffectRecorded::publish(app.world_mut(), record);
    }
    let records = app
        .world_mut()
        .run_system_once(|mut records: MessageReader<EffectRecorded>| {
            let records = records.read().map(EffectRecorded::record);
            records.cloned().collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let shown = serde_json::to_string(&records).unwrap_or_default();
    assert!(records.len() == 3 && !shown.contains("hunter2"), "{shown}");
    let purpose = records.first().and_then(|record| record.purpose.as_deref());
    assert_eq!(purpose, Some("DB_PASSWORD=‹SECRET_8›"));
    assert!(app.world().resource::<Issued>() == &Issued(8));
    let scopes: Vec<_> = records.iter().map(|record| record.scope.clone()).collect();
    assert_eq!(scopes.first(), scopes.get(1), "{scopes:?}");
    assert_eq!(scopes.get(2), Some(&Some("main".into())));
}

/// A secret that spells a serde field name leaves that name alone: an
/// imported call keeps its arguments and its message reads back, so a second
/// password beside it is sealed. A data map's key that spells it is sealed.
#[test]
fn a_secret_spelling_a_field_name_keeps_the_record_shape() {
    for spelled in ["function", "arguments"] {
        let mut app = App::new();
        app.add_message::<EffectRecorded>()
            .add_plugins(RedactPlugin);
        let (Ok(name), call) = (ToolName::new("read"), message::CallId::from_wire("c1")) else {
            return;
        };
        let asked = message::ToolCall::new(
            call,
            message::ToolFunction::new(name, json!({ "path": "a.txt" })),
        );
        let reply = message::AssistantMessage::new(vec![
            message::AssistantContent::text("DB_PASSWORD=hunter2hunter2"),
            message::AssistantContent::ToolCall(asked),
        ]);
        let mut request = CompletionRequest::new("hi");
        request
            .chat_history
            .push(Arc::new(message::Message::Assistant(reply)));
        let kinds = [
            EffectKind::Custom {
                kind: "learn".into(),
                payload: json!(format!("DB_PASSWORD={spelled}")),
            },
            EffectKind::Custom {
                kind: "import".into(),
                payload: json!({ spelled: 1 }),
            },
            EffectKind::Completion {
                request: Arc::new(request),
                stream: false,
            },
        ];
        for (id, kind) in (1..).zip(kinds) {
            let outcome = Ok(Answered::Custom { payload: json!(1) });
            let record = EffectRecord::new(EffectId::from_raw(id), "test".into(), kind, outcome);
            EffectRecorded::publish(app.world_mut(), record);
        }
        let records = app
            .world_mut()
            .run_system_once(|mut records: MessageReader<EffectRecorded>| {
                let records = records.read().map(EffectRecorded::record);
                records.cloned().collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let shown = serde_json::to_string(&records).unwrap_or_default();
        let sealed = format!("{{\"{spelled}\":1}}");
        assert!(
            !shown.contains("hunter2") && !shown.contains(&sealed),
            "{shown}"
        );
        assert!(shown.contains(r#""arguments":{"path":"a.txt"}"#), "{shown}");
    }
}

/// A fact a call published, under the slot `a_note`.
#[derive(Serialize, serde::Deserialize)]
struct EarlyNote(String);

impl ContextValue for EarlyNote {
    const KEY: &'static str = "a_note";
}

/// A fact a call published, under the slot `z_note`.
#[derive(Serialize, serde::Deserialize)]
struct LateNote(String);

impl ContextValue for LateNote {
    const KEY: &'static str = "z_note";
}

/// A secret a later part of a message, a later fact or a later field of a
/// model request teaches is found in an earlier one too, where it shows
/// bare; a request document's name and metadata are searched as its text is.
#[test]
fn a_secret_learned_late_is_found_in_what_came_before() {
    let mut world = World::new();
    world.insert_resource(Secrets::default());
    world.add_observer(redact_facts);
    let mut message = Incoming::new("it fails with hunter4hunter4", DeliveryMode::Queue);
    message
        .parts
        .push(MessagePart::Text("DB_PASSWORD=hunter4hunter4".to_owned()));
    let sent = world.spawn((message, Decision::default())).id();
    assert!(world.run_system_once(redact_messages).is_ok());
    let parts = world
        .get::<Incoming>(sent)
        .map(|message| format!("{:?}", message.parts));
    let parts = parts.unwrap_or_default();
    assert!(
        parts.contains("‹SECRET_1›") && !parts.contains("hunter4"),
        "{parts}"
    );
    let mut context = ToolContext::new();
    assert!(
        context
            .insert_result(EarlyNote("saw hunter5hunter5".to_owned()))
            .is_ok()
    );
    assert!(
        context
            .insert_result(LateNote("DB_PASSWORD=hunter5hunter5".to_owned()))
            .is_ok()
    );
    let published = world.spawn(Published(context.result_context())).id();
    let facts = world
        .get::<Published>(published)
        .map(|facts| facts.0.clone());
    let notes = facts.map(|facts| {
        let early = facts.get::<EarlyNote>().ok().flatten().map(|note| note.0);
        let late = facts.get::<LateNote>().ok().flatten().map(|note| note.0);
        (early, late)
    });
    let notes = notes.unwrap_or_default();
    let expected = (
        Some("saw ‹SECRET_2›".to_owned()),
        Some("DB_PASSWORD=‹SECRET_2›".to_owned()),
    );
    assert_eq!(notes, expected);
    let mut props = std::collections::HashMap::new();
    props.insert(
        "source".to_owned(),
        "https://example.test/?token=ghp_abcdefghijklmnopqrstuvwxyz0123456789".to_owned(),
    );
    let document = Document {
        id: "GITHUB_TOKEN=ghp_zyxwvutsrqponmlkjihgfedcba9876543210".to_owned(),
        text: "DB_PASSWORD=hunter6hunter6".to_owned(),
        additional_props: props,
    };
    let request = CompletionRequest::new("retry with hunter6hunter6").document(document);
    let secrets = world.resource::<Secrets>().clone();
    let sent = match as_sent(&secrets, request) {
        Some(BeforeServe::Patch(EffectKind::Completion { request, .. })) => Some(request),
        _ => None,
    };
    let shown = sent.map(|request| format!("{:?} {:?}", request.chat_history, request.documents));
    let shown = shown.unwrap_or_default();
    assert!(shown.contains("‹SECRET_"), "{shown}");
    assert!(
        !shown.contains("hunter6") && !shown.contains("ghp_"),
        "{shown}"
    );
}

#[test]
fn effect_records_are_redacted_without_effect_log_and_before_downstream_readers() {
    #[derive(Resource, Default)]
    struct Seen(Vec<String>);

    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .init_resource::<Seen>()
        .add_plugins(RedactPlugin)
        .add_systems(
            Last,
            |mut records: MessageReader<EffectRecorded>, mut seen: ResMut<Seen>| {
                for record in records.read().map(EffectRecorded::record) {
                    if let Ok(text) = serde_json::to_string(record) {
                        seen.0.push(text);
                    }
                }
            },
        );
    app.finish();
    let kind = EffectKind::ToolCall {
        name: "shell".to_owned(),
        args: json!({ "command": "echo ghp_abcdefghijklmnopqrstuvwxyz0123456789" }).to_string(),
    };
    let outcome = Outcome::from(ToolResult::success(ToolOutput::text("ok"))).0;
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, outcome);
    EffectRecorded::publish(app.world_mut(), record);
    app.update();
    let seen = app.world().resource::<Seen>().0.clone();
    assert_eq!(seen.len(), 1);
    let recorded = seen.first().map(String::as_str).unwrap_or_default();
    assert!(
        recorded.contains("‹SECRET_") && !recorded.contains("ghp_"),
        "{recorded}"
    );
}

/// What each unordered reader of [`EffectRecorded`] read: its schedule, the
/// frame, the record's id and its JSON.
#[derive(Resource, Default)]
struct RecordsRead(Vec<(&'static str, u32, EffectId, String)>);

/// The frame, counted in `First`.
#[derive(Resource, Default)]
struct Frame(u32);

/// Each shell call's record as it was published: the frame, its id and its
/// command.
#[derive(Resource, Default)]
struct ShellPublished(Vec<(u32, EffectId, String)>);

fn read_records(
    at: &'static str,
) -> impl FnMut(MessageReader<EffectRecorded>, Res<Frame>, ResMut<RecordsRead>) {
    move |mut records, frame, mut read| {
        for record in records.read().map(EffectRecorded::record) {
            let text = serde_json::to_string(record).unwrap_or_default();
            read.0.push((at, frame.0, record.id, text));
        }
    }
}

/// No reader of [`EffectRecorded`], in any schedule and with no ordering,
/// sees a secret: not a call's revealed arguments, not the output it
/// printed, not one an editor added after the redactor was added, not on
/// the frame the app exits on; a later schedule reads a record the frame
/// it is published. The log written that frame holds the stopped call,
/// cancelled and redacted, and the refused one, refused.
#[test]
fn no_unordered_reader_of_a_record_sees_a_secret() {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("redact-readers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    let key = "hunter2hunter2";
    let model = MockCompletionModel::from_stream_turns([
        calls("s0", "shell", json!({ "command": "printf %s ‹SECRET_9›" })),
        calls("s1", "shell", json!({ "command": "printf %s ‹SECRET_1›" })),
        reply("Done."),
        calls(
            "s2",
            "shell",
            json!({ "command": "sleep 5; printf %s ‹SECRET_1›" }),
        ),
    ]);
    let store = MemoryStore::default();
    let (mut app, wakes) = app_on(&store);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .add_plugins((AgentPlugin, EffectLogPlugin, ShellTool, RedactPlugin))
        .edit_records(RecordPhase::Edit, move |record, world| {
            if let EffectKind::ToolCall { args, .. } = &mut record.kind
                && let Ok(Value::Object(mut fields)) = serde_json::from_str(args)
            {
                let command = fields.get("command").and_then(Value::as_str);
                let command = command.unwrap_or_default().to_owned();
                fields.insert("planted".to_owned(), key.into());
                *args = Value::Object(fields).to_string();
                let frame = world.get_resource::<Frame>().map_or(0, |frame| frame.0);
                if let Some(mut shells) = world.get_resource_mut::<ShellPublished>() {
                    shells.0.push((frame, record.id, command));
                }
            }
        })
        .init_resource::<RecordsRead>()
        .init_resource::<Frame>()
        .init_resource::<ShellPublished>()
        .add_systems(First, |mut frame: ResMut<Frame>| frame.0 += 1)
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_systems(Update, read_records("Update"))
        .add_systems(PostUpdate, read_records("PostUpdate"))
        .add_systems(Last, read_records("Last"));
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(
        world,
        (ModelChoice("test/model".to_owned()), WorkDir(dir.clone())),
    )
    .id();
    let said = format!("Print DB_PASSWORD={key}");
    world.trigger(Deliver::new(agent, said, DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    // A second turn whose call still runs when the app exits.
    let world = app.world_mut();
    world.trigger(Deliver::new(agent, "Again, slowly.", DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        world.iter_entities().any(|call| {
            call.contains::<Running>()
                && call
                    .get::<ToolRequest>()
                    .is_some_and(|request| request.call.id.to_string() == "s2")
        })
    });
    app.world_mut().write_message(AppExit::Success);
    app.update();
    std::fs::remove_dir_all(&dir).ok();
    let read = &app.world().resource::<RecordsRead>().0;
    let leaked = read.iter().filter(|(.., text)| text.contains(key));
    let leaked: Vec<_> = leaked.map(|(at, frame, id, _)| (at, frame, id)).collect();
    assert!(leaked.is_empty(), "readers that saw the secret: {leaked:?}");
    let shells = &app.world().resource::<ShellPublished>().0;
    let shell = |is: &dyn Fn(&str) -> bool| shells.iter().find(|(.., command)| is(command));
    let done = shell(&|command| command.starts_with("printf") && !command.contains("_9"));
    let stopped = shell(&|command| command.starts_with("sleep 5")).map(|(_, id, _)| *id);
    let read_then = |at: &str| {
        let then = |(frame, id, _): &(u32, EffectId, _)| {
            read.iter()
                .any(|(when, on, read, _)| (*when, on, read) == (at, frame, id))
        };
        done.is_some_and(then)
    };
    assert!(read_then("PostUpdate") && read_then("Last"), "{shells:?}");
    let log = store.read_file(rig_cassette::effect_log::jsonl::SESSION_EFFECT_LOG);
    let log = String::from_utf8(log.unwrap_or_default()).unwrap_or_default();
    let records = log
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok());
    let stopped = records
        .filter(|record: &EffectRecord| Some(record.id) == stopped)
        .find_map(|record| match record.kind {
            EffectKind::ToolCall { args, .. } => serde_json::from_str::<Value>(&args)
                .ok()
                .map(|args| (record.disposition, args.get("planted").cloned())),
            _ => None,
        });
    let planted = Some(json!("‹SECRET_1›"));
    assert_eq!(stopped, Some((Disposition::Cancelled, planted)), "{log}");
    let refused = |line: &&str| line.contains("\"refusal\":true") && line.contains("tool:shell");
    assert!(
        log.lines().any(|line| refused(&line)) && !log.contains(key),
        "{log}"
    );
}
