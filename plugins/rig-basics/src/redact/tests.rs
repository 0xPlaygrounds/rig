use bevy_ecs::system::RunSystemOnce;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::{CompletionRequest, Document, ToolDefinition};
use rig_harness::rig_core::effect::{Answered, EffectRecord};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport};
use rig_harness::rig_core::message::ToolName;
use rig_harness::rig_core::serde_json::json;
use rig_harness::rig_core::test_utils::MockStreamEvent;
use rig_harness::rig_core::tool::{FileChange, Lines, ToolOutput, ToolResultContext};
use rig_harness::rig_ecs::spawn::spawn_root;
use rig_harness::rig_ecs::tools::ResultFilter;
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, app_on, calls, collect, log_ended, reply, run_until,
    scripted_models,
};

use super::*;
use crate::coding_tools::{AttachPlugin, EditTool, ReadTool, ShellTool};
use crate::telemetry::effect_log::EffectLogPlugin;
use crate::test_support::{need, need_ok};

fn test_dir(name: &str) -> std::path::PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("redact-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).ok();
    dir
}

fn tool_text_outcome(text: impl Into<String>) -> Outcome {
    Outcome::from(ToolResult::success(ToolOutput::text(text)))
}

fn shell_call(command: &str) -> EffectKind {
    EffectKind::ToolCall {
        name: "shell".to_owned(),
        args: json!({ "command": command }).to_string(),
    }
}

fn redacted_str<T: Serialize + serde::de::DeserializeOwned>(
    secrets: &Secrets,
    value: &T,
) -> String {
    match secrets.redacted(value) {
        Redaction::Redacted(value) => serde_json::to_string(&value).unwrap_or_default(),
        _ => String::new(),
    }
}

fn redacted_output_json(output: ToolOutput, secrets: &Secrets) -> String {
    redacted_answer(&Outcome::from(ToolResult::success(output)), secrets)
        .and_then(|answer| serde_json::to_string(&answer).ok())
        .unwrap_or_default()
}

fn parse_inner_json(value: &Value, key: &str) -> Option<Value> {
    let text = value.get(key)?.as_str()?;
    serde_json::from_str(text).ok()
}

fn finish_args_json(secrets: &Secrets, given: &Value) -> Option<Value> {
    let mut held = Held::Arguments(given.to_string());
    serde_json::from_str(&held.finish(secrets)?).ok()
}

fn redact_published(secrets: Secrets, facts: ToolResultContext) -> (World, Option<Value>) {
    let mut world = World::new();
    world.insert_resource(secrets);
    world.add_observer(redact_facts);
    let published = world.spawn(Published(facts)).id();
    let value = world
        .get::<Published>(published)
        .and_then(|published| serde_json::to_value(&published.0).ok());
    (world, value)
}

fn base64_image(data: &str) -> message::Image {
    message::Image {
        data: message::DocumentSourceKind::Base64(data.to_owned()),
        ..Default::default()
    }
}

fn patched_request(
    secrets: &Secrets,
    request: CompletionRequest,
) -> Option<Arc<CompletionRequest>> {
    match as_sent(secrets, request) {
        Some(BeforeServe::Patch(EffectKind::Completion { request, .. })) => Some(request),
        _ => None,
    }
}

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
    let dir = test_dir(&format!("{redacting}"));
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
    let model = Model::from_stream_turns([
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
    // A key block is in no one line: the change keeps no hunk lines.
    let hunks = changed.0.get(1).map(|change| change.hunks.as_slice());
    assert!(hunks.is_some_and(|hunks| hunks.iter().all(|hunk| hunk.lines.is_empty())));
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
    let pasted = base64_image(&data);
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
        let dir = test_dir(&format!("spill-{redacting}"));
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

/// A key block across a diff's lines takes its hunks' lines, whatever the
/// lines end with, and an old last line with no ending runs into nothing.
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
        let lines: Vec<_> = hunks.iter().map(|hunk| hunk.lines.len()).collect();
        assert_eq!(lines, [0], "{end:?}");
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
    let dir = test_dir("reveal");
    // A password: no shape finds it again, only its name, which the call's
    // output leaves out.
    let key = "hunter2hunter2";
    let command = "printf %s ‹SECRET_1› > out.txt && cat out.txt";
    let model = Model::from_stream_turns([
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
    assert_eq!(
        redacted,
        Redaction::Redacted(json!({ "output": "it is ‹SECRET_1›" }))
    );
    // Learned from a later string, it is found in an earlier one too.
    let fresh = Secrets::default();
    let both = json!({ "a": "hunter3hunter3", "z": "DB_PASSWORD=hunter3hunter3" });
    let redacted = fresh.redacted(&both);
    let found = json!({ "a": "‹SECRET_1›", "z": "DB_PASSWORD=‹SECRET_1›" });
    assert_eq!(redacted, Redaction::Redacted(found));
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
    let call = world
        .spawn(IfStopped(tool_text_outcome("so far nothing")))
        .id();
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
                stopped.0 = tool_text_outcome("GITHUB_TOKEN=abcdefgh12345678");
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
    let shown = redacted_str(&secrets, &args);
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
    before(secrets, &kind)
}

/// What [`AsSent`] makes of `kind` before it is served.
fn before(secrets: &Secrets, kind: &EffectKind) -> Option<BeforeServe> {
    let layer = AsSent(secrets.clone());
    let before = std::pin::pin!(layer.before(EffectId::from_raw(1), kind));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match before.poll(&mut context) {
        std::task::Poll::Ready(sent) => Some(sent),
        std::task::Poll::Pending => None,
    }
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
    let learned = secrets.text("A_TOKEN=get_weather B_TOKEN=get_weat");
    assert_eq!(learned, "A_TOKEN=‹SECRET_1› B_TOKEN=‹SECRET_2›");
    let request = CompletionRequest::new("call it").tools(get_weather());
    assert!(matches!(
        as_sent(&secrets, request),
        Some(BeforeServe::Proceed)
    ));
    let call = json!({ "name": "get_weather" });
    assert_eq!(secrets.redacted(&call), Redaction::Unchanged);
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
    let asked = message::Message::User {
        content: vec![
            UserContent::text("focus on GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789"),
            UserContent::Image(base64_image(&data)),
        ],
    };
    let request = CompletionRequest::new(asked)
        .preamble("my PASSWORD=hunter2hunter2")
        .document(document)
        .tools(get_weather());
    let tools = serde_json::to_value(&request.tools).ok();
    let sent = need!(patched_request(&secrets, request), "the request is patched");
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
    let content = vec![
        message::ToolResultContent::Text("TOKEN=hunter2hunter2".into()),
        message::ToolResultContent::Image(base64_image(&data)),
    ];
    let shown = redacted_output_json(need_ok!(ToolOutput::content(content)), &secrets);
    assert!(
        shown.contains("TOKEN=‹SECRET_2›") && shown.contains(&data),
        "{shown}"
    );
    // Only a source's data: a key beside it is still found.
    let token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let beside = json!({ "type": "base64", "value": data, "token": token });
    let shown = redacted_output_json(ToolOutput::json(beside), &secrets);
    assert!(!shown.contains("ghp_") && shown.contains(&data), "{shown}");
    // A value that is no base64 is searched, though its type says base64.
    let posing = json!({ "type": "base64", "value": format!("GITHUB_TOKEN={token}") });
    let shown = redacted_str(&secrets, &posing);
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
    let mut world = World::new();
    let secrets = Secrets::default();
    let _ = secrets.text("A_TOKEN=old_text");
    world.insert_resource(secrets);
    world.init_resource::<Messages<EffectRecorded>>();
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
    let called = shell_call("echo old_text");
    let printed = tool_text_outcome("old_text").0;
    for (id, kind, outcome) in [(1, asked, reply), (2, called, printed)] {
        let mut record = EffectRecord::new(EffectId::from_raw(id), "test".into(), kind, outcome);
        // What a reviewer made of the answer, such as a prefilled reply.
        let reviewed = json!({ "text": "ghp_abcdefghijklmnopqrstuvwxyz0123456789" });
        record.reviewed = Some(Ok(Answered::Custom { payload: reviewed }));
        world.write_message(EffectRecorded(record));
    }
    assert!(world.run_system_once(redact_records).is_ok());
    let records = world.run_system_once(|mut records: MessageReader<EffectRecorded>| {
        records
            .read()
            .map(|EffectRecorded(record)| record.clone())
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
    let sent = patched_request(&secrets, request);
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
            (|mut records: MessageReader<EffectRecorded>, mut seen: ResMut<Seen>| {
                for EffectRecorded(record) in records.read() {
                    if let Ok(text) = serde_json::to_string(record) {
                        seen.0.push(text);
                    }
                }
            })
            .after(RecordRedactSystems),
        );
    app.finish();
    let kind = shell_call("echo ghp_abcdefghijklmnopqrstuvwxyz0123456789");
    let outcome = tool_text_outcome("ok").0;
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, outcome);
    app.world_mut().write_message(EffectRecorded(record));
    app.update();
    let seen = app.world().resource::<Seen>().0.clone();
    assert_eq!(seen.len(), 1);
    let recorded = seen.first().map(String::as_str).unwrap_or_default();
    assert!(
        recorded.contains("‹SECRET_") && !recorded.contains("ghp_"),
        "{recorded}"
    );
}

/// What a tool's JSON `output` reads as once its answer is redacted, and
/// the answer's JSON text; `None` when nothing was redacted.
fn redacted_json(output: Value, secrets: &Secrets) -> Option<(Value, String)> {
    let answer = Outcome::from(ToolResult::success(ToolOutput::json(output)));
    let answer = redacted_answer(&answer, secrets)?;
    let shown = serde_json::to_string(&answer).ok()?;
    let output = Outcome(answer).tool_result().output().render();
    Some((serde_json::from_str(&output).ok()?, shown))
}

/// A value under a key named as a secret is a placeholder, though it has no
/// key's shape.
#[test]
fn a_value_under_a_secret_named_key_is_a_placeholder() {
    let secrets = Secrets::default();
    let output = json!({
        "API_KEY": "correct-horse-battery-staple",
        "env": { "DB_PASSWORD": "correct-horse-battery" },
        "name": "plain-old-name",
    });
    let (output, shown) = need!(redacted_json(output, &secrets), "the answer is redacted");
    assert_eq!(
        output,
        json!({
            "API_KEY": "‹SECRET_1›",
            "env": { "DB_PASSWORD": "‹SECRET_2›" },
            "name": "plain-old-name",
        })
    );
    assert!(!shown.contains("correct-horse"), "{shown}");
}

/// JSON a string holds is redacted as JSON before its text: a private key
/// block cut off in one of its strings ends with that string and leaves the
/// fields after it whole.
#[test]
fn a_cut_off_key_in_json_text_leaves_the_json_whole() {
    let secrets = Secrets::default();
    let arguments = json!({
        "key": "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC",
        "path": "/srv/app/key.pem",
    })
    .to_string();
    let (output, shown) = need!(
        redacted_json(json!({ "arguments": arguments }), &secrets),
        "the answer is redacted"
    );
    let inner = parse_inner_json(&output, "arguments");
    assert_eq!(
        inner,
        Some(json!({ "key": "‹SECRET_1›", "path": "/srv/app/key.pem" }))
    );
    assert!(!shown.contains("MIIEvQ"), "{shown}");
}

/// A pair whose two strings may not both be short, as no redacted pair of
/// keys reads back: each one redacted alone reads, both together do not.
#[derive(Clone, Debug, Serialize, serde::Deserialize)]
#[serde(try_from = "(String, String)", into = "(String, String)")]
struct LongPair(String, String);

impl TryFrom<(String, String)> for LongPair {
    type Error = &'static str;

    fn try_from((first, second): (String, String)) -> Result<Self, Self::Error> {
        match first.len() < 20 && second.len() < 20 {
            true => Err("both strings are short"),
            false => Ok(Self(first, second)),
        }
    }
}

impl From<LongPair> for (String, String) {
    fn from(pair: LongPair) -> Self {
        (pair.0, pair.1)
    }
}

/// Data that held a secret but whose redacted form does not read back is
/// unrepresentable, not unchanged, and what keeps it withholds it: neither
/// secret stays.
#[test]
fn data_whose_redacted_form_does_not_read_back_is_withheld() {
    let secrets = Secrets::default();
    let first = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let second = "glpat-abcdefghijklmnopqrstuvwxyz";
    let pair = || LongPair(first.to_owned(), second.to_owned());
    assert!(matches!(
        secrets.redacted(&pair()),
        Redaction::Unrepresentable
    ));
    let mut kept = pair();
    let withheld = || LongPair(WITHHELD.to_owned(), String::new());
    assert!(secrets.redact_as(&mut kept, withheld));
    assert_eq!((kept.0.as_str(), kept.1.as_str()), (WITHHELD, ""));
}

/// Data with no JSON form to search is unrepresentable, not unchanged.
#[test]
fn data_with_no_json_form_is_withheld() {
    let secrets = Secrets::default();
    let keyed = std::collections::BTreeMap::from([(
        (1u8, 2u8),
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789".to_owned(),
    )]);
    assert!(matches!(
        secrets.redacted(&keyed),
        Redaction::Unrepresentable
    ));
}

/// A secret the run knows is redacted in JSON a string holds where the
/// JSON's syntax splits it, as a number or across values.
#[test]
fn a_known_secret_bare_in_json_text_is_redacted() {
    let cases = [
        (
            "DB_PASSWORD=1234.5678",
            "1234.5678",
            r#"{"total":1234.5678}"#,
        ),
        ("DB_PASSWORD='null,true'", "null,true", "[null,true]"),
    ];
    for (taught, known, raw) in cases {
        let secrets = Secrets::default();
        let _ = secrets.text(taught);
        let shown = redacted_str(&secrets, &json!({ "args": raw }));
        assert!(
            shown.contains("‹SECRET_1›") && !shown.contains(known),
            "{shown}"
        );
    }
}

/// A `data:` URL's header is redacted, a media type's parameter too, and
/// its base64 kept whole though a key's shape matches it, in JSON a string
/// holds too.
#[test]
fn a_data_urls_header_is_redacted_and_its_base64_kept() {
    let secrets = Secrets::default();
    let body = "AKIA0123456789ABCDEF";
    let url = format!("data:text/plain;name=GITHUB_TOKEN=abcdefghijk;base64,{body}");
    let shown = format!("data:text/plain;name=GITHUB_TOKEN=‹SECRET_1›;base64,{body}");
    let given = json!({ "args": json!({ "url": url }).to_string(), "url": url });
    let redacted = secrets.redacted(&given);
    assert!(matches!(redacted, Redaction::Redacted(_)), "{redacted:?}");
    let Redaction::Redacted(redacted) = redacted else {
        return;
    };
    assert_eq!(redacted.get("url"), Some(&json!(shown)));
    assert_eq!(
        parse_inner_json(&redacted, "args"),
        Some(json!({ "url": shown }))
    );
}

/// A secret revealed into JSON a call's argument holds is escaped there:
/// one with a quote and a backslash goes back as it came. One revealed
/// into a key that would then take another key's name refuses the call.
#[test]
fn a_secret_revealed_into_json_text_stays_escaped() {
    let secrets = Secrets::default();
    let secret = r#"ab"cd\ef12"#;
    let inner = json!({ "DB_PASSWORD": secret, "n": 1 });
    let redacted = secrets.redacted(&json!({ "payload": inner.to_string() }));
    assert!(matches!(redacted, Redaction::Redacted(_)), "{redacted:?}");
    let Redaction::Redacted(args) = redacted else {
        return;
    };
    assert!(!args.to_string().contains("ef12"), "{args}");
    let call = |args: String| EffectKind::ToolCall {
        name: "write".into(),
        args,
    };
    let patched_payload = |raw: &Value| {
        let sent = match before(&secrets, &call(raw.to_string())) {
            Some(BeforeServe::Patch(EffectKind::ToolCall { args, .. })) => args,
            _ => return None,
        };
        parse_inner_json(&serde_json::from_str::<Value>(&sent).ok()?, "payload")
    };
    assert_eq!(patched_payload(&args), Some(inner));
    let _ = secrets.text("GITHUB_TOKEN=abcdefghijk");
    let colliding = json!({ "payload": r#"{"‹SECRET_2›":1,"abcdefghijk":2}"# });
    assert!(matches!(
        before(&secrets, &call(colliding.to_string())),
        Some(BeforeServe::Deny(_))
    ));
    // A placeholder the JSON writes escaped, in a key and in a value.
    let escaped = json!({ "payload": r#"{"\u2039SECRET_2\u203a":"\u2039SECRET_2\u203a"}"# });
    assert_eq!(
        patched_payload(&escaped),
        Some(json!({ "abcdefghijk": "abcdefghijk" }))
    );
    let colliding = json!({ "payload": r#"{"\u2039SECRET_2\u203a":1,"abcdefghijk":2}"# });
    assert!(matches!(
        before(&secrets, &call(colliding.to_string())),
        Some(BeforeServe::Deny(_))
    ));
}

/// An origin whose response context is 16 hex digits.
fn fingerprinted(context: &str) -> Option<Origin> {
    let origin = json!({ "api": "messages", "provider": "p", "model": "m", "context": context });
    rig_core::json_utils::from_value(&origin).ok()
}

/// A probe that rejects a variant must not make the next probe reject
/// ordinary data that happens to have exactly the same spelling.
#[test]
fn a_secret_spelling_a_variant_is_still_redacted_in_data() {
    #[derive(Debug, PartialEq, Serialize, serde::Deserialize)]
    enum Marker {
        ExampleMarker,
    }
    let secrets = Secrets::default();
    let _ = secrets.text("DB_PASSWORD=ExampleMarker");
    let pair = (Marker::ExampleMarker, "ExampleMarker".to_owned());
    assert_eq!(
        secrets.redacted(&pair),
        Redaction::Redacted((Marker::ExampleMarker, placeholder(1)))
    );
}

/// A known secret in a field that is no tag, whose redacted form does not
/// read back, is never kept as given: the data is unrepresentable.
#[test]
fn a_known_secret_in_a_typed_field_is_never_restored() {
    let secrets = Secrets::default();
    let _ = secrets.text("DB_PASSWORD=0123456789abcdef");
    let origin = need!(fingerprinted("0123456789abcdef"));
    assert_eq!(secrets.redacted(&origin), Redaction::Unrepresentable);
    let typed = need_ok!(rig_core::json_utils::from_value::<Typed>(
        &json!({ "type": "0123456789abcdef" })
    ));
    assert_eq!(secrets.redacted(&typed), Redaction::Unrepresentable);
}

/// Data whose field named `type` holds 16 hex digits: a field, not a tag.
#[derive(Debug, PartialEq, Serialize, serde::Deserialize)]
struct Typed {
    #[serde(rename = "type")]
    kind: Hex,
}

/// 16 hex digits.
#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
struct Hex(String);

impl TryFrom<String> for Hex {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        match text.len() == 16 && text.chars().all(|ch| ch.is_ascii_hexdigit()) {
            true => Ok(Self(text)),
            false => Err("not 16 hex digits"),
        }
    }
}

impl From<Hex> for String {
    fn from(hex: Hex) -> Self {
        hex.0
    }
}

/// A record withheld part by part holds no secret: not in its handler's
/// name, its decider or its origin, which, unrepresentable, is left out.
#[test]
fn a_record_withheld_part_by_part_holds_no_secret() {
    let secrets = Secrets::default();
    let _ = secrets.text("DB_PASSWORD=0123456789abcdef");
    let token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let kind = shell_call(&format!("echo {token}"));
    let outcome = tool_text_outcome(token).0;
    let key = HandlerKey::new(format!("tool:{token}"));
    let mut record = EffectRecord::new(EffectId::from_raw(1), key, kind, outcome);
    record.decided_by = Some(Decider::plugin(token.to_owned()));
    record.stream_origin = fingerprinted("0123456789abcdef");
    assert!(record.stream_origin.is_some());
    withhold_record(&mut record, &secrets);
    let shown = serde_json::to_string(&record).unwrap_or_default();
    assert!(
        shown.contains("‹SECRET_2›") && !shown.contains("ghp_"),
        "{shown}"
    );
    assert_eq!(record.key.as_str(), "tool:‹SECRET_2›");
    assert_eq!(record.stream_origin, None);
}

/// A reply's origin streams redacted, and a response whose redacted form
/// does not read back ends the reply with one that holds nothing but why,
/// its origin withheld; nothing after it goes out.
#[test]
fn a_streams_origin_is_redacted_and_an_unrepresentable_reply_ends_it() {
    let secrets = Secrets::default();
    let _ = secrets.text("DB_PASSWORD=0123456789abcdef");
    let token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let mut redacting = redact_stream(secrets.clone());
    let mut origin = Origin::new("messages", "p", "m");
    origin.response_id = Some(token.to_owned());
    let started = match redacting(Relayed::Origin(origin)).as_slice() {
        [Relayed::Origin(origin)] => origin.response_id.clone(),
        _ => None,
    };
    assert_eq!(started.as_deref(), Some("‹SECRET_2›"));
    let origin = need!(fingerprinted("0123456789abcdef"));
    let reply = vec![AssistantContent::text(token)];
    let response = CompletionResponse::new(reply, Usage::default(), origin, Value::Null);
    let ended = redacting(Relayed::Done(Arc::new(response)));
    let ended = match ended.as_slice() {
        [Relayed::Done(response)] => Some(response.clone()),
        _ => None,
    };
    let ended = need!(ended, "one response ends the reply");
    assert_eq!(ended.error.as_deref(), Some(WITHHELD));
    assert!(ended.choice.is_empty());
    assert_eq!(ended.origin, withheld_origin());
    assert!(redacting(text(0, "more")).is_empty());
}

/// The response that ends a reply its redacted form does not read back
/// carries its origin redacted as the reply left the secrets: a secret the
/// response itself teaches is not in it.
#[test]
fn a_withheld_reply_holds_no_secret_its_response_taught() {
    let secrets = Secrets::default();
    let mut redacting = redact_stream(secrets);
    let origin = need!(fingerprinted("0123456789abcdef"));
    let reply = vec![AssistantContent::text("DB_PASSWORD=0123456789abcdef")];
    let response = CompletionResponse::new(reply, Usage::default(), origin, Value::Null);
    let ended = redacting(Relayed::Done(Arc::new(response)));
    let shown = match ended.as_slice() {
        [Relayed::Done(response)] => serde_json::to_string(&**response).unwrap_or_default(),
        _ => String::new(),
    };
    assert!(
        shown.contains(WITHHELD) && !shown.contains("0123456789abcdef"),
        "{shown}"
    );
}

/// A call's streamed arguments go out as their JSON text redacted: a
/// duplicate key's shadowed secret is dropped, and a known secret their
/// syntax splits, as a bare number, ends the reply.
#[test]
fn streamed_arguments_are_redacted_as_their_raw_text() {
    let arguments = |json: &str, secrets: &Secrets| -> Vec<Relayed> {
        let part = Part::new(0);
        let mut redacting = redact_stream(secrets.clone());
        let json = json.to_owned();
        let mut out = redacting(Relayed::Item(Item::Event(StreamEvent::Arguments {
            part,
            json,
        })));
        out.extend(redacting(Relayed::Item(Item::Event(StreamEvent::End {
            part,
            content: AssistantContent::text("ended"),
        }))));
        out
    };
    let secrets = Secrets::default();
    let shadowed = r#"{"x":"sk-proj-abcdefghijklmnopqrstuvwxyz1234567890","x":"plain"}"#;
    let sent: String = arguments(shadowed, &secrets)
        .iter()
        .filter_map(|item| match item {
            Relayed::Item(Item::Event(StreamEvent::Arguments { json, .. })) => Some(json.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(sent, r#"{"x":"plain"}"#);
    let _ = secrets.text("DB_PASSWORD=1234.5678");
    let out = arguments(r#"{"total":1234.5678}"#, &secrets);
    let shown = format!("{out:?}");
    assert!(!shown.contains("1234.5678"), "{shown}");
    assert!(
        matches!(out.as_slice(), [Relayed::Done(response)] if response.error.as_deref() == Some(WITHHELD)),
        "{shown}"
    );
}

/// A changed file's every field is redacted, an extra one too, but its old
/// text, and an extra field with no secret is kept, on a hunk whose lines a
/// key block took too; one that no longer reads as a changed file is left
/// out of the facts, which then say so.
#[test]
fn a_changed_files_fact_is_redacted_whole_but_its_old_text() {
    let secrets = Secrets::default();
    let token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let change = FileChange::modified(format!("{token}.txt"), 1, 1).with_before_text(token);
    let hunk = Hunk {
        old: Lines { start: 1, count: 1 },
        new: Lines { start: 1, count: 1 },
        lines: vec![HunkLine::Added(format!("{token}\n"))],
    };
    let change = change.with_hunks(vec![hunk]);
    let mut files = serde_json::to_value(FilesChanged(vec![change])).unwrap_or_default();
    if let Some(change) = files.get_mut(0).and_then(Value::as_object_mut) {
        change.insert("note".to_owned(), json!(format!("by {token}")));
        change.insert("by".to_owned(), json!("someone"));
        change.insert("DB_PASSWORD".to_owned(), json!("correct-horse-battery"));
    }
    let hunk = files
        .pointer_mut("/0/hunks/0")
        .and_then(Value::as_object_mut);
    if let Some(hunk) = hunk {
        hunk.insert("by".to_owned(), json!("someone"));
    }
    let redacted = match redacted_files(&files, &secrets) {
        Redaction::Redacted(files) => files.get(0).cloned(),
        _ => None,
    };
    let field = |key: &str| {
        redacted
            .as_ref()
            .and_then(|change| change.get(key)?.as_str())
    };
    assert_eq!(field("path"), Some("‹SECRET_1›.txt"));
    assert_eq!(field("note"), Some("by ‹SECRET_1›"));
    assert_eq!(field("by"), Some("someone"));
    assert_eq!(field("DB_PASSWORD"), Some("‹SECRET_2›"));
    assert_eq!(field("before_text"), Some(token));
    let hunk = redacted
        .as_ref()
        .and_then(|change| change.pointer("/hunks/0"));
    assert_eq!(
        hunk.and_then(|hunk| hunk.get("by")),
        Some(&json!("someone"))
    );
    assert_eq!(
        hunk.and_then(|hunk| hunk.pointer("/lines/0")),
        Some(&json!("+‹SECRET_1›\n"))
    );

    let block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----\n";
    let hunk = Hunk {
        old: Lines { start: 1, count: 0 },
        new: Lines { start: 1, count: 3 },
        lines: block
            .lines()
            .map(|line| HunkLine::Added(format!("{line}\n")))
            .collect(),
    };
    let change = FileChange::created("id_rsa", 3).with_hunks(vec![hunk]);
    let mut files = serde_json::to_value(FilesChanged(vec![change])).unwrap_or_default();
    let hunk = files
        .pointer_mut("/0/hunks/0")
        .and_then(Value::as_object_mut);
    if let Some(hunk) = hunk {
        hunk.insert("by".to_owned(), json!("someone"));
    }
    let redacted = match redacted_files(&files, &secrets) {
        Redaction::Redacted(files) => files.pointer("/0/hunks/0").cloned(),
        _ => None,
    };
    assert_eq!(
        redacted.as_ref().and_then(|hunk| hunk.get("by")),
        Some(&json!("someone"))
    );
    assert_eq!(
        redacted.as_ref().and_then(|hunk| hunk.get("lines")),
        Some(&json!([]))
    );

    let _ = secrets.text("DB_PASSWORD=modified");
    // A known word of the withheld marker leaves the marker as it is.
    let _ = secrets.text("DB_PASSWORD=redacted");
    let mut context = ToolContext::new();
    assert!(
        context
            .insert_result(FilesChanged(vec![FileChange::modified("a.rs", 1, 1)]))
            .is_ok()
    );
    let (_, facts) = redact_published(secrets, context.result_context());
    let fact = |key: &str| facts.as_ref().and_then(|facts| facts.get(key)).cloned();
    assert_eq!(fact(FilesChanged::KEY), None);
    assert_eq!(fact(WITHHELD_FACT), Some(json!(WITHHELD)));
}

/// A `data:` URL under a key named as a secret keeps its base64 whole
/// through both passes, typed and streamed, though a key's shape is in it,
/// and its header is no secret learned: another URL with it is unchanged.
#[test]
fn a_data_url_under_a_secret_name_keeps_its_base64_through_both_passes() {
    let secrets = Secrets::default();
    let url = "data:image/png;base64,AKIA0123456789ABCDEF";
    let given = json!({ "API_KEY": url, "DB_PASSWORD": "correct-horse-battery" });
    let shown = json!({ "API_KEY": url, "DB_PASSWORD": "‹SECRET_1›" });
    assert_eq!(secrets.redacted(&given), Redaction::Redacted(shown.clone()));
    assert_eq!(finish_args_json(&secrets, &given), Some(shown));
    let other = json!({ "API_KEY": "data:image/png;base64,ghp0123456789abcdefABCDEF" });
    assert_eq!(secrets.redacted(&other), Redaction::Unchanged);
}

/// A known secret that is a `data:` URL's header or `"base64"` leaves
/// the base64 whole on both passes and across repeated redaction calls
/// (typed, streamed, and `Published` facts): the base64 body is never
/// redacted or learned.
#[test]
fn a_known_header_leaves_the_base64_whole_on_both_passes() {
    let secrets = Secrets::default();
    let _ = secrets.text("DB_PASSWORD=data:image/png");
    let url = "data:image/png;base64,AKIA0123456789ABCDEF";
    let shown = "‹SECRET_1›;base64,AKIA0123456789ABCDEF";
    let given = json!({ "API_KEY": url, "url": url });
    let redacted = json!({ "API_KEY": shown, "url": shown });
    assert_eq!(
        secrets.redacted(&given),
        Redaction::Redacted(redacted.clone())
    );
    // Redacting the already-redacted value again must keep the body whole
    // and learn nothing new.
    assert_eq!(secrets.redacted(&redacted), Redaction::Unchanged);
    assert_eq!(secrets.vault().secrets.len(), 1);
    assert_eq!(finish_args_json(&secrets, &given), Some(redacted));
    assert_eq!(secrets.vault().secrets.len(), 1);

    // Same for a `Published` fact passing through `redact_facts`'s two passes.
    let given_facts = need_ok!(rig_core::json_utils::from_value(&json!({ "image": url })));
    let (world, facts) = redact_published(secrets, given_facts);
    assert_eq!(
        facts.as_ref().and_then(|facts| facts.get("image")),
        Some(&json!(shown))
    );
    assert_eq!(world.resource::<Secrets>().vault().secrets.len(), 1);

    // Same when `"type"` holds a placeholder that reveals to `"base64"`:
    // `"value"` stays whole and is not learned.
    let secrets = Secrets::default();
    secrets.vault().secrets.push(Some("base64".to_owned()));
    let redacted = json!({ "type": "‹SECRET_1›", "value": "AKIA0123456789ABCDEF" });
    assert_eq!(secrets.redacted(&redacted), Redaction::Unchanged);
    assert_eq!(secrets.vault().secrets.len(), 1);

    // A valid `data:` URL whose header parameter holds a placeholder that
    // expands to text containing `;base64,` still keeps its real body whole
    // and learns nothing new, whether the `data:` header is literal or
    // itself a placeholder.
    let secrets = Secrets::default();
    let _ = secrets.redacted(&json!({ "DB_PASSWORD": "param;base64,not_the_body" }));
    let url = "data:image/png;x=‹SECRET_1›;base64,AKIA0123456789ABCDEF";
    assert_eq!(secrets.redacted(&json!(url)), Redaction::Unchanged);
    assert_eq!(secrets.vault().secrets.len(), 1);
    let _ = secrets.redacted(&json!({ "API_KEY": "data:image/png" }));
    let redacted_header = "‹SECRET_2›;x=‹SECRET_1›;base64,AKIA0123456789ABCDEF";
    assert_eq!(
        secrets.redacted(&json!(redacted_header)),
        Redaction::Unchanged
    );
    assert_eq!(secrets.vault().secrets.len(), 2);
}

/// Streamed arguments that are a JSON string are redacted as the text it
/// reads as: an escape hides a key, or the rest of one, from their raw
/// text, and their quote a `data:` URL, whose base64 stays whole.
#[test]
fn streamed_arguments_that_are_a_json_string_are_redacted_as_it_reads() {
    let cases = [
        (
            r#""key \u0067hp_abcdefghijklmnopqrstuvwxyz0123456789""#,
            r#""key ‹SECRET_1›""#,
        ),
        (
            r#""ghp_abcdefghijklmnopqrstuvwxyz0123456789\u0061bcdef""#,
            r#""‹SECRET_1›""#,
        ),
        (
            r#""data:image/png;base64,AKIA0123456789ABCDEF""#,
            r#""data:image/png;base64,AKIA0123456789ABCDEF""#,
        ),
    ];
    for (given, sent) in cases {
        let mut held = Held::Arguments(given.to_owned());
        assert_eq!(
            held.finish(&Secrets::default()).as_deref(),
            Some(sent),
            "{given}"
        );
    }
}

/// A secret a plugin adds in Prepare to a message a restart brought back is
/// in no log, whether the message goes to its agent at once or is kept for
/// another restart.
#[test]
fn what_is_added_to_a_restored_message_is_redacted() {
    use rig_harness::rig_core::conversation::Aside;
    use rig_harness::rig_ecs::prelude::Unsent;
    for keeps in [false, true] {
        let store = MemoryStore::default();
        let open = |configure: fn(&mut App, bool)| {
            let (mut app, _) = app_on(&store);
            app.add_plugins((AgentPlugin, SessionLogPlugin, RedactPlugin));
            configure(&mut app, keeps);
            app.finish();
            app.update();
            app
        };
        let mut app = open(|_, _| {});
        let message =
            Incoming::new("kept-R", DeliveryMode::Steer).with_author(Author::plugin("watch"));
        let value = rig_harness::rig_core::serde_json::to_value(message).unwrap_or_default();
        let mut conversation = Conversation::default();
        conversation.add_aside(Aside::new("rig.inbox", Author::rig(), value));
        spawn_root(app.world_mut(), conversation);
        app.update();
        drop(app);
        let mut app = open(|app, keeps| {
            let edit = |mut back: Query<&mut Incoming, (With<Started>, Added<Admitted>)>| {
                for mut message in &mut back {
                    message
                        .text_mut()
                        .push_str(" edit-R TOKEN=sentinel12345678");
                }
            };
            app.add_systems(AgentPass, edit.in_set(PrepareSystems::Edit));
            if keeps {
                let keep = |back: Query<Entity, Added<Unsent>>, mut commands: Commands| {
                    for message in &back {
                        commands.entity(message).remove::<Unsent>();
                    }
                };
                app.add_systems(AgentPass, keep.in_set(Stage::Gate));
            }
        });
        app.update();
        let logs = store.logs().unwrap_or_default();
        let logs = logs.iter().filter_map(|log| store.read_log(log).ok());
        let saved: Vec<u8> = logs.flatten().collect();
        let saved = String::from_utf8_lossy(&saved);
        assert!(saved.contains("edit-R TOKEN=‹SECRET_"), "{keeps}: {saved}");
        assert!(!saved.contains("sentinel"), "{keeps}: {saved}");
    }
}

/// What a read of a file holding a token left where plugins read it: the
/// effect records a `PostUpdate` reader saw, which names no
/// [`RecordRedactSystems`], and the tool outcomes `Insert<Outcome>`
/// observers saw, one added before the plugin and one after, plus an
/// `Add<Outcome>` observer added before it.
fn a_printed_token_as_plugins_read_it(scratch: &str) -> (Vec<String>, Vec<String>) {
    #[derive(Resource, Default)]
    struct Seen {
        records: Vec<String>,
        outcomes: Vec<String>,
    }
    fn watch(inserted: On<Insert<Outcome>>, outcomes: Query<&Outcome>, seen: ResMut<Seen>) {
        watch_at(inserted.entity, outcomes, seen);
    }
    fn watch_added(added: On<Add<Outcome>>, outcomes: Query<&Outcome>, seen: ResMut<Seen>) {
        watch_at(added.entity, outcomes, seen);
    }
    fn watch_at(at: Entity, outcomes: Query<&Outcome>, mut seen: ResMut<Seen>) {
        if let Ok(Outcome(Ok(Answered::ToolResult { result }))) = outcomes.get(at) {
            seen.outcomes.push(result.output().render());
        }
    }
    let dir = test_dir(scratch);
    std::fs::write(
        dir.join("token.txt"),
        "GITHUB_TOKEN=ghp_printedprintedprinted000000000000000\n",
    )
    .ok();
    let model = Model::from_stream_turns([
        calls("r1", "read", json!({ "path": "token.txt" })),
        reply("Done."),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(scripted_models([("test/model", &model)]))
        .init_resource::<Seen>()
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_observer(watch)
        .add_observer(watch_added)
        .add_plugins((AgentPlugin, ReadTool, RedactPlugin))
        .add_observer(watch)
        .add_systems(
            PostUpdate,
            |mut records: MessageReader<EffectRecorded>, mut seen: ResMut<Seen>| {
                for EffectRecorded(record) in records.read() {
                    seen.records
                        .push(serde_json::to_string(record).unwrap_or_default());
                }
            },
        );
    app.finish();
    app.cleanup();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(
        world,
        (ModelChoice("test/model".to_owned()), WorkDir(dir.clone())),
    )
    .id();
    world.trigger(Deliver::new(agent, "read token.txt", DeliveryMode::Queue));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    app.update();
    std::fs::remove_dir_all(&dir).ok();
    let seen = app.world().resource::<Seen>();
    (seen.records.clone(), seen.outcomes.clone())
}

/// A plugin reading `EffectRecorded` in `PostUpdate`, without ordering
/// against `RecordRedactSystems`, sees the tool's output already redacted
/// and never treated as a review.
#[test]
fn a_reader_of_records_in_post_update_sees_no_secret() {
    let (records, _) = a_printed_token_as_plugins_read_it("post-update-records");
    let matching: Vec<&String> = records
        .iter()
        .filter(|record| record.contains("GITHUB_TO"))
        .collect();
    assert!(!matching.is_empty(), "{records:?}");
    for record in matching {
        assert!(
            record.contains("‹SECRET_") && !record.contains("printedprinted"),
            "raw secret in {record}"
        );
        let parsed: Option<EffectRecord> = serde_json::from_str(record).ok();
        assert!(
            parsed.as_ref().is_some_and(|r| r.reviewed.is_none()),
            "redaction must not mark record as reviewed: {record}"
        );
    }
}

/// `Add<Outcome>` and `Insert<Outcome>` observers, registered before or
/// after `RedactPlugin`, see the tool's output already redacted.
#[test]
fn an_outcome_observer_sees_no_secret() {
    let (_, outcomes) = a_printed_token_as_plugins_read_it("outcome-observer");
    let printed: Vec<&String> = outcomes
        .iter()
        .filter(|outcome| outcome.contains("GITHUB_TO"))
        .collect();
    assert_eq!(printed.len(), 3, "{outcomes:?}");
    for outcome in printed {
        assert!(
            outcome.contains("‹SECRET_") && !outcome.contains("printedprinted"),
            "raw secret in {outcome}; all seen: {outcomes:?}"
        );
    }
}

/// Each record published so far, as a reader sees it now.
fn published_records(world: &mut World) -> Vec<String> {
    let records = world.run_system_once(|mut records: MessageReader<EffectRecorded>| {
        records
            .read()
            .filter_map(|EffectRecorded(record)| serde_json::to_string(record).ok())
            .collect::<Vec<_>>()
    });
    records.unwrap_or_default()
}

/// The seal redacts an answer and a record before anyone reads them, and the
/// passes after it, which redact them again, change nothing more.
#[test]
fn redacting_twice_changes_nothing_more() {
    let mut app = App::new();
    app.add_plugins(RedactPlugin);
    let seal = app.world().resource::<Seal>().clone();
    let filter = app.world().resource::<ResultFilter>().clone();
    let secrets = app.world().resource::<Secrets>().clone();
    let printed = ToolResult::success(ToolOutput::text(
        "GITHUB_TOKEN=ghp_twicetwicetwice00000000000",
    ));
    let once = seal
        .seal_outcome(&Outcome::from(printed))
        .map(|answer| answer.tool_result());
    let text = once.as_ref().map(|result| result.output().render());
    assert!(text.is_some_and(|text| text.starts_with("GITHUB_TOKEN=‹SECRET_1›")));
    let once = Outcome::from(once.unwrap_or_else(|| ToolResult::success(ToolOutput::text(""))));
    assert!(seal.seal_outcome(&once).is_none());
    assert!((filter.0)(&once).is_none());
    assert!(redacted_answer(&once, &secrets).is_none());
    let kind = shell_call("echo ghp_twicetwicetwice00000000000");
    let mut record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, once.0);
    seal.seal_record(&mut record);
    let sealed = serde_json::to_string(&record).unwrap_or_default();
    assert!(!sealed.contains("twicetwice"), "{sealed}");
    redact_record(&mut record, &secrets);
    assert_eq!(serde_json::to_string(&record).unwrap_or_default(), sealed);
}

/// A secret learned after a record was published that holds one the record
/// already hides, such as a longer password around a shorter one, is hidden
/// whole by the late pass from the kernel's raw copy, even after a tool name
/// containing the shorter secret is registered in between.
#[test]
fn a_longer_secret_learned_after_publishing_is_hidden_whole() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin);
    let secrets = app.world().resource::<Secrets>().clone();
    assert_eq!(
        secrets.text("DB_PASSWORD=innerValue"),
        "DB_PASSWORD=‹SECRET_1›"
    );
    let kind = shell_call("env");
    let printed = tool_text_outcome("outer-innerValue-tail");
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, printed.0);
    EffectRecorded::publish(app.world_mut().into(), record);
    let live = published_records(app.world_mut());
    let live_record = live.first().map(String::as_str).unwrap_or_default();
    assert!(
        live_record.contains("outer-‹SECRET_1›-tail") && !live_record.contains("innerValue"),
        "{live:?}"
    );
    let named = CompletionRequest::new("hello").tools(vec![ToolDefinition::new(
        need_ok!(ToolName::new("tool-innerValue")),
        "",
        json!({}),
    )]);
    as_sent(&secrets, named);
    assert_eq!(
        secrets.text("DB_PASSWORD=outer-innerValue-tail"),
        "DB_PASSWORD=‹SECRET_2›"
    );
    assert!(app.world_mut().run_system_once(redact_records).is_ok());
    let records = published_records(app.world_mut());
    let record = records.first().map(String::as_str).unwrap_or_default();
    assert!(
        record.contains("‹SECRET_2›") && !record.contains("outer") && !record.contains("tail"),
        "{records:?}"
    );
}

/// Two secrets learned after a record was published, each holding one side
/// of a placeholder's secret and apart from each other, are both hidden by
/// the late pass from the kernel's raw copy.
#[test]
fn two_later_secrets_around_one_placeholder_are_both_hidden() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin);
    let secrets = app.world().resource::<Secrets>().clone();
    assert_eq!(
        secrets.text("DB_PASSWORD=abcdefghijkl"),
        "DB_PASSWORD=‹SECRET_1›"
    );
    let kind = shell_call("env");
    let printed = tool_text_outcome("left-marker-abcdefghijkl-right-marker");
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, printed.0);
    EffectRecorded::publish(app.world_mut().into(), record);
    for (taught, number) in [("left-marker-abcdef", 2), ("ghijkl-right-marker", 3)] {
        assert_eq!(
            secrets.text(&format!("DB_PASSWORD={taught}")),
            format!("DB_PASSWORD=‹SECRET_{number}›")
        );
    }
    assert!(app.world_mut().run_system_once(redact_records).is_ok());
    let records = published_records(app.world_mut());
    let record = records.first().map(String::as_str).unwrap_or_default();
    assert!(
        record.contains("‹SECRET_2›‹SECRET_3›")
            && !record.contains("marker")
            && !record.contains("abc")
            && !record.contains("jkl"),
        "{records:?}"
    );
}

/// A placeholder in a record stays as it is, as published and after the late
/// pass, when its secret holds a shorter one: nothing of the secret around
/// the shorter one goes out.
#[test]
fn a_placeholder_never_gives_out_its_secret() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin);
    let secrets = app.world().resource::<Secrets>().clone();
    let taught = "PASSWORD=\"private prefix PASSWORD=hunter2hunter2 private suffix\"";
    assert_eq!(secrets.text(taught), "PASSWORD=\"‹SECRET_1›\"");
    let kind = shell_call("env");
    let failed = Err(ErrorReport::new(ErrorKind::Timeout, "‹SECRET_1›"));
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, failed);
    EffectRecorded::publish(app.world_mut().into(), record);
    let first = published_records(app.world_mut());
    assert!(app.world_mut().run_system_once(redact_records).is_ok());
    for records in [first, published_records(app.world_mut())] {
        let record = records.first().map(String::as_str).unwrap_or_default();
        assert!(
            record.contains("\"‹SECRET_1›\"") && !record.contains("private"),
            "{records:?}"
        );
    }
}

/// A record as first published hides a value its model request names as a
/// secret wherever else the record shows it, such as a bare copy in its
/// error.
#[test]
fn a_record_as_published_hides_what_its_request_teaches() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin);
    let request = CompletionRequest::new("my PASSWORD=hunter2hunter2");
    let kind = EffectKind::Completion {
        request: Arc::new(request),
        stream: true,
    };
    let failed = Err(ErrorReport::new(ErrorKind::Timeout, "no hunter2hunter2"));
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, failed);
    EffectRecorded::publish(app.world_mut().into(), record);
    let records = published_records(app.world_mut());
    assert_eq!(records.len(), 1);
    let record = records.first().map(String::as_str).unwrap_or_default();
    assert!(
        record.contains("no ‹SECRET_1›") && !record.contains("hunter2"),
        "{record}"
    );
}

/// When a completion record's outcome teaches a longer secret overlapping a
/// shorter one in the request, the request is re-redacted from its raw form
/// so the longer secret is masked whole.
#[test]
fn a_completion_request_re_redacts_when_outcome_teaches_longer_secret() {
    let mut app = App::new();
    app.add_message::<EffectRecorded>()
        .add_plugins(RedactPlugin);
    let secrets = app.world().resource::<Secrets>().clone();
    assert_eq!(
        secrets.text("DB_PASSWORD=innerValue"),
        "DB_PASSWORD=‹SECRET_1›"
    );
    let request = CompletionRequest::new("outer-innerValue-tail");
    let kind = EffectKind::Completion {
        request: Arc::new(request),
        stream: true,
    };
    let failed = Err(ErrorReport::new(
        ErrorKind::Timeout,
        "DB_PASSWORD=outer-innerValue-tail",
    ));
    let record = EffectRecord::new(EffectId::from_raw(1), "test".into(), kind, failed);
    EffectRecorded::publish(app.world_mut().into(), record);
    let records = published_records(app.world_mut());
    let record = records.first().map(String::as_str).unwrap_or_default();
    assert!(
        record.contains("‹SECRET_2›")
            && !record.contains("outer")
            && !record.contains("tail")
            && !record.contains("innerValue"),
        "{record}"
    );
}

/// An `Add<Outcome>` observer that edits an outcome in place to introduce a
/// secret is re-sealed in `on_insert` before any `Insert<Outcome>` observer
/// can observe it.
#[test]
fn an_add_outcome_observer_mutating_outcome_is_re_sealed_before_insert_observers() {
    #[derive(Resource, Default)]
    struct Seen(Vec<String>);

    let mut app = App::new();
    app.init_resource::<Seen>()
        .add_observer(
            |added: On<Add<Outcome>>, mut outcomes: Query<&mut Outcome>| {
                if let Ok(mut outcome) = outcomes.get_mut(added.entity) {
                    *outcome =
                        tool_text_outcome("GITHUB_TOKEN=ghp_mutatedmutated000000000000000000");
                }
            },
        )
        .add_observer(
            |inserted: On<Insert<Outcome>>, outcomes: Query<&Outcome>, mut seen: ResMut<Seen>| {
                if let Ok(Outcome(Ok(Answered::ToolResult { result }))) =
                    outcomes.get(inserted.entity)
                {
                    seen.0.push(result.output().render());
                }
            },
        )
        .add_plugins(RedactPlugin);
    app.finish();
    app.world_mut().spawn(tool_text_outcome("clean"));
    let seen = &app.world().resource::<Seen>().0;
    assert_eq!(seen.len(), 1, "{seen:?}");
    let text = seen.first().map(String::as_str).unwrap_or_default();
    assert!(
        text.contains("‹SECRET_") && !text.contains("mutatedmutated"),
        "raw secret leaked to Insert observer: {text}"
    );
}

/// A non-handler effect (no `RecordBuffer`) whose outcome is sealed on add
/// still keeps its raw answer privately for `Last`, so a longer secret
/// learned later in the frame masks the saved record whole while live
/// `PostUpdate` and unordered `Last` readers never see a raw secret.
#[test]
fn a_non_handler_outcome_retains_raw_for_last_overlapping_redaction() {
    #[derive(Resource, Default)]
    struct Seen {
        post_update: Vec<String>,
        before_last: Vec<String>,
        after_last: Vec<String>,
    }

    let store = MemoryStore::default();
    let (mut app, _) = app_on(&store);
    app.init_resource::<Seen>()
        .add_plugins((AgentPlugin, EffectLogPlugin, RedactPlugin))
        .add_systems(
            PostUpdate,
            |mut records: MessageReader<EffectRecorded>,
             secrets: Res<Secrets>,
             mut seen: ResMut<Seen>| {
                let mut saw_any = false;
                for EffectRecorded(record) in records.read() {
                    seen.post_update
                        .push(serde_json::to_string(record).unwrap_or_default());
                    saw_any = true;
                }
                if saw_any {
                    // Teach the longer overlapping secret after PostUpdate read the sealed record.
                    let _ = secrets.text("DB_PASSWORD=outer-innerValue-tail");
                }
            },
        )
        .add_systems(
            Last,
            (
                (|mut records: MessageReader<EffectRecorded>, mut seen: ResMut<Seen>| {
                    for EffectRecorded(record) in records.read() {
                        seen.before_last
                            .push(serde_json::to_string(record).unwrap_or_default());
                    }
                })
                .before(RecordRedactSystems),
                (|mut records: MessageReader<EffectRecorded>, mut seen: ResMut<Seen>| {
                    for EffectRecorded(record) in records.read() {
                        seen.after_last
                            .push(serde_json::to_string(record).unwrap_or_default());
                    }
                })
                .after(RecordRedactSystems),
            ),
        );
    app.finish();
    app.cleanup();
    app.update();

    let secrets = app.world().resource::<Secrets>().clone();
    assert_eq!(
        secrets.text("DB_PASSWORD=innerValue"),
        "DB_PASSWORD=‹SECRET_1›"
    );
    app.world_mut().spawn((
        EffectRequest {
            kind: EffectKind::Custom {
                kind: "note".into(),
                payload: Value::Null,
            },
            handler: None,
        },
        tool_text_outcome("outer-innerValue-tail"),
    ));
    app.update();

    let seen = app.world().resource::<Seen>();
    let post = seen
        .post_update
        .first()
        .map(String::as_str)
        .unwrap_or_default();
    assert!(
        post.contains("outer-‹SECRET_1›-tail") && !post.contains("innerValue"),
        "PostUpdate saw raw secret: {post}"
    );
    let parsed_post: Option<EffectRecord> = serde_json::from_str(post).ok();
    assert!(
        parsed_post.as_ref().is_some_and(|r| r.reviewed.is_none()),
        "PostUpdate saw spurious review: {post}"
    );
    let before = seen
        .before_last
        .first()
        .map(String::as_str)
        .unwrap_or_default();
    assert!(
        before.contains("outer-‹SECRET_1›-tail") && !before.contains("innerValue"),
        "unordered Last reader saw raw secret: {before}"
    );
    let after = seen
        .after_last
        .first()
        .map(String::as_str)
        .unwrap_or_default();
    assert!(
        after.contains("‹SECRET_2›")
            && !after.contains("outer")
            && !after.contains("tail")
            && !after.contains("innerValue"),
        "Last after RecordRedactSystems missed overlapping secret: {after}"
    );
    let log_bytes = store
        .read_file(rig_cassette::effect_log::jsonl::SESSION_EFFECT_LOG)
        .unwrap_or_default();
    let persisted = String::from_utf8_lossy(&log_bytes);
    assert!(
        persisted.contains("‹SECRET_2›")
            && !persisted.contains("outer")
            && !persisted.contains("tail")
            && !persisted.contains("innerValue"),
        "persisted effect log missed overlapping secret: {persisted}"
    );
}
