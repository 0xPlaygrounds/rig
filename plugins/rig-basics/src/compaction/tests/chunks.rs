use rig_core::completion::CompletionRequest;
use rig_memory::MIN_SUMMARY_OUTPUT;

use super::*;

/// A trailing tool exchange can leave nothing but the opening instruction to cut.
#[test]
fn pressure_from_the_first_result_keeps_the_short_prompt_verbatim() {
    let model = Model::from_stream_turns([reply("done")]);
    let Some(connection) = connect(&model) else {
        return;
    };
    let spec = (*connection.spec).clone().with_context_window(40_000);
    let settings = CompactionSettings {
        keep_recent_tokens: 100,
        ..Default::default()
    };
    let mut conversation = Conversation::default();
    conversation.push(Message::user("Check offline only"));
    conversation.extend(read("1", "src/big.rs", &"x".repeat(100_000)));
    let limits = (&settings, &spec);
    assert!(over_threshold(&conversation, 30_000, limits, 3).is_none());
    // Once the whole exchange is eligible, summarize it before the next prompt.
    conversation.push(Message::user("And now?"));
    assert!(over_threshold(&conversation, 30_000, limits, 3).is_some());
}

/// A second cut in the same turn rewrites the checkpoint instead of appending a block.
#[test]
fn a_repeated_split_updates_the_previous_checkpoint() {
    let prepared = CompactionPreparation {
        replaces: Vec::new(),
        to_summarize: Vec::new(),
        turn_prefix: vec![Arc::new(Message::user("also verify offline"))],
        previous: Some(SummaryState {
            summary: "keep the export".to_owned(),
            ..Default::default()
        }),
        files: Default::default(),
    };
    let plan = Summarizing::of(prepared, CompactReason::Threshold);
    assert!(plan.history.is_none() && plan.turn_prefix.is_none());
    assert_eq!(plan.messages.len(), 1);
    assert_eq!(
        plan.previous.as_ref().map(|state| state.summary.as_str()),
        Some("keep the export")
    );
    assert!(plan.next("updated").is_none());
}

/// Bound each request, not the whole prefix: no message in the middle may disappear.
#[test]
fn a_large_split_turn_includes_its_middle_in_a_chunk() {
    let model = Model::from_stream_turns([summary("done")]);
    let Some(connection) = connect(&model) else {
        return;
    };
    let spec = (*connection.spec).clone().with_context_window(17_000);
    let messages: Vec<_> = (0..12)
        .map(|i| Arc::new(Message::user(format!("item-{i}: {}", "data ".repeat(1200)))))
        .collect();
    let prepared = CompactionPreparation {
        replaces: messages.clone(),
        to_summarize: Vec::new(),
        turn_prefix: messages,
        previous: None,
        files: Default::default(),
    };
    let mut plan = Some(Summarizing::of(prepared, CompactReason::Threshold));
    let mut sent = Vec::new();
    let mut offset = 0;
    while let Some(chunk) = plan.take() {
        let chunk = chunk.fit(&spec);
        let end = offset + chunk.messages.len();
        assert_eq!(
            chunk.replaces.get(offset..end),
            Some(chunk.messages.as_ref())
        );
        if sent.len() == 1 {
            let retry = chunk.overflowed(&spec);
            assert!(
                retry.is_some_and(
                    |retry| chunk.replaces.get(offset..) == Some(retry.messages.as_ref())
                )
            );
        }
        offset = end;
        let request = chunk.request(&spec, None);
        assert!(request.is_ok());
        if let Ok(request) = request {
            sent.push(request);
        }
        assert!(sent.len() <= 12);
        plan = chunk.next("checkpoint");
    }
    assert!(sent.len() > 1);
    let sent = bodies(&sent);
    for i in 0..12 {
        assert_eq!(
            sent.iter()
                .filter(|s| s.contains(&format!("item-{i}:")))
                .count(),
            1
        );
    }
}

/// An automatic recovery that would consume more space cannot replace the original.
#[test]
fn an_expanding_recovery_leaves_the_history_intact() {
    let model = Model::from_stream_turns([too_long(), summary(&"long ".repeat(2000))]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let Some(agent) = agent(&mut app, &model, 200_000, turns(0, 4)) else {
        return;
    };
    ask(&mut app, &wakes, agent, "next", 1);
    assert!(summaries(&app, agent).is_empty());
    assert!(
        notices(&app)
            .iter()
            .any(|notice| notice.contains("would not reduce context")),
        "{:?}",
        notices(&app)
    );
    assert_eq!(model.requests().len(), 2);
}

/// A summary reply saying `text`.
fn summary(text: &str) -> Vec<MockStreamEvent> {
    reply(&format!("## Goal\n{text}"))
}

/// The summaries in `agent`'s conversation.
fn summaries(app: &App, agent: Entity) -> Vec<String> {
    let live = entries(app.world(), agent);
    let held = live.iter().filter(|entry| holds_summary(entry));
    held.map(|entry| entry.message.rag_text().unwrap_or_default())
        .collect()
}

/// The text of each request `model` got, its history as JSON.
fn bodies(requests: &[CompletionRequest]) -> Vec<String> {
    let body = |request: &CompletionRequest| {
        serde_json::to_string(&request.chat_history).unwrap_or_default()
    };
    requests.iter().map(body).collect()
}

/// Whether each summary request of `requests` asks for at least [`MIN_SUMMARY_OUTPUT`].
fn leave_room(requests: &[CompletionRequest]) -> bool {
    let summaries = requests.iter().filter(|request| {
        let text = serde_json::to_string(&request.chat_history).unwrap_or_default();
        text.contains("context summarization assistant")
    });
    summaries.into_iter().all(|request| {
        request
            .max_tokens
            .is_some_and(|most| most >= MIN_SUMMARY_OUTPUT)
    })
}

/// A `/compact` of a history over what one request to a 17k-token window takes is summarized in
/// chunks, each sent within the window with room for its summary, each after the first updating
/// the summary so far; only the last summary goes in, in one splice.
#[test]
fn a_history_over_one_request_is_summarized_in_chunks_and_spliced_once() {
    let script = ["S-ONE", "S-TWO", "S-THREE", "S-FOUR"].map(summary);
    let model = Model::from_stream_turns(script);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let agent = agent(&mut app, &model, 17_000, turns(0, 60));
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    compact(&mut app, &wakes, agent, "", 1);

    let requests = model.requests();
    let sent = bodies(&requests);
    assert!(sent.len() >= 3, "{:?}", notices(&app));
    assert!(leave_room(&requests), "{:?}", notices(&app));
    for (at, body) in sent.iter().enumerate().skip(1) {
        assert!(body.contains("NEW conversation messages"), "{at}");
        let previous = ["S-ONE", "S-TWO", "S-THREE"].get(at - 1).copied();
        assert!(previous.is_some_and(|it| body.contains(it)), "{at}");
    }
    assert!(sent.first().is_some_and(|it| it.contains("question 0")));
    assert!(sent.get(1).is_some_and(|it| !it.contains("question 0:")));
    let last = ["S-ONE", "S-TWO", "S-THREE", "S-FOUR"].get(sent.len() - 1);
    let spliced = summaries(&app, agent);
    assert_eq!(spliced.len(), 1, "{spliced:?}");
    assert!(
        spliced
            .first()
            .is_some_and(|it| last.is_some_and(|last| it.contains(last))),
        "{spliced:?}"
    );
    assert!(entries(app.world(), agent).len() < 10);
}

/// A chunk refused as too long goes again carrying half as much, the rest following in later
/// chunks; the compaction still ends in one splice.
#[test]
fn a_chunk_refused_as_too_long_goes_again_shorter() {
    let mut script = vec![summary("S-ONE"), too_long()];
    script.extend(["S-TWO", "S-THREE", "S-FOUR", "S-FIVE", "S-SIX"].map(summary));
    let model = Model::from_stream_turns(script);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let agent = agent(&mut app, &model, 17_000, turns(0, 60));
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    compact(&mut app, &wakes, agent, "", 1);

    let sent = bodies(&model.requests());
    assert!(sent.len() >= 4, "{:?}", notices(&app));
    let (Some(refused), Some(again)) = (sent.get(1), sent.get(2)) else {
        return;
    };
    assert!(
        again.len() < refused.len(),
        "{} {}",
        again.len(),
        refused.len()
    );
    assert!(again.contains("NEW conversation messages") && again.contains("S-ONE"));
    assert_eq!(summaries(&app, agent).len(), 1, "{:?}", notices(&app));
    assert!(
        notices(&app)
            .iter()
            .any(|it| it.contains("summary request outgrew")),
        "{:?}",
        notices(&app)
    );
}

/// A summary always refused as too long is sent shorter at most three more times, and one whose
/// half is nothing is not sent again; neither replaces anything.
#[test]
fn a_summary_refused_as_too_long_stops_shrinking() {
    let always = Model::from_stream_turns((0..6).map(|_| too_long()));
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let agent = agent(&mut app, &always, 200_000, turns(0, 6));
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    let before = entries(app.world(), agent);
    compact(&mut app, &wakes, agent, "", 1);
    let sent = bodies(&always.requests());
    assert_eq!(
        sent.len(),
        1 + usize::from(MAX_SHRINK),
        "{:?}",
        notices(&app)
    );
    let shrinking = sent.windows(2).all(|pair| match pair {
        [earlier, later] => later.len() < earlier.len(),
        _ => false,
    });
    assert!(shrinking, "{sent:?}");
    assert_eq!(entries(app.world(), agent), before);

    let tiny = Model::from_stream_turns((0..6).map(|_| too_long()));
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    // Only "hi" is summarized, three tokens: halved once to one, then to nothing.
    let messages = vec![
        Message::user("hi"),
        Message::user("x ".repeat(1_000)),
        Message::assistant("done"),
    ];
    let agent = self::agent(&mut app, &tiny, 200_000, messages);
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    let before = entries(app.world(), agent);
    compact(&mut app, &wakes, agent, "", 1);
    assert_eq!(tiny.request_count(), 2, "{:?}", notices(&app));
    assert_eq!(entries(app.world(), agent), before);
    assert!(
        notices(&app)
            .iter()
            .any(|it| it.contains("Summarization failed")),
        "{:?}",
        notices(&app)
    );
}

/// How the test ends a compaction held at its second chunk.
#[derive(Clone, Copy, Debug)]
enum Interrupt {
    /// Esc.
    Stop,
    /// A reviewer clears the summary.
    Cancel,
    /// An edit of a message the compaction replaces.
    Edit,
}

/// Esc, a reviewer's cancel, or an edit of the replaced messages while the second chunk is
/// written ends the compaction: no further chunk is sent, nothing is spliced, and no call is
/// left running.
#[test]
fn a_compaction_interrupted_at_its_second_chunk_splices_nothing() {
    for interrupt in [Interrupt::Stop, Interrupt::Cancel, Interrupt::Edit] {
        let script = ["S-ONE", "S-TWO", "S-THREE", "S-FOUR"].map(summary);
        let model = Model::from_stream_turns(script);
        let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |app| {
            app.add_systems(AgentPass, hold_for_review.in_set(ReviewSystems::Act));
        });
        let agent = agent(&mut app, &model, 17_000, turns(0, 60));
        assert!(agent.is_some(), "the catalog lists the model");
        let Some(agent) = agent else {
            return;
        };
        let before = entries(app.world(), agent);
        app.world_mut().trigger(Compact {
            entity: agent,
            focus: String::new(),
        });
        decide(&mut app, &wakes, Some("## Goal\nS-ONE reviewed"));
        assert!(held(&mut app, &wakes).is_some(), "{interrupt:?}");
        match interrupt {
            Interrupt::Stop => {
                app.world_mut().trigger(StopTurn::new(agent));
                for _ in 0..5 {
                    app.update();
                }
            }
            Interrupt::Cancel => decide(&mut app, &wakes, None),
            Interrupt::Edit => {
                if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
                    let edited = Entry::new(Message::user("edited"));
                    conversation.splice(..1, [edited], Author::user());
                }
                decide(&mut app, &wakes, Some("## Goal\nS-TWO reviewed"));
            }
        }
        run_until(&mut app, &wakes, |world| {
            !world.resource::<Ended>().0.is_empty()
        });

        let sent = bodies(&model.requests());
        assert_eq!(sent.len(), 2, "{interrupt:?}: {:?}", notices(&app));
        assert!(
            sent.get(1).is_some_and(|it| it.contains("S-ONE reviewed")),
            "{interrupt:?}"
        );
        let after = entries(app.world(), agent);
        assert!(!after.iter().any(holds_summary), "{interrupt:?}");
        if !matches!(interrupt, Interrupt::Edit) {
            assert_eq!(after, before, "{interrupt:?}");
        }
        for _ in 0..5 {
            app.update();
        }
        let world = app.world_mut();
        let left = world.query::<&Summarizing>().iter(world).count();
        assert_eq!(left, 0, "{interrupt:?}");
    }
}

/// The incident at a smaller scale: a conversation under the threshold of a 200k-token window
/// (so no compaction ran first) but over what one summary request to it takes is refused as too
/// long. Recovery summarizes it in chunks, each leaving room for its summary, splices once and
/// sends the request again, and the turn is answered.
#[test]
fn an_overflow_over_one_summary_request_recovers_in_chunks() {
    let model = Model::from_stream_turns([
        too_long(),
        summary("S-ONE"),
        summary("S-TWO"),
        reply("done"),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 10, |_| {});
    let agent = agent(&mut app, &model, 200_000, turns(0, 600));
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    ask(&mut app, &wakes, agent, "And the next question?", 1);

    assert_eq!(answer(&app).as_deref(), Some("done"), "{:?}", notices(&app));
    let requests = model.requests();
    let sent = bodies(&requests);
    assert_eq!(sent.len(), 4, "{:?}", notices(&app));
    assert!(leave_room(&requests));
    let holds = |at: usize, text: &str| sent.get(at).is_some_and(|it| it.contains(text));
    assert!(holds(1, "question 0:") && !holds(1, "question 597:"));
    assert!(holds(2, "NEW conversation messages") && holds(2, "S-ONE"));
    assert!(holds(2, "question 597:") && !holds(2, "question 0:"));
    assert!(holds(3, "S-TWO") && !holds(3, "question 0:"));
    assert_eq!(summaries(&app, agent).len(), 1);
    assert!(
        !notices(&app).iter().any(|it| it.contains("failed")),
        "{:?}",
        notices(&app)
    );
}

/// A model whose window leaves a summary request no room for any of the conversation beside its
/// prompt is not asked at all: `/compact` sends nothing, replaces nothing, and says why.
#[test]
fn a_window_with_no_room_for_the_conversation_sends_no_summary() {
    let model = Model::from_stream_turns((0..200).map(|_| summary("S")));
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let agent = agent(&mut app, &model, 8_192, turns(0, 60));
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    let before = entries(app.world(), agent);
    app.world_mut().trigger(Compact {
        entity: agent,
        focus: String::new(),
    });
    let refused = |world: &World| {
        let notices = world.resource::<Collected<Notice>>();
        notices
            .0
            .iter()
            .any(|it| it.text.contains("Cannot compact"))
    };
    run_until(&mut app, &wakes, |world| {
        model.request_count() > 0 || refused(world)
    });
    for _ in 0..5 {
        app.update();
    }
    assert_eq!(model.request_count(), 0, "{:?}", notices(&app));
    assert_eq!(entries(app.world(), agent), before);
}

/// A chunk refused as too long after the messages it summarizes were edited is not sent again:
/// the compaction ends there, replacing nothing.
#[test]
fn a_chunk_refused_after_an_edit_is_not_sent_again() {
    let mut script = vec![summary("S-ONE"), too_long()];
    script.extend(["S-TWO", "S-THREE", "S-FOUR"].map(summary));
    let model = Model::from_stream_turns(script);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |app| {
        app.add_systems(AgentPass, hold_for_review.in_set(ReviewSystems::Act));
    });
    let agent = agent(&mut app, &model, 17_000, turns(0, 60));
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    app.world_mut().trigger(Compact {
        entity: agent,
        focus: String::new(),
    });
    decide(&mut app, &wakes, Some("## Goal\nS-ONE reviewed"));
    assert!(held(&mut app, &wakes).is_some());
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        let edited = Entry::new(Message::user("edited"));
        conversation.splice(..1, [edited], Author::user());
    }
    decide(&mut app, &wakes, None);
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(model.request_count(), 2, "{:?}", notices(&app));
    let after = entries(app.world(), agent);
    assert!(!after.iter().any(holds_summary));
    assert!(
        notices(&app)
            .iter()
            .any(|it| it.contains("changed meanwhile")),
        "{:?}",
        notices(&app)
    );
}

/// A request refused as too long after a tool result over the kept budget is recovered by
/// summarizing that whole tool exchange: the request sent again carries the summary, not the
/// result, and the turn is answered.
#[test]
fn an_overflow_on_a_trailing_giant_tool_result_summarizes_it_and_goes_again() {
    let files = Arc::new(Files::default());
    let line = |n: usize| format!("// line {n:04}: {}\n", "x".repeat(40));
    let mut text: String = (0..300).map(line).collect();
    text.push_str("TAIL-CANARY\n");
    files.put("big.rs", &text);
    let arguments = serde_json::json!({ "path": "big.rs" });
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("call-0", "read", arguments),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        too_long(),
        reply("## Original Request\nRead big.rs."),
        reply("done"),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 10, |app| {
        app.insert_resource(ProjectWorkspace(files.clone()))
            .insert_resource(ProjectRoot(PROJECT.into()))
            .add_plugins(crate::coding_tools::ReadTool);
    });
    let agent = agent(&mut app, &model, 200_000, Vec::new());
    assert!(agent.is_some(), "the catalog lists the model");
    let Some(agent) = agent else {
        return;
    };
    ask(&mut app, &wakes, agent, "Read big.rs.", 1);

    assert_eq!(answer(&app).as_deref(), Some("done"), "{:?}", notices(&app));
    let requests = sent(&model);
    assert_eq!(requests.len(), 4, "{:?}", notices(&app));
    assert!(requests.get(1).is_some_and(|it| it.contains("TAIL-CANARY")));
    // The full result fits the summary budget, including evidence in its middle.
    assert!(
        requests
            .get(2)
            .is_some_and(|it| it.contains("line 0150:") && it.contains("TAIL-CANARY"))
    );
    let resent = requests.get(3).map(String::as_str).unwrap_or_default();
    assert!(!resent.contains("TAIL-CANARY"), "{resent}");
    assert!(resent.contains("Turn Context (split turn)"), "{resent}");
    assert_eq!(summaries(&app, agent).len(), 1);
}
