use super::*;
use crate::message::{
    AssistantContent, StopReason, ToolCall, ToolFunction, ToolResult, ToolResultContent,
};

fn tool_call(id: &str) -> ToolCall {
    ToolCall {
        id: crate::message::CallId::from_wire(id),
        function: ToolFunction::new(
            crate::message::ToolName::new("add").expect("tool name"),
            serde_json::json!({}),
        ),
        native: None,
    }
}
fn call(id: &str) -> AssistantContent {
    AssistantContent::ToolCall(tool_call(id))
}
fn result(id: &str) -> UserContent {
    UserContent::ToolResult(ToolResult {
        is_error: false,
        call: crate::message::CallId::from_wire(id),
        name: crate::message::ToolName::new("add").expect("tool name"),
        content: vec![ToolResultContent::text("3")],
    })
}
fn results(ids: &[&str]) -> Message {
    Message::User {
        content: ids.iter().map(|id| result(id)).collect(),
    }
}
fn assistant(content: Vec<AssistantContent>) -> Message {
    Message::Assistant(crate::message::AssistantMessage::new(content))
}
fn id(id: &str) -> CallId {
    CallId::from_wire(id)
}
fn unanswered(index: usize, call: &str) -> PairingError {
    PairingError::UnansweredToolCall {
        index,
        call_id: id(call),
    }
}
fn orphan(index: usize, call: &str) -> PairingError {
    PairingError::OrphanToolResult {
        index,
        call_id: id(call),
    }
}
/// What `validate` says agrees with what `pair` repaired.
fn repairs(history: &[Message]) -> Vec<PairingError> {
    let repairs = repair(history.to_vec()).repairs;
    assert_eq!(
        validate(history),
        repairs.first().cloned().map_or(Ok(()), Err)
    );
    repairs
}

#[test]
fn unanswered_and_orphan_results_are_rejected() {
    let unanswered_call = vec![assistant(vec![call("c1")]), Message::user("no result")];
    assert!(matches!(
        validate(&unanswered_call),
        Err(PairingError::UnansweredToolCall { .. })
    ));
    assert_eq!(repairs(&unanswered_call), vec![unanswered(0, "c1")]);
    let orphan_result = vec![
        Message::user("hi"),
        Message::User {
            content: vec![result("ghost")],
        },
    ];
    assert!(matches!(
        validate(&orphan_result),
        Err(PairingError::OrphanToolResult { .. })
    ));
    assert_eq!(repairs(&orphan_result), vec![orphan(1, "ghost")]);
    let trailing = vec![assistant(vec![call("c1")])];
    assert!(matches!(
        validate(&trailing),
        Err(PairingError::UnansweredToolCall { .. })
    ));
    assert_eq!(repairs(&trailing), vec![unanswered(0, "c1")]);
    let consecutive = vec![Message::assistant("a"), Message::assistant("b")];
    assert_eq!(
        repairs(&consecutive),
        vec![PairingError::ConsecutiveAssistant { index: 1 }]
    );
}

#[test]
fn parting_errors_precede_forward_errors_in_reverse_turn_order() {
    let history = [
        results(&["ghost"]),
        assistant(vec![call("a"), call("b")]),
        assistant(Vec::new()),
        results(&["a"]),
        assistant(Vec::new()),
        Message::system("context"),
        results(&["b"]),
    ];
    assert_eq!(
        repairs(&history),
        [orphan(6, "b"), orphan(3, "a"), orphan(0, "ghost")]
    );
}

#[test]
fn repeated_ids_are_answered_once_per_occurrence() {
    let calls = assistant(vec![call("c1"), call("c1"), call("c2")]);
    let answered = vec![
        Message::user("go"),
        calls.clone(),
        results(&["c2", "c1", "c1"]),
    ];
    assert_eq!(repairs(&answered), Vec::new());
    assert_eq!(repair(answered.clone()).messages, answered);

    // One result for two occurrences leaves the second unanswered.
    let short = vec![calls.clone(), results(&["c1", "c2"])];
    assert_eq!(repairs(&short), vec![unanswered(0, "c1")]);
    assert_eq!(
        repair(short).messages[1],
        Message::User {
            content: vec![
                result("c1"),
                result("c2"),
                tool_result_message(
                    id("c1"),
                    crate::message::ToolName::new("add").expect("tool name"),
                    NO_RESULT_PROVIDED.to_owned()
                ),
            ]
        }
    );

    // A result past the occurrences is an orphan, and is dropped.
    let extra = vec![calls, results(&["c1", "c1", "c1", "c2"])];
    assert_eq!(repairs(&extra), vec![orphan(1, "c1")]);
    assert_eq!(repair(extra).messages[1], results(&["c1", "c1", "c2"]));
}

#[test]
fn missing_answers_do_not_steal_the_first_occurrence_after_text() {
    let calls = assistant(vec![call("x"), call("x")]);
    let reply = Message::User {
        content: vec![UserContent::text("note"), result("x")],
    };
    let paired = repair(vec![calls, reply]);
    let [_, Message::User { content }] = paired.messages.as_slice() else {
        panic!("expected one exchange")
    };
    assert_eq!(content.len(), 3);
    assert_eq!(
        content.first(),
        Some(&result("x")),
        "real answer must precede synthetic answer"
    );
    assert!(matches!(content.get(1), Some(UserContent::ToolResult(answer)) if answer.is_error));
    assert_eq!(content.last(), Some(&UserContent::text("note")));
}

#[test]
fn normalization_keeps_real_answers_in_their_entries_before_repairs() {
    let history = vec![
        Entry::new(assistant(vec![call("x"), call("x"), call("y")])),
        Entry::new(results(&["y"])),
        Entry::new(results(&["x"])),
    ];
    let normalized = normalize(history);
    let [_, first, second] = normalized.entries.as_slice() else {
        panic!("normalization must preserve both result entries")
    };
    assert_eq!(first.message.as_ref(), &results(&["y"]));
    let Message::User { content } = second.message.as_ref() else {
        panic!("expected user results")
    };
    assert_eq!(content.first(), Some(&result("x")));
    assert!(
        matches!(content.as_slice(), [_, UserContent::ToolResult(answer)] if answer.is_error && answer.call == id("x"))
    );
    assert_eq!(
        normalize(normalized.entries.clone()).entries,
        normalized.entries
    );
}

#[test]
fn repeated_id_repair_does_not_move_past_an_unrelated_answer() {
    let calls = assistant(vec![call("x"), call("x"), call("y")]);
    let normalized = normalize(vec![
        Entry::new(calls),
        Entry::new(Message::user("note")),
        Entry::new(results(&["x", "y"])),
    ]);
    let [_, note, results] = normalized.entries.as_slice() else {
        panic!("expected three entries")
    };
    assert_eq!(note.message.as_ref(), &Message::user("note"));
    let Message::User { content } = results.message.as_ref() else {
        panic!("expected user results")
    };
    assert!(
        matches!(content.as_slice(), [first, UserContent::ToolResult(missing), last]
        if first == &result("x") && missing.call == id("x") && missing.is_error && last == &result("y"))
    );
}

#[test]
fn repairs_follow_the_last_conflicting_real_answer_only() {
    let history = vec![
        assistant(vec![
            call("a"),
            call("b"),
            AssistantContent::text("wait"),
            call("a"),
            call("b"),
            call("a"),
        ]),
        Message::user("note"),
        results(&["ghost", "a", "b", "a", "b"]),
    ];
    assert_eq!(repairs(&history), [orphan(2, "ghost"), unanswered(0, "a")]);
    let (_, waiting) = pending(&history).expect("the reply still owes a result");
    assert!(matches!(waiting.as_slice(), [(4, call)] if call.id == id("a")));
    let normalized = normalize(history.iter().cloned().map(Entry::new).collect());
    let merged = repair(history);
    for message in [
        normalized
            .entries
            .last()
            .map(|entry| entry.message.as_ref()),
        merged.messages.last(),
    ] {
        let answers: Vec<_> = message
            .expect("answers")
            .results()
            .map(|answer| (answer.call.clone(), answer.is_error))
            .collect();
        assert_eq!(
            answers,
            [
                (id("a"), false),
                (id("b"), false),
                (id("a"), false),
                (id("a"), true),
                (id("b"), false)
            ]
        );
    }
}

#[test]
fn a_failed_turn_owes_no_results_and_its_results_are_orphans() {
    for stop in [
        StopReason::Error("boom".to_owned()),
        StopReason::Aborted("stopped".to_owned()),
    ] {
        let failed = Message::Assistant(
            crate::message::AssistantMessage::new(vec![call("c1")]).with_stop(stop),
        );
        let history = vec![Message::user("go"), failed.clone(), Message::user("again")];
        assert_eq!(repairs(&history), Vec::new());
        assert_eq!(repair(history.clone()).messages, history);

        let answered = vec![Message::user("go"), failed, results(&["c1"])];
        assert_eq!(repairs(&answered), vec![orphan(2, "c1")]);
    }
}

#[test]
fn results_may_split_around_system_and_user_messages() {
    let split = vec![
        assistant(vec![call("c1"), call("c2")]),
        results(&["c1"]),
        Message::system("context"),
        results(&["c2"]),
        Message::assistant("done"),
    ];
    assert_eq!(repairs(&split), Vec::new());
    let adjacent = vec![
        assistant(vec![call("c1"), call("c2")]),
        results(&["c1"]),
        results(&["c2"]),
    ];
    assert_eq!(repairs(&adjacent), Vec::new());

    // A user message with more than results ends the turn's results.
    let ended = vec![
        assistant(vec![call("c1"), call("c2")]),
        Message::User {
            content: vec![UserContent::text("and"), result("c1")],
        },
        Message::system("context"),
        results(&["c2"]),
    ];
    assert_eq!(repairs(&ended), vec![unanswered(0, "c2"), orphan(3, "c2")]);
    let Message::User { mut content } = close_pending([&tool_call("c2")]) else {
        panic!("expected a result");
    };
    content.extend([result("c1"), UserContent::text("and")]);
    assert_eq!(
        repair(ended).messages,
        vec![
            assistant(vec![call("c1"), call("c2")]),
            Message::User { content },
            Message::system("context"),
        ]
    );
}

/// A batch holding only results no call asked for leaves the calls waiting,
/// so the real answer after a system message still answers its call.
#[test]
fn a_batch_of_orphans_does_not_end_the_wait_for_the_real_result() {
    let real = Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            is_error: false,
            call: id("real"),
            name: crate::message::ToolName::new("add").expect("tool name"),
            content: vec![ToolResultContent::text("the real answer")],
        })],
    };
    let turn = assistant(vec![call("real")]);
    let system = Message::system("context");
    let history = [
        turn.clone(),
        results(&["ghost"]),
        system.clone(),
        real.clone(),
    ];
    let expected = [turn, real, system];
    let check = |paired: Paired| {
        assert_eq!(paired.repairs, [orphan(1, "ghost")]);
        assert_eq!(paired.messages, expected);
    };
    assert_eq!(repairs(&history), [orphan(1, "ghost")]);
    check(repair(history.to_vec()));
    let slots = || history.iter().cloned().map(Some).collect();
    check(pair(slots(), Pairing::canonical()));
    let unanswered = Pairing {
        answers: false,
        ..Pairing::canonical()
    };
    check(pair(slots(), unanswered));

    let mut conversation = crate::conversation::Conversation::default();
    for message in history {
        conversation.push(message);
    }
    conversation.normalize(crate::conversation::Author::rig());
    let kept: Vec<&Message> = conversation.messages().iter().map(|m| &**m).collect();
    assert_eq!(kept, expected.iter().collect::<Vec<_>>());
}

#[test]
fn a_duplicate_result_for_an_answered_call_is_an_orphan() {
    let history = vec![
        assistant(vec![call("c1")]),
        results(&["c1"]),
        Message::assistant("ok"),
        results(&["c1"]),
    ];
    assert_eq!(repairs(&history), vec![orphan(3, "c1")]);
}

#[test]
fn close_pending_answers_each_occurrence_in_call_order() {
    let calls = [tool_call("c1"), tool_call("c2"), tool_call("c1")];
    assert_eq!(
        close_pending(&calls),
        close_pending_with(&calls, NO_RESULT_PROVIDED)
    );
    let Message::User { content } = close_pending_with(&calls, "skipped") else {
        panic!("a closure is a user message");
    };
    let ids: Vec<CallId> = content
        .iter()
        .filter_map(|part| match part {
            UserContent::ToolResult(result) => {
                assert!(result.is_error);
                assert_eq!(result.content, vec![ToolResultContent::text("skipped")]);
                Some(result.call.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(ids, vec![id("c1"), id("c2"), id("c1")]);
}

#[test]
fn repair_closes_any_history_into_a_canonical_one() {
    let broken = vec![
        Message::user("q"),
        assistant(vec![call("c1"), call("c2")]),
        Message::User {
            content: vec![result("c2"), result("ghost")],
        },
        assistant(vec![AssistantContent::text("a")]),
        Message::User {
            content: vec![result("ghost")],
        },
        assistant(vec![AssistantContent::text("b"), call("c3"), call("c3")]),
        Message::system("s"),
    ];
    let closed = repair(broken).messages;
    assert_eq!(validate(&closed), Ok(()), "{closed:?}");
    assert_eq!(repair(closed.clone()).messages, closed);
    let Message::User { content } = &closed[2] else {
        panic!("results follow the turn: {closed:?}");
    };
    assert!(matches!(&content[..], [_, UserContent::ToolResult(r)] if r.call == id("c1")));
    let Message::Assistant(merged) = &closed[3] else {
        panic!("the turns an orphan result parted are merged: {closed:?}");
    };
    assert_eq!(merged.content.len(), 4);
    assert_eq!(
        closed[4],
        close_pending([&tool_call("c3"), &tool_call("c3")])
    );
    assert_eq!(closed[5], Message::system("s"));
}

#[test]
fn stored_results_are_kept_once_per_id_and_an_empty_user_message_stands() {
    let paired = pair(
        vec![
            Some(results(&["s1"])),
            Some(results(&["s1"])),
            Some(Message::User {
                content: Vec::new(),
            }),
            Some(Message::user("next")),
            Some(assistant(vec![AssistantContent::text("a")])),
            None,
        ],
        Pairing {
            stored: true,
            answers: true,
        },
    );
    assert_eq!(paired.repairs, vec![orphan(1, "s1")]);
    // The empty message stands, and the user message after it is not
    // merged into it.
    assert_eq!(
        paired.messages,
        vec![
            results(&["s1"]),
            Message::User {
                content: Vec::new()
            },
            Message::user("next"),
            assistant(vec![AssistantContent::text("a")]),
        ]
    );
}

#[test]
fn pending_calls_are_the_last_turns_unanswered_calls() {
    let history = vec![
        assistant(vec![call("old")]),
        results(&["old"]),
        assistant(vec![call("c1"), call("c2"), call("c3")]),
        results(&["c2"]),
    ];
    let pending: Vec<CallId> = pending_calls(&history)
        .into_iter()
        .map(|call| call.id)
        .collect();
    assert_eq!(pending, vec![id("c1"), id("c3")]);
    assert!(pending_calls(&[Message::user("hi")]).is_empty());
    // A stopped or failed turn's calls never run, so it owes nothing.
    for stop in [
        StopReason::Aborted("stopped".into()),
        StopReason::Error("lost".into()),
    ] {
        let cut = AssistantMessage::new(vec![call("cut")]).with_stop(stop);
        assert!(pending_calls(&[Message::Assistant(cut)]).is_empty());
    }
}

#[test]
fn the_nth_result_with_an_id_answers_the_nth_call_with_it() {
    let (c1, c2) = (id("c1"), id("c2"));
    let calls = [&c1, &c2, &c1];
    let answers = [(&c1, 'a'), (&c1, 'b'), (&c2, 'c'), (&c1, 'd')];
    assert_eq!(
        answered_by(calls, answers),
        vec![Some('a'), Some('c'), Some('b')]
    );
    // One result for a repeated id answers its first call; the second is
    // still owed.
    let history = vec![
        assistant(vec![call("c1"), call("c2"), call("c1")]),
        results(&["c2", "c1"]),
    ];
    let pending = pending(&history).map(|(_, calls)| {
        let calls = calls.into_iter();
        calls
            .map(|(at, call)| (at, call.id.clone()))
            .collect::<Vec<_>>()
    });
    assert_eq!(pending, Some(vec![(2, c1)]));
}

#[test]
fn a_window_starts_past_results_whose_calls_it_cuts_off() {
    let history = vec![
        assistant(vec![call("c1")]),
        results(&["c1"]),
        Message::user("next"),
        results(&["c0"]),
        assistant(vec![call("c2")]),
        results(&["c2"]),
    ];
    assert_eq!(safe_start(&history, 0), 0);
    assert_eq!(safe_start(&history, 1), 4);
    assert_eq!(safe_start(&history, 2), 4);
    assert_eq!(safe_start(&history, 4), 4);
    assert_eq!(safe_start(&history, 5), 6);
    assert_eq!(safe_start(&history, 9), 6);
}

#[test]
fn a_merged_turn_keeps_its_origin_only_when_both_turns_share_it() {
    use crate::message::{AssistantMessage, Fingerprint, Origin};
    let anthropic = Origin::new("messages", "anthropic", "claude");
    let gemini = Origin::new("generate_content", "gemini", "gemini-pro");
    let mut next_reply = anthropic.clone();
    next_reply.response_id = Some("msg_b".to_owned());
    let mut other_context = anthropic.clone();
    other_context.context = Some(Fingerprint::of_canonical(&"tools"));
    let turn = |origin: Option<&Origin>| {
        let block = AssistantContent::text("a").with_native(serde_json::json!({"text": "a"}));
        Message::Assistant(AssistantMessage::new(vec![block]).with_origin(origin.cloned()))
    };
    let first = Some(&anthropic);
    for (origins, expected) in [
        (vec![first, first], vec![first]),
        (vec![first, Some(&next_reply)], vec![first]),
        (vec![None, None], vec![None]),
        (vec![first, Some(&gemini)], vec![first, Some(&gemini)]),
        (
            vec![first, Some(&other_context)],
            vec![first, Some(&other_context)],
        ),
        (vec![first, None], vec![first, None]),
        (vec![None, first], vec![None, first]),
        (
            vec![None, first, Some(&gemini)],
            vec![None, first, Some(&gemini)],
        ),
        (
            vec![first, None, Some(&gemini)],
            vec![first, None, Some(&gemini)],
        ),
        (
            vec![first, Some(&gemini), first],
            vec![first, Some(&gemini), first],
        ),
    ] {
        let turns: Vec<Message> = origins.iter().map(|origin| turn(*origin)).collect();
        let repaired = repair(turns.clone()).messages;
        let kept: Vec<Option<&Origin>> = repaired
            .iter()
            .filter_map(|message| match message {
                Message::Assistant(turn) => Some(turn.origin.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(kept, expected, "{turns:?}");
        assert_eq!(validate(&repaired), Ok(()), "{turns:?}");
    }

    // An empty turn has nothing to protect: it goes into its neighbour,
    // whose origin stands.
    let empty = |origin: Option<&Origin>| {
        Message::Assistant(AssistantMessage::new(Vec::new()).with_origin(origin.cloned()))
    };
    let native = turn(first);
    let foreign = turn(Some(&gemini));
    for (turns, expected) in [
        (vec![native.clone(), empty(None)], vec![first]),
        (vec![empty(None), native.clone()], vec![first]),
        (vec![native.clone(), empty(Some(&gemini))], vec![first]),
        (vec![empty(Some(&gemini)), native.clone()], vec![first]),
        (
            vec![native.clone(), empty(None), foreign.clone()],
            vec![first, Some(&gemini)],
        ),
        (
            vec![empty(None), native.clone(), foreign],
            vec![first, Some(&gemini)],
        ),
    ] {
        assert!(validate(&turns).is_err(), "{turns:?}");
        let repaired = repair(turns.clone()).messages;
        let kept: Vec<Option<&Origin>> = repaired
            .iter()
            .filter_map(|message| match message {
                Message::Assistant(turn) if !turn.content.is_empty() => Some(turn.origin.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(kept, expected, "{turns:?}");
        assert_eq!(repaired.len(), expected.len(), "{turns:?}");
        assert_eq!(validate(&repaired), Ok(()), "{turns:?}");
    }

    // Nor does a failure with nothing in it fail its neighbour, whenever
    // the merge happens.
    let failed = Message::Assistant(
        AssistantMessage::new(Vec::new()).with_stop(StopReason::Error("refused".to_owned())),
    );
    for turns in [
        vec![native.clone(), failed.clone()],
        vec![failed.clone(), native.clone()],
        vec![native.clone(), failed.clone(), turn(Some(&gemini))],
        vec![native.clone(), failed.clone(), empty(None)],
    ] {
        let repaired = repair(turns.clone()).messages;
        let Some(Message::Assistant(kept)) = repaired.first() else {
            panic!("a turn: {repaired:?}");
        };
        assert_eq!(kept.stop, None, "{turns:?}");
        assert_eq!(kept.origin.as_ref(), first, "{turns:?}");
    }
    let lone = repair(vec![empty(None), failed.clone()]).messages;
    assert_eq!(lone, vec![failed.clone()]);

    // An empty turn can't part a call from its result, or a result from
    // the rest of its batch.
    let (asked, answer) = (assistant(vec![call("c1")]), results(&["c1"]));
    let parted = vec![asked.clone(), empty(None), answer.clone()];
    assert!(validate(&parted).is_err());
    assert_eq!(repair(parted).messages, vec![asked.clone(), answer.clone()]);
    for parted in [
        vec![
            asked.clone(),
            Message::user("wait"),
            empty(None),
            answer.clone(),
        ],
        vec![
            asked.clone(),
            empty(None),
            Message::user("wait"),
            empty(None),
            answer.clone(),
        ],
    ] {
        assert!(validate(&parted).is_err(), "{parted:?}");
        let joined = vec![asked.clone(), Message::user("wait"), answer.clone()];
        assert_eq!(repair(parted).messages, repair(joined).messages);
    }
    // Where it parts nothing it stands, so a valid history stays valid.
    let standing = vec![Message::user("hi"), failed.clone()];
    assert_eq!(validate(&standing), Ok(()));
    assert_eq!(repair(standing.clone()).messages, standing);
    let batch = assistant(vec![call("c1"), call("c2")]);
    let (one, two) = (results(&["c1"]), results(&["c2"]));
    let parted = vec![batch.clone(), one.clone(), empty(None), two.clone()];
    assert!(validate(&parted).is_err());
    assert_eq!(
        repair(parted).messages,
        repair(vec![batch, one, two]).messages
    );

    // Turns with different outcomes stay apart, each with its own stop, so
    // no failure takes a good turn down or comes back as good. Those with
    // the same outcome merge, the later stop standing.
    let error = StopReason::Error("refused".to_owned());
    let aborted = StopReason::Aborted("stopped".to_owned());
    let stops = [
        None,
        Some(StopReason::Stop),
        Some(StopReason::Length),
        Some(StopReason::ToolUse),
        Some(error.clone()),
        Some(aborted.clone()),
    ];
    let ended = |stop: &Option<StopReason>| {
        Message::Assistant(
            AssistantMessage::new(vec![AssistantContent::text("a")])
                .with_origin(anthropic.clone())
                .with_stop(stop.clone()),
        )
    };
    let outcome = |stop: &Option<StopReason>| match stop {
        Some(StopReason::Error(_)) => 1,
        Some(StopReason::Aborted(_)) => 2,
        _ => 0,
    };
    for a in &stops {
        for b in &stops {
            let turns = vec![ended(a), ended(b)];
            let repaired = repair(turns.clone()).messages;
            let kept: Vec<Option<StopReason>> = repaired
                .iter()
                .filter_map(|message| match message {
                    Message::Assistant(turn) => Some(turn.stop.clone()),
                    _ => None,
                })
                .collect();
            let expected = if outcome(a) == outcome(b) {
                vec![b.clone()]
            } else {
                vec![a.clone(), b.clone()]
            };
            assert_eq!(kept, expected, "{turns:?}");
            assert_eq!(validate(&repaired), Ok(()), "{turns:?}");
        }
    }
    let of = |stop: &StopReason| ended(&Some(stop.clone()));
    for turns in [
        vec![of(&aborted), of(&error), native.clone()],
        vec![of(&error), of(&aborted), turn(Some(&gemini))],
        vec![native.clone(), of(&error), turn(Some(&gemini))],
    ] {
        assert_eq!(repair(turns.clone()).messages.len(), 3, "{turns:?}");
    }
}

/// `normalize` repairs entries as `repair` repairs messages, keeping ids
/// and leaving user entries apart: adjacent turns merge into the first's
/// id, author and made-time with the later stop standing, an entry of
/// orphan results is dropped, a made-up result goes into the next user
/// entry or, with none, a new entry by rig. Its result normalizes to
/// itself.
#[test]
fn normalize_keeps_ids_merges_turns_and_never_merges_user_entries() {
    let entry = |id: u64, message: Message| Entry {
        message: message.into(),
        author: None,
        id: Some(MessageId(id)),
        made: Some(id * 10),
        facts: Default::default(),
    };
    let first_turn = assistant(vec![AssistantContent::text("a")]);
    let Message::Assistant(second_turn) = assistant(vec![AssistantContent::text("b"), call("c1")])
    else {
        return;
    };
    let second_turn = Message::Assistant(second_turn.with_stop(StopReason::ToolUse));
    let normalized = normalize(vec![
        entry(0, Message::user("q")),
        entry(1, Message::user("more")),
        entry(2, first_turn),
        entry(3, results(&["ghost"])),
        Entry {
            author: Some(Author::plugin("continue")),
            ..entry(4, second_turn)
        },
        entry(5, Message::user("next")),
        entry(6, assistant(vec![call("c2")])),
    ]);
    assert_eq!(normalized.merged, [(MessageId(2), MessageId(4))]);
    assert_eq!(normalized.dropped, [MessageId(3)]);
    assert!(!normalized.repairs.is_empty());
    let ids: Vec<Option<MessageId>> = normalized.entries.iter().map(|entry| entry.id).collect();
    let id = |id| Some(MessageId(id));
    assert_eq!(ids, [id(0), id(1), id(2), id(5), id(6), None]);
    let merged = normalized.entries.get(2).expect("the merged turn");
    assert_eq!((merged.author.clone(), merged.made), (None, Some(20)));
    let Message::Assistant(turn) = &*merged.message else {
        panic!("a turn: {merged:?}");
    };
    assert_eq!(
        (turn.content.len(), turn.stop.clone()),
        (3, Some(StopReason::ToolUse))
    );
    let next = normalized.entries.get(3).map(|entry| &*entry.message);
    let made_up = close_pending([&tool_call("c1")]);
    let Some(Message::User { content }) = next else {
        panic!("a user entry: {next:?}");
    };
    let Message::User { content: result } = made_up else {
        panic!("results are a user message");
    };
    assert_eq!(
        content.first(),
        result.first(),
        "the made-up result goes in"
    );
    let last = normalized.entries.last().expect("an entry");
    assert_eq!(last.author, Some(Author::rig()));
    assert_eq!(last.message, close_pending([&tool_call("c2")]).into());

    let again = normalize(normalized.entries.clone());
    assert_eq!(again.entries, normalized.entries);
    assert!(again.merged.is_empty() && again.dropped.is_empty() && again.repairs.is_empty());
}

/// A system entry that arrives while calls wait goes after the entry that
/// answers them, keeping its id, as `repair` places a held system message;
/// the results keep what their calls published.
#[test]
fn normalize_puts_a_system_entry_after_the_results_it_waited_for() {
    let entry = |id: u64, message: Message| Entry {
        message: message.into(),
        author: None,
        id: Some(MessageId(id)),
        made: None,
        facts: Default::default(),
    };
    let mut context = crate::tool::ToolContext::new();
    assert!(
        context
            .insert_result(crate::tool::ExitStatus::Exited(3))
            .is_ok()
    );
    let facts: ResultFacts = [(id("c1"), context.result_context())].into_iter().collect();
    let turn = assistant(vec![call("c1"), call("c2")]);
    let first = results(&["c1"]);
    let note = Message::system("note");
    let last = Message::User {
        content: vec![result("c2"), UserContent::text("more")],
    };
    let history = vec![turn.clone(), first.clone(), note.clone(), last.clone()];
    assert_eq!(
        repair(history).messages,
        vec![
            turn.clone(),
            results(&["c1", "c2"]),
            note.clone(),
            Message::user("more")
        ]
    );
    let normalized = normalize(vec![
        entry(0, turn.clone()),
        entry(1, first.clone()).with_facts(facts.clone()),
        entry(2, note.clone()),
        entry(3, last.clone()),
    ]);
    assert_eq!(
        normalized.entries,
        vec![
            entry(0, turn),
            entry(1, first).with_facts(facts),
            entry(3, last),
            entry(2, note),
        ]
    );
    assert!(normalized.repairs.is_empty() && normalized.merged.is_empty());
}

/// An edit that deletes the first of two calls moves the second into the
/// first's place; it keeps its own item, not the one kept at that place.
#[test]
fn a_call_moved_into_a_deleted_calls_place_keeps_its_own_item() {
    let place = |index| CallRef {
        reply: MessageId(1),
        index,
    };
    let (first, second) = (id("c1"), id("c2"));
    let items = [
        (&first, Some(place(0)), "first's"),
        (&second, Some(place(1)), "second's"),
    ];
    assert_eq!(placed(&[(place(0), &second)], &items), [Some("second's")]);
    let both = [(place(0), &first), (place(1), &second)];
    assert_eq!(placed(&both, &items), [Some("first's"), Some("second's")]);

    let repeated = [(place(0), &first), (place(1), &first), (place(2), &first)];
    let mixed = [
        (&first, Some(place(1)), "reserved"),
        (&first, None, "earliest"),
        (&first, Some(place(3)), "latest"),
    ];
    assert_eq!(
        placed(&repeated, &mixed),
        [Some("earliest"), Some("reserved"), Some("latest")]
    );
}

#[test]
fn validate_matches_repair_first_error_across_shapes() {
    let origin_a = Origin::new("messages", "anthropic", "a");
    let origin_b = Origin::new("messages", "anthropic", "b");
    let failed_call = Message::Assistant(
        AssistantMessage::new(vec![call("c1")]).with_stop(StopReason::Error("boom".into())),
    );
    let mut with_origin_a = AssistantMessage::new(vec![AssistantContent::text("a")]);
    with_origin_a.origin = Some(origin_a);
    let mut with_origin_b = AssistantMessage::new(vec![AssistantContent::text("b")]);
    with_origin_b.origin = Some(origin_b);
    let alphabet = [
        Message::user("u"),
        Message::User {
            content: Vec::new(),
        },
        results(&["c1"]),
        results(&["c2"]),
        Message::User {
            content: vec![UserContent::text("pre"), result("c1")],
        },
        Message::system("sys"),
        assistant(Vec::new()),
        assistant(vec![call("c1")]),
        assistant(vec![call("c1"), call("c2")]),
        failed_call,
        Message::Assistant(with_origin_a),
        Message::Assistant(with_origin_b),
    ];
    // Deterministic PRNG over 600 mixed histories of length 1..=7.
    let mut seed = 0x517c_c1b7_2722_0a95_u64;
    for case in 0..600 {
        let len = (case % 7) + 1;
        let mut history = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let pick = (seed >> 33) as usize % alphabet.len();
            if let Some(msg) = alphabet.get(pick) {
                history.push(msg.clone());
            }
        }
        let paired = repair(history.clone());
        let expected = paired.repairs.into_iter().next().map_or(Ok(()), Err);
        assert_eq!(validate(&history), expected, "case {case}: {history:?}");
        assert_eq!(
            validate(&paired.messages),
            Ok(()),
            "case {case}: {history:?}"
        );
        assert_eq!(
            repair(paired.messages.clone()).messages,
            paired.messages,
            "repair must be a fixed point, case {case}: {history:?}"
        );
    }
}
