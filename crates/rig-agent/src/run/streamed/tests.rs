use super::super::{AgentRun, AgentRunStep, ModelTurn, PendingToolCall, ToolAnswer};
use super::*;
use rig_core::completion::{CompletionResponse, Usage};
use rig_core::message::{CallId, ToolFunction};
use rig_core::streaming::StreamRecord;
use serde_json::json;

/// Answer an executable call with the success `2`.
fn answer_two(call: PendingToolCall) -> ToolAnswer {
    let PendingToolCall::Execute(call) = call else {
        panic!("expected an executable call, got {call:?}");
    };
    call.answer(rig_core::tool::ToolResult::success(
        rig_core::tool::ToolOutput::text("2"),
    ))
}

fn add_policy() -> TurnPolicy {
    TurnPolicy::new(["add".to_string()].into(), None, None).expect("policy")
}

fn tool_call(id: &str, name: &str) -> ToolCall {
    ToolCall::from_wire(
        id,
        ToolFunction::new(
            ToolName::new(name.to_string()).expect("tool name"),
            json!({"x": 1}),
        ),
    )
}

fn event(value: serde_json::Value) -> serde_json::Value {
    json!({"item": "event", "value": value})
}

fn text(part: u32, text: &str) -> Vec<serde_json::Value> {
    vec![
        event(json!({"event": "start", "part": part, "kind": "text"})),
        event(json!({"event": "text", "part": part, "text": text})),
        event(json!({"event": "end", "part": part, "content": AssistantContent::text(text)})),
    ]
}

/// A call as a wire that sends it whole streams it: its start naming the
/// tool, its arguments, its end.
fn call(part: u32, call: &ToolCall) -> Vec<serde_json::Value> {
    vec![
        event(json!({
            "event": "start",
            "part": part,
            "kind": "tool_call",
            "name": call.function.name,
        })),
        event(json!({
            "event": "arguments",
            "part": part,
            "json": call.function.arguments_value().to_string(),
        })),
        event(json!({
            "event": "end",
            "part": part,
            "content": AssistantContent::ToolCall(call.clone()),
        })),
    ]
}

/// The items of a stream, in order.
fn items(events: impl IntoIterator<Item = Vec<serde_json::Value>>) -> Vec<Item<StreamEvent>> {
    StreamRecord::parse_prefix(serde_json::Value::Array(
        events.into_iter().flatten().collect(),
    ))
    .expect("a stream in order")
    .into_items()
}

fn response(choice: Vec<AssistantContent>) -> CompletionResponse {
    CompletionResponse::new(
        choice,
        Usage::default(),
        rig_core::message::Origin::new("test.api", "mock", ""),
        json!({}),
    )
}

/// What `gate` lets through of `items`, with the names.
fn through(
    gate: &mut StreamGate,
    items: &[Item<StreamEvent>],
) -> Vec<(Item<StreamEvent>, Option<String>)> {
    let mut shown = Vec::new();
    for item in items {
        let released = gate.ingest(item.clone());
        shown.extend(released.map(|(item, name)| (item, name.map(ToString::to_string))));
    }
    shown
}

/// `items` as released under `name`.
fn named(items: Vec<Item<StreamEvent>>, name: &str) -> Vec<(Item<StreamEvent>, String)> {
    let named = items.into_iter().map(|item| (item, name.to_owned()));
    named.collect()
}

fn released(gate: StreamGate, accepted: &[ToolCall]) -> Vec<(Item<StreamEvent>, String)> {
    let accepted: Vec<_> = accepted
        .iter()
        .cloned()
        .map(AssistantContent::ToolCall)
        .collect();
    let items = gate.release(&accepted).into_iter();
    items.map(|(item, name)| (item, name.to_string())).collect()
}

/// Text and an allowed call pass as they arrive. A call the turn does not
/// allow is held, across a checkpoint, until the turn keeps it, and then
/// shown whole under the name it was repaired to.
#[test]
fn a_call_not_allowed_is_held_until_the_turn_keeps_it() {
    let add = tool_call("kept", "add");
    let live = items([text(0, "thinking"), call(1, &add)]);
    let stream = items([
        text(0, "thinking"),
        call(1, &add),
        call(2, &tool_call("held", "typo")),
    ]);
    let mut gate = StreamGate::new(add_policy());
    let (before, after) = stream.split_at(live.len() + 1);
    let mut shown = through(&mut gate, before);
    let mut gate: StreamGate =
        serde_json::from_value(serde_json::to_value(&gate).unwrap()).unwrap();
    shown.extend(through(&mut gate, after));
    let (shown, names): (Vec<_>, Vec<_>) = shown.into_iter().unzip();
    assert_eq!(shown, live);
    let add_name = || Some("add".to_owned());
    assert_eq!(
        names,
        [None, None, None, add_name(), add_name(), add_name()]
    );

    let repaired = tool_call("held", "add");
    let mut expected = items([text(0, "thinking"), call(1, &add), call(2, &repaired)]);
    let expected = expected.split_off(live.len());
    assert_eq!(released(gate, &[add, repaired]), named(expected, "add"));
}

/// A held call the turn left out is never shown, also when an allowed call
/// shares its id.
#[test]
fn a_held_call_the_turn_left_out_is_never_shown() {
    let mut peer = tool_call("dup", "add");
    peer.function.arguments.insert("x".into(), json!(2));
    let mut gate = StreamGate::new(add_policy());
    let stream = items([call(0, &tool_call("dup", "typo")), call(1, &peer)]);
    assert_eq!(through(&mut gate, &stream).len(), 3);
    assert!(released(gate, &[peer]).is_empty());
}

/// Calls whose items interleave stay apart: the allowed one passes as it
/// arrives, the other is held whole.
#[test]
fn interleaved_calls_are_held_apart() {
    let add = tool_call("live", "add");
    let mut events: Vec<_> = call(0, &tool_call("held", "typo"))
        .into_iter()
        .zip(call(1, &add))
        .flat_map(|(held, live)| [held, live])
        .collect();
    // The live call ends first.
    events.swap(4, 5);
    let mut gate = StreamGate::new(add_policy());
    let shown = through(&mut gate, &items([events]));
    assert_eq!(shown.len(), 3);
    assert!(
        shown
            .iter()
            .all(|(item, _)| { matches!(item, Item::Event(event) if event.part().index() == 1) })
    );
    let repaired = tool_call("held", "add");
    let expected = items([call(0, &repaired)]);
    assert_eq!(released(gate, &[repaired, add]), named(expected, "add"));
}

/// A shown call equal to a held one in id and arguments does not stand in for
/// it, whichever came first: the held call is shown only if it was kept too.
#[test]
fn a_shown_call_does_not_stand_in_for_an_equal_held_one() {
    let (typo, add) = (tool_call("dup", "typo"), tool_call("dup", "add"));
    for calls in [[&typo, &add], [&add, &typo]] {
        let mut gate = StreamGate::new(add_policy());
        let stream = items([call(0, calls[0]), call(1, calls[1])]);
        assert_eq!(through(&mut gate, &stream).len(), 3);
        assert!(released(gate.clone(), std::slice::from_ref(&add)).is_empty());
        let repaired = released(gate, &[add.clone(), add.clone()]);
        assert_eq!(repaired.len(), 3);
        assert!(repaired.iter().all(|(_, name)| name == "add"));
    }
}

/// A call that opens under a name the turn does not allow, and settles on an
/// allowed one at its end, is shown whole then, under that name.
#[test]
fn a_call_that_settles_on_an_allowed_name_is_shown_whole() {
    let add = tool_call("c1", "add");
    let mut events = call(0, &add);
    if let Some(start) = events.first_mut() {
        start["value"]["name"] = json!("typo");
    }
    let mut gate = StreamGate::new(add_policy());
    let shown = through(&mut gate, &items([events]));
    let (shown, _): (Vec<_>, Vec<_>) = shown.into_iter().unzip();
    assert_eq!(shown, items([call(0, &add)]));
}

/// The decode-outcome contract, as a total matrix: every unknown payload
/// has exactly one of two outcomes — excluded-and-counted (one warning at
/// turn end), or excluded-quiet (provider-native unmodeled) — and no shape
/// is silent. `expected` is a wildcard-free match, so a new shape class
/// cannot compile without a mandated outcome, and the coverage assert
/// below fails until it also has a fixture.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ShapeClass {
    WellFormedText,
    UnknownKeyedText,
    TaggedText,
    TaggedRigBlock,
    MalformedParamsText,
    /// A provider-native frame that happens to carry a string `text`
    /// key (e.g. an annotation event). Not rig content: it stays quiet.
    ProviderNativeTextCarrying,
    ProviderNativeUnmodeled,
}

#[derive(Debug, PartialEq)]
enum ExpectedOutcome {
    /// The payload is rig assistant content: excluding it from assembly
    /// loses transcript content, so the gate counts it.
    ExcludedAndCounted,
    /// A provider-native shape rig does not model: excluded quietly.
    ExcludedQuiet,
}

/// The matrix's outcome column. No wildcard arm — the compiler is the
/// missing-cell error.
///
/// Every row reaches the gate as an `Unknown` payload — the stream
/// vocabulary is typed, so a decoder emits text as a text event and only
/// unmodeled frames travel as `Unknown`. What the matrix pins is the
/// classification of what *does* arrive there: a tagged rig block (a
/// replayed assistant item, text included) is counted; a text carrier
/// whose params were malformed is counted; a bare or unknown-tagged object
/// is a provider-native shape and stays quiet.
fn expected(shape: ShapeClass) -> ExpectedOutcome {
    match shape {
        ShapeClass::TaggedText | ShapeClass::TaggedRigBlock | ShapeClass::MalformedParamsText => {
            ExpectedOutcome::ExcludedAndCounted
        }
        ShapeClass::WellFormedText
        | ShapeClass::UnknownKeyedText
        | ShapeClass::ProviderNativeTextCarrying
        | ShapeClass::ProviderNativeUnmodeled => ExpectedOutcome::ExcludedQuiet,
    }
}

/// The matrix's fixture rows. Every shape class appears at least once
/// (pinned by the coverage assert in the test); classes with several
/// wire spellings carry one fixture per spelling.
fn decode_matrix_cases() -> Vec<(ShapeClass, serde_json::Value)> {
    vec![
        (ShapeClass::WellFormedText, json!({"text": "hi"})),
        (
            ShapeClass::UnknownKeyedText,
            json!({"text": "hi", "citations": ["stray"], "future": 1}),
        ),
        (
            ShapeClass::TaggedText,
            json!({"type": "text", "text": "hi"}),
        ),
        (
            ShapeClass::TaggedRigBlock,
            json!({"type": "toolcall", "id": {"provider": "call_1"},
                   "function": {"name": "add", "arguments": {}}}),
        ),
        (
            ShapeClass::TaggedRigBlock,
            json!({"type": "image", "data": {"type": "base64", "value": "aGk="}}),
        ),
        (
            ShapeClass::MalformedParamsText,
            json!({"text": "hi", "native": []}),
        ),
        (
            ShapeClass::MalformedParamsText,
            json!({"type": "text", "text": "hi", "native": []}),
        ),
        (
            ShapeClass::ProviderNativeUnmodeled,
            json!({"type": "web_search_call", "id": "ws_1"}),
        ),
        (
            ShapeClass::ProviderNativeTextCarrying,
            json!({"type": "output_text.annotation", "text": "hi"}),
        ),
        (ShapeClass::ProviderNativeUnmodeled, json!({"text": 42})),
    ]
}

#[test]
fn decode_outcome_matrix_is_total_and_no_shape_is_silent() {
    let cases = decode_matrix_cases();
    // Vacuity floor: an emptied fixture table must fail loudly, not
    // pass by checking nothing.
    assert!(!cases.is_empty(), "decode_matrix_cases returned no rows");
    // Coverage: every shape class has at least one fixture. Extend
    // `witnesses` (and `decode_matrix_cases`) when adding a variant —
    // `expected` already refuses to compile without a classification.
    let witnesses = [
        ShapeClass::WellFormedText,
        ShapeClass::UnknownKeyedText,
        ShapeClass::TaggedText,
        ShapeClass::TaggedRigBlock,
        ShapeClass::MalformedParamsText,
        ShapeClass::ProviderNativeTextCarrying,
        ShapeClass::ProviderNativeUnmodeled,
    ];
    for shape in witnesses {
        assert!(
            cases.iter().any(|(case_shape, _)| *case_shape == shape),
            "no fixture for {shape:?} — add a row to decode_matrix_cases"
        );
    }

    for (shape, payload) in cases {
        let item = Item::Unknown(payload.clone().into());
        let mut gate = StreamGate::new(add_policy());
        let _ = gate.ingest(item);
        match expected(shape) {
            ExpectedOutcome::ExcludedAndCounted => {
                assert_eq!(
                    gate.excluded_assistant_content(),
                    1,
                    "{shape:?} loses assistant content and must be counted: {payload}"
                );
            }
            ExpectedOutcome::ExcludedQuiet => {
                assert_eq!(
                    gate.excluded_assistant_content(),
                    0,
                    "{shape:?} is provider-native and must stay quiet: {payload}"
                );
            }
        }
    }
}

#[test]
fn typed_namespaces_survive_pending_tool_checkpoints_and_completed_turn_reuse() {
    for reverse in [false, true] {
        for after_call_tools in [false, true] {
            let mut run = AgentRun::new("do both twice").max_turns(3);
            run.next_step().unwrap();
            for turn in 0..2 {
                let generated = ToolCall::new(
                    CallId::from_wire(""),
                    ToolFunction::new(ToolName::new("add").expect("tool name"), json!({"x": 1})),
                );
                let explicit = tool_call(&generated.id.wire(), "add");
                let mut calls = [generated, explicit];
                if reverse {
                    calls.reverse();
                }
                let choice = calls
                    .iter()
                    .cloned()
                    .map(AssistantContent::ToolCall)
                    .collect::<Vec<_>>();
                run.model_response(ModelTurn::from_response(response(choice), add_policy()))
                    .unwrap();
                if after_call_tools {
                    run.next_step().unwrap();
                }
                let mut restored: AgentRun =
                    serde_json::from_value(serde_json::to_value(&run).unwrap()).unwrap();
                let AgentRunStep::CallTools {
                    calls: restored_calls,
                } = restored.next_step().unwrap()
                else {
                    panic!("pending tools");
                };
                let AgentRunStep::CallTools { calls: run_calls } = run.next_step().unwrap() else {
                    panic!("pending tools");
                };
                for (index, call) in restored_calls.iter().enumerate() {
                    assert!(
                        matches!(call, PendingToolCall::Execute(call) if *call.tool_call() == calls[index])
                    );
                }
                let before = serde_json::to_value(&restored).unwrap();
                assert!(
                    restored
                        .answer_all([
                            answer_two(restored_calls[0].clone()),
                            answer_two(restored_calls[0].clone()),
                        ])
                        .is_err()
                );
                assert_eq!(
                    before,
                    serde_json::to_value(&restored).unwrap(),
                    "duplicate namespace answer must not consume state"
                );
                restored
                    .answer_all(restored_calls.into_iter().rev().map(answer_two))
                    .unwrap();
                run.answer_all(run_calls.into_iter().rev().map(answer_two))
                    .unwrap();
                assert!(
                    matches!(restored.next_step().unwrap(), AgentRunStep::CallModel { turn: next, .. } if next == turn + 2)
                );
                run.next_step().unwrap();
                assert_eq!(
                    serde_json::to_value(&restored).unwrap(),
                    serde_json::to_value(&run).unwrap()
                );
                run = restored;
            }
        }
    }
}
