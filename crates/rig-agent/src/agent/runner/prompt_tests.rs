use crate::agent::ResponseIdentity;
use crate::agent::typed::TypedPromptResponse;
use crate::run::response::{CompletionCall, PromptResponse};
use crate::{
    agent::{
        AgentBuilder,
        hook::{
            AgentHook, CompletionCallEvent, HookAction, HookContext, InvalidToolCallAction,
            InvalidToolCallContext, RequestPatch,
        },
    },
    completion::{
        AssistantContent, CompletionRequest, FinishReason, Message, PromptError,
        StructuredOutputError, Usage,
    },
    test_utils::harness::{
        PanicOnUnknownToolHook, RepairDefaultApiHook, RetryDefaultApiHook, history_contains_text,
        history_contains_tool_call, usage,
    },
    test_utils::{MockAddTool, MockContextProbeTool, MockSubtractTool, MockTurn, SessionId},
    tool::ToolContext,
};
use rig_core::Model;
use rig_core::error::ProviderError;
use rig_core::message::{ToolChoice, UserContent};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// The blocking surface enforces the same truncation contract as the
/// streamed one, so the response's finish reason must reach the guard.
#[tokio::test]
async fn blocking_prompt_rejects_an_empty_truncated_turn() {
    let agent = AgentBuilder::new(Model::from_turns([
        MockTurn::from_contents([]).with_finish_reason(FinishReason::Length)
    ]))
    .build();

    let err = agent
        .prompt("write a long essay")
        .await
        .expect_err("a content-less truncated turn must not return an empty answer");

    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("Length") && rendered.contains("max_tokens"),
        "the blocking error must name the reason and the remedy: {rendered}"
    );
}

/// The blocking surface also rejects a reasoning-only truncated turn.
#[tokio::test]
async fn blocking_prompt_rejects_a_reasoning_only_truncated_turn() {
    let agent = AgentBuilder::new(Model::from_turns([MockTurn::from_content(
        AssistantContent::Reasoning(rig_core::message::Reasoning::new(
            "thinking, never answering",
        )),
    )
    .with_finish_reason(FinishReason::Length)]))
    .build();

    let err = agent
        .prompt("solve this")
        .await
        .expect_err("a reasoning-only truncated turn must not return an empty answer");

    assert!(format!("{err:?}").contains("Length"));
}

#[derive(Serialize)]
struct SerializeOnly {
    value: &'static str,
}

#[derive(Deserialize)]
struct DeserializeOnly {
    value: String,
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct TypedAnswer {
    value: String,
}

#[test]
fn typed_prompt_response_serializes_with_serialize_only_output() {
    let response = TypedPromptResponse {
        output: SerializeOnly { value: "ok" },
        usage: Usage::new()
            .input_tokens(1)
            .output_tokens(2)
            .total_tokens(3),
        completion_calls: Vec::new(),
        messages: Vec::new(),
    };

    let json = serde_json::to_string(&response).expect("serialize typed prompt response");
    assert!(json.contains("\"value\":\"ok\""));
}

#[test]
fn typed_prompt_response_deserializes_with_deserialize_only_output() {
    let response: TypedPromptResponse<DeserializeOnly> = serde_json::from_str(
        r#"{"output":{"value":"ok"},"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3,"cached_input_tokens":0,"cache_creation_input_tokens":0,"reasoning_tokens":0}}"#,
    )
    .expect("deserialize typed prompt response");

    assert_eq!(response.requests(), 0);
    assert_eq!(response.output.value, "ok");
    assert_eq!(response.usage.input_tokens, Some(1));
    assert_eq!(response.usage.output_tokens, Some(2));
    assert_eq!(response.usage.total_tokens, Some(3));
}

#[test]
fn prompt_response_serializes_completion_calls_with_missing_usage() {
    let reported_usage = usage(3, 4);
    let response = PromptResponse {
        completion_calls: vec![
            CompletionCall::new(0, Usage::default(), json!({"id": "resp_0"})),
            CompletionCall::new(1, reported_usage, json!({"id": "resp_1"})),
        ],
        ..PromptResponse::new("ok", reported_usage)
    };

    let value = serde_json::to_value(&response).expect("serialize prompt response");

    // Unreported usage serializes as an empty object: every counter is
    // `None`, and `None` counters are omitted rather than encoded as zero.
    assert_eq!(
        value.get("completion_calls"),
        Some(&json!([
            {
                "call_index": 0,
                "usage": {},
                "raw": {"id": "resp_0"}
            },
            {
                "call_index": 1,
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 4,
                    "total_tokens": 7,
                },
                "raw": {"id": "resp_1"}
            }
        ]))
    );

    let response: PromptResponse =
        serde_json::from_value(value).expect("deserialize prompt response");
    assert_eq!(
        response.completion_calls(),
        &[
            CompletionCall::new(0, Usage::default(), json!({"id": "resp_0"})),
            CompletionCall::new(1, reported_usage, json!({"id": "resp_1"}))
        ]
    );
    assert_eq!(response.requests(), 2);
}

#[test]
fn prompt_response_output_tool_marker_is_never_serialized() {
    let response = PromptResponse::new("ok", usage(1, 2)).with_output_tool_calls(3);

    let value = serde_json::to_value(&response).expect("serialize prompt response");
    assert!(value.get("output_tool_calls").is_none());

    let decoded: PromptResponse =
        serde_json::from_value(value).expect("deserialize prompt response");
    assert_eq!(decoded.output_tool_calls(), 0);
}

#[test]
fn empty_turn_classification_survives_a_serde_round_trip() {
    let is_empty_turn = |choice: &[AssistantContent]| {
        rig_core::message::AssistantMessage::new(choice.to_vec()).is_empty_turn()
    };
    // A suspended run restored from JSON must classify its empty-text
    // turn exactly like the live run did, whatever spelling of "no
    // extras" the JSON carries, and an *annotated* empty block must
    // still read as content either way. The serde canonicalization
    // mechanics behind this (`{}`/`null` decode to `None`, empty params
    // never serialize) are pinned where they live, by rig-core's
    // `empty_params_canonicalize_to_none_in_both_serde_directions` —
    // this test asserts classification only.
    let live = vec![AssistantContent::text("")];
    assert!(is_empty_turn(&live));

    let round: Vec<AssistantContent> =
        serde_json::from_str(&serde_json::to_string(&live).expect("serialize"))
            .expect("deserialize");
    assert!(
        is_empty_turn(&round),
        "restored turn must classify like the live one: {round:?}"
    );

    // An explicit `{}` or `null` in the JSON — the shape a mechanical
    // migration script writes — classifies exactly like an absent field.
    for empty_spelling in [serde_json::json!({}), serde_json::Value::Null] {
        let migrated: Vec<AssistantContent> = serde_json::from_value(serde_json::json!([
            {"type": "text", "text": "", "additional_params": empty_spelling}
        ]))
        .expect("deserialize migrated");
        assert!(is_empty_turn(&migrated));
    }

    // Text with no provider item is empty, live and restored alike.
    let canonical_absent = vec![AssistantContent::Text(rig_core::message::Text::new(""))];
    assert!(is_empty_turn(&canonical_absent));
    let restored: Vec<AssistantContent> =
        serde_json::from_value(serde_json::to_value(&canonical_absent).expect("serialize"))
            .expect("deserialize");
    assert!(is_empty_turn(&restored));

    // An empty block holding a current provider item carries data; one whose
    // item no longer matches it (an edit) replays as nothing, so it is empty.
    let annotated =
        vec![AssistantContent::text("").with_native(serde_json::json!({"signature": "sig"}))];
    let restored: Vec<AssistantContent> =
        serde_json::from_value(serde_json::to_value(&annotated).expect("serialize"))
            .expect("deserialize annotated");
    assert!(
        !is_empty_turn(&restored),
        "an annotated empty block carries data: {restored:?}"
    );
    let stale: Vec<AssistantContent> = serde_json::from_value(serde_json::json!([
        {"type": "text", "text": "", "native": {"item": {"signature": "sig"}, "fingerprint": "0000000000000000"}}
    ]))
    .expect("deserialize stale");
    assert!(is_empty_turn(&stale), "{stale:?}");
}

#[test]
fn the_type_key_is_the_tag_and_the_untagged_shape_does_not_load() {
    // Assistant content is tagged like user content: `"type"` is consumed
    // as the discriminant, never captured into `additional_params`. And
    // there is deliberately no untagged fallback — the bare shape 0.41
    // serialized fails to deserialize (MIGRATING carries the recipe),
    // pinned here so removing the tag requirement is a visible decision,
    // not an accident.
    let tagged: Vec<AssistantContent> =
        serde_json::from_value(serde_json::json!([{"type": "text", "text": "ok"}]))
            .expect("deserialize");
    let [AssistantContent::Text(text)] = tagged.as_slice() else {
        panic!("expected one text block, got {tagged:?}");
    };
    assert_eq!(text.text, "ok");
    assert_eq!(text.native, None, "the tag is not data");

    serde_json::from_value::<Vec<AssistantContent>>(serde_json::json!([{"text": "ok"}]))
        .expect_err("the untagged shape must not deserialize");
}

#[test]
fn prompt_response_roundtrip_preserves_structured_content() {
    let response = PromptResponse::from_content(
        vec![
            AssistantContent::Reasoning(rig_core::message::Reasoning::new("thinking")),
            AssistantContent::text("visible "),
            AssistantContent::text("text"),
        ],
        Usage::default(),
    );
    assert_eq!(response.output(), "visible text");

    let value = serde_json::to_value(&response).expect("serialize prompt response");
    assert!(
        value.get("content").is_some(),
        "content is part of the serialized shape"
    );
    assert!(
        value.get("output").is_none(),
        "output is derived from content, not stored"
    );

    let round: PromptResponse = serde_json::from_value(value).expect("deserialize prompt response");
    assert_eq!(round.output(), "visible text");
    // Compare parts directly to sidestep the `Text::additional_params` serde
    // round-trip asymmetry.
    assert!(matches!(
        round.content(),
        [AssistantContent::Reasoning(_), AssistantContent::Text(a), AssistantContent::Text(b)]
            if a.text == "visible " && b.text == "text"
    ));
}

#[test]
fn prompt_response_serialize_and_deserialize_agree_on_wire_shape() {
    // `content` is a required, bare list in both serde directions — the
    // pre-`content` reconstruction (and the shadow repr that carried it)
    // is gone, so serialize and deserialize agree by construction. Pin
    // the shape: `content` present, `completion_calls` omitted only when
    // empty, and the value round-trips.
    let response = PromptResponse {
        completion_calls: vec![CompletionCall::new(0, usage(1, 2), json!({}))],
        ..PromptResponse::new("hi", usage(1, 2))
    };

    let from_response = serde_json::to_value(&response).expect("serialize response");
    assert!(from_response.get("content").is_some());
    assert!(from_response.get("completion_calls").is_some());

    let round: PromptResponse =
        serde_json::from_value(from_response).expect("deserialize response");
    assert_eq!(round.output(), "hi");
    assert_eq!(round.usage(), usage(1, 2));
    assert_eq!(
        round.completion_calls(),
        &[CompletionCall::new(0, usage(1, 2), json!({}))]
    );

    // The omission direction of `completion_calls`' skip-when-empty:
    // an empty list serializes without the key (the shadow-era wire
    // shape), and the keyless JSON still deserializes.
    let bare = serde_json::to_value(PromptResponse::new("hi", usage(1, 2)))
        .expect("serialize bare response");
    assert!(bare.get("completion_calls").is_none());
    let round: PromptResponse = serde_json::from_value(bare).expect("deserialize keyless response");
    assert!(round.completion_calls().is_empty());
}

#[tokio::test]
async fn typed_prompt_response_preserves_completion_calls() {
    let call_usage = Usage::new()
        .input_tokens(4)
        .output_tokens(6)
        .total_tokens(10);
    let turn = MockTurn::text(r#"{"value":"ok"}"#).with_usage(call_usage);
    let raw = turn.raw().expect("a scripted turn has a document");
    // The failed attempt finished no call, so it leaves no mark on the usage.
    let model = Model::from_turns([MockTurn::error("down"), turn]);
    let agent = AgentBuilder::new(model).build();

    let response = agent
        .prompt_typed::<TypedAnswer>("return typed json")
        .retries(1)
        .await
        .expect("typed prompt should succeed");

    assert_eq!(
        response.output,
        TypedAnswer {
            value: "ok".to_string()
        }
    );
    assert_eq!(response.usage, call_usage);
    assert_eq!(
        response.completion_calls(),
        &[CompletionCall::new(0, call_usage, raw)]
    );
    assert_eq!(
        response.messages.len(),
        2,
        "the accepted attempt's prompt and answer: {:?}",
        response.messages
    );
}

// The schema check ignores `format`, so only the typed read rejects a bad address.
#[derive(Debug, Deserialize, JsonSchema)]
struct Address {
    value: std::net::IpAddr,
}

#[tokio::test]
async fn typed_prompt_counts_deserialization_failures_but_not_unbilled_retries() {
    let model = Model::from_turns([
        MockTurn::text(r#"{"value":"invalid"}"#).with_usage(usage(1, 2)),
        MockTurn::error("down"),
        MockTurn::text(r#"{"value":"127.0.0.1"}"#).with_usage(usage(3, 4)),
    ]);
    let response = AgentBuilder::new(model)
        .build()
        .prompt_typed::<Address>("return an address")
        .retries(2)
        .await
        .expect("third attempt should succeed");

    assert!(response.output.value.is_loopback());
    assert_eq!(response.usage, usage(4, 6));
    assert_eq!(response.requests(), 1);
}

#[tokio::test]
async fn typed_prompt_deserialization_error_keeps_the_model_output() {
    let output = r#"{"value": "not an address"}"#;
    let model = Model::from_turns([MockTurn::text(output)]);
    let agent = AgentBuilder::new(model).build();

    let error = agent
        .prompt_typed::<Address>("return typed json")
        .await
        .expect_err("the text is not an address");

    match error {
        StructuredOutputError::Deserialization { output: got, .. } => {
            assert_eq!(got, output);
        }
        other => panic!("expected a deserialization error, got {other:?}"),
    }
}

fn validate_follow_up_tool_history(request: &CompletionRequest) {
    let history = request.chat_history.clone();
    assert_eq!(
        history.len(),
        3,
        "follow-up request should contain the prompt, assistant tool call, and user tool result: {history:?}"
    );

    assert!(matches!(
        history.first().map(|message| &**message),
        Some(Message::User { content })
            if matches!(
                content.first(),
                Some(UserContent::Text(text)) if text.text == "do tool work"
            )
    ));

    // The provider's correlator was overridden to "call_1"; the call carries
    // that one id and the result answers it.
    assert!(matches!(
        history.get(1).map(|message| &**message),
        Some(Message::Assistant(rig_core::message::AssistantMessage { content, .. }))
            if matches!(
                content.first(),
                Some(AssistantContent::ToolCall(tool_call))
                    if tool_call.id.provider().map(|provider| provider.as_str()) == Some("call_1")
            )
    ));

    assert!(matches!(
        history.get(2).map(|message| &**message),
        Some(Message::User { content })
            if matches!(
                content.first(),
                Some(UserContent::ToolResult(tool_result))
                    if tool_result.call.provider().map(|provider| provider.as_str()) == Some("call_1")
            )
    ));
}

async fn assert_rejected_tool_call(
    called: &str,
    with_subtract: bool,
    choice: Option<ToolChoice>,
    expected_available: &[&str],
    expected_allowed: &[&str],
) {
    let model = Model::from_turns([
        MockTurn::tool_call("tool_call_1", called, json!({"x": 1, "y": 2})),
        MockTurn::text("should not be requested"),
    ]);
    let recorded = model.clone();
    let mut builder = AgentBuilder::new(model).tool(MockAddTool);
    if with_subtract {
        builder = builder.tool(MockSubtractTool);
    }
    if let Some(choice) = choice {
        builder = builder.tool_choice(choice);
    }
    let err = builder
        .build()
        .prompt("use tool")
        .add_hook(PanicOnUnknownToolHook::blocking())
        .max_turns(3)
        .await
        .expect_err("invalid tool call should fail");
    match err {
        PromptError::UnknownToolCall {
            tool_name,
            available_tools,
            allowed_tools,
            chat_history,
        } => {
            assert_eq!(tool_name, called);
            assert_eq!(available_tools, expected_available);
            assert_eq!(allowed_tools, expected_allowed);
            assert!(history_contains_tool_call(&chat_history, called));
        }
        other => panic!("expected UnknownToolCall, got {other:?}"),
    }
    assert_eq!(recorded.request_count(), 1);
}

#[tokio::test]
async fn unknown_tool_call_fails_before_non_streaming_second_request() {
    assert_rejected_tool_call("default_api", false, None, &["add"], &["add"]).await;
}

#[tokio::test]
async fn tool_context_persists_across_multiple_rounds() {
    let model = Model::from_turns([
        MockTurn::tool_call("c1", "context_probe", json!({})),
        MockTurn::tool_call("c2", "context_probe", json!({})),
        MockTurn::text("done"),
    ]);
    let probe = MockContextProbeTool::default();
    let agent = AgentBuilder::new(model).tool(probe.clone()).build();
    let mut context = ToolContext::new();
    context.insert(SessionId("abc-123".to_string())).unwrap();
    let out = agent
        .prompt("use the tool twice")
        .tool_context(context)
        .max_turns(5)
        .await
        .expect("run succeeds");
    assert_eq!(out.output(), "done");
    assert_eq!(probe.observations(), ["session:abc-123", "session:abc-123"]);
}

#[tokio::test]
async fn disallowed_specific_tool_call_fails_before_non_streaming_second_request() {
    let choice = ToolChoice::Specific {
        function_names: vec![rig_core::message::ToolName::new("add").expect("tool name")],
    };
    assert_rejected_tool_call(
        "subtract",
        true,
        Some(choice),
        &["add", "subtract"],
        &["add"],
    )
    .await;
}

#[tokio::test]
async fn tool_choice_none_rejects_non_streaming_tool_call() {
    assert_rejected_tool_call("add", false, Some(ToolChoice::None), &["add"], &[]).await;
}

async fn assert_typed_invalid_recovery(
    hook: impl AgentHook + 'static,
    value: &str,
    retries: usize,
) {
    let model = Model::from_turns([
        MockTurn::tool_call("tool_call_1", "default_api", json!({"x": 2, "y": 3})),
        MockTurn::text(format!(r#"{{"value":"{value}"}}"#)),
    ]);
    let recorded = model.clone();
    let response = AgentBuilder::new(model)
        .tool(MockAddTool)
        .build()
        .prompt_typed::<TypedAnswer>("return typed json")
        .add_hook(hook)
        .max_invalid_tool_call_retries(retries)
        .max_turns(3)
        .await
        .expect("typed prompt should recover");
    assert_eq!(
        response.output,
        TypedAnswer {
            value: value.to_string()
        }
    );
    assert_eq!(recorded.request_count(), 2);
}

#[tokio::test]
async fn typed_prompt_invalid_tool_call_hook_can_repair_tool_name() {
    assert_typed_invalid_recovery(RepairDefaultApiHook, "repaired", 0).await;
}

#[tokio::test]
async fn typed_prompt_invalid_tool_call_hook_can_retry_and_parse_response() {
    assert_typed_invalid_recovery(RetryDefaultApiHook, "retried", 1).await;
}

#[tokio::test]
async fn invalid_specific_tool_choice_fails_before_non_streaming_provider_request() {
    let model = Model::text("should not be requested");
    let recorded = model.clone();
    let agent = AgentBuilder::new(model)
        .tool(MockAddTool)
        .tool_choice(ToolChoice::Specific {
            function_names: vec![rig_core::message::ToolName::new("missing").expect("tool name")],
        })
        .build();

    let err = agent
        .prompt("use the missing tool")
        .await
        .expect_err("invalid ToolChoice::Specific should fail before provider request");

    match err {
        PromptError::Provider(ProviderError::Request(err)) => {
            let msg = err.to_string();
            assert!(msg.contains("missing"), "got: {msg}");
            assert!(msg.contains("add"), "got: {msg}");
        }
        other => panic!("expected ProviderError::Request, got {other:?}"),
    }
    assert_eq!(recorded.request_count(), 0);
}

#[tokio::test]
async fn prompt_request_stops_cleanly_on_empty_terminal_turn() {
    let call_usage = usage(1, 1);
    let first_turn = MockTurn::tool_call("tool_call_1", "add", json!({"x": 1, "y": 2}))
        .with_call_id("call_1")
        .with_usage(call_usage);
    let second_turn = MockTurn::text("").with_usage(call_usage);
    let first_raw = first_turn.raw().expect("a scripted turn has a document");
    let second_raw = second_turn.raw().expect("a scripted turn has a document");
    let model = Model::from_turns([first_turn, second_turn]);
    let response = AgentBuilder::new(model.clone())
        .tool(MockAddTool)
        .build()
        .prompt("do tool work")
        .max_turns(3)
        .await
        .expect("empty terminal turn should not error");

    assert!(response.output().is_empty());
    assert_eq!(response.usage, usage(2, 2));
    assert_eq!(
        response.completion_calls(),
        &[
            CompletionCall::new(0, call_usage, first_raw),
            CompletionCall::new(1, call_usage, second_raw)
        ]
    );
    let history = response.messages;
    assert_eq!(history.len(), 3);
    assert_eq!(history.first(), Some(&Message::user("do tool work")));
    assert!(history.iter().any(|m| matches!(
        m, Message::Assistant(a) if matches!(a.content.first(), Some(AssistantContent::ToolCall(tc)) if tc.id.provider().map(|p| p.as_str()) == Some("call_1"))
    )));
    assert!(history.iter().any(|m| matches!(
        m, Message::User { content } if matches!(content.first(), Some(UserContent::ToolResult(r)) if r.call.provider().map(|p| p.as_str()) == Some("call_1"))
    )));
    assert!(!history_contains_text(&history, ""));
    let requests = model.requests();
    assert_eq!(requests.len(), 2);
    validate_follow_up_tool_history(&requests[1]);
}

/// The identity fields are skipped when `None`, so a record
/// written without them loads with every identity field `None`.
#[test]
fn completion_call_without_identity_fields_deserializes() {
    let call: CompletionCall = serde_json::from_str(
        r#"{"call_index": 3, "usage": {"input_tokens": 1, "output_tokens": 2,
                "total_tokens": 3, "cached_input_tokens": 0,
                "cache_creation_input_tokens": 0, "reasoning_tokens": 0},
                "raw": {}}"#,
    )
    .expect("a CompletionCall without identity fields should load");
    assert_eq!(call.call_index, 3);
    assert_eq!(call.identity, ResponseIdentity::default());
}

/// And a populated record round-trips the identity losslessly.
#[test]
fn completion_call_identity_round_trips() {
    let call = CompletionCall {
        identity: ResponseIdentity {
            response_id: Some("resp_1".into()),
            provider_request_id: Some("req_1".into()),
        },
        ..CompletionCall::new(0, crate::completion::Usage::default(), json!({}))
    };
    let json = serde_json::to_string(&call).expect("serialize");
    let restored: CompletionCall = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(restored, call);
}

/// A turn the provider failed with nothing to show never ends a run as a
/// success (an empty answer would pass for one).
#[tokio::test]
async fn a_failed_turn_without_an_answer_fails_the_run() {
    let model = Model::from_turns([MockTurn::from_contents(Vec::new()).with_finish_reason(
        rig_core::completion::FinishReason::Other("MALFORMED_FUNCTION_CALL".to_owned()),
    )]);
    let agent = AgentBuilder::new(model).build();
    let error = agent
        .prompt("hello")
        .await
        .expect_err("a failed, answerless turn fails the run");
    assert!(
        error.to_string().contains("MALFORMED_FUNCTION_CALL"),
        "the run names why the provider failed the turn: {error}"
    );
}

fn unknown_finish(turn: MockTurn) -> MockTurn {
    turn.with_finish_reason(FinishReason::Other("weird".to_owned()))
}

fn replays_assistant_text(request: &CompletionRequest, text: &str) -> bool {
    request.chat_history.iter().any(|message| {
        matches!(
            &**message,
            Message::Assistant(turn) if turn.content.iter().any(|block| matches!(
                block,
                AssistantContent::Text(t) if t.text == text
            ))
        )
    })
}

/// By default a text answer that ends in an unknown finish reason fails the
/// run, naming the reason, as replay would leave the turn out.
#[tokio::test]
async fn an_answer_with_an_unknown_finish_reason_fails_the_run_by_default() {
    let model = Model::from_turns([unknown_finish(MockTurn::text("answer"))]);
    let agent = AgentBuilder::new(model).build();
    let error = agent
        .prompt("hello")
        .await
        .expect_err("a failed turn is no answer");
    assert!(error.to_string().contains("weird"), "{error}");
}

/// Accepted, the answer succeeds and the next run replays it.
#[tokio::test]
async fn an_accepted_unknown_finish_reason_answers_and_replays() {
    let model = Model::from_turns([
        unknown_finish(MockTurn::text("answer")),
        MockTurn::text("again"),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .accept_unknown_finish_reasons(true)
        .build();
    let first = agent
        .prompt("hello")
        .await
        .expect("the accepted turn answers");
    assert_eq!(first.output(), "answer");
    agent
        .prompt("and now")
        .history(first.messages)
        .await
        .expect("the follow-up answers");
    let requests = model.requests();
    assert!(
        requests
            .iter()
            .all(|request| request.accept_unknown_finish_reasons)
    );
    assert!(replays_assistant_text(&requests[1], "answer"));
}

/// A run can accept unknown reasons where its agent does not.
#[tokio::test]
async fn a_run_accepts_unknown_finish_reasons_on_its_own() {
    let model = Model::from_turns([unknown_finish(MockTurn::text("answer"))]);
    let agent = AgentBuilder::new(model).build();
    let answer = agent
        .prompt("hello")
        .accept_unknown_finish_reasons(true)
        .await
        .expect("the run accepts the reason");
    assert_eq!(answer.output(), "answer");
}

/// A host driving the run itself from the agent's spec keeps the setting:
/// the prepared request accepts the reason and the run answers.
#[tokio::test]
async fn a_sans_io_run_from_the_agent_spec_accepts_unknown_finish_reasons() {
    use crate::run::{AgentRun, AgentRunStep, ModelTurn, PreparedRequest, prepare_request};

    let model = Model::from_turns([unknown_finish(MockTurn::text("answer"))]);
    let agent = AgentBuilder::new(model.clone())
        .accept_unknown_finish_reasons(true)
        .build();
    let spec = agent.run_spec();
    assert!(spec.accept_unknown_finish_reasons);
    let mut run = AgentRun::from_spec(&spec, "hello", None);
    let output = loop {
        match run.next_step().expect("a step") {
            AgentRunStep::CallModel {
                prompt, history, ..
            } => {
                let PreparedRequest {
                    request, policy, ..
                } = prepare_request(
                    &spec,
                    &Default::default(),
                    prompt,
                    &history,
                    Vec::new(),
                    None,
                    None,
                )
                .expect("prepared");
                assert!(request.accept_unknown_finish_reasons);
                let response = model.call(request).await.expect("the reply folds");
                run.model_response(ModelTurn::from_response(response, policy))
                    .expect("the accepted turn is no failure");
            }
            AgentRunStep::CallTools { .. } => panic!("no tools were called"),
            AgentRunStep::Done(response) => break response.output().to_owned(),
        }
    };
    assert_eq!(output, "answer");
}

/// The tool calls of a turn with an unknown finish reason run only when the
/// agent accepts the reason.
#[tokio::test]
async fn calls_with_an_unknown_finish_reason_run_only_when_accepted() {
    for accept in [false, true] {
        let model = Model::from_turns([
            unknown_finish(MockTurn::tool_call(
                "call_1",
                "add",
                json!({"x": 1, "y": 2}),
            )),
            MockTurn::text("3"),
        ]);
        let agent = AgentBuilder::new(model.clone())
            .tool(MockAddTool)
            .accept_unknown_finish_reasons(accept)
            .build();
        let outcome = agent.prompt("add").max_turns(3).await;
        if accept {
            assert_eq!(outcome.expect("the call runs").output(), "3");
            assert_eq!(model.request_count(), 2);
        } else {
            let error = outcome.expect_err("the failed turn runs no call");
            assert!(
                error.to_string().contains("none of its tool calls ran"),
                "{error}"
            );
            assert_eq!(model.request_count(), 1);
        }
    }
}

/// Patches every turn's tool choice and answers invalid calls with a Skip,
/// recording the tool choice each invalid-call context reports.
#[derive(Clone)]
pub(crate) struct PatchChoiceThenSkip {
    choice: ToolChoice,
    seen: std::sync::Arc<std::sync::Mutex<Vec<Option<ToolChoice>>>>,
}

impl PatchChoiceThenSkip {
    pub(crate) fn new(choice: ToolChoice) -> Self {
        Self {
            choice,
            seen: std::sync::Arc::default(),
        }
    }

    pub(crate) fn seen(&self) -> Vec<Option<ToolChoice>> {
        self.seen
            .lock()
            .map(|seen| seen.clone())
            .unwrap_or_default()
    }
}

impl AgentHook for PatchChoiceThenSkip {
    async fn on_completion_call(
        &self,
        _ctx: &HookContext,
        _event: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        HookAction::Apply(RequestPatch::new().tool_choice(self.choice.clone()))
    }

    async fn on_invalid_tool_call(
        &self,
        _ctx: &HookContext,
        event: &InvalidToolCallContext,
    ) -> Option<InvalidToolCallAction> {
        if let Ok(mut seen) = self.seen.lock() {
            seen.push(event.tool_choice.clone());
        }
        Some(InvalidToolCallAction::skip("skipped"))
    }
}

/// A turn patched to `ToolChoice::None` forbids every tool call, so a Skip is
/// rejected exactly as it is under an agent-level `ToolChoice::None`
/// (`tool_choice_none_rejects_non_streaming_tool_call`).
async fn run_patched_choice_skip(
    called: &str,
    base_choice: Option<ToolChoice>,
    patched: ToolChoice,
) -> (
    Result<PromptResponse, PromptError>,
    usize,
    Vec<Option<ToolChoice>>,
) {
    let model = Model::from_turns([
        MockTurn::tool_call("tool_call_1", called, json!({"x": 1, "y": 2})),
        MockTurn::text("done"),
    ]);
    let recorded = model.clone();
    let mut builder = AgentBuilder::new(model).tool(MockAddTool);
    if let Some(c) = base_choice {
        builder = builder.tool_choice(c);
    }
    let hook = PatchChoiceThenSkip::new(patched);
    let result = builder
        .build()
        .prompt("go")
        .add_hook(hook.clone())
        .max_turns(3)
        .await;
    (result, recorded.request_count(), hook.seen())
}

#[tokio::test]
async fn a_turn_patched_to_tool_choice_none_rejects_a_skip() -> anyhow::Result<()> {
    let (result, count, _) = run_patched_choice_skip("add", None, ToolChoice::None).await;
    anyhow::ensure!(
        matches!(result, Err(PromptError::UnknownToolCall { ref tool_name, .. }) if tool_name == "add"),
        "{result:?}"
    );
    anyhow::ensure!(count == 1);
    Ok(())
}

#[tokio::test]
async fn a_turn_patched_away_from_tool_choice_none_accepts_a_skip() -> anyhow::Result<()> {
    let (result, _, _) =
        run_patched_choice_skip("default_api", Some(ToolChoice::None), ToolChoice::Auto).await;
    anyhow::ensure!(
        matches!(result, Ok(ref answer) if answer.output() == "done"),
        "{result:?}"
    );
    Ok(())
}

#[tokio::test]
async fn invalid_tool_call_context_reports_the_patched_tool_choice() -> anyhow::Result<()> {
    let (result, _, seen) =
        run_patched_choice_skip("default_api", None, ToolChoice::Required).await;
    anyhow::ensure!(result.is_ok(), "{result:?}");
    anyhow::ensure!(seen == [Some(ToolChoice::Required)], "{seen:?}");
    Ok(())
}

#[tokio::test]
async fn prompt_typed_honors_output_mode_tool_and_output_tool_strict() -> anyhow::Result<()> {
    let model = Model::from_turns([
        MockTurn::tool_call("c1", "add", json!({"x": 2, "y": 3})),
        MockTurn::tool_call("c2", "final_result", json!({"value": "five"})),
    ]);
    let recorded = model.clone();
    let agent = AgentBuilder::new(model)
        .tool(MockAddTool)
        .output_mode(crate::run::OutputMode::Tool)
        .output_tool_strict(rig_core::completion::Strictness::On)
        .build();

    let response = agent
        .prompt_typed::<TypedAnswer>("add 2 and 3")
        .max_turns(4)
        .await?;

    anyhow::ensure!(
        response.output
            == TypedAnswer {
                value: "five".into()
            }
    );
    let requests = recorded.requests();
    anyhow::ensure!(
        requests.len() == 2,
        "expected 2 turns, got {}",
        requests.len()
    );
    for req in &requests {
        anyhow::ensure!(
            req.output_schema.is_none(),
            "Tool mode must not send native output_schema"
        );
        let add_tool = req.tools.iter().find(|t| t.name.as_str() == "add");
        let output_tool = req.tools.iter().find(|t| t.name.as_str() == "final_result");
        anyhow::ensure!(
            add_tool.is_some_and(|t| t.strict.is_none()),
            "regular tool must stay present and non-strict"
        );
        anyhow::ensure!(
            output_tool.and_then(|t| t.strict) == Some(rig_core::completion::Strictness::On),
            "final_result must carry strict = On"
        );
    }
    Ok(())
}

#[tokio::test]
async fn prompt_typed_keeps_native_under_default_auto_and_honors_prompted() -> anyhow::Result<()> {
    // Under default OutputMode::Auto, prompt_typed preserves Native mode even
    // when tools are present on a non-composing provider.
    let auto_model = Model::from_turns([
        MockTurn::tool_call("c1", "add", json!({"x": 1, "y": 1})),
        MockTurn::text(r#"{"value":"two"}"#),
    ]);
    let auto_recorded = auto_model.clone();
    let auto_agent = AgentBuilder::new(auto_model).tool(MockAddTool).build();

    let auto_resp = auto_agent
        .prompt_typed::<TypedAnswer>("add 1 and 1")
        .max_turns(4)
        .await?;
    anyhow::ensure!(
        auto_resp.output
            == TypedAnswer {
                value: "two".into()
            }
    );
    let auto_first = auto_recorded
        .requests()
        .first()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing Auto request"))?;
    anyhow::ensure!(
        auto_first.output_schema.is_some()
            && !auto_first
                .tools
                .iter()
                .any(|t| t.name.as_str() == "final_result"),
        "default Auto in prompt_typed must stay Native"
    );

    // Explicit OutputMode::Prompted embeds schema instructions in the preamble
    // without native output_schema or a synthetic output tool.
    let prompted_model =
        Model::from_turns([MockTurn::text("Result:\n```json\n{\"value\":\"ok\"}\n```")]);
    let prompted_recorded = prompted_model.clone();
    let prompted_agent = AgentBuilder::new(prompted_model)
        .output_mode(crate::run::OutputMode::Prompted)
        .build();
    let prompted_resp = prompted_agent.prompt_typed::<TypedAnswer>("say ok").await?;
    anyhow::ensure!(prompted_resp.output == TypedAnswer { value: "ok".into() });
    let prompted_first = prompted_recorded
        .requests()
        .first()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing Prompted request"))?;
    anyhow::ensure!(
        prompted_first.output_schema.is_none() && prompted_first.tools.is_empty(),
        "Prompted mode must omit native output_schema and output tool"
    );
    Ok(())
}

#[tokio::test]
async fn prompt_typed_derives_schema_from_requested_type_over_agent_schema() -> anyhow::Result<()> {
    let unrelated_schema: rig_core::schemars::Schema = serde_json::from_value(json!({
        "title": "UnrelatedSchema",
        "type": "object",
        "properties": {"other": {"type": "integer"}},
        "required": ["other"]
    }))?;
    let model = Model::from_turns([MockTurn::text(r#"{"value":"typed"}"#)]);
    let recorded = model.clone();
    let agent = AgentBuilder::new(model)
        .output_schema_raw(unrelated_schema)
        .build();

    let response = agent.prompt_typed::<TypedAnswer>("say typed").await?;

    anyhow::ensure!(
        response.output
            == TypedAnswer {
                value: "typed".into()
            }
    );
    let first = recorded
        .requests()
        .first()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing request"))?;
    anyhow::ensure!(
        first
            .output_schema
            .as_ref()
            .and_then(|s| s.as_value().get("title"))
            == Some(&json!("TypedAnswer")),
        "prompt_typed must own the schema derived from T: {:?}",
        first.output_schema
    );
    Ok(())
}
