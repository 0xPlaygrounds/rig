use super::*;
use crate::message::CallId;

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn raw_sse_unknown_preamble_and_fragmented_utf8_preserve_content() {
    use crate::test_utils::SequencedStreamingHttpClient;

    let mut frames = vec![json!({"type": "ping"}), json!({"type": "gateway_ready"})];
    frames.extend(reply(
        vec![block(0, text_block("héllo 🦀"), &[])],
        "end_turn",
    ));
    frames.push(json!({"type": "message_stop"}));
    let bytes = frames
        .iter()
        .map(|frame| {
            format!(
                "event: {}\ndata: {frame}\n\n",
                frame
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            )
        })
        .collect::<String>();
    let chunks = bytes
        .as_bytes()
        .iter()
        .map(|byte| Ok(bytes::Bytes::copy_from_slice(&[*byte])))
        .collect();
    let model = crate::driver::Model::new(
        AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6),
        SequencedStreamingHttpClient::new(chunks),
    );
    let stream = model
        .stream(CompletionRequest::new("hello"))
        .expect("stream opens");
    let result = stream.finish().await.expect("stream finishes");
    assert!(
        matches!(result.choice.as_slice(), [AssistantContent::Text(t)] if t.text == "héllo 🦀")
    );
    assert_eq!(result.stop(), StopReason::Stop);
}

fn response(frames: &[Value]) -> crate::completion::CompletionResponse {
    streamed(frames).expect("stream succeeds")
}

fn reconnect() -> Vec<Value> {
    vec![json!({"type": "message_start", "message": {"id": "msg_1"}})]
}

#[test]
fn duplicate_envelopes_preserve_first_metadata_and_closed_content() {
    for (content, reason) in [
        (block(0, text_block("hello"), &[]), "end_turn"),
        (
            block(
                0,
                tool_block("call_1", "lookup", json!({})),
                &[json_delta("{\"query\":\"rust\"}")],
            ),
            "tool_use",
        ),
    ] {
        let expected = response(&reply(vec![content.clone()], reason));
        for replay in [false, true] {
            let mut blocks = vec![
                content.clone(),
                vec![json!({"type": "message_start", "message": {
                    "id": "msg_duplicate", "model": "wrong-model",
                    "usage": {"input_tokens": 99, "output_tokens": 99}
                }})],
            ];
            if replay {
                blocks.push(content.clone());
            }
            let result = response(&reply(blocks, reason));
            assert_eq!(result.origin.response_id.as_deref(), Some("msg_1"));
            assert_eq!(
                (&result.usage, &result.choice, result.stop(), &result.raw),
                (
                    &expected.usage,
                    &expected.choice,
                    expected.stop(),
                    &expected.raw
                )
            );
        }
    }
}

#[test]
fn reused_indexes_preserve_distinct_blocks_and_fragmented_arguments() {
    for (first, second, first_deltas, second_deltas, reason) in [
        (
            tool_block("a1", "weather", json!({})),
            tool_block("b2", "weather", json!({})),
            vec![json_delta("{\"city\":"), json_delta("\"Paris\"}")],
            vec![json_delta("{\"city\":"), json_delta("\"Rome\"}")],
            "tool_use",
        ),
        (
            text_block(""),
            text_block(""),
            vec![text_delta("first")],
            vec![text_delta("second")],
            "end_turn",
        ),
    ] {
        let expected = response(&reply(
            vec![
                block(0, first.clone(), &first_deltas),
                block(1, second.clone(), &second_deltas),
                block(2, text_block("after"), &[]),
            ],
            reason,
        ));
        let result = response(&reply(
            vec![
                block(0, first, &first_deltas),
                block(0, second, &second_deltas),
                block(1, text_block("after"), &[]),
            ],
            reason,
        ));
        assert_eq!(
            (&result.choice, &result.raw),
            (&expected.choice, &expected.raw)
        );
    }
}

#[test]
fn completed_call_replay_requires_a_repeated_envelope() {
    let call = block(
        0,
        tool_block("a1", "weather", json!({})),
        &[json_delta("{\"city\":"), json_delta("\"Paris\"}")],
    );
    let expected = response(&reply(vec![call.clone()], "tool_use"));
    let result = response(&reply(vec![call.clone(), reconnect(), call], "tool_use"));
    assert_eq!(
        (&result.choice, &result.raw),
        (&expected.choice, &expected.raw)
    );
}

#[test]
fn a_whole_message_after_reconnect_skips_only_the_replayed_prefix() {
    let (first, last) = (text_block("before"), text_block("after"));
    let whole = json!({"type": "message", "content": [first, last], "stop_reason": "end_turn"});
    let mut frames = reconnect();
    frames.extend(block(0, first, &[]));
    frames.extend(reconnect());
    frames.push(whole.clone());
    let result = response(&frames);
    assert_eq!(result.raw, whole);
    assert!(matches!(result.choice.as_slice(),
        [AssistantContent::Text(a), AssistantContent::Text(b)]
            if a.text == "before" && b.text == "after"));
}

#[test]
fn reconnect_replays_all_completed_blocks_at_a_reused_index() {
    let first = block(0, tool_block("a1", "read", json!({"path": "a"})), &[]);
    let second = block(0, tool_block("b2", "write", json!({"path": "b"})), &[]);
    let expected = response(&reply(vec![first.clone(), second.clone()], "tool_use"));
    let result = response(&reply(
        vec![first.clone(), second.clone(), reconnect(), first, second],
        "tool_use",
    ));
    assert_eq!(
        (&result.choice, &result.raw),
        (&expected.choice, &expected.raw)
    );
    assert_eq!(result.tool_calls().count(), 2);
}

#[test]
fn reused_call_ids_without_reconnect_preserve_distinct_calls_and_repair_identity() {
    for (name, input) in [
        ("write", json!({"path": "b"})),
        ("read", json!({"path": "b"})),
        ("read", json!({"path": "a"})),
    ] {
        let first = tool_block("x", "read", json!({"path": "a"}));
        let second = tool_block("x", name, input.clone());
        let result = response(&reply(
            vec![block(0, first.clone(), &[]), block(0, second.clone(), &[])],
            "tool_use",
        ));
        assert_eq!(result.raw.get("content"), Some(&json!([first, second])));
        let calls: Vec<_> = result.tool_calls().collect();
        let [first, second] = calls.as_slice() else {
            panic!("both calls must survive: {calls:?}");
        };
        assert_eq!(first.id, CallId::from_wire("x"));
        assert!(first.native.is_some());
        assert!(matches!(second.id, CallId::Local(_)));
        assert!(second.native.is_none());
        assert_eq!(second.function.name.as_str(), name);
        assert_eq!(Some(&second.function.arguments), input.as_object());
    }
}

#[test]
fn duplicate_envelope_does_not_reset_an_open_block() {
    let result = response(&reply(
        vec![vec![
            block_start(0, text_block("hello")),
            json!({"type": "message_start", "message": {"id": "duplicate", "usage": {"input_tokens": 99}}}),
            block_delta(0, text_delta(" world")),
            block_stop(0),
        ]],
        "end_turn",
    ));
    assert!(
        matches!(result.choice.as_slice(), [AssistantContent::Text(t)] if t.text == "hello world")
    );
    assert_eq!(result.usage.input_tokens, Some(3));
}

#[test]
fn duplicate_block_starts_preserve_partial_text_and_tool_arguments() {
    for (start, first, rest, reason) in [
        (
            text_block(""),
            text_delta("hello"),
            text_delta(" world"),
            "end_turn",
        ),
        (
            tool_block("call_1", "lookup", json!({})),
            json_delta("{\"query\":"),
            json_delta("\"rust\"}"),
            "tool_use",
        ),
    ] {
        let expected = response(&reply(
            vec![block(0, start.clone(), &[first.clone(), rest.clone()])],
            reason,
        ));
        let result = response(&reply(
            vec![vec![
                block_start(0, start.clone()),
                block_delta(0, first),
                block_start(0, start),
                block_delta(0, rest),
                block_stop(0),
            ]],
            reason,
        ));
        assert_eq!(
            (&result.choice, result.stop(), &result.usage, &result.raw),
            (
                &expected.choice,
                expected.stop(),
                &expected.usage,
                &expected.raw
            )
        );
    }
}

#[test]
fn unknown_events_and_pings_do_not_change_the_reply() {
    let mut frames = vec![
        json!({"type": "ping"}),
        json!({"type": "gateway_ready", "data": 17}),
    ];
    frames.extend(reply(vec![block(0, text_block("hello"), &[])], "end_turn"));
    frames.extend(reply(
        vec![block(0, text_block("wrong"), &[])],
        "max_tokens",
    ));
    let result = response(&frames);
    assert!(matches!(result.choice.as_slice(), [AssistantContent::Text(t)] if t.text == "hello"));
    assert_eq!(
        (result.stop(), result.usage.output_tokens),
        (StopReason::Stop, Some(5))
    );
}

#[test]
fn missing_usage_and_nonterminal_delta_are_tolerated() {
    let result = response(&[
        json!({"type": "message_start", "message": {"id": "msg_no_usage"}}),
        json!({"type": "message_delta"}),
        block_start(0, text_block("hello")),
        message_delta(Some("end_turn"), None),
    ]);
    assert_eq!(
        (
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.stop()
        ),
        (None, None, StopReason::Stop)
    );
}

#[test]
fn native_server_tools_keep_wire_order_and_fragmented_input() {
    let server = json!({"type": "server_tool_use", "id": "srv_1", "name": "tool_search_tool_regex", "input": {}});
    let search_result = json!({"type": "tool_search_tool_result", "tool_use_id": "srv_1", "content": [{"type": "tool_reference", "tool_name": "lookup"}]});
    let signed =
        json!({"type": "thinking", "thinking": "  exact signed bytes\n", "signature": "sig"});
    let client = tool_block("call_1", "lookup", json!({"query": "rust"}));
    let result = response(&reply(
        vec![
            block(0, signed.clone(), &[]),
            block(
                1,
                server,
                &[json_delta("{\"pattern\":"), json_delta("\"lookup\"}")],
            ),
            block(2, search_result.clone(), &[]),
            block(3, client.clone(), &[]),
        ],
        "tool_use",
    ));
    let native: Vec<_> = result.choice.iter().filter_map(item).cloned().collect();
    assert_eq!(
        native,
        vec![
            signed,
            json!({"type": "server_tool_use", "id": "srv_1", "name": "tool_search_tool_regex", "input": {"pattern": "lookup"}}),
            search_result,
            client
        ]
    );
    assert_eq!(result.stop(), StopReason::ToolUse);
}

#[test]
fn truncated_streams_never_claim_success_even_after_a_closed_tool() {
    for blocks in [
        vec![],
        vec![block(
            0,
            tool_block("done", "lookup", json!({"query": "complete"})),
            &[],
        )],
    ] {
        let mut frames = reply(blocks, "tool_use");
        frames.pop();
        frames.extend([
            block_start(1, tool_block("cut", "lookup", json!({}))),
            block_delta(1, json_delta("{\"query\":")),
        ]);
        assert!(matches!(streamed(&frames), Err(ProviderError::Truncated)));
    }
}

#[test]
fn malformed_closed_tool_is_not_replayable() {
    for arguments in ["{bad json", "{\"query\":"] {
        let result = response(&reply(
            vec![block(
                0,
                tool_block("bad", "lookup", json!({})),
                &[json_delta(arguments)],
            )],
            "tool_use",
        ));
        assert_eq!(result.stop(), StopReason::ToolUse);
        assert!(
            matches!(result.choice.as_slice(), [AssistantContent::ToolCall(call)]
            if call.function.invalid_arguments.as_deref() == Some(arguments))
        );
        assert!(result.choice.iter().all(|content| item(content).is_none()));
    }
}
