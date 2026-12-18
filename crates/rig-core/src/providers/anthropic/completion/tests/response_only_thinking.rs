use super::*;

fn thinking() -> Value {
    json!({"type": "thinking", "thinking": "  signed\nreasoning 🦀\t", "signature": "sig_+/==\n", "estimated_tokens": 17, "extension": {"estimated_tokens": 23}})
}

fn request_thinking() -> Value {
    json!({"type": "thinking", "thinking": "  signed\nreasoning 🦀\t", "signature": "sig_+/==\n", "extension": {"estimated_tokens": 23}})
}

fn assert_replay(response: completion::CompletionResponse) {
    let original = response.clone();
    assert_eq!(
        response.choice.first().and_then(|p| p.native_item()),
        Some(&thinking())
    );
    let turn = response.message().expect("history turn");
    let body = prepared_body(vec![Message::user("hello"), turn]);
    assert_eq!(
        body.pointer("/messages/1/content/0"),
        Some(&request_thinking())
    );
    assert_eq!(
        response.choice.first().and_then(|p| p.native_item()),
        Some(&thinking())
    );
    assert_eq!(response.raw, original.raw);
}

#[test]
fn unary_and_streamed_response_only_thinking_project_without_mutating_response() {
    let reply = json!({
        "type": "message", "id": "msg_1", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "end_turn", "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [thinking(), {"type": "text", "text": "done"}]
    });
    let response = fold_reply(&reply).expect("unary decodes");
    assert_eq!(
        response.raw.pointer("/content/0/estimated_tokens"),
        Some(&json!(17))
    );
    assert_replay(response);

    let mut start = thinking();
    if let Some(obj) = start.as_object_mut() {
        obj.insert("thinking".into(), json!(""));
        obj.insert("signature".into(), json!(""));
    }
    let frames = [
        json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": CLAUDE_SONNET_4_6, "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": start}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "  signed\nreasoning 🦀\t"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_+/==\n"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 17}}),
        json!({"type": "message_stop"}),
    ];
    let response = crate::test_utils::decode_reply(
        &anthropic_wire(CLAUDE_SONNET_4_6),
        &hello_request(),
        Mode::Streaming,
        frames.iter().map(|f| WireFrame::Text(f.to_string())),
        Value::Null,
    )
    .expect("stream decodes");
    assert_replay(response);
}

#[test]
fn mixed_and_saved_response_blocks_project_only_signed_thinking_estimates() {
    let redacted = json!({"type": "redacted_thinking", "data": "opaque_+/==\n", "extension": {"estimated_tokens": 9}});
    let unsigned = json!({"type": "thinking", "thinking": "unsigned plan", "signature": "", "estimated_tokens": 5});
    let tool = json!({"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"estimated_tokens": 42}, "caller": {"type": "direct"}, "extension": {"trace": "preserve"}});
    let reply = json!({
        "type": "message", "id": "msg_mixed", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "tool_use", "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [thinking(), redacted.clone(), unsigned, tool.clone()]
    });
    let response = fold_reply(&reply).expect("decodes");
    let original = response.clone();
    let body = prepared_body(vec![
        Message::user("hello"),
        response.message().expect("turn"),
        Message::tool_result(CallId::from_wire("toolu_1"), tname("add"), "42"),
    ]);
    assert_eq!(
        body.pointer("/messages/1/content"),
        Some(
            &json!([request_thinking(), redacted, {"type": "text", "text": "unsigned plan"}, tool])
        )
    );
    assert_eq!(response.raw, original.raw);
    assert_eq!(response.raw.get("content"), reply.get("content"));
    assert_eq!(
        response.choice.first().and_then(|p| p.native_item()),
        Some(&thinking())
    );

    let saved_tool = json!({"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"estimated_tokens": 42, "nested": {"estimated_tokens": 43}}, "estimated_tokens": 44});
    let parts = vec![
        AssistantContent::reasoning("  signed\nreasoning 🦀\t").with_native(thinking()),
        AssistantContent::tool_call(
            "toolu_1",
            tname("add"),
            json!({"estimated_tokens": 42, "nested": {"estimated_tokens": 43}}),
        )
        .with_native(saved_tool.clone()),
    ];
    assert_eq!(
        assistant_wire(parts.clone()),
        vec![request_thinking(), saved_tool]
    );
    assert_eq!(
        parts.first().and_then(|p| p.native_item()),
        Some(&thinking())
    );
}
