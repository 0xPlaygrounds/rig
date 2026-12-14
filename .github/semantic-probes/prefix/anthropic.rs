#[test]
fn evidence_of_an_interrupted_tool_is_only_the_frames_read() {
    use crate::wire::FramePrefix;

    let frames = reply(
        vec![block(
            0,
            json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}),
            &[json!({"type": "input_json_delta", "partial_json": "{\"location\":"})],
        )],
        "tool_use",
    );
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let request = CompletionRequest::new("hello");
    let interrupted = frames
        .iter()
        .take(3)
        .map(|frame| WireFrame::Text(frame.to_string()));
    let (result, prefix) =
        FramePrefix::decode(&wire, &request, Mode::Streaming, interrupted, 3, 4096);
    assert!(matches!(result, Err(ProviderError::Truncated)));
    assert!(!prefix.limited());
    assert_eq!(prefix.frames().len(), 3);
    for ((id, frame), original) in prefix.frames().iter().zip(&frames) {
        assert_eq!(*id, 0);
        assert_eq!(frame.as_bytes(), original.to_string().as_bytes());
    }
}
