use serde_json::json;
use tokio::io::AsyncWriteExt;

use super::{LossyLines, Part, parse_usage, sum_io};

#[test]
fn acp_prompts_and_mcp_results_share_text_and_image_blocks() {
    let parts = [
        Part::text("look"),
        Part::Image {
            media_type: "image/png".into(),
            data: "AA==".into(),
        },
    ];
    assert_eq!(
        json!(parts),
        json!([
            { "type": "text", "text": "look" },
            { "type": "image", "mimeType": "image/png", "data": "AA==" }
        ])
    );
}

#[tokio::test]
async fn a_line_whose_read_was_cancelled_is_read_whole() {
    let (mut theirs, ours) = tokio::io::duplex(1 << 10);
    let mut lines = LossyLines::new(ours);
    assert!(theirs.write_all(b"half a ").await.is_ok());
    // The read takes the half, waits for the rest and is dropped.
    let cancelled = tokio::select! {
        biased;
        _ = lines.next_line() => false,
        () = std::future::ready(()) => true,
    };
    assert!(cancelled);
    assert_eq!(lines.line, b"half a ");
    assert!(theirs.write_all(b"line").await.is_ok());
    drop(theirs);

    assert_eq!(lines.next_line().await.as_deref(), Some("half a line"));
    assert_eq!(lines.next_line().await, None);
}

#[test]
fn sum_io_adds_reported_tokens_and_guards_overflow() {
    assert_eq!(sum_io(Some(3), Some(4)), Some(7));
    assert_eq!(sum_io(Some(u64::MAX), Some(1)), None);
    assert_eq!(sum_io(Some(3), None), None);
    assert_eq!(sum_io(None, Some(4)), None);
}

#[test]
fn counters_are_read_under_each_harness_s_names_and_none_is_no_report() {
    let camel = json!({ "inputTokens": 10, "outputTokens": 5, "cachedInputTokens": 4,
        "cacheWriteInputTokens": 3, "reasoningOutputTokens": 2, "totalTokens": 99 });
    let counted = parse_usage(&camel, false).unwrap_or_default();
    assert_eq!(
        (counted.input_tokens, counted.total_tokens),
        (Some(10), Some(15))
    );
    assert_eq!(
        (
            counted.cached_input_tokens,
            counted.cache_creation_input_tokens,
            counted.reasoning_tokens
        ),
        (Some(4), Some(3), Some(2))
    );
    // The cache is added to an input counter that leaves it out.
    let snake = json!({ "input_tokens": 1, "cache_read_input_tokens": 20,
        "cache_creation_input_tokens": 300, "total_tokens": 7 });
    let counted = parse_usage(&snake, true).unwrap_or_default();
    assert_eq!(
        (counted.input_tokens, counted.total_tokens),
        (Some(321), Some(7))
    );
    assert_eq!(parse_usage(&json!({}), true), None);
    assert_eq!(parse_usage(&json!({ "unknown": 1 }), false), None);
}

#[test]
fn a_counter_too_large_to_add_to_saturates() {
    let huge = json!({ "input_tokens": u64::MAX, "cache_read_input_tokens": 1 });
    let counted = parse_usage(&huge, true).unwrap_or_default();
    assert_eq!(counted.input_tokens, Some(u64::MAX));
}
