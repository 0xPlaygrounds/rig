use super::*;
use crate::Model;
use crate::test_utils::MockStreamEvent;
use futures::StreamExt;

/// The stream a scripted reply opens.
fn stream_of(events: Vec<MockStreamEvent>) -> Streamed<Completion> {
    Model::from_stream_turns([events])
        .stream("hi")
        .expect("the stream opens")
}

/// Every item of `stream`, read to its end.
async fn items_of(
    stream: &mut Streamed<Completion>,
) -> Vec<Result<Item<StreamEvent>, ProviderError>> {
    let mut items = Vec::new();
    while let Some(item) = stream.next().await {
        items.push(item);
    }
    items
}

#[tokio::test]
async fn an_error_is_the_last_item_and_finish_returns_it() {
    let mut stream = stream_of(vec![
        MockStreamEvent::text("kept"),
        MockStreamEvent::error("aborted by the provider"),
        MockStreamEvent::text("never read"),
    ]);
    let items = items_of(&mut stream).await;
    let Some(Err(yielded)) = items.last() else {
        panic!("the error is the last item: {items:?}");
    };
    assert!(yielded.to_string().contains("aborted"), "{yielded}");
    let partial = stream.partial();
    assert_eq!(partial.text(), "kept", "the text taken so far stays");
    let finished = stream.finish().await.expect_err("the error stands");
    assert_eq!(finished.to_string(), yielded.to_string());
}

#[tokio::test]
async fn items_behind_an_error_are_dropped_with_it() {
    use crate::driver::{Opened, Opening, Reply};
    use crate::providers::anthropic::streaming::MessagesDecoder;
    use crate::providers::anthropic::wire::Quirks;
    use crate::wire::document::Unreassembled;

    let decoder = MessagesDecoder::new(Quirks::anthropic());
    let fold = ReplyFold::relayed("anthropic");
    let reply = Reply::new(fold, decoder, None::<Unreassembled>);
    let opening = Opening::ready(Opened::new(futures::stream::pending()));
    let mut reading = LinkSession::new(reply, opening);
    reading
        .tx
        .events
        .extend((0..2).map(|_| Err(ProviderError::Truncated)));
    let mut stream = Streamed::<Completion>::new(Box::new(reading), tracing::Span::none(), "test");
    assert!(stream.next().await.is_some_and(|item| item.is_err()));
    assert!(stream.reading.take(false).is_none());
}

/// A reply the provider did not end is a failed turn by construction: its
/// message is never replayed, whatever it holds.
#[tokio::test]
async fn a_partial_turn_after_an_error_is_marked_failed() {
    use crate::message::{Message, StopReason};
    let mut stream = stream_of(vec![
        MockStreamEvent::text("answer"),
        MockStreamEvent::tool_call("call_1", "lookup", serde_json::json!({"q": 1})),
        MockStreamEvent::error("mid-stream failure"),
    ]);
    let _ = items_of(&mut stream).await;
    let Some(Message::Assistant(turn)) = stream.partial().message() else {
        panic!("the partial turn has content");
    };
    assert!(
        matches!(&turn.stop, Some(StopReason::Error(error)) if error.contains("mid-stream failure")),
        "{:?}",
        turn.stop
    );
}

/// A usage-only frame leaves the relay before the transport sends anything
/// more.
#[tokio::test]
async fn anthropic_partial_usage_reaches_the_relay_before_content() {
    use crate::driver::{Opened, Opening, Reply};
    use crate::providers::anthropic::streaming::MessagesDecoder;
    use crate::providers::anthropic::wire::Quirks;
    use crate::wire::{WireFrame, document::Unreassembled};

    let frames = [
        serde_json::json!({"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-sonnet-4-6", "content": [],
            "usage": {"input_tokens": 10, "output_tokens": 0}
        }}),
        serde_json::json!({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 3}}),
    ]
    .map(|frame| Ok(WireFrame::Text(frame.to_string())));
    let frames = futures::stream::iter(frames).chain(futures::stream::pending());
    let decoder = MessagesDecoder::new(Quirks::anthropic());
    let fold = ReplyFold::relayed("anthropic");
    let reply = Reply::new(fold, decoder, None::<Unreassembled>);
    let reading = crate::session::LinkSession::new(reply, Opening::ready(Opened::new(frames)));
    let stream = Streamed::<Completion>::new(Box::new(reading), tracing::Span::none(), "anthropic");
    let mut relay = stream.into_relay();
    assert!(matches!(relay.next().await, Some(Ok(Relayed::Origin(_)))));
    for output in [0, 3] {
        let item = tokio::time::timeout(std::time::Duration::from_secs(1), relay.next()).await;
        assert!(
            matches!(item, Ok(Some(Ok(Relayed::Usage(usage))))
            if usage.input_tokens == Some(10) && usage.output_tokens == Some(output)),
            "{item:?}"
        );
    }
}

/// Intermediate relays retain reports even when the provider has not ended the reply.
#[tokio::test]
async fn partial_usage_survives_a_relay_round_trip() {
    let usage = crate::completion::Usage::new()
        .input_tokens(10)
        .output_tokens(2);
    let events =
        futures::stream::iter([Ok(Relayed::Usage(usage))]).chain(futures::stream::pending());
    let mut relay = Streamed::<Completion>::relay("test", Box::pin(events)).into_relay();
    assert!(matches!(relay.next().await, Some(Ok(Relayed::Origin(_)))));
    assert_eq!(relay.next().await, Some(Ok(Relayed::Usage(usage))));
}
