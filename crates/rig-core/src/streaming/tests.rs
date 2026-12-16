use super::*;
use crate::Model;
use crate::driver::Reply;
use crate::session::LinkSession;
use crate::test_utils::MockStreamEvent;
use crate::wire::{Decoder, document::Reassemble};
use futures::{FutureExt, StreamExt};
use web_time::Instant;

// These tests drive a session directly. Production attempts own their policy clock.
impl<Op, F, D, R> Reading<Op> for (LinkSession<Reply<Op, F, D, R>>, Option<Instant>)
where
    Op: Operation,
    F: WasmCompatSend + 'static,
    D: Decoder<Op, F> + WasmCompatSend,
    R: Reassemble<D::Event>,
{
    fn poll_turn(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        self.0
            .poll_turn(cx, self.1.get_or_insert_with(Instant::now))
    }

    fn take(&mut self, how: Disposition) -> Option<Taken<Op::Event>> {
        self.0
            .machine
            .state
            .take_next(how, || self.0.tx.events.pop_front())
    }

    fn state(&self) -> &State<Op> {
        &self.0.machine.state
    }

    fn abort(&mut self) {
        self.0.abort();
        self.0.tx.events.clear();
        (self.0.machine.decoder, self.0.machine.reassembler) = (None, None);
    }

    fn into_state(self: Box<Self>) -> (State<Op>, Option<Duration>) {
        (self.0.into_machine().state, None)
    }
}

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

#[test]
fn items_behind_an_error_are_dropped_with_it() {
    use crate::driver::{Opened, Opening};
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
    let mut stream =
        Streamed::<Completion>::new(Box::new((reading, None)), tracing::Span::none(), "test");
    assert!(matches!(stream.next().now_or_never(), Some(Some(Err(_)))));
    assert!(stream.reading.take(Disposition::Observe).is_none());
}

/// A turn can fail after writing both usage and items, including an earlier error.
struct LastTurn {
    state: State<Completion>,
    items: std::collections::VecDeque<Result<Item<StreamEvent>, ProviderError>>,
    queued: bool,
    link: Option<Arc<()>>,
}

impl Reading<Completion> for LastTurn {
    fn poll_turn(&mut self, _: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        assert!(self.state.request_id.is_none(), "polled past the last turn");
        self.state.request_id = Some("opening".into());
        self.state.usage = Some(crate::completion::Usage::new().input_tokens(7));
        let text = crate::message::AssistantContent::text("kept");
        for event in StreamEvent::whole(Part::new(0), &text) {
            self.items.push_back(Ok(Item::Event(event)));
        }
        if self.queued {
            let error = ProviderError::from_provider_body("queued")
                .with_provider_request_id(Some("provider".into()));
            self.items.push_back(Err(error));
        }
        Poll::Ready(Err(ProviderError::from_provider_body("tail")))
    }

    fn take(&mut self, how: Disposition) -> Option<Taken<StreamEvent>> {
        self.state.take_next(how, || self.items.pop_front())
    }

    fn state(&self) -> &State<Completion> {
        &self.state
    }

    fn abort(&mut self) {
        self.link = None;
        self.items.clear();
    }

    fn into_state(self: Box<Self>) -> (State<Completion>, Option<Duration>) {
        (self.state, None)
    }
}

#[test]
fn a_failed_turn_drains_before_exposing_the_first_error() {
    for (queued, cancel) in [(false, false), (true, false), (false, true)] {
        let link = Arc::new(());
        let reading = LastTurn {
            state: State::new(ReplyFold::relayed("test")),
            items: Default::default(),
            queued,
            link: Some(link.clone()),
        };
        let mut stream = Streamed::new(Box::new(reading), tracing::Span::none(), "test");
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(matches!(
            stream.poll_taken(&mut cx, Disposition::Forward),
            Poll::Ready(Some(Taken::Usage(usage))) if usage.input_tokens == Some(7)
        ));
        assert!(stream.partial().choice.is_empty());
        let text = crate::message::AssistantContent::text("kept");
        for expected in StreamEvent::whole(Part::new(0), &text) {
            assert!(matches!(
                stream.poll_item(&mut cx),
                Poll::Ready(Some(Ok(Item::Event(event)))) if event == expected
            ));
        }
        let partial = stream.partial();
        assert_eq!(partial.text(), "kept");
        assert_eq!(partial.provider_request_id.as_deref(), Some("opening"));
        assert!(partial.error.is_none());
        assert_eq!(Arc::strong_count(&link), 2);
        if cancel {
            drop(stream);
            assert_eq!(Arc::strong_count(&link), 1);
            continue;
        }
        let Poll::Ready(Some(Err(error))) = stream.poll_item(&mut cx) else {
            panic!("expected the first error immediately after the items");
        };
        assert_eq!(Arc::strong_count(&link), 1);
        assert_eq!(stream.partial().error, Some(error.to_string()));
        assert!(matches!(stream.poll_item(&mut cx), Poll::Ready(None)));
        let Some(Err(finished)) = stream.finish().now_or_never() else {
            panic!("finish must keep the failure without polling again");
        };
        let (body, id) = if queued {
            ("queued", "provider")
        } else {
            ("tail", "opening")
        };
        for failure in [error, finished] {
            assert_eq!(failure.provider_response_body(), Some(body));
            assert_eq!(failure.provider_request_id(), Some(id));
        }
    }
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
    use crate::driver::{Opened, Opening};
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
    let stream = Streamed::<Completion>::new(
        Box::new((reading, None)),
        tracing::Span::none(),
        "anthropic",
    );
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

#[test]
fn forwarding_after_drain_still_has_the_unforwarded_usage_and_origin_response() {
    let usage = crate::completion::Usage::new().input_tokens(9);
    let origin = crate::message::Origin::new("api", "source", "model");
    let response = Arc::new(CompletionResponse::new(
        Vec::new(),
        usage.output_tokens(4),
        origin.clone(),
        serde_json::json!({"final": true}),
    ));
    let draft = Item::Event(StreamEvent::End {
        part: Part::new(0),
        content: crate::message::AssistantContent::text("draft"),
    });
    let events = futures::stream::iter([
        Ok(Relayed::Usage(usage)),
        Ok(Relayed::Item(draft.clone())),
        Ok(Relayed::Done(response.clone())),
    ]);
    let mut stream = Streamed::relay("local", Box::pin(events));
    assert!(matches!(stream.next().now_or_never(), Some(Some(Ok(item))) if item == draft));
    assert_eq!(stream.partial().text(), "draft");
    assert!(matches!(stream.next().now_or_never(), Some(None)));
    assert_eq!(&stream.partial(), response.as_ref());
    let mut relay = stream.into_relay();
    for frame in [Relayed::Origin(origin), Relayed::Usage(usage)] {
        assert_eq!(relay.next().now_or_never(), Some(Some(Ok(frame))));
    }
    assert!(matches!(
        relay.next().now_or_never(),
        Some(Some(Ok(Relayed::Done(done)))) if Arc::ptr_eq(&done, &response)
    ));
    assert_eq!(relay.next().now_or_never(), Some(None));
}

#[test]
fn forwarding_waits_for_the_origin_without_reading_past_it() {
    let (tx, rx) = futures::channel::mpsc::unbounded();
    let mut relay = Streamed::<Completion>::relay("relay", Box::pin(rx)).into_relay();
    assert!(relay.next().now_or_never().is_none());
    let origin = Relayed::Origin(crate::message::Origin::new("api", "source", "model"));
    tx.unbounded_send(Ok(origin.clone()))
        .expect("receiver open");
    assert_eq!(relay.next().now_or_never(), Some(Some(Ok(origin))));
    drop(relay);
    assert!(tx.is_closed());
}

#[test]
fn cumulative_usage_survives_partial_reads_and_interruption() {
    let (tx, rx) = futures::channel::mpsc::unbounded();
    let mut stream = Streamed::<Completion>::relay("relay", Box::pin(rx));
    for count in [0, 2, 5] {
        let usage = crate::completion::Usage::new().output_tokens(count);
        tx.unbounded_send(Ok(Relayed::Usage(usage)))
            .expect("receiver open");
        assert!(stream.next().now_or_never().is_none());
        assert_eq!(stream.partial().usage, usage);
    }
    drop(tx);
    assert!(matches!(stream.next().now_or_never(), Some(None)));
    assert_eq!(stream.partial().usage.output_tokens, Some(5));
    assert!(matches!(
        stream.finish().now_or_never(),
        Some(Err(ProviderError::Truncated))
    ));
}

#[test]
fn a_headerless_first_report_survives_forwarding_once() {
    let usage = crate::completion::Usage::new().input_tokens(9);
    let events = futures::stream::iter([
        Ok(Relayed::Usage(usage)),
        Ok(Relayed::Origin(crate::message::Origin::new(
            "api", "late", "model",
        ))),
    ]);
    let mut relay = Streamed::<Completion>::relay("fallback", Box::pin(events)).into_relay();
    assert!(matches!(
        relay.next().now_or_never(),
        Some(Some(Ok(Relayed::Origin(origin)))) if origin.provider == "fallback"
    ));
    assert_eq!(
        relay.next().now_or_never(),
        Some(Some(Ok(Relayed::Usage(usage))))
    );
    assert_eq!(relay.next().now_or_never(), Some(None));
}
