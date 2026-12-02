//! How a reply settles: which end wins when several arrive, what a relay
//! that already folded its response returns, and what the effect record
//! says when a dispatch's reply fails or is dropped.

use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt;

use super::{Broken, Echo, UNARY_BODY, call, prompt, text_of};
use crate::driver::{Exchange, Local, Model, Opened, Opening, Step, Transport};
use crate::effect::{Answered, EffectId, EffectKind, EffectRecord};
use crate::error::{ErrorKind, ErrorReport, ProviderError};
use crate::operation::Completion;
use crate::serve::adapters::ModelAdapter;
use crate::serve::{Dispatch, DispatchContext, ErasedHandler, RecordBuffer, Recorder};
use crate::streaming::{Item, Part, PartKind, Relayed, StreamEvent, Streamed};
use crate::test_utils::{MockStreamingClient, RecordingHttpClient};
use crate::wire::{Call, Fold, Free, Operation, Reply};

const DELTA: &str = r#"{"type":"delta","text":"hi"}"#;
const STOP: &str = r#"{"type":"stop","usage":{"output_tokens":1}}"#;

/// A streamed reply of `frames`, one SSE event each.
fn sse(frames: &[&str]) -> MockStreamingClient {
    let body: String = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    MockStreamingClient {
        sse_bytes: Bytes::from(body),
    }
}

/// How a streamed reply settled: the error its last item carried, the text
/// `partial()` holds after it, and what `finish()` returned.
struct Settled {
    last_error: Option<String>,
    partial: String,
    finished: Result<String, String>,
}

async fn settle<T: Transport<Echo>>(transport: T) -> Settled {
    let mut stream = Model::new(Echo::streaming(), transport)
        .stream(prompt())
        .expect("the stream opens");
    let items: Vec<_> = (&mut stream).collect().await;
    let errors = items.iter().filter(|item| item.is_err()).count();
    assert!(errors <= 1, "at most one error item: {items:?}");
    let last_error = match items.last() {
        Some(Err(error)) => Some(error.to_string()),
        _ => {
            assert_eq!(errors, 0, "an error is the last item: {items:?}");
            None
        }
    };
    let partial = stream.partial().text();
    let finished = stream
        .finish()
        .await
        .map(|response| text_of(&response).unwrap_or_default().to_owned())
        .map_err(|error| error.to_string());
    Settled {
        last_error,
        partial,
        finished,
    }
}

/// Each way a streamed reply ends, with what its items, `partial()` and
/// `finish()` say: the provider's end settles it and nothing after the end
/// is read; otherwise the first error is the last item and `finish()`
/// returns that same error, and what arrived before it stays partial.
#[tokio::test]
async fn each_end_of_a_streamed_reply_settles_it_once() {
    let truncated = ProviderError::Truncated.to_string();
    let cases = [
        ("ended", settle(sse(&[DELTA, STOP])).await, None),
        (
            "ended, then junk",
            settle(sse(&[
                DELTA,
                STOP,
                "{not json",
                r#"{"type":"error","message":"late"}"#,
            ]))
            .await,
            None,
        ),
        (
            "out of frames",
            settle(sse(&[DELTA])).await,
            Some(truncated.as_str()),
        ),
        (
            "decoder error",
            settle(sse(&[DELTA, r#"{"type":"error","message":"boom"}"#, STOP])).await,
            Some("boom"),
        ),
        (
            "corrupt frame",
            settle(sse(&[DELTA, "{not json", STOP])).await,
            Some("key must be a string"),
        ),
        (
            "transport error",
            settle(Broken(vec![DELTA, STOP])).await,
            None,
        ),
        (
            "transport error before the end",
            settle(Broken(vec![DELTA])).await,
            Some("the connection dropped"),
        ),
    ];
    for (case, settled, error) in cases {
        assert_eq!(settled.partial, "hi", "{case}: the text so far stays");
        match error {
            None => {
                assert_eq!(settled.last_error, None, "{case}");
                assert_eq!(settled.finished, Ok("hi".to_owned()), "{case}");
            }
            Some(expected) => {
                let last = settled.last_error.unwrap_or_default();
                assert!(last.contains(expected), "{case}: {last}");
                assert_eq!(settled.finished, Err(last), "{case}: finish returns it");
            }
        }
    }
}

/// A unary reply whose whole body holds no end is truncated, as a stream
/// that ran out is.
#[tokio::test]
async fn a_unary_reply_without_an_end_is_truncated() {
    let error = call(&Echo::unary(), &RecordingHttpClient::new(DELTA), prompt())
        .await
        .expect_err("no end");
    assert!(matches!(error, ProviderError::Truncated), "{error:?}");
}

// ── a fold that refuses an event ───────────────────────────────────────

/// An operation whose fold refuses the tick 13.
struct Picky;

#[derive(Default)]
struct Kept(Vec<u32>);

impl Operation for Picky {
    type Request = ();
    type Event = u32;
    type End = ();
    type Response = Vec<u32>;
    type Fold = Kept;
    type Emit = Free;

    fn fold(_request: &(), _call: &mut Call<'_>) -> Kept {
        Kept::default()
    }
}

impl Fold<Picky> for Kept {
    fn absorb(&mut self, tick: &u32) -> Result<(), ProviderError> {
        if *tick == 13 {
            return Err(ProviderError::Response("tick 13 refused".to_owned()));
        }
        self.0.push(*tick);
        Ok(())
    }

    fn finish(self, _end: (), _reply: Reply) -> Result<Vec<u32>, ProviderError> {
        Ok(self.0)
    }
}

/// A runtime that sends its ticks, then its end.
#[derive(Clone)]
struct Ticker(Vec<u32>);

impl Transport<Local<Picky>> for Ticker {
    fn send(&self, _request: (), _exchange: Exchange) -> Opening<Step<Picky>> {
        let steps = self
            .0
            .iter()
            .map(|tick| Ok(Step::Event(*tick)))
            .chain([Ok(Step::End(()))])
            .collect::<Vec<_>>();
        Opening::ready(Opened::new(futures::stream::iter(steps)))
    }
}

/// An event the fold refuses fails the reply, though the provider ended it:
/// the refusal is the stream's last item and what `finish()` and a call
/// return.
#[tokio::test]
async fn an_event_the_fold_refuses_fails_a_reply_the_provider_ended() {
    let model = Model::new(Local::<Picky>::new("picky"), Ticker(vec![1, 13, 2]));
    let mut stream = model.stream(()).expect("opens");
    let items: Vec<_> = (&mut stream).collect().await;
    let shape: Vec<_> = items
        .iter()
        .map(|item| match item {
            Ok(Item::Event(tick)) => Ok(*tick),
            Ok(Item::Unknown(_)) => Ok(0),
            Err(error) => Err(error.to_string()),
        })
        .collect();
    assert_eq!(
        shape,
        [Ok(1), Err("ResponseError: tick 13 refused".to_owned())]
    );
    let finished = stream.finish().await.expect_err("refused");
    assert!(finished.to_string().contains("tick 13"), "{finished}");
    let called = model.call(()).await.expect_err("refused");
    assert!(called.to_string().contains("tick 13"), "{called}");

    let fine = Model::new(Local::<Picky>::new("picky"), Ticker(vec![1, 2]));
    assert_eq!(fine.call(()).await.ok(), Some(vec![1, 2]));
}

// ── relays ──────────────────────────────────────────────────────────────

fn start() -> Result<Relayed, ErrorReport> {
    Ok(Relayed::Item(Item::Event(StreamEvent::Start {
        part: Part::new(0),
        kind: PartKind::Text,
        name: None,
    })))
}

fn text(text: &str) -> Result<Relayed, ErrorReport> {
    Ok(Relayed::Item(Item::Event(StreamEvent::Text {
        part: Part::new(0),
        text: text.to_owned(),
    })))
}

/// The response a unary reply folds to, `"hi there"`.
async fn folded() -> Arc<crate::completion::CompletionResponse> {
    let response = call(
        &Echo::unary(),
        &RecordingHttpClient::new(UNARY_BODY),
        prompt(),
    )
    .await
    .expect("folds");
    Arc::new(response)
}

fn relay(items: Vec<Result<Relayed, ErrorReport>>) -> Streamed<Completion> {
    Streamed::relay("relay", Box::pin(futures::stream::iter(items)))
}

/// A relay that ends with its origin's response returns that response as
/// it was folded, not one refolded from the relayed events, and reads
/// nothing after it. A relayed error before it wins, and a relay that
/// closes without either is truncated.
#[tokio::test]
async fn a_relay_returns_the_response_its_origin_folded() {
    let response = folded().await;
    let report = ErrorReport::new(ErrorKind::Internal, "origin failed");

    let mut done = relay(vec![
        start(),
        text("streamed"),
        Ok(Relayed::Done(Arc::clone(&response))),
        text("after"),
        Err(report.clone()),
    ]);
    let items: Vec<_> = (&mut done).collect().await;
    assert_eq!(items.len(), 2, "nothing after the response: {items:?}");
    assert_eq!(done.partial().text(), "hi there");
    let finished = done.finish().await.expect("the origin's response");
    assert_eq!(text_of(&finished), Some("hi there"));

    let mut failed = relay(vec![
        start(),
        text("kept"),
        Err(report),
        Ok(Relayed::Done(Arc::clone(&response))),
    ]);
    let items: Vec<_> = (&mut failed).collect().await;
    assert!(
        matches!(items.last(), Some(Err(ProviderError::Relayed(report))) if report.message == "origin failed"),
        "{items:?}"
    );
    assert_eq!(failed.partial().text(), "kept");
    let error = failed.finish().await.expect_err("the relayed error");
    assert_eq!(error.kind(), ErrorKind::Internal);

    let cut = relay(vec![start(), text("kept")]).finish().await;
    assert!(matches!(cut, Err(ProviderError::Truncated)), "{cut:?}");
}

/// What a stream relays at each end: its origin first; then the response
/// after its items, or its one error last, or, cut short, neither.
#[tokio::test]
async fn a_relayed_stream_closes_with_its_response_its_error_or_nothing() {
    async fn relayed(transport: MockStreamingClient) -> Vec<&'static str> {
        Model::new(Echo::streaming(), transport)
            .stream(prompt())
            .expect("opens")
            .into_relay()
            .map(|item| match item {
                Ok(Relayed::Origin(_)) => "origin",
                Ok(Relayed::Item(_)) => "item",
                Ok(Relayed::Usage(_)) => "usage",
                Ok(Relayed::Done(_)) => "done",
                Err(_) => "error",
            })
            .collect()
            .await
    }
    let ended = relayed(sse(&[DELTA, STOP])).await;
    assert_eq!(ended.first(), Some(&"origin"));
    assert_eq!(ended.last(), Some(&"done"), "{ended:?}");
    assert!(!ended.contains(&"error"), "{ended:?}");

    let cut = relayed(sse(&[DELTA])).await;
    assert!(
        !cut.contains(&"done") && !cut.contains(&"error"),
        "a reply cut short closes the relay: {cut:?}"
    );

    let failed = relayed(sse(&[DELTA, r#"{"type":"error","message":"boom"}"#])).await;
    assert_eq!(failed.last(), Some(&"error"), "{failed:?}");
    assert_eq!(failed.iter().filter(|item| **item == "error").count(), 1);
    assert!(!failed.contains(&"done"), "{failed:?}");
}

// ── effect records ──────────────────────────────────────────────────────

/// The record of one completion dispatch to a model over `transport`,
/// whose reply the consumer reads `read` items of (all of them for `None`)
/// before it drops it.
async fn recorded<T>(wire: Echo, transport: T, stream: bool, read: Option<usize>) -> EffectRecord
where
    T: Transport<Echo> + crate::wasm_compat::WasmCompatSync + 'static,
{
    let handler = ErasedHandler::new(ModelAdapter::<Completion>::new(
        "echo/echo-1",
        Model::new(wire, transport),
    ));
    let buffer = RecordBuffer::new();
    let id = EffectId::from_raw(1);
    let kind = EffectKind::Completion {
        request: prompt().into(),
        stream,
    };
    buffer.begin(
        id,
        handler.key().clone(),
        kind.clone(),
        DispatchContext::default(),
    );
    let dispatch = Dispatch::new(id, stream).recorded_by(Arc::new(buffer.clone()));
    let mut reply = handler.handle(kind, dispatch).await.into_stream();
    match read {
        None => while reply.next().await.is_some() {},
        Some(count) => {
            for _ in 0..count {
                let _ = reply.next().await;
            }
        }
    }
    drop(reply);
    buffer.take(id).expect("the dispatch resolved")
}

fn outcome(record: &EffectRecord) -> Result<String, (ErrorKind, String)> {
    match &record.outcome {
        Ok(Answered::Completion(response)) => Ok(text_of(response).unwrap_or_default().to_owned()),
        Ok(other) => Ok(format!("{other:?}")),
        Err(report) => Err((report.kind, report.message.clone())),
    }
}

/// A dispatch's record is the reply's own end: its response, the error that
/// failed it, truncation for one cut short, and cancellation only when the
/// consumer dropped the reply before it ended.
#[tokio::test]
async fn a_dispatch_records_an_error_apart_from_a_drop() {
    let boom = r#"{"type":"error","message":"boom"}"#;
    let ended = recorded(Echo::streaming(), sse(&[DELTA, STOP]), true, None).await;
    assert_eq!(outcome(&ended), Ok("hi".to_owned()));

    let failed = recorded(Echo::streaming(), sse(&[DELTA, boom]), true, None).await;
    let Err((kind, message)) = outcome(&failed) else {
        panic!("an error: {:?}", failed.outcome);
    };
    assert_ne!(kind, ErrorKind::Cancelled);
    assert!(message.contains("boom"), "{message}");

    let broken = recorded(Echo::streaming(), Broken(vec![DELTA]), true, None).await;
    assert!(
        matches!(outcome(&broken), Err((_, message)) if message.contains("connection dropped")),
        "{:?}",
        broken.outcome
    );

    let cut = recorded(Echo::streaming(), sse(&[DELTA]), true, None).await;
    assert_eq!(
        outcome(&cut).err().map(|(kind, _)| kind),
        Some(crate::serve::stream_truncated().kind)
    );

    let dropped = recorded(Echo::streaming(), sse(&[DELTA, STOP]), true, Some(1)).await;
    assert_eq!(
        outcome(&dropped).err().map(|(kind, _)| kind),
        Some(ErrorKind::Cancelled)
    );

    let unary = recorded(
        Echo::unary(),
        RecordingHttpClient::new(boom),
        false,
        Some(0),
    )
    .await;
    assert!(
        matches!(outcome(&unary), Err((kind, message)) if kind != ErrorKind::Cancelled && message.contains("boom")),
        "a unary error is recorded before the consumer reads it: {:?}",
        unary.outcome
    );
}
