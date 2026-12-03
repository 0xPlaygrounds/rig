//! When the reader starts its idle clock, clones the wire, builds its
//! decoder and lets go of the decoder and the transport's frames, watched
//! through a wire and transport that log what happens to them.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::StreamExt;

use super::{Echo, EchoDecoder, EchoDocument, Frame, LateOpening, Paced, prompt};
use crate::completion::CompletionRequest;
use crate::driver::{Exchange, Model, Opened, Opening, Transport};
use crate::error::{EncodeError, ProviderError};
use crate::operation::Completion;
use crate::test_utils::TraceCapture;
use crate::wire::document::{Reassemble, Serves};
use crate::wire::{Decoder, Descriptor, Encoded, Mode, Out, Wire, WireEvent, WireFrame};

const DELTA: &str = r#"{"type":"delta","text":"hi"}"#;
const MESSAGE: &str = r#"{"type":"message","text":"hi","usage":{"output_tokens":1}}"#;

/// What happened, in order.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<String>>>);

impl Log {
    fn push(&self, entry: impl Into<String>) {
        if let Ok(mut log) = self.0.lock() {
            log.push(entry.into());
        }
    }

    /// The entries other than clones and encode counts, a run of `Event`s
    /// as one.
    fn order(&self) -> Vec<String> {
        let mut order: Vec<String> = self
            .entries()
            .into_iter()
            .filter(|entry| !entry.ends_with("Clone") && !entry.starts_with("Encoded"))
            .collect();
        order.dedup();
        order
    }

    fn entries(&self) -> Vec<String> {
        self.0.lock().map(|log| log.clone()).unwrap_or_default()
    }

    fn count(&self, prefix: &str) -> usize {
        self.entries()
            .iter()
            .filter(|entry| entry.starts_with(prefix))
            .count()
    }
}

/// The fake wire, logging its clones and each decoder it builds with the
/// request id recorded on the span it was built under by then and the
/// encodes it counted. Its encode count is per-request state a clone
/// snapshots; it takes `decoding` to build a decoder, and when it `refuses`,
/// every encode fails.
struct Watched {
    echo: Echo,
    log: Log,
    capture: TraceCapture,
    encodes: Arc<AtomicUsize>,
    decoding: Duration,
    refuses: bool,
}

impl Clone for Watched {
    fn clone(&self) -> Self {
        self.log.push("WireClone");
        Self {
            echo: self.echo.clone(),
            log: self.log.clone(),
            capture: self.capture.clone(),
            encodes: Arc::new(AtomicUsize::new(self.encodes.load(Ordering::SeqCst))),
            decoding: self.decoding,
            refuses: self.refuses,
        }
    }
}

impl Wire for Watched {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;

    fn describe(&self) -> Descriptor<'_> {
        self.echo.describe()
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        if self.refuses {
            return Err(EncodeError::request("refused"));
        }
        self.encodes.fetch_add(1, Ordering::SeqCst);
        self.echo.encode(request, mode)
    }

    fn decoder(
        &self,
    ) -> impl Decoder<Self::Op, Self::Frame> + crate::wasm_compat::WasmCompatSend + use<> {
        let current = tracing::Span::current().id().map(|id| id.into_u64());
        let request_id = self
            .capture
            .spans()
            .into_iter()
            .find(|span| Some(span.id) == current)
            .and_then(|span| span.text(crate::telemetry::PROVIDER_REQUEST_ID_FIELD));
        self.log.push(format!("Decoder {request_id:?}"));
        self.log
            .push(format!("Encoded {}", self.encodes.load(Ordering::SeqCst)));
        std::thread::sleep(self.decoding);
        WatchedDecoder(self.log.clone())
    }
}

/// A decoder that logs its drop.
struct WatchedDecoder(Log);

impl Drop for WatchedDecoder {
    fn drop(&mut self) {
        self.0.push("DecoderDrop");
    }
}

impl Decoder<Completion> for WatchedDecoder {
    type Event = Frame;
    type Document = WatchedDocument;

    fn document(&self) -> WatchedDocument {
        WatchedDocument(EchoDocument::default(), self.0.clone())
    }

    fn classify(&self, frame: WireFrame) -> WireEvent<Frame> {
        EchoDecoder.classify(frame)
    }

    fn decode<'id>(
        &mut self,
        event: Frame,
        out: Out<'id, Completion>,
    ) -> Result<(), ProviderError> {
        EchoDecoder.decode(event, out)
    }
}

#[derive(Default)]
struct WatchedDocument(EchoDocument, Log);

impl Serves<Completion> for WatchedDocument {}

impl Reassemble<Frame> for WatchedDocument {
    fn absorb(&mut self, event: &Frame) {
        self.0.absorb(event);
    }

    fn finish(self) -> serde_json::Value {
        self.1.push("DocumentFinish");
        self.0.finish()
    }
}

/// A transport that logs its clones, opens with `req_1` or fails to open,
/// and whose frames log each poll and their drop.
struct Logged {
    frames: Vec<Result<&'static str, &'static str>>,
    opens: bool,
    log: Log,
}

impl Clone for Logged {
    fn clone(&self) -> Self {
        self.log.push("TransportClone");
        Self {
            frames: self.frames.clone(),
            opens: self.opens,
            log: self.log.clone(),
        }
    }
}

impl Transport<Watched> for Logged {
    fn send(&self, _payload: Encoded, _exchange: Exchange) -> Opening<WireFrame> {
        if !self.opens {
            return Opening::failed(ProviderError::Response("refused".to_owned()));
        }
        let frames = self
            .frames
            .iter()
            .map(|frame| match frame {
                Ok(text) => Ok(WireFrame::Text((*text).to_owned())),
                Err(error) => Err(ProviderError::Response((*error).to_owned())),
            })
            .collect();
        let rx = Rx {
            frames,
            log: self.log.clone(),
        };
        Opening::ready(Opened::new(rx).with_request_id(Some("req_1".to_owned())))
    }
}

/// The frames of one reply, logging each poll and their drop.
struct Rx {
    frames: VecDeque<Result<WireFrame, ProviderError>>,
    log: Log,
}

impl futures::Stream for Rx {
    type Item = Result<WireFrame, ProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let next = self.frames.pop_front();
        self.log.push(match &next {
            Some(Ok(_)) => "Frame",
            Some(Err(_)) => "RxError",
            None => "RxEnd",
        });
        Poll::Ready(next)
    }
}

impl Drop for Rx {
    fn drop(&mut self) {
        self.log.push("RxDrop");
    }
}

fn watched(
    echo: Echo,
    frames: Vec<Result<&'static str, &'static str>>,
    opens: bool,
) -> (Model<Watched, Logged>, Log, TraceCapture) {
    let log = Log::default();
    let capture = TraceCapture::default();
    let wire = Watched {
        echo,
        log: log.clone(),
        capture: capture.clone(),
        encodes: Arc::default(),
        decoding: Duration::ZERO,
        refuses: false,
    };
    let transport = Logged {
        frames,
        opens,
        log: log.clone(),
    };
    (Model::new(wire, transport), log, capture)
}

/// Drain `stream`, logging each item as the consumer receives it.
async fn drain(mut stream: crate::streaming::Streamed<Completion>, log: &Log) {
    while let Some(item) = stream.next().await {
        log.push(if item.is_ok() { "Event" } else { "Error" });
    }
}

/// A stream held unpolled for longer than its idle timeout still gets the
/// whole timeout from its first poll: the clock starts when the reply is
/// first asked to open, not when the stream is made.
#[tokio::test]
async fn an_unpolled_stream_times_its_opening_from_its_first_poll() {
    let idle = std::time::Duration::from_millis(400);
    let late = LateOpening {
        opens_after: idle / 4,
        gap: idle / 4,
        frame: DELTA,
    };
    let mut stream = Model::new(Echo::streaming(), late)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens");
    tokio::time::sleep(idle * 2).await;
    let first = stream.next().await;
    assert!(
        matches!(first, Some(Ok(_))),
        "the first frame comes within the timeout from the first poll: {first:?}"
    );
}

/// The idle clock starts before the opening is first polled, so time the
/// opening and the decoder's construction take counts: a reply that opens at
/// once but whose decoder takes longer than the timeout stalls on a first
/// frame that is not yet in hand.
#[tokio::test]
async fn building_the_decoder_counts_against_the_idle_timeout() {
    let idle = Duration::from_millis(200);
    let (model, log, _) = watched(Echo::streaming(), Vec::new(), true);
    let paced = Paced {
        frames: vec![DELTA],
        gap: idle / 4,
    };
    let wire = Watched {
        decoding: idle * 5 / 4,
        ..model.wire.clone()
    };
    let mut stream = Model::new(wire, paced)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens");
    let first = stream.next().await;
    assert!(
        matches!(first, Some(Err(ProviderError::Stalled(after))) if after == idle),
        "a slow decoder spends the first frame's wait: {first:?} {log:?}"
    );
}

/// A stream clones its wire for the decoder only after the request encoded
/// and was sent, so a clone sees what encoding the request changed, and a
/// request that fails to encode clones nothing.
#[tokio::test]
async fn a_stream_clones_its_wire_after_encoding() {
    let (model, log, _) = watched(Echo::streaming(), vec![Ok(MESSAGE)], true);
    drain(model.stream(prompt()).expect("the stream opens"), &log).await;
    assert!(
        log.entries().contains(&"Encoded 1".to_owned()),
        "the decoder sees the request's encode: {log:?}"
    );

    let (model, log, _) = watched(Echo::streaming(), vec![Ok(MESSAGE)], true);
    let refused = Model::new(
        Watched {
            refuses: true,
            ..model.wire.clone()
        },
        model.transport.clone(),
    );
    let clones = log.count("WireClone");
    assert!(refused.stream(prompt()).is_err(), "the request is refused");
    assert_eq!(log.count("WireClone"), clones, "{log:?}");
}

/// The wire's decoder is built once a reply opened and its request id is
/// recorded, on the call's span: never for a stream left unpolled or a
/// reply that failed to open.
#[test]
fn the_decoder_is_built_only_for_a_reply_that_opened() {
    let (unpolled, log, capture) = watched(Echo::streaming(), vec![Ok(MESSAGE)], true);
    tracing::subscriber::with_default(capture.subscriber(), || {
        drop(unpolled.stream(prompt()).expect("the stream opens"));
        assert_eq!(log.count("Decoder "), 0, "an unpolled stream: {log:?}");

        let refused = Model::new(
            unpolled.wire.clone(),
            Logged {
                opens: false,
                ..unpolled.transport.clone()
            },
        );
        let failed = futures::executor::block_on(
            refused.stream(prompt()).expect("the stream opens").finish(),
        );
        assert!(failed.is_err(), "the reply fails to open");
        assert_eq!(log.count("Decoder "), 0, "a failed opening: {log:?}");

        let response =
            futures::executor::block_on(unpolled.stream(prompt()).expect("opens").finish());
        assert!(response.is_ok(), "the reply ends: {response:?}");
    });
    assert_eq!(
        log.count("Decoder "),
        1,
        "one decoder for the reply that opened: {log:?}"
    );
    assert!(
        log.entries()
            .contains(&r#"Decoder Some("req_1")"#.to_owned()),
        "built on the call's span after its request id: {log:?}"
    );
}

impl std::fmt::Debug for Log {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.entries().fmt(f)
    }
}

/// The reply's decoder and frames outlive its document's finish and the
/// delivery of the terminal step's events, and are let go without the
/// frames being polled again; a transport failure finishes the document and
/// queues the error before the decoder and the frames go.
#[tokio::test]
async fn the_frames_outlive_the_documents_finish() {
    let (model, log, _) = watched(Echo::streaming(), vec![Ok(MESSAGE)], true);
    drain(model.stream(prompt()).expect("the stream opens"), &log).await;
    assert_eq!(
        log.order(),
        [
            "Decoder None",
            "Frame",
            "DocumentFinish",
            "Event",
            "DecoderDrop",
            "RxDrop"
        ],
        "a reply that ended"
    );

    let (model, log, _) = watched(Echo::streaming(), vec![Ok(DELTA), Err("dropped")], true);
    drain(model.stream(prompt()).expect("the stream opens"), &log).await;
    assert_eq!(
        log.order(),
        [
            "Decoder None",
            "Frame",
            "Event",
            "RxError",
            "DocumentFinish",
            "DecoderDrop",
            "RxDrop",
            "Error"
        ],
        "a reply its transport failed"
    );
}

/// An erased call drives the stored model: neither half is cloned for a
/// call dropped unpolled or one awaited.
#[tokio::test]
async fn an_erased_call_clones_neither_wire_nor_transport() {
    let (model, log, _) = watched(Echo::unary(), vec![Ok(MESSAGE)], true);
    let model = model.erase();
    drop(model.call(prompt()));
    let response = model.call(prompt()).await;
    assert!(response.is_ok(), "the call folds: {response:?}");
    assert_eq!(log.count("WireClone"), 0, "{log:?}");
    assert_eq!(log.count("TransportClone"), 0, "{log:?}");
}
