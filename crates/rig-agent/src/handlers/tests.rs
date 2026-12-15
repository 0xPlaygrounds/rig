use std::sync::Arc;

use futures::StreamExt;
use rig_core::{
    completion::CompletionRequest,
    effect::{Answered, EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey},
    error::ErrorKind,
    serve::{Dispatch, RecordBuffer, Reply, Serve},
    streaming::Relayed,
};

use super::Handlers;

fn note(payload: serde_json::Value) -> EffectKind {
    EffectKind::Custom {
        kind: Arc::from("test:note"),
        payload,
    }
}

fn completion(stream: bool) -> EffectKind {
    EffectKind::Completion {
        request: CompletionRequest::new("hi").into(),
        stream,
    }
}

fn descriptor(key: &str, family: FamilyDescriptor) -> HandlerDescriptor {
    HandlerDescriptor {
        key: HandlerKey::from(key),
        family,
        layers: Vec::new(),
    }
}

fn custom() -> FamilyDescriptor {
    FamilyDescriptor::Custom {
        kind: "test:note".into(),
    }
}

/// Answers a note with its payload; a note with `"nest": true` first sends a
/// note of its own through the handlers it is served with.
struct Notes;

impl Serve for Notes {
    fn descriptor(&self) -> HandlerDescriptor {
        descriptor("notes", custom())
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        let EffectKind::Custom { payload, .. } = kind else {
            return Reply::Outcome(Ok(Answered::Custom {
                payload: serde_json::Value::Null,
            }));
        };
        if payload["nest"] == true {
            let handlers = Handlers::serving(&dispatch).expect("served by a table");
            assert_eq!(handlers.parent(), Some(dispatch.id()));
            let inner = handlers
                .dispatch(&HandlerKey::from("notes"), note(serde_json::json!("inner")))
                .await;
            return Reply::Outcome(inner);
        }
        Reply::Outcome(Ok(Answered::Custom { payload }))
    }
}

/// A completion stream that ends with neither its response nor an error,
/// or, unary, never answers.
struct Cut;

impl Serve for Cut {
    fn descriptor(&self) -> HandlerDescriptor {
        descriptor(
            "cut",
            FamilyDescriptor::Completion {
                model: "cut".into(),
                capabilities: Default::default(),
            },
        )
    }

    async fn serve(&self, _kind: EffectKind, dispatch: Dispatch) -> Reply {
        if dispatch.is_stream() {
            return Reply::Stream(Box::pin(futures::stream::empty()));
        }
        std::future::pending().await
    }
}

#[tokio::test]
async fn a_nested_dispatch_is_recorded_under_the_one_that_made_it() {
    let handlers = Handlers::default();
    handlers.register("notes", Notes).expect("a fresh key");
    let records = RecordBuffer::new();
    handlers.record_to(records.clone());

    let answer = handlers
        .dispatch(
            &HandlerKey::from("notes"),
            note(serde_json::json!({"nest": true})),
        )
        .await
        .expect("answered");
    assert!(matches!(answer, Answered::Custom { payload } if payload == "inner"));

    let records = records.take_resolved();
    let shape: Vec<_> = records
        .iter()
        .map(|record| (record.id.as_u64(), record.parent.map(|id| id.as_u64())))
        .collect();
    assert_eq!(shape, [(1, None), (2, Some(1))]);
}

#[tokio::test]
async fn a_missing_key_answers_handler_unavailable_and_records_nothing() {
    let handlers = Handlers::default();
    let records = RecordBuffer::new();
    handlers.record_to(records.clone());
    let key = HandlerKey::from("absent");

    let unary = handlers.dispatch(&key, note(serde_json::Value::Null)).await;
    assert_eq!(
        unary.err().map(|report| report.kind),
        Some(ErrorKind::HandlerUnavailable)
    );
    let streamed: Vec<_> = handlers
        .dispatch_stream(&key, completion(true))
        .collect()
        .await;
    assert!(matches!(
        streamed.as_slice(),
        [Err(report)] if report.kind == ErrorKind::HandlerUnavailable
    ));
    assert_eq!(records.in_flight() + records.resolved(), 0);
}

#[test]
fn a_typed_handle_takes_its_family_from_the_handlers_descriptor() {
    let handlers = Handlers::default();
    handlers.register("notes", Notes).expect("a fresh key");
    handlers.register("cut", Cut).expect("a fresh key");
    let notes = HandlerKey::from("notes");
    let cut = HandlerKey::from("cut");

    assert!(handlers.handle::<CompletionRequest>(&cut).is_ok());
    let refused = handlers
        .handle::<CompletionRequest>(&notes)
        .expect_err("a custom handler is no completion handler");
    assert_eq!(refused.kind, ErrorKind::HandlerUnavailable);
    let refused = handlers
        .handle::<rig_core::effect::ToolCallRequest>(&cut)
        .expect_err("a completion handler is no tool handler");
    assert_eq!(refused.kind, ErrorKind::HandlerUnavailable);
}

#[test]
fn a_registration_keeps_the_family_of_its_key() {
    let handlers = Handlers::default();
    handlers.register("notes", Notes).expect("a fresh key");
    let refused = handlers.register("notes", Cut).expect_err("another family");
    assert_eq!(refused.kind, ErrorKind::HandlerUnavailable);
    assert!(handlers.deregister(&HandlerKey::from("notes")));
    handlers.register("notes", Cut).expect("a free key again");
}

#[tokio::test]
async fn a_stream_cut_short_ends_truncated() {
    let handlers = Handlers::default();
    let mut stream = handlers.dispatch_stream(&HandlerKey::from("cut"), completion(true));
    // Lookup must see a registration made after the initial yield.
    {
        let mut next = tokio_test::task::spawn(stream.next());
        assert!(next.poll().is_pending());
        assert!(next.is_woken());
    }
    handlers.register("cut", Cut).expect("a fresh key");
    let items: Vec<_> = stream.collect().await;
    assert!(matches!(
        items.as_slice(),
        [Err(report)] if report.kind == rig_core::serve::stream_truncated().kind
    ));
    let unary: Vec<Result<Relayed, _>> = handlers
        .dispatch_stream(&HandlerKey::from("cut"), completion(false))
        .collect()
        .await;
    assert!(matches!(unary.as_slice(), [Err(report)] if report.kind == ErrorKind::Request));
}

#[tokio::test]
async fn dropping_a_dispatch_cancels_it_and_records_the_cancellation() {
    let handlers = Handlers::default();
    handlers.register("cut", Cut).expect("a fresh key");
    let records = RecordBuffer::new();
    handlers.record_to(records.clone());

    let mut pending = Box::pin(handlers.dispatch(&HandlerKey::from("cut"), completion(false)));
    // The first poll yields, so the dispatches made beside it begin first.
    assert!(futures::poll!(pending.as_mut()).is_pending());
    assert_eq!(records.in_flight(), 0);
    assert!(futures::poll!(pending.as_mut()).is_pending());
    assert_eq!(records.in_flight(), 1);
    drop(pending);

    let records = records.take_resolved();
    assert!(matches!(
        records.as_slice(),
        [record] if record.outcome.as_ref().err().map(|report| report.kind) == Some(ErrorKind::Cancelled)
    ));
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Note;

impl rig_core::effect::CustomEffect for Note {
    const KIND: &'static str = "test:note";
    type Answer = serde_json::Value;
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Other;

impl rig_core::effect::CustomEffect for Other {
    const KIND: &'static str = "test:other";
    type Answer = serde_json::Value;
}

#[test]
fn a_key_read_from_a_log_is_checked_for_its_family_and_kind_at_bind() {
    use rig_core::effect::Key;

    let handlers = Handlers::default();
    handlers.register("notes", Notes).expect("a fresh key");
    let read = |json: &str| -> HandlerKey { serde_json::from_str(json).expect("a key") };

    let note: Key<Note> = Key::new_unchecked(read("\"notes\""));
    assert!(handlers.bind(&note).is_ok());

    let other: Key<Other> = serde_json::from_str("\"notes\"").expect("a key");
    let report = handlers.bind(&other).expect_err("another custom kind");
    assert_eq!(report.kind, ErrorKind::HandlerUnavailable);
    assert!(
        report.message.contains("`test:note`, not `test:other`"),
        "{}",
        report.message
    );

    let model: Key<CompletionRequest> = serde_json::from_str("\"notes\"").expect("a key");
    let report = handlers.bind(&model).expect_err("another family");
    assert_eq!(report.kind, ErrorKind::HandlerUnavailable);
    assert!(
        report.message.contains("custom family, not completion"),
        "{}",
        report.message
    );
}

/// Answers any effect with a custom answer, advertising its family, and
/// counts its calls.
struct Others(Arc<std::sync::atomic::AtomicUsize>, FamilyDescriptor);

impl Serve for Others {
    fn descriptor(&self) -> HandlerDescriptor {
        descriptor("notes", self.1.clone())
    }

    async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Reply::Outcome(Ok(Answered::Custom {
            payload: serde_json::Value::Null,
        }))
    }
}

#[tokio::test]
async fn custom_kind_is_checked_at_dispatch_lookup() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let unavailable = |result: Result<serde_json::Value, rig_core::error::ErrorReport>| matches!(result, Err(report) if report.kind == ErrorKind::HandlerUnavailable);
    let handlers = Handlers::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let key = HandlerKey::from("notes");
    let other = FamilyDescriptor::Custom {
        kind: "test:other".into(),
    };
    handlers.register("notes", Notes).expect("a fresh key");
    let bound = handlers.handle::<Note>(&key).expect("serves test:note");
    let bound = bound.clone();
    let early = bound.dispatch(Note);

    handlers
        .register("notes", Others(calls.clone(), other.clone()))
        .expect("the same family");
    assert!(
        unavailable(early.await),
        "dispatched before replacement, looked up after"
    );
    assert!(unavailable(bound.dispatch(Note).await), "after replacement");

    assert!(handlers.deregister(&key));
    handlers
        .register("notes", Others(calls.clone(), other))
        .expect("a free key again");
    assert!(
        unavailable(bound.dispatch(Note).await),
        "after re-registering"
    );

    assert!(handlers.deregister(&key));
    handlers
        .register(
            "notes",
            Others(calls.clone(), FamilyDescriptor::Retrieve {}),
        )
        .expect("a free key again");
    assert!(
        unavailable(bound.dispatch(Note).await),
        "a handler of no custom kind"
    );
    let raw = handlers.dispatch(
        &key,
        EffectKind::Custom {
            kind: Arc::from("test:note"),
            payload: serde_json::Value::Null,
        },
    );
    assert!(matches!(
        raw.await,
        Err(report) if report.kind == ErrorKind::HandlerUnavailable
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}
