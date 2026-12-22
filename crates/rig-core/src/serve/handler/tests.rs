use std::{sync::Mutex, task::Context};

use futures::{StreamExt, executor::block_on, task::noop_waker_ref};

use super::*;
use crate::completion::CompletionResponse;
use crate::operation::Finish;
use crate::streaming::{Item, Part, Relayed, StreamEvent, UnknownPayload};

#[derive(Default)]
struct Seen {
    outcomes: Vec<Result<Answered, ErrorReport>>,
}

struct Observer(Arc<Mutex<Seen>>);

impl crate::serve::Recorder for Observer {
    fn handlers(&self, _: Vec<HandlerDescriptor>) {}
    fn begin(&self, _: EffectId, _: HandlerKey, _: EffectKind, _: crate::serve::DispatchContext) {}
    fn discard(&self, _: EffectId) {}
    fn patch(&self, _: EffectId, _: EffectKind) {}
    fn keep_events(&self) -> bool {
        true
    }
    fn event(&self, _: EffectId, _: &Item<StreamEvent>) {}
    fn origin(&self, _: EffectId, _: &crate::message::Origin) {}
    fn tool_output(&self, _: EffectId, _: crate::tool::ToolResultContext) {}
    fn resolve(&self, _: EffectId, outcome: Result<Answered, ErrorReport>) {
        self.0.lock().expect("seen").outcomes.push(outcome);
    }
}

#[test]
fn a_written_reply_names_its_origin_before_its_first_item() {
    let origin = crate::message::Origin::new("example.api", "example", "example-1");
    let Reply::Stream(stream) = Reply::written(origin.clone(), |mut writer| async move {
        writer.text("prefix").await.expect("open");
    }) else {
        panic!("a written reply is a stream");
    };
    let first: Vec<_> = block_on(stream.take(2).collect());
    assert!(
        matches!(first.as_slice(), [Ok(Relayed::Origin(sent)), Ok(Relayed::Item(_))] if *sent == origin),
        "{first:?}"
    );
}

#[test]
fn restating_stored_float_calls_preserves_native_currentness() {
    use crate::message::{AssistantContent, CallId, Origin, ToolCall, ToolFunction, ToolName};
    use serde_json::json;

    for edited in [false, true] {
        let original = 0.100_000_000_000_000_03_f64;
        let mut block = AssistantContent::ToolCall(ToolCall::new(
            CallId::from_wire("call_1"),
            ToolFunction::new(
                ToolName::new("measure").expect("tool name"),
                json!({"value": original}),
            ),
        ))
        .with_native(json!({"id": "fc_1", "signature": "keep"}));
        if edited && let AssistantContent::ToolCall(call) = &mut block {
            call.function.arguments.insert(
                "value".into(),
                json!(f64::from_bits(original.to_bits() + 1)),
            );
        }
        let block: AssistantContent =
            serde_json::from_str(&serde_json::to_string(&block).expect("save call"))
                .expect("load call");
        let response = Arc::new(CompletionResponse::new(
            vec![block.clone()],
            crate::completion::Usage::default(),
            Origin::new("test", "test", "test"),
            json!({}),
        ));
        let items: Vec<_> = block_on(
            Reply::Outcome(Ok(Answered::Completion(response.clone())))
                .into_stream()
                .collect(),
        );
        let ended = items
            .iter()
            .find_map(|item| match item.as_ref().ok()? {
                Relayed::Item(Item::Event(StreamEvent::End { content, .. })) => Some(content),
                _ => None,
            })
            .expect("ended call");
        let done = items
            .iter()
            .find_map(|item| match item.as_ref().ok()? {
                Relayed::Done(response) => Some(response),
                _ => None,
            })
            .expect("final response");
        assert_eq!(ended, &block);
        assert_eq!(done, &response);
        assert_eq!(ended.native_item().is_some(), !edited);
        assert_eq!(
            done.choice
                .first()
                .and_then(AssistantContent::native_item)
                .is_some(),
            !edited
        );
    }
}

/// A writer relaying a provider's reply reports its request id and document
/// in place of a transport; an empty id is no id.
#[test]
fn a_writer_reports_the_request_id_and_document_of_the_reply_it_relays() {
    let finished = |request_id: &'static str| {
        let items: Vec<_> = block_on(
            Reply::written(
                crate::message::Origin::new("relay", "relay", "relay"),
                move |mut writer| async move {
                    writer.request_id(request_id);
                    writer.raw(serde_json::json!({"id": "body"}));
                    writer.finish(Finish::default()).await.expect("open");
                },
            )
            .into_stream()
            .collect(),
        );
        let Some(Ok(Relayed::Done(done))) = items.into_iter().last() else {
            panic!("the response ends the stream");
        };
        done
    };
    let response = finished("req-1");
    assert_eq!(response.provider(), "relay");
    assert_eq!(response.provider_request_id.as_deref(), Some("req-1"));
    assert_eq!(response.raw, serde_json::json!({"id": "body"}));
    assert_eq!(finished("").provider_request_id, None);
}

#[test]
fn writer_execution_outlives_its_final_until_the_owned_future_finishes() {
    let (release, wait) = futures::channel::oneshot::channel::<()>();
    let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished = completed.clone();
    let mut stream = Reply::written(
        crate::message::Origin::new("writer", "writer", "writer"),
        move |writer| async move {
            writer.finish(Finish::default()).await.expect("open");
            wait.await.expect("released");
            finished.store(true, std::sync::atomic::Ordering::SeqCst);
        },
    )
    .into_stream();
    let mut cx = Context::from_waker(noop_waker_ref());
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        std::task::Poll::Ready(Some(Ok(Relayed::Origin(_))))
    ));
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        std::task::Poll::Ready(Some(Ok(Relayed::Done(_))))
    ));
    assert!(
        stream.as_mut().poll_next(&mut cx).is_pending(),
        "the response must not end the owned writing future"
    );
    assert!(!completed.load(std::sync::atomic::Ordering::SeqCst));
    release.send(()).expect("writer remains alive");
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        std::task::Poll::Ready(None)
    ));
    assert!(completed.load(std::sync::atomic::Ordering::SeqCst));
}

/// Recording is consumer-invisible: whatever shape a handler answers in —
/// a completed response, a setup failure, a stream with an in-band error,
/// one cut short before its terminal, one with a frame after it — the
/// items a streaming consumer receives and the outcome a unary consumer
/// receives are the same with an observer attached and without one, and
/// the observer is told exactly one outcome.
#[test]
fn an_observer_never_changes_what_the_consumer_receives() {
    use crate::message::{AssistantContent, DocumentSourceKind, Image};

    fn terminal() -> Result<Relayed, ErrorReport> {
        Ok(Relayed::Done(Arc::new(CompletionResponse::new(
            vec![AssistantContent::text("body")],
            Default::default(),
            crate::message::Origin::new("test.api", "test", ""),
            serde_json::json!({}),
        ))))
    }
    fn text(fragment: &str) -> Result<Relayed, ErrorReport> {
        Ok(text_item(fragment))
    }
    fn items(items: Vec<Result<Relayed, ErrorReport>>) -> Reply {
        Reply::Stream(Box::pin(futures::stream::iter(items)))
    }
    let shapes: [(&str, fn() -> Reply); 6] = [
        ("a completed response with an image", || {
            Reply::Outcome(Ok(Answered::Completion(
                CompletionResponse::new(
                    vec![
                        AssistantContent::text("done"),
                        AssistantContent::Image(Image {
                            data: DocumentSourceKind::base64("aW1hZ2U="),
                            ..Image::default()
                        }),
                    ],
                    Default::default(),
                    crate::message::Origin::new("test.api", "test", ""),
                    serde_json::json!({}),
                )
                .into(),
            )))
        }),
        ("a setup failure", || {
            Reply::Outcome(Err(ErrorReport::new(ErrorKind::Provider, "refused")))
        }),
        ("an in-band error before the terminal", || {
            items(vec![
                Err(ErrorReport::new(ErrorKind::Response, "mid-stream")),
                text("after"),
                terminal(),
            ])
        }),
        ("a stream cut short before its terminal", || {
            items(vec![text("prefix")])
        }),
        ("a frame after the terminal", || {
            items(vec![
                text("body"),
                terminal(),
                Ok(Relayed::Item(Item::Unknown(UnknownPayload::new(
                    serde_json::json!({
                        "late": true
                    }),
                )))),
            ])
        }),
        ("a stream that ends at once", || items(Vec::new())),
    ];
    for (name, shape) in shapes {
        for streaming in [true, false] {
            let seen = Arc::new(Mutex::new(Seen::default()));
            let observed = Observed {
                recorder: Arc::new(Observer(seen.clone())),
                id: EffectId::from_raw(0),
                published: None,
                streamed: false,
                told: false,
            };
            if streaming {
                assert_eq!(
                    block_on(
                        shape()
                            .observed(true, None)
                            .into_stream()
                            .collect::<Vec<_>>(),
                    ),
                    block_on(
                        shape()
                            .observed(true, Some(observed))
                            .into_stream()
                            .collect::<Vec<_>>(),
                    ),
                    "{name}, streaming"
                );
            } else {
                assert_eq!(
                    serde_json::to_value(block_on(shape().observed(false, None).into_outcome(),))
                        .expect("serde"),
                    serde_json::to_value(block_on(
                        shape().observed(false, Some(observed)).into_outcome(),
                    ))
                    .expect("serde"),
                    "{name}, unary"
                );
            }
            assert_eq!(
                seen.lock().expect("seen").outcomes.len(),
                1,
                "{name}, streaming: {streaming}: one outcome told"
            );
        }
    }
}

/// A text fragment of the reply's first part.
fn text_item(fragment: &str) -> Relayed {
    Relayed::Item(Item::Event(StreamEvent::Text {
        part: Part::new(0),
        text: fragment.to_owned(),
    }))
}

/// A response the origin folded, carrying `text`.
fn done(text: &str) -> Result<Relayed, ErrorReport> {
    Ok(Relayed::Done(Arc::new(CompletionResponse::new(
        vec![crate::message::AssistantContent::text(text)],
        Default::default(),
        crate::message::Origin::new("test.api", "local", ""),
        serde_json::Value::Null,
    ))))
}

/// A stream reply yields one outcome, the first: an error item is the
/// outcome, and later items do not replace it.
#[test]
fn a_stream_reply_yields_only_its_first_outcome() {
    let items: Vec<Result<Relayed, ErrorReport>> = vec![
        Err(ErrorReport::new(ErrorKind::Provider, "reset")),
        Ok(text_item("late")),
        done("late"),
    ];
    let outcome = block_on(Reply::Stream(Box::pin(futures::stream::iter(items))).into_outcome());
    assert!(matches!(outcome, Err(report) if report.message == "reset"));
}

/// An unavailable handler keeps the descriptor it was given and answers
/// every effect, unary or streamed, `HandlerUnavailable` with its reason.
#[test]
fn an_unavailable_handler_answers_every_effect_with_its_reason() {
    let descriptor = crate::effect::HandlerDescriptor::tool("lookup", "", serde_json::json!({}));
    let handler = ErasedHandler::unavailable(descriptor.clone(), "answered from the batch API");
    assert_eq!(handler.descriptor(), descriptor);
    let kinds = [
        EffectKind::Completion {
            request: crate::completion::CompletionRequest::new("hi").into(),
            stream: true,
        },
        EffectKind::ToolCall {
            name: "lookup".to_owned(),
            args: "{}".to_owned(),
        },
    ];
    for (at, kind) in (1..).zip(kinds) {
        let streams = kind.streams();
        let dispatch = Dispatch::new(EffectId::from_raw(at), streams);
        let answer = block_on(async { handler.handle(kind, dispatch).await.into_outcome().await });
        assert!(
            matches!(
                &answer,
                Err(report) if report.kind == ErrorKind::HandlerUnavailable
                    && report.message == "answered from the batch API"
            ),
            "{answer:?}"
        );
    }
}

/// A model's handler says which options of a completion its model would
/// leave out, through every wrapper a host puts around it (layers, stream
/// maps, sharing, erasing again), and sends nothing to say so; a tool call
/// has nothing to leave out.
#[test]
fn a_model_handler_names_what_its_model_leaves_out() {
    struct Pass;
    impl crate::serve::Intercept for Pass {
        fn name(&self) -> String {
            "pass".to_owned()
        }
    }
    let http = crate::test_utils::RecordingHttpClient::new("{}");
    let model = crate::catalog::Catalog::builtin()
        .connect_with(
            "anthropic/claude-fable-5",
            crate::providers::registry::ConnectOptions::new()
                .api_key("sk-test")
                .http(http.clone()),
        )
        .expect("connects");
    let handler = ErasedHandler::new(crate::serve::adapters::ModelAdapter::new(
        "anthropic/claude-fable-5",
        model,
    ))
    .layered(Pass)
    .map_stream("same", |_| |relayed| vec![relayed]);
    // Shared and erased again, as a host registers one handler twice.
    let handler = ErasedHandler::new(Arc::new(ErasedHandler::new(handler)));
    let request = crate::completion::CompletionRequest::new("hi")
        .temperature(0.2)
        .top_p(0.9);
    let left_out = |request: &crate::completion::CompletionRequest| -> Vec<String> {
        let kind = EffectKind::Completion {
            request: request.clone().into(),
            stream: true,
        };
        handler
            .check(&kind)
            .iter()
            .map(|refusal| refusal.option.to_string())
            .collect()
    };
    assert_eq!(left_out(&request), ["top_p", "temperature"]);
    // The next call, a message longer, is answered as the last was; one
    // that changes an option is checked again.
    let next = request
        .clone()
        .message(crate::completion::Message::user("and then?"));
    assert_eq!(left_out(&next), ["top_p", "temperature"]);
    assert_eq!(left_out(&next.temperature(None)), ["top_p"]);
    assert!(http.requests().is_empty(), "a check sends nothing");
    let call = EffectKind::ToolCall {
        name: "lookup".to_owned(),
        args: "{}".to_owned(),
    };
    assert!(handler.check(&call).is_empty());
}

/// A tool's handler, and a wrapper around it, says its key without building
/// its descriptor, and the key is the descriptor's.
#[test]
fn a_tool_handler_and_its_wrappers_have_their_descriptors_key() {
    let tool = ErasedHandler::new(crate::serve::adapters::ToolAdapter::new(
        crate::tool::builtin::ThinkTool,
    ));
    let mapped = tool.clone().map_stream("same", |_| |item| vec![item]);
    for handler in [tool, mapped] {
        assert_eq!(Serve::key(&handler), handler.descriptor().key);
        assert_eq!(handler.key(), &crate::effect::tool_key("think"));
    }
}

/// Counts how often it is asked whether to keep events, and keeps none.
#[derive(Default)]
struct Asked(std::sync::atomic::AtomicUsize);

impl crate::serve::Recorder for Asked {
    fn handlers(&self, _: Vec<HandlerDescriptor>) {}
    fn begin(&self, _: EffectId, _: HandlerKey, _: EffectKind, _: crate::serve::DispatchContext) {}
    fn discard(&self, _: EffectId) {}
    fn patch(&self, _: EffectId, _: EffectKind) {}
    fn keep_events(&self) -> bool {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        false
    }
    fn event(&self, _: EffectId, _: &Item<StreamEvent>) {}
    fn origin(&self, _: EffectId, _: &crate::message::Origin) {}
    fn tool_output(&self, _: EffectId, _: crate::tool::ToolResultContext) {}
    fn resolve(&self, _: EffectId, _: Result<Answered, ErrorReport>) {}
}

/// A recorder is asked whether it keeps events only where the answer
/// decides something: an origin, an error item and each item after the
/// first.
#[test]
fn a_recorder_is_asked_to_keep_events_only_where_it_decides() {
    let asked = Arc::new(Asked::default());
    let mut observed = Observed {
        recorder: asked.clone(),
        id: EffectId::from_raw(0),
        published: None,
        streamed: false,
        told: false,
    };
    let item = || {
        Ok(Relayed::Item(Item::Unknown(UnknownPayload::new(
            serde_json::json!({}),
        ))))
    };
    for relayed in [
        Ok(Relayed::Origin(crate::message::Origin::new(
            "test", "test", "test",
        ))),
        item(),
        item(),
        Err(ErrorReport::new(crate::error::ErrorKind::Internal, "item")),
    ] {
        observed.item(&relayed);
    }
    assert_eq!(asked.0.load(std::sync::atomic::Ordering::SeqCst), 3);
}

/// Says its key without its descriptor, and counts the descriptors built.
#[derive(Default)]
struct CheapKey(std::sync::atomic::AtomicUsize);

impl Serve for CheapKey {
    fn descriptor(&self) -> HandlerDescriptor {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        HandlerDescriptor {
            key: HandlerKey::from("cheap"),
            family: crate::effect::FamilyDescriptor::Custom {
                kind: "test".into(),
            },
            layers: Vec::new(),
        }
    }

    fn key(&self) -> HandlerKey {
        HandlerKey::from("cheap")
    }

    async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
        Reply::Outcome(Ok(Answered::Custom {
            payload: serde_json::Value::Null,
        }))
    }
}

/// Sharing and erasing a handler, again and again, keeps its cheap key:
/// no descriptor is built to learn it. Checking a custom kind reads the
/// descriptor lazily, at most once.
#[test]
fn sharing_and_erasing_keep_a_cheap_key() {
    let handler = Arc::new(CheapKey::default());
    let erased = ErasedHandler::new(Arc::clone(&handler));
    let again = ErasedHandler::new(Arc::new(erased.clone()));
    assert_eq!(Serve::key(&erased), HandlerKey::from("cheap"));
    assert_eq!(again.key(), &HandlerKey::from("cheap"));
    assert_eq!(handler.0.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(again.serves_custom("test"));
    assert!(!again.serves_custom("other"));
    let mapped = again.map_stream("same", |_| |item| vec![item]);
    assert!(mapped.serves_custom("test"));
    assert!(!mapped.serves_custom("other"));
    assert_eq!(handler.0.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// An embedding model of unknown width is described without one, not as
/// zero wide, in the descriptor a record keeps.
#[test]
fn an_embedding_model_of_unknown_width_has_no_dims() {
    let described = |ndims| {
        let model = crate::driver::Model::new(
            crate::driver::Local::new("mock")
                .with_capabilities(crate::wire::Capabilities::embedding(5, ndims)),
            crate::test_utils::MockEmbeddings,
        );
        let handler = ErasedHandler::new(crate::serve::adapters::ModelAdapter::new("mock", model));
        serde_json::to_value(handler.descriptor().family).expect("serializes")
    };
    assert_eq!(described(10)["dims"], 10);
    assert_eq!(described(0).get("dims"), None);
}

#[test]
fn a_written_reply_logs_what_its_fold_reported_when_its_items_leave() {
    use crate::completion::FinishReason;
    use crate::test_utils::TraceCapture;

    let origin = crate::message::Origin::new("example.api", "example", "example-1");
    let Reply::Stream(stream) = Reply::written(origin, |writer| async move {
        let reason = Some(FinishReason::Other("odd".to_owned()));
        let finish = Finish {
            reason,
            ..Finish::default()
        };
        writer.finish(finish).await.expect("open");
    }) else {
        panic!("a written reply is a stream");
    };
    let capture = TraceCapture::default();
    let sent: Vec<_> =
        tracing::subscriber::with_default(capture.subscriber(), || block_on(stream.collect()));
    assert!(
        matches!(sent.last(), Some(Ok(Relayed::Done(_)))),
        "{sent:?}"
    );
    let warnings = capture.warnings();
    let unknown = "the provider ended the reply with an unknown finish reason";
    let told = |warning: &String| warning.starts_with(unknown) && warning.contains("reason=odd");
    assert!(
        warnings.len() == 1 && warnings.iter().all(told),
        "{warnings:?}"
    );
}

#[test]
fn tool_effect_id_belongs_to_one_dispatch() {
    use crate::tool::{DynamicTool, PublishedContext, ToolContext, ToolOutput};

    let seen = Arc::new(Mutex::new(ToolContext::new()));
    let captured = seen.clone();
    let tool = DynamicTool::new_with_context(
        crate::message::ToolName::new_unchecked("probe"),
        "Capture the call context",
        serde_json::json!({}),
        move |ctx, _| {
            *lock(&captured) = ctx.clone();
            Box::pin(async { Ok(ToolOutput::text("ok")) })
        },
    );
    let handler = ErasedHandler::new(tool.clone());
    let call = || EffectKind::ToolCall {
        name: "probe".into(),
        args: "{}".into(),
    };
    let run =
        |dispatch| block_on(async { handler.handle(call(), dispatch).await.into_outcome().await });
    let published = PublishedContext::new();
    let id = EffectId::from_raw(7);
    let dispatch = Dispatch::new(id, false).with_scope(published.clone());
    assert!(run(dispatch).is_ok());
    let mut parent = lock(&seen).clone();
    assert_eq!(parent.effect_id(), Some(id));
    assert_eq!(parent.for_dispatch().effect_id(), None);
    assert_eq!(
        serde_json::to_value(&parent).ok(),
        Some(serde_json::json!({}))
    );
    assert!(
        published
            .take()
            .is_some_and(|ctx| ctx.effect_id().is_none())
    );

    // A driver may issue zero as a real id. Only the inline path has no id.
    let child = EffectId::from_raw(0);
    let dispatch = Dispatch::new(child, false).with_scope(Arc::new(parent.clone()));
    assert!(run(dispatch).is_ok());
    assert_eq!(lock(&seen).effect_id(), Some(child));
    assert!(block_on(tool.run_with(&mut parent, serde_json::json!({}))).is_ok());
    assert_eq!(lock(&seen).effect_id(), None);
    assert_eq!(parent.effect_id(), Some(id));
    assert!(block_on(serve_inline(&handler, call())).is_ok());
    assert_eq!(lock(&seen).effect_id(), None);
}

/// A dynamic tool runs only the call that names it, as a typed tool does:
/// a call for another tool sent to its handler is refused, not run.
#[test]
fn a_dynamic_tool_refuses_a_call_that_names_another_tool() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let ran = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&ran);
    let echo = crate::tool::DynamicTool::new(
        crate::message::ToolName::new("echo").expect("a tool name"),
        "Echoes",
        serde_json::json!({}),
        move |args| {
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move { Ok(crate::tool::ToolOutput::json(args)) })
        },
    );
    let (_, handler, _) = echo.into_parts();
    let call = |name: &str| EffectKind::ToolCall {
        name: name.to_owned(),
        args: "{}".to_owned(),
    };
    assert!(matches!(
        block_on(serve_inline(&handler, call("echo"))),
        Ok(Answered::ToolResult { .. })
    ));
    assert_eq!(ran.load(Ordering::SeqCst), 1, "the call that names it ran");
    let refused = block_on(serve_inline(&handler, call("other"))).expect_err("refused");
    assert_eq!(refused.kind, ErrorKind::Internal);
    assert_eq!(ran.load(Ordering::SeqCst), 1, "the other call did not run");
}
