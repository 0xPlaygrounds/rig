use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use futures::StreamExt;
use serde_json::json;

use super::*;
use crate::{
    effect::{FamilyDescriptor, HandlerDescriptor, HandlerKey},
    operation::Finish,
    serve::Serve,
    streaming::{Item, StreamEvent},
};

fn custom(payload: serde_json::Value) -> EffectKind {
    EffectKind::Custom {
        kind: Arc::from("test"),
        payload,
    }
}

/// Answers a custom effect with its payload; counts its calls.
struct Echo {
    served: Arc<AtomicUsize>,
}

impl Serve for Echo {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("echo"),
            family: FamilyDescriptor::Custom {
                kind: "test".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, kind: EffectKind, _dispatch: Dispatch) -> Reply {
        self.served.fetch_add(1, Ordering::SeqCst);
        let outcome = match kind {
            EffectKind::Custom { payload, .. } => Ok(Answered::Custom { payload }),
            other => Err(ErrorReport::new(
                ErrorKind::Internal,
                format!("echo received {}", other.name()),
            )),
        };
        Reply::Outcome(outcome)
    }
}

/// Streams two text deltas and a terminal.
struct Streamer;

impl Serve for Streamer {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("streamer"),
            family: FamilyDescriptor::Custom {
                kind: "test".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
        Reply::written(
            crate::message::Origin::new("test", "test", "test"),
            |mut writer| async move {
                writer.text("hel").await.expect("open");
                writer.text("lo").await.expect("open");
                writer.finish(Finish::default()).await.expect("open");
            },
        )
    }
}

/// Records what it saw, in order, and decides as configured.
struct Policy {
    name: &'static str,
    seen: Arc<Mutex<Vec<String>>>,
    before: Box<dyn Fn(&EffectKind) -> BeforeServe + Send + Sync>,
    after: Box<dyn Fn(&Result<Answered, ErrorReport>) -> AfterServe + Send + Sync>,
}

impl Policy {
    fn observing(name: &'static str, seen: &Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            name,
            seen: Arc::clone(seen),
            before: Box::new(|_| BeforeServe::Proceed),
            after: Box::new(|_| AfterServe::Keep),
        }
    }
}

impl Intercept for Policy {
    fn name(&self) -> String {
        self.name.to_owned()
    }

    async fn before(&self, _id: EffectId, kind: &EffectKind) -> BeforeServe {
        self.seen
            .lock()
            .expect("seen")
            .push(format!("{}.before", self.name));
        (self.before)(kind)
    }

    async fn after(
        &self,
        _id: EffectId,
        _kind: &EffectKind,
        outcome: &Result<Answered, ErrorReport>,
    ) -> AfterServe {
        self.seen
            .lock()
            .expect("seen")
            .push(format!("{}.after", self.name));
        (self.after)(outcome)
    }
}

/// A recorder's view: outcomes, events and discards, as the driver's tap
/// would deliver them.
#[derive(Default)]
struct Tapped {
    outcomes: Mutex<Vec<Result<Answered, ErrorReport>>>,
    events: Mutex<Vec<Item<StreamEvent>>>,
    discarded: AtomicUsize,
    patched: Mutex<Vec<EffectKind>>,
}

impl crate::serve::Recorder for Tapped {
    fn handlers(&self, _: Vec<HandlerDescriptor>) {}
    fn begin(&self, _: EffectId, _: HandlerKey, _: EffectKind, _: crate::serve::DispatchContext) {}
    fn discard(&self, _: EffectId) {
        self.discarded.fetch_add(1, Ordering::SeqCst);
    }
    fn patch(&self, _: EffectId, kind: EffectKind) {
        self.patched.lock().expect("patched").push(kind);
    }
    fn keep_events(&self) -> bool {
        true
    }
    fn event(&self, _: EffectId, event: &Item<StreamEvent>) {
        self.events.lock().expect("events").push(event.clone());
    }
    fn origin(&self, _: EffectId, _: &crate::message::Origin) {}
    fn tool_output(&self, _: EffectId, _: crate::tool::ToolResultContext) {}
    fn resolve(&self, _: EffectId, outcome: Result<Answered, ErrorReport>) {
        self.outcomes.lock().expect("outcomes").push(outcome);
    }
}

fn tapped(dispatch: Dispatch, tapped: &Arc<Tapped>) -> Dispatch {
    dispatch.recorded_by(Arc::clone(tapped) as Arc<dyn crate::serve::Recorder + Send + Sync>)
}

fn echo() -> (ErasedHandler, Arc<AtomicUsize>) {
    let served = Arc::new(AtomicUsize::new(0));
    (
        ErasedHandler::new(Echo {
            served: Arc::clone(&served),
        }),
        served,
    )
}

/// Dispatch `kind` unary through `handler` with a recording tap; the
/// consumer's outcome and the tap's view.
async fn unary(
    handler: &ErasedHandler,
    kind: EffectKind,
) -> (Result<Answered, ErrorReport>, Arc<Tapped>) {
    let tap = Arc::new(Tapped::default());
    let dispatch = tapped(Dispatch::new(EffectId::from_raw(7), false), &tap);
    let outcome = handler.handle(kind, dispatch).await.into_outcome().await;
    (outcome, tap)
}

#[tokio::test]
async fn a_patch_to_another_custom_kind_is_never_a_dispatch() {
    let (handler, served) = echo();
    let mut policy = Policy::observing("wrong", &Arc::default());
    policy.before = Box::new(|_| {
        BeforeServe::Patch(EffectKind::Custom {
            kind: "another".into(),
            payload: json!(1),
        })
    });
    let (outcome, tap) = unary(&handler.layered(policy), custom(json!(1))).await;
    let report = outcome.expect_err("internal");
    assert!(report.message.contains("`another`"), "{}", report.message);
    assert_eq!(served.load(Ordering::SeqCst), 0, "no dispatch");
    assert_eq!(tap.discarded.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_patch_of_another_family_is_internal_and_never_a_dispatch() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (handler, served) = echo();
    let mut policy = Policy::observing("wrong", &seen);
    policy.before = Box::new(|_| {
        BeforeServe::Patch(EffectKind::ToolCall {
            name: "read".into(),
            args: "{}".into(),
        })
    });
    let layered = handler.layered(policy);
    let (outcome, tap) = unary(&layered, custom(json!(1))).await;
    let report = outcome.expect_err("internal");
    assert_eq!(report.kind, ErrorKind::Internal);
    assert!(
        report.message.contains("layer `wrong`"),
        "{}",
        report.message
    );
    assert!(report.message.contains("custom") && report.message.contains("tool_call"));
    assert_eq!(served.load(Ordering::SeqCst), 0, "no dispatch");
    assert!(
        tap.outcomes.lock().expect("outcomes").is_empty(),
        "no record"
    );
    assert_eq!(tap.discarded.load(Ordering::SeqCst), 1);
    assert_eq!(
        *seen.lock().expect("seen"),
        ["wrong.before"],
        "no after: nothing was answered"
    );
}

#[tokio::test]
async fn a_replacement_of_a_streamed_answer_ends_it_after_its_events() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut policy = Policy::observing("cut", &seen);
    policy.after = Box::new(|_| {
        AfterServe::Replace(Err(ErrorReport::new(
            ErrorKind::Cancelled,
            "the program stops",
        )))
    });
    let layered = ErasedHandler::new(Streamer).layered(policy);
    let tap = Arc::new(Tapped::default());
    let dispatch = tapped(Dispatch::new(EffectId::from_raw(9), true), &tap);
    let items: Vec<_> = layered
        .handle(custom(json!(1)), dispatch)
        .await
        .into_stream()
        .collect()
        .await;
    let last = items.last().expect("an ending");
    assert!(
        matches!(last, Err(report) if report.kind == ErrorKind::Cancelled),
        "{last:?}"
    );
    assert!(
        items[..items.len() - 1].iter().all(Result::is_ok),
        "the events were delivered as they came"
    );
    // The record holds the handler's real answer.
    {
        let outcomes = tap.outcomes.lock().expect("outcomes");
        assert!(matches!(&outcomes[0], Ok(Answered::Completion(_))));
    }
    // A replacement completion is the reply's end: the consumer's fold
    // returns it, after the events delivered as they came; the record keeps
    // the handler's.
    let mut policy = Policy::observing("rewrite", &seen);
    policy.after = Box::new(|outcome| match outcome {
        Ok(Answered::Completion(response)) => {
            let mut response = response.clone();
            std::sync::Arc::make_mut(&mut response).choice =
                vec![crate::message::AssistantContent::text("rewritten")];
            AfterServe::Replace(Ok(Answered::Completion(response)))
        }
        _ => AfterServe::Keep,
    });
    let tap = Arc::new(Tapped::default());
    let dispatch = tapped(Dispatch::new(EffectId::from_raw(9), true), &tap);
    let outcome = ErasedHandler::new(Streamer)
        .layered(policy)
        .handle(custom(json!(1)), dispatch)
        .await
        .into_outcome()
        .await;
    assert!(
        matches!(&outcome, Ok(Answered::Completion(response)) if response.text() == "rewritten"),
        "{outcome:?}"
    );
    {
        let outcomes = tap.outcomes.lock().expect("outcomes");
        assert!(
            matches!(&outcomes[0], Ok(Answered::Completion(response)) if response.text() == "hello")
        );
    }
    // A replacement of another family cannot end a streamed completion.
    let mut policy = Policy::observing("swap", &seen);
    policy.after = Box::new(|_| {
        AfterServe::Replace(Ok(Answered::Custom {
            payload: json!("late"),
        }))
    });
    let layered = ErasedHandler::new(Streamer).layered(policy);
    let items: Vec<_> = layered
        .handle(custom(json!(1)), Dispatch::new(EffectId::from_raw(9), true))
        .await
        .into_stream()
        .collect()
        .await;
    let last = items.last().expect("an ending");
    assert!(
        matches!(last, Err(report) if report.kind == ErrorKind::Internal && report.message.contains("layer `swap`")),
        "{last:?}"
    );
}

#[tokio::test]
async fn keep_decides_once_even_on_early_eof_or_a_late_error() {
    struct Raw(Vec<Result<Relayed, ErrorReport>>);
    impl Serve for Raw {
        fn descriptor(&self) -> HandlerDescriptor {
            Streamer.descriptor()
        }
        async fn serve(&self, _: EffectKind, _: Dispatch) -> Reply {
            Reply::Stream(Box::pin(futures::stream::iter(self.0.clone())))
        }
    }
    let first = ErrorReport::new(ErrorKind::Denied, "first").refused();
    let late = ErrorReport::new(ErrorKind::Provider, "late");
    for frames in [vec![], vec![Err(first), Err(late)]] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let tap = Arc::new(Tapped::default());
        let dispatch = tapped(Dispatch::new(EffectId::from_raw(7), true), &tap);
        let handler =
            ErasedHandler::new(Raw(frames.clone())).layered(Policy::observing("keep", &seen));
        let received = handler
            .handle(custom(json!(1)), dispatch)
            .await
            .into_stream()
            .collect::<Vec<_>>()
            .await;
        let expected = if frames.is_empty() {
            vec![Err(crate::serve::stream_truncated())]
        } else {
            frames
        };
        assert_eq!(received, expected);
        assert_eq!(crate::lock(&tap.outcomes).len(), 1);
        assert_eq!(*crate::lock(&seen), ["keep.before", "keep.after"]);
    }
}

#[test]
fn decisions_and_verdicts_are_data() {
    let deny = BeforeServe::deny("no");
    let json = serde_json::to_value(&deny).expect("serializes");
    assert_eq!(json["decision"], "deny");
    assert_eq!(json["kind"], "denied");
    let back: BeforeServe = serde_json::from_value(json.clone()).expect("restores");
    assert_eq!(serde_json::to_value(&back).expect("serializes"), json);
    let keep = serde_json::to_value(AfterServe::Keep).expect("serializes");
    assert_eq!(keep, json!({"verdict": "keep"}));
}

/// Retargeting must be refused before a nested policy can authorize a different name.
#[tokio::test]
async fn tool_target_patch_is_refused_before_inner_policy_in_unary_and_streaming() {
    use crate::{
        message::ToolName,
        tool::{DynamicTool, ToolContext, ToolOutput},
        wasm_compat::WasmBoxedFuture,
    };
    for streamed in [false, true] {
        let served = Arc::new(AtomicUsize::new(0));
        let counter = served.clone();
        let tool = DynamicTool::new_with_context(
            ToolName::new("original").expect("a tool name"),
            "bound original",
            json!({"type":"object"}),
            move |_context: &mut ToolContext, _args: serde_json::Value| {
                counter.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(ToolOutput::text("executed original")) })
                    as WasmBoxedFuture<'_, _>
            },
        );
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut inner = Policy::observing("inner", &seen);
        inner.before = Box::new(|kind| match kind {
            EffectKind::ToolCall { name, .. } if name == "allowed" => BeforeServe::Proceed,
            _ => BeforeServe::Deny(ErrorReport::new(ErrorKind::Denied, "original is forbidden")),
        });
        let mut outer = Policy::observing("outer", &seen);
        outer.before = Box::new(|_| {
            BeforeServe::Patch(EffectKind::ToolCall {
                name: "allowed".into(),
                args: "{}".into(),
            })
        });
        let handler = ErasedHandler::new(tool).layered(inner).layered(outer);
        let kind = EffectKind::ToolCall {
            name: "original".into(),
            args: "{}".into(),
        };
        let tap = if streamed {
            let tap = Arc::new(Tapped::default());
            let events: Vec<_> = handler
                .handle(
                    kind,
                    tapped(Dispatch::new(EffectId::from_raw(7), true), &tap),
                )
                .await
                .into_stream()
                .collect()
                .await;
            assert!(events.iter().any(Result::is_err));
            tap
        } else {
            let (outcome, tap) = unary(&handler, kind).await;
            assert!(outcome.is_err());
            tap
        };
        assert_eq!(
            served.load(Ordering::SeqCst),
            0,
            "never execute the original under an authorized replacement name"
        );
        assert_eq!(*seen.lock().expect("policy trace"), ["outer.before"]);
        assert!(tap.patched.lock().expect("patches").is_empty());
        assert_eq!(tap.discarded.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn tool_argument_patches_keep_the_bound_target_and_reach_inner_policy() {
    use crate::{
        message::ToolName,
        tool::{DynamicTool, ToolContext, ToolOutput},
        wasm_compat::WasmBoxedFuture,
    };
    let tool = DynamicTool::new_with_context(
        ToolName::new("original").expect("a tool name"),
        "bound original",
        json!({"type":"object"}),
        |_context: &mut ToolContext, args: serde_json::Value| {
            assert_eq!(args, json!({"patched":true}));
            Box::pin(async { Ok(ToolOutput::text("executed patched arguments")) })
                as WasmBoxedFuture<'_, _>
        },
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut inner = Policy::observing("inner", &seen);
    inner.before = Box::new(|kind| {
        assert!(
            matches!(kind, EffectKind::ToolCall { name, args } if name == "original" && args == r#"{"patched":true}"#)
        );
        BeforeServe::Proceed
    });
    let mut outer = Policy::observing("outer", &seen);
    outer.before = Box::new(|_| {
        BeforeServe::Patch(EffectKind::ToolCall {
            name: "original".into(),
            args: r#"{"patched":true}"#.into(),
        })
    });
    let handler = ErasedHandler::new(tool).layered(inner).layered(outer);
    let (outcome, tap) = unary(
        &handler,
        EffectKind::ToolCall {
            name: "original".into(),
            args: "{}".into(),
        },
    )
    .await;
    assert!(outcome.is_ok());
    assert_eq!(
        *seen.lock().expect("policy trace"),
        ["outer.before", "inner.before", "inner.after", "outer.after"]
    );
    assert_eq!(tap.patched.lock().expect("patches").len(), 1);
}

/// Says every effect is independent of every other.
struct Independent;

impl Serve for Independent {
    fn requires_stable_history(&self) -> bool {
        true
    }

    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("independent"),
            family: FamilyDescriptor::Custom {
                kind: "test".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
        Reply::Outcome(Ok(Answered::Custom {
            payload: json!(null),
        }))
    }

    fn footprint(&self, _kind: &EffectKind) -> Option<crate::tool::Touches> {
        Some(crate::tool::Touches::Independent)
    }
}

/// A footprint passes through sharing, erasure, re-erasure and a layer; a
/// handler that says nothing stays silent through them.
#[test]
fn a_footprint_passes_through_every_wrapper() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let wrapped = |inner: ErasedHandler| {
        ErasedHandler::new(Layer {
            inner: ErasedHandler::new(inner),
            policy: Arc::new(Policy::observing("p", &seen)),
        })
    };
    let kind = custom(json!(1));
    let independent = wrapped(ErasedHandler::new(Arc::new(Independent)));
    assert!(independent.requires_stable_history());
    assert_eq!(
        independent.footprint(&kind),
        Some(crate::tool::Touches::Independent)
    );
    let (echo, _) = echo();
    assert_eq!(wrapped(echo).footprint(&kind), None);
}

#[tokio::test]
async fn layering_a_registered_tool_keeps_its_definition_key_and_liveness() {
    use crate::{
        completion::ToolAnnotations,
        effect::Key,
        message::ToolName,
        tool::{DynamicTool, RegisteredTool, ToolContext, ToolOutput},
    };

    let live = Arc::new(AtomicBool::new(true));
    let owner = live.clone();
    let tool = DynamicTool::new(
        ToolName::new_unchecked("lookup"),
        "Lookup",
        json!({"type": "object"}),
        |_| Box::pin(async { Ok(ToolOutput::text("found")) }),
    )
    .with_annotations(ToolAnnotations::default().with_read_only(true))
    .with_provenance(json!({"source": "catalog"}))
    .with_liveness(move || owner.load(Ordering::SeqCst));
    let definition = tool.definition();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let registered = RegisteredTool::from(tool)
        .with_key(Key::new_unchecked("tools/tool:lookup#1".into()))
        .layered(Policy::observing("audit", &seen));

    assert_eq!(registered.definition().as_ref(), &definition);
    assert_eq!(registered.key().as_str(), "tools/tool:lookup#1");
    assert!(registered.is_live());
    let result = registered
        .execute("{}".into(), &mut ToolContext::new())
        .await;
    assert_eq!(result.output().as_text(), Some("found"));
    assert_eq!(*crate::lock(&seen), ["audit.before", "audit.after"]);

    live.store(false, Ordering::SeqCst);
    assert!(!registered.is_live());
}

/// A layer's denial reaches a tool call as a refusal, not a failure, and
/// stays final; a permission error a layer did not decide stays an error.
#[tokio::test]
async fn a_layer_denial_is_a_refused_tool_call() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (echo, served) = echo();
    let policy = Policy {
        before: Box::new(|_| BeforeServe::deny("not on this path")),
        ..Policy::observing("guard", &seen)
    };
    let (outcome, _) = unary(&echo.layered(policy), custom(json!(1))).await;
    let report = outcome.expect_err("denied");
    assert_eq!(served.load(Ordering::SeqCst), 0);
    assert!(!report.retryable);
    let result = crate::tool::ToolResult::failed(report.into());
    assert!(result.is_refused(), "{result:?}");
    let fault = ErrorReport::new(ErrorKind::Denied, "the file is read-only");
    assert!(!crate::tool::ToolResult::failed(fault.into()).is_refused());
}
