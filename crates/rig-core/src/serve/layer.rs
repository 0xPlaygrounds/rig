//! Handler composition with pre-dispatch decisions and post-answer verdicts.
//! Recording observes the handler a layer wraps: denied dispatches leave no record,
//! and replaced answers retain the handler's original outcome for replay.
//!
//! ```
//! use rig_core::serve::BeforeServe;
//!
//! let decision = BeforeServe::deny("Not authorized");
//! assert!(matches!(decision, BeforeServe::Deny(_)));
//! ```

use std::sync::Arc;

use futures::StreamExt;
use serde::{Deserialize, Serialize};

use crate::{
    effect::{Answered, EffectId, EffectKind, HandlerDescriptor},
    error::{ErrorKind, ErrorReport},
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};

use super::handler::terminal_outcome;
use super::{Dispatch, ErasedHandler, Reply, Serve, stream_truncated};
use crate::streaming::Relayed;

/// What a layer decides about a dispatch before the handler sees it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum BeforeServe {
    /// Serve it as it is.
    Proceed,
    /// Serve this instead. A patch never changes the family or a tool call's
    /// target name: either change returns an `Internal` report without reaching
    /// the next layer or dispatching. Tool argument patches remain supported.
    Patch(EffectKind),
    /// Returns this report without invoking the handler or recording a dispatch.
    /// The report's kind is preserved; [`BeforeServe::deny`] uses `ErrorKind::Denied`.
    Deny(ErrorReport),
}

impl BeforeServe {
    /// A denial by policy: an `ErrorKind::Denied` refusal, never retryable.
    pub fn deny(reason: impl Into<String>) -> Self {
        Self::Deny(
            ErrorReport::new(ErrorKind::Denied, reason)
                .refused()
                .with_retryable(false),
        )
    }
}

/// What a layer decides about an answer on its way out.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum AfterServe {
    /// The consumer receives what the handler answered.
    Keep,
    /// The consumer receives this instead; the record keeps the handler's
    /// answer. Over a streaming dispatch the events were already delivered
    /// as they came, so a replacement is the reply's end: a completion
    /// replaces the response the stream ends with (its
    /// [`Relayed::Done`](crate::streaming::Relayed::Done)), which is what
    /// the consumer's fold returns, and an error ends the stream with that
    /// error. A replacement of another family reaches the consumer as an
    /// `Internal` error naming the layer.
    Replace(Result<Answered, ErrorReport>),
}

/// Host policy before a handler and after its first answer. A suspended
/// verdict keeps execution in flight; driver cancellation drops its future.
/// Streamed verdict futures are polled on the stream consumer's thread.
/// The layer name identifies policy when recording and validating replay.
pub trait Intercept: WasmCompatSend + WasmCompatSync + 'static {
    /// The layer's name, as the log records it.
    fn name(&self) -> String;

    /// Before the handler: the dispatch as it will be served, or not. By
    /// default it proceeds.
    fn before(
        &self,
        _id: EffectId,
        _kind: &EffectKind,
    ) -> impl Future<Output = BeforeServe> + WasmCompatSend {
        async { BeforeServe::Proceed }
    }

    /// After the handler: the answer as the consumer will receive it. For a
    /// streaming dispatch `outcome` is the fold of the events (the
    /// completion the record stores). By default the answer is kept.
    fn after(
        &self,
        _id: EffectId,
        _kind: &EffectKind,
        _outcome: &Result<Answered, ErrorReport>,
    ) -> impl Future<Output = AfterServe> + WasmCompatSend {
        async { AfterServe::Keep }
    }
}

/// A layer controls delivery, not routing or scheduling. The wrapped
/// handler remains the authority for its key, footprint and option checks.
pub(super) struct Layer<P> {
    pub(super) inner: ErasedHandler,
    pub(super) policy: P,
}

pub(super) trait Around: WasmCompatSend + WasmCompatSync + 'static {
    fn layer_name(&self) -> String;
    fn around(
        &self,
        inner: &ErasedHandler,
        kind: EffectKind,
        dispatch: Dispatch,
    ) -> impl Future<Output = Reply> + WasmCompatSend;
}

impl<I: Intercept> Layer<Arc<I>> {
    pub(super) fn new(inner: ErasedHandler, intercept: I) -> Self {
        Self {
            inner,
            policy: Arc::new(intercept),
        }
    }
}

/// The report of a layer that broke its contract.
fn internal(intercept: &impl Intercept, message: String) -> ErrorReport {
    let message = format!("layer `{}`: {message}", intercept.name());
    ErrorReport::new(ErrorKind::Internal, message).with_retryable(false)
}

impl<P: Around> Serve for Layer<P> {
    fn descriptor(&self) -> HandlerDescriptor {
        let mut descriptor = self.inner.descriptor();
        descriptor.layers.insert(0, self.policy.layer_name());
        descriptor
    }

    fn key(&self) -> crate::effect::HandlerKey {
        self.inner.key().clone()
    }

    fn footprint(&self, kind: &EffectKind) -> Option<crate::tool::Touches> {
        self.inner.footprint(kind)
    }

    fn check(&self, kind: &EffectKind) -> Vec<crate::completion::UnsupportedOption> {
        self.inner.check(kind)
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        self.policy.around(&self.inner, kind, dispatch).await
    }
}

impl<I: Intercept> Around for Arc<I> {
    fn layer_name(&self) -> String {
        self.name()
    }

    async fn around(
        &self,
        inner: &ErasedHandler,
        kind: EffectKind,
        mut dispatch: Dispatch,
    ) -> Reply {
        let id = dispatch.id();
        let kind = match self.before(id, &kind).await {
            BeforeServe::Proceed => kind,
            BeforeServe::Deny(report) => {
                dispatch.discard();
                return Reply::Outcome(Err(report));
            }
            BeforeServe::Patch(patched) => {
                let mut invalid = |message| {
                    dispatch.discard();
                    Reply::Outcome(Err(internal(self.as_ref(), message)))
                };
                if patched.family() != kind.family() {
                    return invalid(format!(
                        "patched a {} effect into a {} effect; a layer never changes the family",
                        kind.family(),
                        patched.family()
                    ));
                }
                if let (
                    EffectKind::ToolCall { name: original, .. },
                    EffectKind::ToolCall {
                        name: replacement, ..
                    },
                ) = (&kind, &patched)
                    && original != replacement
                {
                    return invalid(format!(
                        "patched tool target `{original}` into `{replacement}`; a layer never changes the bound tool"
                    ));
                }
                dispatch.patched(&patched);
                patched
            }
        };
        let streaming = dispatch.is_stream();
        let reply = inner.handle(kind.clone(), dispatch.inner()).await;
        if !streaming {
            let outcome = reply.into_outcome().await;
            return Reply::Outcome(match self.after(id, &kind, &outcome).await {
                AfterServe::Keep => outcome,
                AfterServe::Replace(replacement) => replacement,
            });
        }
        let stream = reply.into_stream().fuse();
        let intercept = Arc::clone(self);
        Reply::Stream(Box::pin(futures::stream::unfold(
            (stream, intercept, kind, false),
            move |(mut stream, intercept, kind, mut decided)| async move {
                let item = stream.next().await;
                // The first terminal item, or the end of a stream without one.
                let outcome = match &item {
                    _ if decided => None,
                    Some(item) => terminal_outcome(item),
                    None => Some(Err(stream_truncated())),
                };
                let item = if let Some(outcome) = outcome {
                    decided = true;
                    match intercept.after(id, &kind, &outcome).await {
                        AfterServe::Keep => item.unwrap_or_else(|| Err(stream_truncated())),
                        AfterServe::Replace(Err(report)) => Err(report),
                        AfterServe::Replace(Ok(Answered::Completion(response))) => {
                            Ok(Relayed::Done(response))
                        }
                        AfterServe::Replace(Ok(other)) => Err(internal(
                            &*intercept,
                            format!(
                                "replaced a streamed completion with a {} outcome",
                                other.family()
                            ),
                        )),
                    }
                } else {
                    item?
                };
                Some((item, (stream, intercept, kind, decided)))
            },
        )))
    }
}

#[cfg(test)]
mod tests;
