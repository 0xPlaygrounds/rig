//! The one owner of a dispatch id. A [`DispatchScope`] mints the id, fires
//! `on_dispatch`, and closes the id with `on_outcome`; nothing else in the
//! engine mints an id or builds either event. [`drive_agent`] holds a
//! completion's [`CompletionScope`] across its model turn and closes it once.

use super::super::hook::{DispatchAction, DispatchEvent, OutcomeEvent};
use super::*;
use crate::handlers::Beside;
use crate::run::response::CompletionCall;
use crate::tool::ToolContext;
use rig_core::{completion::CompletionRequest, streaming::CompletionStream};
use rig_core::{completion::CompletionResponse, effect::EffectId, message::CallId};

/// One dispatched effect: its id and the effect after any hook's patch.
pub(crate) struct DispatchScope {
    id: EffectId,
    kind: EffectKind,
}

impl DispatchScope {
    /// Mint an id and fire `on_dispatch`. The stack has already turned a patch
    /// that changes the family or the tool target into a denial. A denied
    /// effect never reaches a handler and has no outcome unless the caller
    /// closes the returned scope, which carries the patch an earlier hook made
    /// before the denial.
    pub(crate) async fn open(
        runner: &AgentRunner,
        ctx: &HookContext,
        kind: EffectKind,
        call: Option<(&CallId, &ToolContext)>,
    ) -> Result<Self, (Self, ErrorReport)> {
        let id = runner.config.handlers.mint_id();
        let (call_id, context) = call.unzip();
        let event = DispatchEvent {
            id,
            kind: &kind,
            turn: ctx.turn(),
            call_id,
            context,
        };
        match runner.config.hooks.on_dispatch(ctx, event).await {
            DispatchAction::Proceed => Ok(Self { id, kind }),
            DispatchAction::Patch(kind) => Ok(Self { id, kind }),
            DispatchAction::Deny(report) => {
                let kind = ctx.take_salvaged_patch(id).unwrap_or(kind);
                Err((Self { id, kind }, report))
            }
        }
    }

    pub(crate) fn kind(&self) -> &EffectKind {
        &self.kind
    }

    /// The dispatch's id.
    pub(crate) fn id(&self) -> EffectId {
        self.id
    }

    /// Fire `on_outcome` for `outcome`, closing the id.
    pub(crate) async fn close(
        &self,
        runner: &AgentRunner,
        ctx: &HookContext,
        outcome: &Result<Answered, ErrorReport>,
        call: Option<(&CallId, &ToolContext)>,
        definition: Option<&crate::completion::ToolDefinition>,
    ) -> OutcomeAction {
        let ((call_id, context), turn) = (call.unzip(), ctx.turn());
        let (id, kind) = (self.id, &self.kind);
        let event = OutcomeEvent {
            id,
            kind,
            outcome,
            turn,
            call_id,
            context,
            definition,
        };
        runner.config.hooks.on_outcome(ctx, event).await
    }
}

/// One handler reply. Only a live stream borrows the source that tracks its deltas.
pub(super) enum CompletionReply<'a> {
    Unary(Result<Answered, ErrorReport>),
    Streaming(&'a mut StreamingTurnSource, CompletionStream),
}

/// A sent completion. Settlement takes the dispatch for its outcome hook.
/// On any other exit the driver takes it for observation only.
pub(super) struct CompletionScope {
    pending: Option<DispatchScope>,
    response: Option<CompletionResponse>,
}

impl CompletionScope {
    /// A denial fails or cancels the run without an outcome. Once sent, even
    /// a provider error belongs to the reply and must close this dispatch.
    pub(super) async fn open<'a>(
        runner: &AgentRunner,
        hook_ctx: &HookContext,
        run: &AgentRun,
        request: CompletionRequest,
        prepared: &PreparedCompletionRequest,
        chat_span: &tracing::Span,
        source: &'a mut TurnSource,
    ) -> Result<(Self, CompletionReply<'a>), PromptError> {
        hook_ctx.set_output_tool(prepared.policy.output_tool());
        let streams = source.streams();
        let kind = EffectKind::Completion {
            request: request.into(),
            stream: streams,
        };
        let mut scope = DispatchScope::open(runner, hook_ctx, kind, None)
            .instrument(chat_span.clone())
            .await
            .map_err(|(_, report)| match report.kind {
                ErrorKind::Cancelled => run.cancel_error(report.message),
                _ => PromptError::Report(report),
            })?;
        if let EffectKind::Completion { request, stream } = &mut scope.kind {
            *stream = streams;
            // After dispatch hooks, so the span shows the tools actually sent.
            rig_core::telemetry::record_tool_definitions(
                chat_span,
                request,
                runner.config.record_telemetry_content,
            );
        }
        let handlers = &runner.config.handlers;
        let model = &prepared.model;
        let (id, key, kind) = (scope.id, model.key().clone(), scope.kind.clone());
        let reply = match source {
            TurnSource::Unary(_) => {
                let call = chat_span.in_scope(|| handlers.serve(id, key, kind, Beside::default()));
                CompletionReply::Unary(call.await)
            }
            TurnSource::Streaming(streaming) => chat_span.in_scope(|| {
                let events = handlers.serve_stream(id, key, kind, None);
                let stream = CompletionStream::relay(model.label().to_string(), events);
                CompletionReply::Streaming(streaming, stream)
            }),
        };
        let attempt = Self {
            pending: Some(scope),
            response: None,
        };
        Ok((attempt, reply))
    }

    pub(super) fn choice(&self) -> &[AssistantContent] {
        self.response.as_ref().map_or(&[], |r| &r.choice)
    }

    /// Settle an accepted turn: fire `on_outcome` with the recorded response
    /// and return the hook's action with that response.
    pub(super) async fn close(
        &mut self,
        runner: &AgentRunner,
        ctx: &HookContext,
    ) -> Result<(OutcomeAction, &CompletionResponse), PromptError> {
        let action = self.fire(runner, ctx, None).await;
        match &self.response {
            Some(response) => Ok((action, response)),
            None => Err(PromptError::Report(no_answer())),
        }
    }

    /// Fire the outcome once: the recorded answer, else `error`. No-op once
    /// settled. Outside [`Self::close`] it is observe-only, so a replacement
    /// is ignored.
    pub(super) async fn fire(
        &mut self,
        runner: &AgentRunner,
        ctx: &HookContext,
        error: Option<&PromptError>,
    ) -> OutcomeAction {
        let Some(scope) = self.pending.take() else {
            return OutcomeAction::Proceed;
        };
        // Nothing observes the outcome: skip building it.
        let observed = StepEventKind::for_family(rig_core::effect::EffectFamily::Completion);
        if !runner.config.hooks.observes(observed) {
            return OutcomeAction::Proceed;
        }
        let outcome = match &self.response {
            // The hook sees the turn's normalized fields, not the abort marker.
            Some(response) => {
                let mut folded = response
                    .clone()
                    .with_optional_finish_reason(response.finish_reason());
                folded.aborted = None;
                Ok(Answered::Completion(folded.into()))
            }
            None => Err(error.map_or_else(no_answer, report_of)),
        };
        scope.close(runner, ctx, &outcome, None, None).await
    }

    pub(super) fn record_unary(
        &mut self,
        answer: Result<Answered, ErrorReport>,
    ) -> Result<&CompletionResponse, PromptError> {
        Ok(self.response.insert(CompletionRequest::unwrap(answer?)?))
    }

    /// Drain `stream` and record its response and usage. The turn can amend
    /// the choice hooks see. Move the raw payload if no hook needs it.
    pub(super) async fn finish_stream(
        &mut self,
        stream: CompletionStream,
        run: &mut AgentRun,
        span: &tracing::Span,
        observe_outcome: bool,
    ) -> Result<(&mut CompletionResponse, CompletionCall), PromptError> {
        let response = self.response.insert(stream.finish().await?);
        span.record_token_usage(&response.usage);
        let raw = if observe_outcome {
            response.raw.clone()
        } else {
            std::mem::take(&mut response.raw)
        };
        let (usage, identity) = (response.usage, response.identity());
        let call =
            run.record_streamed_completion_call(usage, identity, response.finish_reason(), raw)?;
        Ok((response, call))
    }
}

fn no_answer() -> ErrorReport {
    ErrorReport::new(ErrorKind::Internal, "completion ended without an answer")
}

/// The report a failed completion attempt closes with.
fn report_of(error: &PromptError) -> ErrorReport {
    match error {
        PromptError::Report(report) => report.clone(),
        PromptError::Provider(error) => error.report(),
        PromptError::Cancelled { reason, .. } => ErrorReport::new(ErrorKind::Cancelled, reason),
        other => ErrorReport::new(ErrorKind::Internal, other.to_string()),
    }
}
