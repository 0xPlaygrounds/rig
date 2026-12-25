//! The one owner of a dispatch id. A [`DispatchScope`] mints the id, fires
//! `on_dispatch`, and closes the id with `on_outcome`; nothing else in the
//! engine mints an id or builds either event. [`drive_agent`] holds a
//! completion's [`CompletionScope`] across its model turn and closes it once.

use super::super::hook::{DispatchAction, DispatchEvent, OutcomeEvent};
use super::*;
use crate::handlers::Beside;
use crate::run::response::CompletionCall;
use crate::tool::ToolContext;
use rig_core::{completion::CompletionRequest, operation::Completion, streaming::Streamed};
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
        runner: &AgentBuilder<RunTools>,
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
            DispatchAction::Deny(denial) => {
                let kind = denial.patch.map_or(kind, |(_, patch)| patch);
                Err((Self { id, kind }, denial.report))
            }
        }
    }

    pub(crate) fn kind(&self) -> &EffectKind {
        &self.kind
    }

    pub(super) fn into_kind(self) -> EffectKind {
        self.kind
    }

    /// The dispatch's id.
    pub(crate) fn id(&self) -> EffectId {
        self.id
    }

    /// Fire `on_outcome` for `outcome`, closing the id.
    pub(crate) async fn close(
        &self,
        runner: &AgentBuilder<RunTools>,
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

pub(super) enum CompletionReply {
    Unary(Result<Answered, ErrorReport>),
    Streaming(Streamed<Completion>),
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
    pub(super) async fn open(
        runner: &AgentBuilder<RunTools>,
        hook_ctx: &HookContext,
        run: &AgentRun,
        request: CompletionRequest,
        model: &crate::handlers::Handle<CompletionRequest>,
        output_tool: Option<&str>,
        chat_span: &tracing::Span,
    ) -> Result<(Self, CompletionReply), PromptError> {
        hook_ctx.set_output_tool(output_tool);
        let streams = hook_ctx.is_streaming();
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
        let (id, key) = (scope.id, model.key().clone());
        let reply = if let EffectKind::Completion {
            request,
            stream: true,
        } = &scope.kind
        {
            chat_span.in_scope(|| {
                let events = handlers.serve_stream(id, key, request.clone());
                let stream = Streamed::<Completion>::relay(model.label().to_string(), events);
                CompletionReply::Streaming(stream)
            })
        } else {
            let call = chat_span
                .in_scope(|| handlers.serve(id, key, scope.kind.clone(), Beside::default()));
            CompletionReply::Unary(call.await)
        };
        let attempt = Self {
            pending: Some(scope),
            response: None,
        };
        Ok((attempt, reply))
    }

    /// Close the dispatch once, even on a rejected or abandoned turn.
    pub(super) async fn fire(
        &mut self,
        runner: &AgentBuilder<RunTools>,
        ctx: &HookContext,
        run: &AgentRun,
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
        let outcome = match self.response.take() {
            Some(mut folded) => {
                let reason = folded.finish_reason();
                if ctx.is_streaming()
                    && let Some(call) = run.completion_calls().last()
                {
                    folded.raw = call.raw.clone();
                }
                folded.aborted = None;
                Ok(Answered::Completion(
                    folded.with_optional_finish_reason(reason).into(),
                ))
            }
            None => Err(error.map_or_else(no_answer, report_of)),
        };
        scope.close(runner, ctx, &outcome, None, None).await
    }

    pub(super) fn retain(&mut self, response: CompletionResponse) -> &CompletionResponse {
        self.response.insert(response)
    }

    /// Drain `stream` and record its response and usage. The turn can amend
    /// the choice hooks see. Keep the provider document on its receipt.
    pub(super) async fn finish_stream(
        &mut self,
        stream: Streamed<Completion>,
        run: &mut AgentRun,
        span: &tracing::Span,
    ) -> Result<(&mut CompletionResponse, CompletionCall), PromptError> {
        let mut response = stream.finish().await?;
        span.record_token_usage(&response.usage);
        let raw = std::mem::take(&mut response.raw);
        let (usage, identity) = (response.usage, response.identity());
        let call =
            run.record_streamed_completion_call(usage, identity, response.finish_reason(), raw)?;
        Ok((self.response.insert(response), call))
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
