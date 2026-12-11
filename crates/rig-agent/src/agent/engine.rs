//! Shared agent drive loop, tool dispatch, and turn settlement. Unary and
//! streaming [`TurnSource`] implementations supply model responses; the engine
//! applies lifecycle policy and advances the sans-I/O [`AgentRun`].

use std::collections::{BTreeMap, VecDeque};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use futures::{
    Stream, StreamExt,
    channel::{mpsc, oneshot},
    future::{self, Either},
    stream,
};
use tracing::{Instrument, span::Id};

use rig_core::error::ProviderError;
use rig_core::{
    completion::{CompletionRequest, ModelRef},
    effect::{Answered, EffectKind, Family, ToolCallRequest},
    error::{ErrorKind, ErrorReport},
    message::{
        self, AssistantContent, Message, ToolCall, ToolFunction, ToolName, ToolResultContent,
    },
    telemetry::SpanCombinator,
    tool::Touches,
    wasm_compat::{WasmBoxedFuture, WasmCompatSend},
};

use super::{
    ModelHandle,
    completion::{PreparedCompletionRequest, build_prepared_completion_request},
    hook::{
        AgentHook, CompletionCallAction, CompletionCallEvent, HookContext, HookStack,
        InvalidToolCallAction, InvalidToolCallContext, ModelSelection, ModelSelectionAction,
        ModelTurnAction, ModelTurnFinished, ObservationAction, OutcomeAction, ReasoningDelta,
        RunSettled, RunStart, RunStartAction, SettledOutcome, StepEventKind, TextDelta,
        ToolCallDelta,
    },
    runner::AgentRunner,
    telemetry::{build_chat_span, new_execute_tool_span},
};
use crate::run::{
    AgentRun, AgentRunStep, ExecCall, MalformedCall, ModelTurn, ModelTurnOutcome, PendingToolCall,
    ToolAnswer, UnhandledInvalidToolCall,
    response::{CompletionCall, PromptResponse, finalize_output_tool_choice},
    streamed::{StreamedResolution, StreamedTurnAssembler, StreamedTurnEvent},
};
use crate::{
    completion::PromptError,
    streaming::{Item, Part, StreamEvent},
    tool::{ToolCatalog, ToolResult},
};
use dispatch::{CompletionScope, DispatchScope};
use projection::{ProjectedItems, committed_stream_items};

mod dispatch;
mod projection;

/// What a model turn surfaces directly. It has no tool variants: tool items
/// reach the stream only as [`ProjectedItems`] of committed history.
pub(crate) enum Surfaced {
    /// See [`MultiTurnStreamItem::StreamAssistantItem`](crate::agent::MultiTurnStreamItem::StreamAssistantItem).
    Provider(Item<StreamEvent>),
    /// See [`MultiTurnStreamItem::CompletionCall`](crate::agent::MultiTurnStreamItem::CompletionCall).
    CompletionCall(CompletionCall),
    /// See [`MultiTurnStreamItem::ModelTurnRetried`](crate::agent::MultiTurnStreamItem::ModelTurnRetried).
    ModelTurnRetried { turn: usize },
    /// See [`MultiTurnStreamItem::FinalResponse`](crate::agent::MultiTurnStreamItem::FinalResponse).
    Final(PromptResponse),
}

/// Engine output: stream items for forwarding (no bare tool item: only
/// [`committed_stream_items`] builds [`ProjectedItems`]), what a tool call
/// reports while its batch runs, or the terminal response.
pub(crate) enum DriveItem {
    /// A non-tool item, including the streaming surface's final response.
    Surfaced(Surfaced),
    /// A call's live start or output item, before its batch commits.
    Live(LiveTool),
    /// The tool items of what the run committed since the last projection.
    Projected(ProjectedItems),
    /// The run finished: the response the blocking fold returns.
    Done(PromptResponse),
}

/// Medium-specific model turns, span chaining, and final-item
/// construction. Driving both mediums through one enum lets [`drive_agent`]
/// yield streamed deltas directly without a nested `async_stream` generator.
pub(crate) enum TurnSource {
    Unary(UnaryTurnSource),
    Streaming(StreamingTurnSource),
}

impl TurnSource {
    fn streams(&self) -> bool {
        matches!(self, Self::Streaming(_))
    }

    fn chain_span(&self, span: tracing::Span) -> tracing::Span {
        match self {
            Self::Unary(source) => source.chain_span(span),
            Self::Streaming(_) => span,
        }
    }

    fn finish(&mut self, response: PromptResponse) -> DriveItem {
        match self {
            Self::Unary(_) => DriveItem::Done(response),
            Self::Streaming(source) => source.finish(response),
        }
    }
}

pub(crate) fn store_error_usage(runner: &AgentRunner, run: &AgentRun) {
    if let Some(usage) = &runner.error_usage {
        *crate::lock(usage) = run.usage();
    }
}

/// Drive `runner`'s run with `source` under an agent span opened now in
/// `ambient`. Yields stream items and a terminal response, or settles and
/// yields an error. Only an agent span the run created receives run-level
/// telemetry, so a caller's span is never polluted.
pub(crate) fn drive_agent(
    runner: AgentRunner,
    mut source: TurnSource,
    ambient: tracing::Span,
) -> impl Stream<Item = Result<DriveItem, PromptError>> {
    let (agent_span, created_agent_span) = runner.open_agent_span(ambient);
    let hook_ctx = runner.hook_context(source.streams());
    let mut run = runner.build_run();
    let driver_span = agent_span.clone();
    let driver = async_stream::stream! {
        // Hooks must see resumed entries from their first invocation.
        hook_ctx.seed_entries(run.entries());
        // Step-boundary flushing includes hook state in serialization; settlement
        // appends occur after the final flush and remain local.
        macro_rules! flush_entries {
            () => {
                for entry in hook_ctx.drain_pending_entries() {
                    run.append_entry(entry);
                }
            };
        }
        // Every failed exit records usage and settles before yielding the
        // error, because consumers need not poll again, then leaves by `exit`.
        macro_rules! fail {
            ($err:expr, $($exit:tt)+) => {{
                let err: PromptError = $err;
                store_error_usage(&runner, &run);
                let reason = err.to_string();
                settle_run(&runner, &hook_ctx, &run, SettledOutcome::Error(&reason)).await;
                yield Err(err);
                $($exit)+;
            }};
        }
        // Set only after a model turn commits successfully and consumed by its
        // immediately following CallTools step. This keeps the sans-IO run state
        // serializable while pinning execution to the definitions sent that turn.
        let mut pending_tool_snapshot: Option<Arc<ToolCatalog>> = None;
        // Restore routing history so resumed hooks see the last issued model.
        let mut previous_model: Option<ModelRef> = run.previous_model().cloned();
        // Tool items stream only as the projection of what the run committed
        // past `cursor`, which starts at `projection_start`. `executed` holds
        // the settled batch's slots in commit order; both surfaces check it.
        let mut cursor = run.projection_start();
        let mut executed: Vec<Option<ToolCall>> = Vec::new();
        macro_rules! project {
            ($label:lifetime) => {{
                let committed = run.messages().get(cursor..).unwrap_or_default();
                match committed_stream_items(committed, &std::mem::take(&mut executed)) {
                    Ok(items) => yield Ok(DriveItem::Projected(items)),
                    Err(at) => fail!(run.cancel_error(format!(
                        "agent run driver protocol violation: tool batch \
                         does not line up with its committed results at {at}"
                    )), break $label),
                }
                cursor = run.messages().len();
            }};
        }

        // The conversation a memory store keeps: a fresh run goes on from it,
        // a resumed one carries its own history; both are saved to it once done.
        let mut memory = None;
        if let Some((store, log)) = runner.memory_log() {
            match store.load(&log).await {
                Ok(conversation) => {
                    if matches!(runner.origin, super::runner::RunOrigin::Prompt(_)) {
                        run = run.with_history(conversation.messages().iter().cloned());
                    }
                    memory = Some((store, log, conversation));
                }
                Err(error) => fail!(PromptError::Memory { error, response: None }, return),
            }
        }

        if runner.config.hooks.observes(StepEventKind::RunStart) {
            let action = match run.initial_prompt() {
                Some(prompt) => {
                    runner
                        .config
                        .hooks
                        .on_run_start(
                            &hook_ctx,
                            RunStart {
                                prompt,
                                history: run.input_chat_history(),
                            },
                        )
                        .await
                }
                // A run resumed past its first model call has no pending
                // initial prompt to steer.
                None => RunStartAction::Continue,
            };
            let early_stop = match action {
                RunStartAction::Continue => None,
                RunStartAction::Rewrite(prompt) => run
                    .rewrite_initial_prompt(prompt)
                    .err(),
                RunStartAction::Stop(reason) => {
                    Some(run.cancel_error(reason))
                }
            };
            if let Some(err) = early_stop {
                fail!(err, return);
            }
        }

        let mut turn_retries_used: u32 = 0;

        'outer: loop {
            flush_entries!();
            // A failed step is not projected: a failed turn may have committed
            // calls it never answers, and the error carries that history.
            let step = match run.next_step() {
                Ok(step) => step,
                Err(err) => fail!(err, break 'outer),
            };
            project!('outer);

            match step {
                AgentRunStep::CallModel { prompt, history, turn } => {
                    drop(pending_tool_snapshot.take());
                    if runner.config.max_turns() > 1 {
                        tracing::info!("Current conversation Turns: {}/{}", turn, runner.config.max_turns());
                    }
                    hook_ctx.set_turn(turn);

                    // Selection must see merged request patches and must not run after a stop.
                    let completion_call = CompletionCallEvent { prompt: &prompt, history: &history, turn };
                    let request_patch = match runner.config.hooks.on_completion_call(&hook_ctx, completion_call).await {
                        CompletionCallAction::Stop(reason) => {
                            fail!(run.cancel_error(reason), break 'outer)
                        }
                        CompletionCallAction::Patch(patch) => Some(patch),
                        CompletionCallAction::Continue => None,
                    };

                    // Preparation and execution must use the same selected model's capabilities.
                    let default_label = runner.config.model_label();
                    let selected_label = match runner.config.hooks.on_model_select(
                        &hook_ctx,
                        ModelSelection {
                            prompt: &prompt,
                            history: &history,
                            request_patch: request_patch.as_ref(),
                            previous_model: previous_model.as_ref(),
                            default_model: &default_label,
                            selected_model: &default_label,
                        },
                    ) {
                        ModelSelectionAction::Continue => default_label.clone(),
                        ModelSelectionAction::Select(model) => model,
                        ModelSelectionAction::Stop(reason) => {
                            fail!(run.cancel_error(reason), break 'outer)
                        }
                    };
                    // Bind the typed view now: an unregistered label is a
                    // wiring error, surfaced before any request is built.
                    let selected_model = if selected_label == default_label {
                        runner.config.model_handle()
                    } else {
                        runner.config.model_by_ref(&selected_label)
                    };
                    let selected_model: ModelHandle = match selected_model {
                        Ok(model) => model,
                        Err(report) => fail!(PromptError::Report(report), break 'outer),
                    };

                    // Telemetry uses the effective preamble before output-mode augmentation.
                    let effective_preamble = request_patch
                        .as_ref()
                        .and_then(|o| o.preamble.as_deref())
                        .or(runner.config.spec.preamble.as_deref());

                    let chat_span =
                        source.chain_span(build_chat_span!(runner, effective_preamble));

                    // Pin output mode across registry changes between turns.
                    let committed_output_tool = run.output_tool_name().map(str::to_owned);
                    let (request, prepared) = match build_prepared_completion_request(
                        &runner,
                        &hook_ctx,
                        &selected_model,
                        prompt,
                        &history,
                        committed_output_tool.as_deref(),
                        request_patch.as_ref(),
                    )
                    .await
                    {
                        Ok(prepared) => prepared,
                        Err(err) => fail!(PromptError::from(err), break 'outer),
                    };
                    let turn_tool_snapshot = prepared.tool_snapshot.clone();
                    // What this request advertises becomes run data, so a
                    // resumed run or another driver can re-pair the calls
                    // that come back with the tools that were offered.
                    run.advertise_tools(turn, request.tools.clone());
                    // The agent records the input itself, so the request the
                    // provider sees carries the telemetry flag off.
                    if runner.config.record_telemetry_content {
                        let input_messages = request.messages_for_telemetry();
                        rig_core::telemetry::record_model_input(&chat_span, &input_messages, true);
                    }

                    // Only issued attempts advance routing history, including provider errors.
                    run.set_previous_model(selected_label.clone());
                    previous_model = Some(selected_label);

                    let observe_outcome = runner.config.hooks.observes(
                        StepEventKind::for_family(rig_core::effect::EffectFamily::Completion),
                    );
                    let turn_error = match &mut source {
                        TurnSource::Unary(unary) => {
                            let mut scope = match CompletionScope::<UnaryTurnSource>::open(
                                &runner,
                                &hook_ctx,
                                &run,
                                request,
                                prepared.policy.output_tool(),
                                &chat_span,
                                false,
                            )
                            .await
                            {
                                Ok(scope) => scope,
                                Err(err) => fail!(err, break 'outer),
                            };
                            let err = unary
                                .run_model_turn(
                                    &runner,
                                    &hook_ctx,
                                    &mut run,
                                    prepared,
                                    chat_span,
                                    &mut scope,
                                )
                                .await
                                .err();
                            scope.fire(&runner, &hook_ctx, err.as_ref()).await;
                            err
                        }
                        TurnSource::Streaming(streaming) => {
                            let mut scope = match CompletionScope::<StreamingTurnSource>::open(
                                &runner,
                                &hook_ctx,
                                &run,
                                request,
                                prepared.policy.output_tool(),
                                &chat_span,
                                true,
                            )
                            .await
                            {
                                Ok(scope) => scope,
                                Err(err) => fail!(err, break 'outer),
                            };
                            let attempt_max_tokens = prepared.max_tokens;
                            let mut turn_err: Option<PromptError> = None;
                            'stream_turn: {
                                let mut stream = match chat_span
                                    .in_scope(|| scope.dispatch_stream(&runner, &prepared.model))
                                {
                                    Ok(stream) => stream,
                                    Err(err) => {
                                        turn_err = Some(err);
                                        break 'stream_turn;
                                    }
                                };
                                let mut assembler = StreamedTurnAssembler::new(prepared.policy);
                                let mut deltas = DeltaObserver {
                                    hooks: &runner.config.hooks,
                                    ctx: &hook_ctx,
                                    observes_text: streaming.observes_text_delta,
                                    observes_reasoning: streaming.observes_reasoning_delta,
                                    observes_tool_call: streaming.observes_tool_call_delta,
                                    text: String::new(),
                                    reasoning: BTreeMap::new(),
                                    arguments: BTreeMap::new(),
                                };
                                let mut turn_recovered = false;
                                let mut held: BTreeMap<Part, Vec<StreamEvent>> = BTreeMap::new();
                                let mut ahead = VecDeque::new();
                                while let Some(item) = match ahead.pop_front() {
                                    Some(item) => item,
                                    None => stream.next().await,
                                } {
                                    let item = match item {
                                        Ok(item) => item,
                                        Err(err) => {
                                            turn_err = Some(err.into());
                                            break 'stream_turn;
                                        }
                                    };
                                    let mut next = match assembler.ingest(&item) {
                                        Ok(event) => Some(event),
                                        Err(err) => {
                                            turn_err = Some(err.into());
                                            break 'stream_turn;
                                        }
                                    };
                                    let mut item_slot = Some(item);
                                    while let Some(event) = next.take() {
                                        match event {
                                            StreamedTurnEvent::EmitIngested
                                            | StreamedTurnEvent::EmitToolCallDelta => {
                                                if deltas.any_observed()
                                                    && let Some(Item::Event(event)) =
                                                        item_slot.as_ref()
                                                    && let Some(reason) = deltas
                                                        .observe(event, |index| {
                                                            assembler.streaming_tool_name(index)
                                                        })
                                                        .await
                                                {
                                                    drop(stream);
                                                    turn_err = Some(run.cancel_error(reason));
                                                    break 'stream_turn;
                                                }
                                                if let Some(item) = item_slot.take() {
                                                    if is_forwarded_answer_text(&item) {
                                                        run.record_answer_forwarded();
                                                    }
                                                    yield Ok(DriveItem::Surfaced(
                                                        Surfaced::Provider(item),
                                                    ));
                                                }
                                            }
                                            StreamedTurnEvent::HoldToolCall => {
                                                if let Some(Item::Event(event)) = item_slot.take()
                                                {
                                                    held.entry(event.part())
                                                        .or_default()
                                                        .push(event);
                                                }
                                            }
                                            StreamedTurnEvent::EmitToolCall { call } => {
                                                let end = match item_slot.take() {
                                                    Some(Item::Event(StreamEvent::End {
                                                        part,
                                                        ..
                                                    })) => Some(part),
                                                    _ => None,
                                                };
                                                let replay = end
                                                    .and_then(|part| held.remove(&part))
                                                    .unwrap_or_default();
                                                if let Some(part) = end {
                                                    deltas.arguments.remove(&part.index());
                                                }
                                                for mut event in replay {
                                                    if let StreamEvent::Start { name, .. } =
                                                        &mut event
                                                    {
                                                        *name = Some(call.function.name.clone());
                                                    }
                                                    if deltas.any_observed()
                                                        && let Some(reason) = deltas
                                                            .observe(&event, |_| {
                                                                Some(&call.function.name)
                                                            })
                                                            .await
                                                    {
                                                        drop(stream);
                                                        turn_err = Some(run.cancel_error(reason));
                                                        break 'stream_turn;
                                                    }
                                                    yield Ok(DriveItem::Surfaced(
                                                        Surfaced::Provider(Item::Event(event)),
                                                    ));
                                                }
                                                if let Some(part) = end {
                                                    yield Ok(DriveItem::Surfaced(
                                                        Surfaced::Provider(Item::Event(
                                                            StreamEvent::End {
                                                                part,
                                                                content:
                                                                    AssistantContent::ToolCall(
                                                                        call,
                                                                    ),
                                                            },
                                                        )),
                                                    ));
                                                }
                                            }
                                            StreamedTurnEvent::InvalidToolCall(invalid) => {
                                                while !matches!(ahead.back(), Some(None)) {
                                                    match futures::FutureExt::now_or_never(
                                                        stream.next(),
                                                    ) {
                                                        Some(item) => ahead.push_back(item),
                                                        None => break,
                                                    }
                                                }
                                                let cut = matches!(ahead.back(), Some(None))
                                                    && stream
                                                        .partial()
                                                        .cut_off_calls()
                                                        .any(|cut| cut.id == invalid.tool_call.id);
                                                if cut {
                                                    next = assembler.keep_pending_cut_off();
                                                    continue;
                                                }
                                                let rejected = match item_slot.as_ref() {
                                                    Some(Item::Event(event)) => Some(event.part()),
                                                    _ => None,
                                                };
                                                let partial =
                                                    assembler.partial_turn(&stream.partial());
                                                let hook_action = if streaming.has_hooks {
                                                    let context = run
                                                        .streamed_invalid_tool_call_context(
                                                            &partial, &invalid,
                                                        );
                                                    runner
                                                        .config
                                                        .hooks
                                                        .on_invalid_tool_call(&hook_ctx, &context)
                                                        .await
                                                } else {
                                                    None
                                                };
                                                let action = hook_action.or_else(|| {
                                                    match run.unhandled_invalid_tool_call() {
                                                        UnhandledInvalidToolCall::Fail => {
                                                            Some(InvalidToolCallAction::fail())
                                                        }
                                                        UnhandledInvalidToolCall::Ignore => None,
                                                    }
                                                });
                                                let resolution = match match action {
                                                    Some(action) => run
                                                        .resolve_streamed_invalid_tool_call(
                                                            &partial, &invalid, action,
                                                        ),
                                                    None => run.ignore_streamed_invalid_tool_call(),
                                                } {
                                                    Ok(res) => res,
                                                    Err(err) => {
                                                        turn_err = Some(err);
                                                        break 'stream_turn;
                                                    }
                                                };
                                                match resolution {
                                                    StreamedResolution::Ignored => {
                                                        assembler
                                                            .resolve_pending_invalid(&resolution);
                                                        if let Some(part) = rejected {
                                                            held.remove(&part);
                                                        }
                                                        item_slot = None;
                                                    }
                                                    StreamedResolution::Repaired { .. } => {
                                                        turn_recovered = true;
                                                        next = assembler
                                                            .resolve_pending_invalid(&resolution);
                                                    }
                                                    StreamedResolution::TurnAbandoned => {
                                                        assembler
                                                            .resolve_pending_invalid(&resolution);
                                                        held.clear();
                                                        match scope
                                                            .finish_stream(
                                                                stream,
                                                                &mut run,
                                                                &chat_span,
                                                                observe_outcome,
                                                            )
                                                            .await
                                                        {
                                                            Ok((_, call)) => {
                                                                yield Ok(DriveItem::Surfaced(
                                                                    Surfaced::CompletionCall(call),
                                                                ));
                                                            }
                                                            Err(err) => turn_err = Some(err),
                                                        }
                                                        break 'stream_turn;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                let (response, call) = match scope
                                    .finish_stream(stream, &mut run, &chat_span, observe_outcome)
                                    .await
                                {
                                    Ok(finished) => finished,
                                    Err(err) => {
                                        turn_err = Some(err);
                                        break 'stream_turn;
                                    }
                                };
                                yield Ok(DriveItem::Surfaced(Surfaced::CompletionCall(call)));

                                let streamed_turn = assembler.finish(response);
                                streaming.last_response_id =
                                    response.response_id().map(str::to_owned);
                                let mut final_turn_content = std::mem::replace(
                                    &mut response.choice,
                                    streamed_turn.choice.clone(),
                                );
                                if let Err(err) = run.streamed_turn(streamed_turn) {
                                    turn_err = Some(err);
                                    break 'stream_turn;
                                }
                                let settlement = match settle_model_turn(
                                    &runner,
                                    &hook_ctx,
                                    &mut run,
                                    &mut scope,
                                    attempt_max_tokens,
                                    turn_recovered,
                                )
                                .await
                                {
                                    Ok(settlement) => settlement,
                                    Err(err) => {
                                        turn_err = Some(err);
                                        break 'stream_turn;
                                    }
                                };
                                match settlement {
                                    ModelTurnDecision::Advance { replaced } => {
                                        if let Some(choice) = replaced {
                                            final_turn_content = choice;
                                        }
                                    }
                                    ModelTurnDecision::Retried => {
                                        yield Ok(DriveItem::Surfaced(
                                            Surfaced::ModelTurnRetried {
                                                turn: hook_ctx.turn(),
                                            },
                                        ));
                                        break 'stream_turn;
                                    }
                                    ModelTurnDecision::Terminate(reason) => {
                                        rig_core::telemetry::record_model_output(
                                            &chat_span,
                                            scope.choice(),
                                            streaming.record_telemetry_content,
                                        );
                                        turn_err = Some(run.cancel_error(reason));
                                        break 'stream_turn;
                                    }
                                }
                                rig_core::telemetry::record_model_output(
                                    &chat_span,
                                    scope.choice(),
                                    streaming.record_telemetry_content,
                                );
                                streaming.last_final_choice = final_turn_content;
                            }
                            scope.fire(&runner, &hook_ctx, turn_err.as_ref()).await;
                            turn_err
                        }
                    };
                    if let Some(err) = turn_error {
                        if let Some(policy) = &runner.config.turn_retry
                            && run.can_retry_turn()
                            && run.is_awaiting_unrecorded_model()
                            && turn_retries_used < policy.retries
                            && let Some(class) = retryable_turn_error_class(&err)
                            && policy.allows(class)
                        {
                            let wait = turn_retry_delay(policy, &err, turn_retries_used);
                            turn_retries_used = turn_retries_used.saturating_add(1);
                            if !wait.is_zero() {
                                rig_core::wasm_compat::sleep(wait).await;
                            }
                            continue 'outer;
                        }
                        fail!(err, break 'outer);
                    }
                    // An abandoned turn commits its call and the answers.
                    project!('outer);
                    pending_tool_snapshot = Some(turn_tool_snapshot);
                }
                AgentRunStep::CallTools { calls } => {
                    // Resume cannot restore registration leases; bind advertised names
                    // to this process's current implementations.
                    if pending_tool_snapshot.is_none()
                        && let Some(advertised) = run.advertised_tools()
                    {
                        let names: Vec<String> = advertised
                            .definitions
                            .iter()
                            .map(|definition| definition.name.to_string())
                            .collect();
                        pending_tool_snapshot = Some(Arc::new(
                            runner.tool_server_handle.snapshot_with_dynamic(&names),
                        ));
                    }
                    let Some(tool_snapshot) = pending_tool_snapshot.take() else {
                        fail!(PromptError::Provider(ProviderError::Response(
                            "agent requested tool execution without a prepared registry snapshot"
                                .to_string(),
                        )), break 'outer);
                    };
                    // Live items are reported only where something forwards them.
                    let (report, mut reports) = mpsc::unbounded();
                    let settled = {
                        let mut settle = drive_tool_calls(
                            &runner,
                            &hook_ctx,
                            &mut run,
                            calls,
                            tool_snapshot,
                            |span| source.chain_span(span),
                            source.streams().then_some(report),
                        );
                        loop {
                            match future::select(&mut settle, reports.next()).await {
                                Either::Left((settled, _)) => break settled,
                                Either::Right((Some((live, taken)), _)) => {
                                    yield Ok(DriveItem::Live(live));
                                    // The consumer took the item: the call goes on.
                                    let _ = taken.send(());
                                }
                                Either::Right((None, _)) => break settle.await,
                            }
                        }
                    };
                    match settled {
                        Ok(ran) => executed = ran,
                        Err(err) => fail!(err, break 'outer),
                    }
                    project!('outer);
                }
                AgentRunStep::Done(response) => {
                    flush_entries!();
                    if let Some((store, log, conversation)) = &mut memory {
                        conversation.extend(run.messages().iter().cloned());
                        if let Err(error) = store.save(log, conversation).await {
                            let response = Some(Box::new(response));
                            fail!(PromptError::Memory { error, response }, break 'outer);
                        }
                    }
                    tracing::info!(
                        turn = run.turn(),
                        max_turns = runner.config.max_turns(),
                        "Agent run finished"
                    );
                    if created_agent_span {
                        if runner.config.record_telemetry_content {
                            agent_span.record("gen_ai.completion", response.output());
                        }
                        agent_span.record_token_usage(&response.usage);
                    }
                    settle_run(&runner, &hook_ctx, &run, SettledOutcome::Response(&response)).await;
                    yield Ok(source.finish(response));
                    break 'outer;
                }
            }
        }
    };
    // Streams need tracing-futures' `Instrument`; futures here use tracing's.
    tracing_futures::Instrument::instrument(driver, driver_span)
}

/// Call `on_run_settled` with `outcome` and the messages `run` committed,
/// when a hook observes it.
async fn settle_run(
    runner: &AgentRunner,
    hook_ctx: &HookContext,
    run: &AgentRun,
    outcome: SettledOutcome<'_>,
) {
    let hooks = &runner.config.hooks;
    if hooks.observes(StepEventKind::RunSettled) {
        let messages = Some(run.messages());
        hooks
            .on_run_settled(hook_ctx, RunSettled { outcome, messages })
            .await;
    }
}

/// Execute a turn's tool calls **atomically per batch**, shared by both surfaces.
/// It streams nothing: the engine projects what it commits. It returns one
/// slot per committed result, in commit order, holding the effective call when
/// that body ran (a [`ToolExecutionCommitted`](crate::agent::MultiTurnStreamItem::ToolExecutionCommitted)).
///
/// - Every tool runs (sequentially at `tool_concurrency <= 1`, else
///   concurrently bounded by it), with outcomes collected. Ordered by
///   footprint, a call starts only once every earlier unsettled call of its
///   batch it conflicts with has settled. A malformed call
///   never runs: its invalid-call hook decides its answer.
/// - Once the batch drains, each settled call is answered into the run in
///   call order, so a stop cancels with the settled results kept (see below).
///   A run a host drove to a part-answered batch itself resumes here with only
///   the unanswered calls.
/// - On the first hook termination / fail-closed error the batch fails fast: no
///   new tool starts, not-yet-started concurrent siblings are dropped,
///   already-started ones are drained, and the deterministic lowest call-index
///   error is returned. A termination's history is
///   [`AgentRun::canonical_history`]: the settled results, every other call
///   closed by `pairing::close_pending`.
/// - Only if the whole batch settles successfully does the run commit the
///   results to history, in call order, with any results answered before
///   (a preresolved invalid-recovery result, or one a host already fed).
///
/// `chain_tool_span` lets the blocking surface chain spans into its linear
/// `follows_from` sequence.
/// With `live`, each call that is dispatched reports its start there before
/// its hooks and body run, then its accepted output items once its outcome
/// hooks ran, and waits until each report is taken.
pub(crate) fn drive_tool_calls<'a, F>(
    runner: &'a AgentRunner,
    hook_ctx: &'a HookContext,
    run: &'a mut AgentRun,
    calls: Vec<PendingToolCall>,
    tool_snapshot: Arc<ToolCatalog>,
    chain_tool_span: F,
    live: Option<LiveSender>,
) -> WasmBoxedFuture<'a, Result<Vec<Option<ToolCall>>, PromptError>>
where
    F: Fn(tracing::Span) -> tracing::Span + WasmCompatSend + 'a,
{
    Box::pin(async move {
        let call_count = calls.len();

        // A malformed call carries the invalid-call context its hook is
        // offered before the call is answered.
        let prepared: Vec<_> = calls
            .into_iter()
            .map(|call| {
                let call = match call {
                    PendingToolCall::Execute(call) => Ok(call),
                    PendingToolCall::Malformed(call) => {
                        let context = run.malformed_context(&call, hook_ctx.is_streaming());
                        Err((call, context))
                    }
                };
                (call, chain_tool_span(new_execute_tool_span()))
            })
            .collect();

        // Answers are collected in call order and nothing is committed until
        // the whole batch settles. After the first termination or fail-closed
        // error no new tool starts and started ones are drained. An `answer_all`
        // refusal returns first, else the lowest call-index error wins.
        let mut collected: Vec<Option<(ToolAnswer, Option<ToolCall>)>> =
            (0..call_count).map(|_| None).collect();
        let mut first_error: Option<(usize, ErrorReport)> = None;
        let tool_body_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));

        {
            // Bounded by `tool_concurrency` (`0`/`1` poll strictly in call
            // order, giving sequential fail-fast). A shared `terminating`
            // flag makes a not-yet-started sibling skip (its side effect never
            // runs) once any sibling terminates, while in-flight siblings are
            // drained so the lowest call-index terminator wins and no task is left
            // detached.
            let terminating = Arc::new(std::sync::atomic::AtomicBool::new(false));
            // Ordered by footprint, each call that runs a tool has one.
            let footprints: Vec<Option<Touches>> = prepared
                .iter()
                .map(|(call, _)| match call {
                    Ok(call) if runner.ordered => Some(footprint(&tool_snapshot, call.tool_call())),
                    _ => None,
                })
                .collect();
            let mut queued: Vec<_> = prepared.into_iter().map(Some).collect();
            let mut settled = vec![false; call_count];
            let start = |index: usize,
                         (call, span): (
                Result<ExecCall, (MalformedCall, InvalidToolCallContext)>,
                tracing::Span,
            )| {
                let tool_snapshot = &tool_snapshot;
                let terminating = terminating.clone();
                let live = live.clone();
                let tool_body_ran = tool_body_ran.clone();
                async move {
                    // `None` marks a dropped (never-started) sibling.
                    if terminating.load(std::sync::atomic::Ordering::SeqCst) {
                        return (index, None);
                    }
                    let outcome = match call {
                        Ok(call) => {
                            let tool_call = call.tool_call();
                            if let Some(live) = &live {
                                report(live, LiveTool::Started(tool_call.clone())).await;
                            }
                            let outcome = run_single_tool(
                                runner,
                                hook_ctx,
                                tool_snapshot,
                                tool_call,
                                Some(&tool_body_ran),
                            )
                            .await;
                            if let (Some(live), Ok(outcome)) = (&live, &outcome) {
                                for item in output_items(tool_call.answer(&outcome.result)) {
                                    report(live, item).await;
                                }
                            }
                            outcome.map(|outcome| (call.answer(outcome.result), outcome.executed))
                        }
                        Err((call, context)) => {
                            let action = runner
                                .config
                                .hooks
                                .on_invalid_tool_call(hook_ctx, &context)
                                .await;
                            Ok((call.answer(action), None))
                        }
                    };
                    (index, Some(outcome))
                }
                .instrument(span)
            };
            let mut running = stream::FuturesUnordered::new();
            loop {
                // Start, in call order, each queued call that waits for no
                // unsettled call before it, while a slot is free.
                for index in 0..call_count {
                    if running.len() >= runner.concurrency.max(1) {
                        break;
                    }
                    if waits(&footprints, &settled, index) {
                        continue;
                    }
                    if let Some(call) = queued.get_mut(index).and_then(Option::take) {
                        running.push(start(index, call));
                    }
                }
                let Some((index, outcome)) = running.next().await else {
                    break;
                };
                if let Some(slot) = settled.get_mut(index) {
                    *slot = true;
                }
                // A dropped sibling records nothing.
                let Some(result) = outcome else { continue };
                match result {
                    Ok(answered) => {
                        // An answer that ends the run fails the batch when applied.
                        if answered.0.ends_run() {
                            terminating.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        if let Some(slot) = collected.get_mut(index) {
                            *slot = Some(answered);
                        }
                    }
                    Err(err) => {
                        // Fail-fast: stop starting new siblings; keep draining
                        // in-flight ones so the lowest call-index terminator wins.
                        terminating.store(true, std::sync::atomic::Ordering::SeqCst);
                        if first_error.as_ref().is_none_or(|(i, _)| index < *i) {
                            first_error = Some((index, err));
                        }
                    }
                }
            }
        }

        // Answer the settled calls into the run, so a stop still cancels with
        // them kept. The run applies a run-ending answer after the rest, and
        // one after the lowest error is never applied.
        let mut answers = Vec::with_capacity(call_count);
        let mut ran = Vec::with_capacity(call_count);
        for (index, slot) in collected.into_iter().enumerate() {
            let Some((answer, executed)) = slot else {
                continue;
            };
            if answer.ends_run() && first_error.as_ref().is_some_and(|(i, _)| *i < index) {
                continue;
            }
            ran.push((answer.index, executed));
            answers.push(answer);
        }
        if tool_body_ran.load(std::sync::atomic::Ordering::SeqCst) {
            run.record_tool_executed();
        }
        run.answer_all(answers)?;

        // On termination return only the deterministic error; a stop keeps history.
        if let Some((_, report)) = first_error {
            return Err(match report.kind {
                ErrorKind::Cancelled => run.cancel_error(report.message),
                _ => PromptError::Report(report),
            });
        }

        // The batch is committed as one user message holding a result per
        // call, in call order: a call answered here holds its effective call
        // when its body ran, and any other slot (answered before) holds none.
        let committed = match run.messages().last().map(|message| &**message) {
            Some(Message::User { content }) => content.len(),
            _ => 0,
        };
        let mut executed: Vec<Option<ToolCall>> = vec![None; committed];
        for (index, call) in ran {
            if let Some(slot) = executed.get_mut(index) {
                *slot = call;
            }
        }
        Ok(executed)
    })
}

/// What a call reports while its batch runs.
pub(crate) enum LiveTool {
    /// See [`MultiTurnStreamItem::ToolExecutionStarted`](crate::agent::MultiTurnStreamItem::ToolExecutionStarted).
    Started(ToolCall),
    /// See [`MultiTurnStreamItem::ToolResultItem`](crate::agent::MultiTurnStreamItem::ToolResultItem).
    Output {
        tool_result: message::ToolResult,
        index: usize,
        count: usize,
    },
}

/// Where [`drive_tool_calls`] reports what its calls do live: the report,
/// and the signal that it was taken.
pub(crate) type LiveSender = mpsc::UnboundedSender<(LiveTool, oneshot::Sender<()>)>;

/// Report `live` and wait until the report is taken. A report nobody
/// receives holds nothing back.
async fn report(sender: &LiveSender, live: LiveTool) {
    let (taken, wait) = oneshot::channel();
    if sender.unbounded_send((live, taken)).is_ok() {
        let _ = wait.await;
    }
}

/// The output items of `result`: one per element when its content is exactly
/// one JSON array, else one holding all its content.
fn output_items(result: message::ToolResult) -> Vec<LiveTool> {
    let message::ToolResult {
        call,
        name,
        content,
        is_error,
    } = result;
    let items: Vec<Vec<ToolResultContent>> = match <[ToolResultContent; 1]>::try_from(content) {
        Ok(
            [
                ToolResultContent::Json {
                    value: serde_json::Value::Array(elements),
                },
            ],
        ) => elements
            .into_iter()
            .map(|value| vec![ToolResultContent::Json { value }])
            .collect(),
        Ok(one) => vec![Vec::from(one)],
        Err(content) => vec![content],
    };
    let count = items.len();
    items
        .into_iter()
        .enumerate()
        .map(|(index, content)| LiveTool::Output {
            tool_result: message::ToolResult {
                call: call.clone(),
                name: name.clone(),
                content,
                is_error,
            },
            index,
            count,
        })
        .collect()
}

/// Whether call `index` waits for an earlier unsettled call of its batch,
/// started or not, that it conflicts with. A call without a footprint waits
/// for nothing and holds nothing back.
fn waits(footprints: &[Option<Touches>], settled: &[bool], index: usize) -> bool {
    let earlier = footprints
        .iter()
        .zip(settled)
        .take(index)
        .filter(|(_, settled)| !**settled)
        .filter_map(|(footprint, _)| footprint.as_ref());
    footprints
        .get(index)
        .and_then(Option::as_ref)
        .is_some_and(|footprint| footprint.must_wait(earlier))
}

/// What `call` may read and change: what its tool says of the arguments the
/// model sent, else anything ([`Touches::default`]), with `.` and `..`
/// folded away.
fn footprint(catalog: &ToolCatalog, call: &ToolCall) -> Touches {
    catalog
        .get(call.function.name.as_str())
        .and_then(|tool| tool.handler().footprint(&EffectKind::from(call)))
        .unwrap_or_default()
        .normalized()
}

/// [`TurnSource`] for the streaming surface: each turn opens a provider stream,
/// drives a [`StreamedTurnAssembler`], and yields assistant/tool deltas.
pub(crate) struct StreamingTurnSource {
    /// The raw provider choice of the most recent turn; the final response
    /// surfaces it as-is, even when canonical reordering was recorded in history.
    last_final_choice: Vec<AssistantContent>,
    last_response_id: Option<String>,
    /// Resolved agent name, kept only for the empty-turn diagnostic warning.
    agent_name: String,
    /// Whether sensitive prompt and completion content may be recorded.
    record_telemetry_content: bool,
    /// Hot-path interest gates, computed once: skip building/dispatching the
    /// high-frequency delta events when no hook observes them.
    observes_text_delta: bool,
    observes_reasoning_delta: bool,
    observes_tool_call_delta: bool,
    /// Whether any hook is present. Gates building the history-cloning
    /// invalid-tool diagnostic context.
    has_hooks: bool,
}

/// Aggregated delta buffers and hook dispatch for one streamed model turn.
struct DeltaObserver<'a> {
    hooks: &'a HookStack,
    ctx: &'a HookContext,
    observes_text: bool,
    observes_reasoning: bool,
    observes_tool_call: bool,
    text: String,
    reasoning: BTreeMap<usize, String>,
    arguments: BTreeMap<usize, String>,
}

impl DeltaObserver<'_> {
    fn any_observed(&self) -> bool {
        self.observes_text || self.observes_reasoning || self.observes_tool_call
    }

    /// Observe one streamed delta through its matching hook, appending to its
    /// aggregated buffer first. Returns the stop reason when a hook cancels.
    async fn observe<'b>(
        &mut self,
        event: &StreamEvent,
        tool_name: impl FnOnce(usize) -> Option<&'b ToolName>,
    ) -> Option<String> {
        let action = match event {
            StreamEvent::Text { text: delta, .. } if self.observes_text => {
                self.text.push_str(delta);
                let event = TextDelta {
                    delta,
                    aggregated: &self.text,
                };
                self.hooks.on_text_delta(self.ctx, event).await
            }
            StreamEvent::Reasoning { part, text: delta } if self.observes_reasoning => {
                let aggregated = self.reasoning.entry(part.index()).or_default();
                aggregated.push_str(delta);
                let event = ReasoningDelta {
                    part: *part,
                    delta,
                    aggregated,
                };
                self.hooks.on_reasoning_delta(self.ctx, event).await
            }
            StreamEvent::Arguments { part, json } if self.observes_tool_call => {
                let aggregated = self.arguments.entry(part.index()).or_default();
                aggregated.push_str(json);
                let tool_name = tool_name(part.index())
                    .map(ToolName::as_str)
                    .unwrap_or_default();
                let event = ToolCallDelta {
                    part: *part,
                    tool_name,
                    delta: json,
                    aggregated,
                };
                self.hooks.on_tool_call_delta(self.ctx, event).await
            }
            _ => return None,
        };
        observe_action(action)
    }
}

impl StreamingTurnSource {
    pub(crate) fn new(
        hooks: &HookStack,
        agent_name: String,
        record_telemetry_content: bool,
    ) -> Self {
        Self {
            // Nothing has streamed yet, so the last final choice is nothing.
            last_final_choice: Vec::new(),
            last_response_id: None,
            agent_name,
            record_telemetry_content,
            observes_text_delta: hooks.observes(StepEventKind::TextDelta),
            observes_reasoning_delta: hooks.observes(StepEventKind::ReasoningDelta),
            observes_tool_call_delta: hooks.observes(StepEventKind::ToolCallDelta),
            has_hooks: !hooks.is_empty(),
        }
    }
}

impl StreamingTurnSource {
    fn finish(&mut self, mut response: PromptResponse) -> DriveItem {
        // In tool output mode, when the finishing turn made the output-tool call,
        // surface the run's structured output as the final content.
        let final_choice = finalize_output_tool_choice(&self.last_final_choice, &response.output())
            .unwrap_or_else(|| {
                if self.last_final_choice.iter().all(AssistantContent::is_blank) {
                    tracing::warn!(
                        agent_name = self.agent_name.as_str(),
                        response_id = ?self.last_response_id,
                        "Streaming turn completed without assistant text; final response will be empty"
                    );
                }
                std::mem::take(&mut self.last_final_choice)
            });
        response.content = final_choice;
        DriveItem::Surfaced(Surfaced::Final(response.with_output_tool_calls(0)))
    }
}

/// Convert an observe-only action into an optional stop reason.
pub(crate) fn observe_action(action: ObservationAction) -> Option<String> {
    match action {
        ObservationAction::Continue => None,
        ObservationAction::Stop(reason) => Some(reason),
    }
}

/// Resolved outcome of the shared, medium-neutral model-turn hook.
pub(crate) enum ModelTurnDecision {
    /// Accept the turn and advance normally. Carries the content a hook
    /// replaced the turn with, when one did. The streaming surface's final item
    /// follows it.
    Advance {
        replaced: Option<Vec<AssistantContent>>,
    },
    /// The turn was rejected and the run is ready to issue another model call.
    Retried,
    /// Stop the run with the supplied reason.
    Terminate(String),
}

/// Settle a parked model turn: close the completion `scope` with
/// [`AgentHook::on_outcome`] (a replacement lands on the parked turn, a
/// `Cancelled` replacement terminates), then
/// [`AgentHook::on_model_turn_finished`] and apply its action to the sans-IO
/// run. Both media close an accepted turn in this slot, after the run
/// validated the answer's tool calls and while the turn can still be
/// replaced. A `recovered` turn fires neither hook and advances; the engine
/// closes its scope, observe-only, as it does for every attempt that ends
/// unsettled. Both drivers call this once per accepted attempt, so retry
/// history, tool-turn rejection, and state transitions cannot diverge by
/// medium. `scope` holds this attempt's response with the choice the hooks
/// see, and `max_tokens` the cap it was prepared with. The callers own what
/// happens next: both record the accepted turn's telemetry, and the streaming
/// driver also keeps the content its final item surfaces.
pub(crate) async fn settle_model_turn<M>(
    runner: &AgentRunner,
    hook_ctx: &HookContext,
    run: &mut AgentRun,
    scope: &mut CompletionScope<M>,
    max_tokens: Option<u64>,
    recovered: bool,
) -> Result<ModelTurnDecision, PromptError> {
    if recovered {
        return Ok(ModelTurnDecision::Advance { replaced: None });
    }
    let (action, response) = scope.close(runner, hook_ctx).await?;
    let hooks = &runner.config.hooks;
    let mut replaced: Option<Vec<AssistantContent>> = None;
    match action {
        OutcomeAction::Proceed => {}
        OutcomeAction::Replace(Ok(Answered::Completion(replacement))) => {
            let replacement = Arc::unwrap_or_clone(replacement);
            run.replace_accepted_turn_choice(replacement.choice.clone())?;
            replaced = Some(replacement.choice);
        }
        OutcomeAction::Replace(Ok(other)) => {
            return Err(PromptError::Report(CompletionRequest::mismatch(&other)));
        }
        OutcomeAction::Replace(Err(report)) => {
            if report.kind == ErrorKind::Cancelled {
                return Ok(ModelTurnDecision::Terminate(report.message));
            }
            return Err(PromptError::Report(report));
        }
    }
    let identity = response.identity();
    let finish_reason = response.finish_reason();
    let content = replaced.as_ref().unwrap_or(&response.choice);
    let action = hooks
        .on_model_turn_finished(
            hook_ctx,
            ModelTurnFinished {
                turn: hook_ctx.turn(),
                content,
                usage: response.usage,
                identity: &identity,
                finish_reason: finish_reason.as_ref(),
                max_tokens,
                raw: &response.raw,
            },
        )
        .await;
    match action {
        ModelTurnAction::Continue => Ok(ModelTurnDecision::Advance { replaced }),
        ModelTurnAction::Retry(request) => {
            run.retry_model_turn(request)?;
            Ok(ModelTurnDecision::Retried)
        }
        ModelTurnAction::Stop(reason) => Ok(ModelTurnDecision::Terminate(reason)),
    }
}

/// Dispatch any effect through the agent's handlers at the dispatch boundary:
/// `on_dispatch` before (a same-family patch or a denial), the handler, then
/// `on_outcome` after (a replacement). The engine's retrieval effects go
/// through here; completions and tool calls have their own
/// entry points because their denials have run-level meaning.
pub(crate) async fn dispatch_effect(
    runner: &AgentRunner,
    ctx: &HookContext,
    key: &rig_core::effect::HandlerKey,
    kind: EffectKind,
) -> Result<Answered, ErrorReport> {
    let scope = DispatchScope::open(runner, ctx, kind, None)
        .await
        .map_err(|(_, report)| report)?;
    let kind = scope.kind().clone();
    let beside = crate::handlers::Beside::for_kind(&kind);
    let outcome = runner
        .config
        .handlers
        .serve(scope.id(), key.clone(), kind, beside)
        .await;
    match scope.close(runner, ctx, &outcome, None, None).await {
        OutcomeAction::Proceed => outcome,
        OutcomeAction::Replace(replaced) => replaced,
    }
}

/// Outcome of [`run_single_tool`]: the tool result plus whether the tool's
/// body ran (and the effective call) or the call was skipped or denied.
pub(crate) struct ToolCallOutcome {
    /// The tool result delivered to the model (a real output, a redacted
    /// replacement, or the reason it was skipped or denied).
    pub result: ToolResult,
    /// The effective call when the tool's body ran: the model's call with any
    /// [`DispatchAction::Patch`] hook rewrite applied, reported as
    /// [`ToolExecutionCommitted`](crate::agent::streaming::MultiTurnStreamItem::ToolExecutionCommitted).
    /// `None` when the call was skipped or denied before it ran.
    pub executed: Option<ToolCall>,
}

fn record_tool_result(span: &tracing::Span, result: &ToolResult) {
    span.record("gen_ai.tool.call.outcome", result.status_name());
    if let Some(error) = result.error() {
        span.record("gen_ai.tool.error.type", error.kind().as_str());
    }
}

/// [`TurnSource`] for the blocking surface: each turn issues a unary
/// `model.completion()` request and feeds the whole response into the machine.
/// Emits no intermediate items (the blocking surface folds the engine to its
/// final response), but keeps the blocking driver's linear `follows_from` span
/// chain across chat and tool spans.
#[derive(Default)]
pub(crate) struct UnaryTurnSource {
    /// Sequences chat and tool spans into a linear `follows_from` chain (the
    /// streaming surface parents the same tree but does not chain).
    ///
    /// Atomic rather than `Cell` despite being driven by a single sequential
    /// task: the engine passes `chain_span` as a closure into
    /// `drive_tool_calls`, whose returned `DriveStream` is `Send`. That closure
    /// borrows the source, so every `TurnSource` must be `Sync`, which
    /// `AtomicU64` provides and `Cell` does not.
    current_span_id: AtomicU64,
}

impl UnaryTurnSource {
    /// Chain `span` onto the previous step's span and record it as the new chain
    /// head, preserving the blocking driver's linear causal trace.
    fn chain_span(&self, span: tracing::Span) -> tracing::Span {
        let span = match self.current_span_id.load(Ordering::Relaxed) {
            0 => span,
            id => {
                span.follows_from(Id::from_u64(id));
                span
            }
        };
        if let Some(id) = span.id() {
            self.current_span_id.store(id.into_u64(), Ordering::Relaxed);
        }
        span
    }

    async fn run_model_turn(
        &mut self,
        runner: &AgentRunner,
        hook_ctx: &HookContext,
        run: &mut AgentRun,
        prepared: PreparedCompletionRequest,
        chat_span: tracing::Span,
        scope: &mut CompletionScope<Self>,
    ) -> Result<(), PromptError> {
        // Content telemetry for the accepted provider turn. Called at each
        // terminal site (stop, terminate, accept) rather than hoisted: a
        // retried turn must not record output for the discarded attempt.
        let record_accepted_turn = |run: &AgentRun| {
            if runner.config.record_telemetry_content
                && let Some(choice) = run.accepted_turn_choice()
            {
                rig_core::telemetry::record_model_output(&chat_span, &choice, true);
            }
        };

        // Bound before the builder is consumed: this is the cap this exact
        // attempt was prepared with, patches included, and it is what the
        // per-turn hook reports. Reading it later off the agent config would
        // silently drop a completion-call hook's patch.
        let attempt_max_tokens = prepared.max_tokens;

        let response = scope
            .dispatch_response(runner, &prepared.model)
            .instrument(chat_span.clone())
            .await?;
        let mut outcome = run.model_response(ModelTurn::from_policy(response, prepared.policy))?;

        loop {
            match outcome {
                ModelTurnOutcome::NeedsResolution(context) => {
                    let action = runner
                        .config
                        .hooks
                        .on_invalid_tool_call(hook_ctx, &context)
                        .await;
                    let resolution = match action {
                        Some(action) => run.resolve_invalid_tool_call(action),
                        None => run.resolve_unhandled_invalid_tool_call(),
                    };
                    outcome = resolution?;
                }
                ModelTurnOutcome::TurnRetried => break,
                ModelTurnOutcome::Continue {
                    response_hook_suppressed,
                } => {
                    let settlement = settle_model_turn(
                        runner,
                        hook_ctx,
                        run,
                        scope,
                        attempt_max_tokens,
                        response_hook_suppressed,
                    )
                    .await?;
                    match settlement {
                        ModelTurnDecision::Advance { .. } => {}
                        ModelTurnDecision::Retried => break,
                        ModelTurnDecision::Terminate(reason) => {
                            record_accepted_turn(run);
                            return Err(run.cancel_error(reason));
                        }
                    }
                    record_accepted_turn(run);
                    break;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

/// Execute a single tool call through the dispatch boundary, shared by the
/// blocking and streaming drivers: `on_dispatch` before (patch the arguments,
/// skip with a reason, or stop), the catalog's handler, `on_outcome` after
/// (replace what the run sees, or stop). A hook's skip becomes
/// [`ToolResult::skipped`]. A stop, a call no handler serves, or a replay
/// divergence ends the run with its report; other failures are tool results.
/// Records `gen_ai.tool.*` on the current span.
pub(crate) async fn run_single_tool(
    runner: &AgentRunner,
    ctx: &HookContext,
    tool_snapshot: &ToolCatalog,
    tool_call: &ToolCall,
    tool_body_ran: Option<&std::sync::atomic::AtomicBool>,
) -> Result<ToolCallOutcome, ErrorReport> {
    let record_content = runner.config.record_telemetry_content;
    let (tool_name, call_id) = (tool_call.function.name.as_str(), &tool_call.id);
    let model_args = tool_call.function.arguments_json();

    let tool_span = tracing::Span::current();
    tool_span.record("gen_ai.tool.name", tool_name);
    tool_span.record("gen_ai.tool.call.id", tracing::field::display(call_id));
    if record_content {
        tool_span.record("gen_ai.tool.call.arguments", &model_args);
    }

    let kind = EffectKind::ToolCall {
        name: tool_name.to_owned(),
        args: model_args.clone(),
    };
    // The context the tool runs with travels beside the effect, never in it
    // (format 5): the hooks see it on the event, the dispatch carries it to the
    // tool's sink, and what the tool published comes back the same way.
    let inbound = runner.tool_context.for_dispatch();
    let (scope, denied) = match DispatchScope::open(runner, ctx, kind, Some((call_id, &inbound)))
        .await
    {
        Ok(scope) => (scope, None),
        Err((_, report)) if report.kind == ErrorKind::Cancelled => return Err(report),
        Err((scope, report)) => {
            tracing::info!(tool_name = tool_name, reason = %report.message, "Tool call rejected");
            (scope, Some(report))
        }
    };
    let args = match scope.kind() {
        EffectKind::ToolCall { args, .. } => args.clone(),
        _ => String::new(),
    };
    let mut published: Option<crate::tool::ToolContext> = None;
    let mut executed = false;
    let tool_entry = tool_snapshot.get(tool_name);
    let outcome: Result<Answered, ErrorReport> = match denied {
        Some(report) if report.kind == ErrorKind::Denied => Ok(Answered::ToolResult {
            result: ToolResult::failed(report.refused().into()),
        }),
        Some(report) => Ok(Answered::ToolResult {
            result: ToolResult::skipped(report.message),
        }),
        // The call runs on the registration the catalog pinned for this turn.
        None => match tool_entry {
            Some(tool) => {
                if let Some(flag) = tool_body_ran {
                    flag.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                let slot = rig_core::tool::PublishedContext::new();
                let beside = crate::handlers::Beside {
                    handler: Some(tool.handler().clone()),
                    context: Some(inbound),
                    published: Some(std::sync::Arc::clone(&slot)),
                };
                let key = tool.key().raw().clone();
                let served =
                    runner
                        .config
                        .handlers
                        .serve(scope.id(), key, scope.kind().clone(), beside);
                let outcome = served.await;
                executed =
                    matches!(&outcome, Ok(Answered::ToolResult { result }) if !result.is_skipped());
                published = slot.take();
                outcome
            }
            None => Ok(Answered::ToolResult {
                result: ToolResult::failed(
                    crate::tool::ToolExecutionError::not_found(format!(
                        "no tool named `{tool_name}` is registered"
                    ))
                    .with_model_feedback(
                        rig_core::tool::feedback::unknown_tool_feedback(
                            tool_name,
                            tool_snapshot.names(),
                        ),
                    ),
                ),
            }),
        },
    };
    let context = published.unwrap_or_else(|| runner.tool_context.for_dispatch());
    let definition = tool_entry.map(|tool| tool.definition_ref());
    let outcome = match scope
        .close(runner, ctx, &outcome, Some((call_id, &context)), definition)
        .await
    {
        OutcomeAction::Proceed => outcome,
        OutcomeAction::Replace(replaced) => replaced,
    };
    let result = match outcome.and_then(ToolCallRequest::unwrap) {
        Ok(result) => result,
        // A hook that observed the result stopped the run, no handler could
        // serve the call, or a replayer refused it as a divergence: the run ends
        // rather than continuing on an answer the record never gave.
        Err(report)
            if matches!(
                report.kind,
                ErrorKind::Cancelled | ErrorKind::HandlerUnavailable | ErrorKind::Divergence
            ) =>
        {
            return Err(report);
        }
        // A layer on the tool's key denied the call: a refusal, as for a
        // hook's denial and in the kernel.
        Err(report) if report.kind == ErrorKind::Denied => {
            tracing::info!(tool_name = tool_name, reason = %report.message, "Tool call denied");
            ToolResult::failed(report.refused().into())
        }
        Err(report) => ToolResult::failed(report.into()),
    };

    // A hook patched the arguments: re-record the span so the trace reflects
    // what the tool actually received rather than what the model emitted.
    if args != model_args {
        if record_content {
            tool_span.record("gen_ai.tool.call.arguments", &args);
        }
        tracing::debug!(
            tool_name = tool_name,
            "tool-call arguments rewritten by a hook"
        );
    }

    // A skip runs nothing and surfaces no execution commit; a real execution
    // carries the effective tool call (the model's call with any patch
    // applied) so a redaction rewrite does not leak.
    let executed = executed.then(|| {
        let mut effective_tool_call = tool_call.clone();
        effective_tool_call.function = ToolFunction::parse(tool_call.function.name.clone(), &args);
        effective_tool_call
    });
    // Outcome metadata describes the execution itself, while result content
    // follows the same presentation policy as the model: what the outcome
    // hook let through is what telemetry records.
    record_tool_result(&tool_span, &result);
    if record_content {
        tool_span.record("gen_ai.tool.call.result", result.output().render());
    }
    Ok(ToolCallOutcome { result, executed })
}

/// Whether `item` forwards visible answer text to the caller.
fn is_forwarded_answer_text(item: &Item<StreamEvent>) -> bool {
    match item {
        Item::Event(StreamEvent::Text { text, .. }) => !text.is_empty(),
        Item::Event(StreamEvent::End {
            content: AssistantContent::Text(text),
            ..
        }) => !text.text.is_empty(),
        _ => false,
    }
}

/// Failure class for a failed model turn eligible for whole-turn retry.
/// Cancellation and hook denials are never retried.
fn retryable_turn_error_class(err: &PromptError) -> Option<rig_core::error::FailureClass> {
    match err {
        PromptError::Provider(provider) => Some(provider.failure_class()),
        PromptError::Report(report)
            if !matches!(report.kind, ErrorKind::Cancelled | ErrorKind::Denied) =>
        {
            Some(report.failure_class())
        }
        _ => None,
    }
}

/// Backoff delay before retrying a failed model turn.
fn turn_retry_delay(
    policy: &rig_core::driver::RetryPolicy,
    err: &PromptError,
    retry_index: u32,
) -> std::time::Duration {
    let now = rig_core::driver::RetryPolicy::wall_system_time();
    match err {
        PromptError::Provider(provider) => policy.delay_for(provider, retry_index, now),
        PromptError::Report(report) => policy.delay_for_report(report, retry_index, now),
        _ => policy.backoff.delay(retry_index),
    }
}
