//! Shared agent drive loop, tool dispatch, and turn settlement. The engine
//! advances the sans-I/O [`AgentRun`] with unary or streamed model replies.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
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
    completion::CompletionRequest,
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
    completion::build_prepared_completion_request,
    hook::{
        AgentHook, CompletionCallEvent, HookAction, HookContext, HookStack, ModelSelection,
        ModelTurnFinished, OutcomeAction, ReasoningDelta, RunSettled, RunStart, SettledOutcome,
        StepEventKind, TextDelta, ToolCallDelta,
    },
    runner::AgentRunner,
    telemetry::{build_chat_span, new_execute_tool_span},
};
use crate::run::{
    AgentRun, AgentRunStep, ModelTurn, ModelTurnOutcome, PendingToolCall, ToolAnswer,
    response::{CompletionCall, PromptResponse, output_content},
    streamed::{StreamedResolution, StreamedTurnAssembler, StreamedTurnEvent},
};
use crate::{
    completion::{PromptError, Usage},
    streaming::{Item, Part, StreamEvent},
    tool::{ToolCatalog, ToolResult},
};
use dispatch::{CompletionReply, CompletionScope, DispatchScope};
use projection::{ProjectedItems, committed_stream_items};

mod dispatch;
mod projection;

/// Only a projection of committed history can announce a tool commit.
/// Live reports and provider events may precede it even if the batch fails.
pub(crate) enum DriveItem {
    Provider(Item<StreamEvent>),
    CompletionCall(CompletionCall),
    ModelTurnRetried { turn: usize },
    Live(LiveTool),
    Projected(ProjectedItems),
    Done(PromptResponse),
}

pub(crate) enum Medium {
    Unary,
    Streaming,
}

/// Drive `runner` under an agent span opened now in
/// `ambient`. Yields stream items and a terminal response, or settles and
/// yields an error with the usage consumed before failure. Only an agent span
/// the run created receives run-level telemetry.
pub(crate) fn drive_agent(
    runner: AgentRunner,
    medium: Medium,
    ambient: tracing::Span,
) -> impl Stream<Item = Result<DriveItem, (PromptError, Usage)>> {
    let streams = matches!(medium, Medium::Streaming);
    let hooks = &runner.config.hooks;
    let has_hooks = !hooks.is_empty();
    let interest = DeltaInterest {
        text: streams && hooks.observes(StepEventKind::TextDelta),
        reasoning: streams && hooks.observes(StepEventKind::ReasoningDelta),
        tool_call: streams && hooks.observes(StepEventKind::ToolCallDelta),
    };
    let (agent_span, created_agent_span) = runner.open_agent_span(ambient);
    let hook_ctx = runner.hook_context(streams);
    let mut run = runner.build_run();
    let driver_span = agent_span.clone();
    let driver = async_stream::stream! {
        // Unary chat and tool spans form a linear follows_from chain. The
        // tool future borrows the head across awaits, so it must be Sync.
        let head = AtomicU64::new(0);
        let chain_span = |span: tracing::Span| {
            if !streams {
                let previous = head.load(Ordering::Relaxed);
                if previous != 0 {
                    span.follows_from(Id::from_u64(previous));
                }
                if let Some(id) = span.id() {
                    head.store(id.into_u64(), Ordering::Relaxed);
                }
            }
            span
        };
        // Keep the provider order for the stream even if history reorders it.
        let mut last_final_choice = Vec::new();
        let mut last_response_id = None;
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
        // Settle before yielding the error because consumers need not poll again.
        macro_rules! fail {
            ($err:expr, $($exit:tt)+) => {{
                let err: PromptError = $err;
                let reason = err.to_string();
                settle_run(&runner, &hook_ctx, &run, SettledOutcome::Error(&reason)).await;
                yield Err((err, run.usage()));
                $($exit)+;
            }};
        }
        // Set only after a model turn commits successfully and consumed by its
        // immediately following CallTools step. This keeps the sans-IO run state
        // serializable while pinning execution to the definitions sent that turn.
        let mut pending_tool_snapshot: Option<Arc<ToolCatalog>> = None;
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

        let hooks = &runner.config.hooks;
        if hooks.observes(StepEventKind::RunStart) && let Some(prompt) = run.initial_prompt() {
            let event = RunStart { prompt, history: run.input_chat_history() };
            match hooks.on_run_start(&hook_ctx, event).await {
                HookAction::Continue => {}
                HookAction::Apply(prompt) => {
                    if let Err(err) = run.rewrite_initial_prompt(prompt) {
                        fail!(err, return);
                    }
                }
                HookAction::Stop(reason) => fail!(run.cancel_error(reason), return),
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
                    let request_patch = match hooks.on_completion_call(&hook_ctx, completion_call).await {
                        HookAction::Stop(reason) => {
                            fail!(run.cancel_error(reason), break 'outer)
                        }
                        HookAction::Apply(patch) => Some(patch),
                        HookAction::Continue => None,
                    };

                    // Preparation and execution must use the same selected model's capabilities.
                    let default_label = runner.config.model_label();
                    let selected_label = match hooks.on_model_select(
                        &hook_ctx,
                        ModelSelection {
                            prompt: &prompt,
                            history: &history,
                            request_patch: request_patch.as_ref(),
                            previous_model: run.previous_model(),
                            default_model: &default_label,
                            selected_model: &default_label,
                        },
                    ) {
                        HookAction::Continue => default_label.clone(),
                        HookAction::Apply(model) => model,
                        HookAction::Stop(reason) => {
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
                    let selected_model = match selected_model {
                        Ok(model) => model,
                        Err(report) => fail!(PromptError::Report(report), break 'outer),
                    };

                    // Telemetry uses the effective preamble before output-mode augmentation.
                    let effective_preamble = request_patch
                        .as_ref()
                        .and_then(|o| o.preamble.as_deref())
                        .or(runner.config.spec.preamble.as_deref());

                    let chat_span =
                        chain_span(build_chat_span!(runner, effective_preamble));

                    // Pin output mode across registry changes between turns.
                    let (prepared, turn_tool_snapshot) = match build_prepared_completion_request(
                        &runner,
                        &hook_ctx,
                        &selected_model,
                        prompt,
                        &history,
                        run.output_tool_name(),
                        request_patch.as_ref(),
                    )
                    .await
                    {
                        Ok(prepared) => prepared,
                        Err(err) => fail!(PromptError::from(err), break 'outer),
                    };
                    let crate::run::PreparedRequest { request, policy, .. } = prepared;
                    let max_tokens = request.max_tokens;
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
                    run.set_previous_model(selected_label);

                    let observe_outcome = hooks.observes(StepEventKind::CompletionDispatch);
                    let (mut scope, reply) = match CompletionScope::open(
                        &runner,
                        &hook_ctx,
                        &run,
                        request,
                        &selected_model,
                        policy.output_tool(),
                        &chat_span,
                    )
                    .await
                    {
                        Ok(attempt) => attempt,
                        Err(err) => fail!(err, break 'outer),
                    };
                    // Keep abandonment and errors on the same settlement path.
                    let turn_error = 'attempt: {
                        let recovered = match reply {
                            CompletionReply::Unary(answer) => {
                                let outcome = accept_unary_reply(
                                    hooks, &hook_ctx, &mut run, policy, &mut scope, answer,
                                ).await;
                                match outcome {
                                    Ok(Some(recovered)) => recovered,
                                    Ok(None) => break 'attempt None,
                                    Err(err) => break 'attempt Some(err),
                                }
                            }
                            CompletionReply::Streaming(mut stream) => {
                                let mut assembler = StreamedTurnAssembler::new(policy);
                                let mut deltas = DeltaObserver {
                                    hooks,
                                    ctx: &hook_ctx,
                                    interest: &interest,
                                    text: String::new(),
                                    reasoning: BTreeMap::new(),
                                    arguments: BTreeMap::new(),
                                };
                                let mut recovered = false;
                                let mut held: BTreeMap<Part, Vec<StreamEvent>> = BTreeMap::new();
                                let mut ahead = VecDeque::new();
                                let assembler = 'events: loop {
                                    let next = match ahead.pop_front() {
                                        Some(item) => item,
                                        None => stream.next().await,
                                    };
                                    let item = match next {
                                        None => break Some(assembler),
                                        Some(Ok(item)) => item,
                                        Some(Err(err)) => break 'attempt Some(err.into()),
                                    };
                                    let event = match assembler.ingest(&item) {
                                        Ok(event) => event,
                                        Err(err) => break 'attempt Some(err.into()),
                                    };
                                    // A rejected end can still be a cut-off proposal. Look only
                                    // through immediately available items, retaining their order.
                                    let event = if let StreamedTurnEvent::InvalidToolCall(invalid) = event {
                                        while !matches!(ahead.back(), Some(None)) {
                                            match futures::FutureExt::now_or_never(stream.next()) {
                                                Some(item) => ahead.push_back(item),
                                                None => break,
                                            }
                                        }
                                        let cut = matches!(ahead.back(), Some(None))
                                            && stream.partial().cut_off_calls().any(|cut| cut.id == invalid.tool_call.id);
                                        if cut {
                                            assembler.keep_pending_cut_off()
                                        } else {
                                            let partial = assembler.partial_turn(&stream.partial());
                                            let action = if has_hooks {
                                                let context = run.streamed_invalid_tool_call_context(&partial, &invalid);
                                                hooks.on_invalid_tool_call(&hook_ctx, &context).await
                                            } else {
                                                None
                                            };
                                            let resolution = match action.or_else(|| run.unhandled_action()) {
                                                Some(action) => run.resolve_streamed_invalid_tool_call(&partial, &invalid, action),
                                                None => run.ignore_streamed_invalid_tool_call(),
                                            };
                                            let resolution = match resolution {
                                                Ok(resolution) => resolution,
                                                Err(err) => break 'attempt Some(err),
                                            };
                                            let next = assembler.resolve_pending_invalid(&resolution);
                                            match resolution {
                                                StreamedResolution::Ignored => {
                                                    if let Item::Event(event) = &item {
                                                        held.remove(&event.part());
                                                    }
                                                }
                                                StreamedResolution::Repaired { .. } => recovered = true,
                                                StreamedResolution::TurnAbandoned => break 'events None,
                                            }
                                            next
                                        }
                                    } else {
                                        Some(event)
                                    };
                                    let item = match event {
                                        Some(StreamedTurnEvent::HoldToolCall) => {
                                            if let Item::Event(event) = item {
                                                held.entry(event.part()).or_default().push(event);
                                            }
                                            continue;
                                        }
                                        Some(StreamedTurnEvent::EmitToolCall { call }) => {
                                            let Item::Event(StreamEvent::End { part, .. }) = item else { continue };
                                            deltas.arguments.remove(&part.index());
                                            for mut event in held.remove(&part).unwrap_or_default() {
                                                if let StreamEvent::Start { name, .. } = &mut event {
                                                    *name = Some(call.function.name.clone());
                                                }
                                                if let Some(reason) = deltas.observe(&event, |_| Some(&call.function.name)).await {
                                                    break 'attempt Some(run.cancel_error(reason));
                                                }
                                                run.record_answer_forwarded();
                                                yield Ok(DriveItem::Provider(Item::Event(event)));
                                            }
                                            Item::Event(StreamEvent::End { part, content: AssistantContent::ToolCall(call) })
                                        }
                                        Some(StreamedTurnEvent::EmitIngested | StreamedTurnEvent::EmitToolCallDelta) => item,
                                        None | Some(StreamedTurnEvent::InvalidToolCall(_)) => continue,
                                    };
                                    if let Item::Event(event) = &item {
                                        if deltas.any_observed()
                                            && let Some(reason) = deltas.observe(event, |index| assembler.streaming_tool_name(index)).await
                                        {
                                            break 'attempt Some(run.cancel_error(reason));
                                        }
                                        run.record_answer_forwarded();
                                    }
                                    yield Ok(DriveItem::Provider(item));
                                };

                                // Even an abandoned stream must drain and report its usage once.
                                let finished = scope.finish_stream(stream, &mut run, &chat_span, observe_outcome).await;
                                let (response, call) = match finished {
                                    Ok(finished) => finished,
                                    Err(err) => break 'attempt Some(err),
                                };
                                yield Ok(DriveItem::CompletionCall(call));
                                let Some(assembler) = assembler else { break 'attempt None };
                                let turn = assembler.finish(response);
                                last_response_id = response.response_id().map(str::to_owned);
                                last_final_choice = std::mem::replace(&mut response.choice, turn.choice.clone());
                                if let Err(err) = run.streamed_turn(turn) {
                                    break 'attempt Some(err);
                                }
                                recovered
                            }
                        };
                        let decision = settle_model_turn(
                            &runner, &hook_ctx, &mut run, &mut scope, max_tokens,
                            recovered, &chat_span,
                        ).await;
                        match decision {
                            Err(err) => break 'attempt Some(err),
                            Ok(ModelTurnDecision::Advance { replaced: Some(choice) }) if streams => {
                                last_final_choice = choice;
                            }
                            Ok(ModelTurnDecision::Retried) if streams => {
                                yield Ok(DriveItem::ModelTurnRetried { turn });
                            }
                            _ => {}
                        }
                        None
                    };
                    scope.fire(&runner, &hook_ctx, turn_error.as_ref()).await;
                    if let Some(err) = turn_error {
                        if let Some(policy) = &runner.config.turn_retry
                            && run.can_retry_turn()
                            && run.is_awaiting_unrecorded_model()
                            && turn_retries_used < policy.retries
                            && let Some(wait) = turn_retry_delay(policy, &err, turn_retries_used)
                        {
                            turn_retries_used = turn_retries_used.saturating_add(1);
                            rig_core::driver::RetryPolicy::sleep_bounded(wait).await;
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
                            chain_span,
                            streams.then_some(report),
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
                    yield Ok(match medium {
                        Medium::Unary => DriveItem::Done(response),
                        Medium::Streaming => finish_streaming(
                            &runner,
                            response,
                            last_final_choice,
                            last_response_id,
                        ),
                    });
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
    live: Option<mpsc::UnboundedSender<(LiveTool, oneshot::Sender<()>)>>,
) -> WasmBoxedFuture<'a, Result<Vec<Option<ToolCall>>, PromptError>>
where
    F: Fn(tracing::Span) -> tracing::Span + WasmCompatSend + 'a,
{
    Box::pin(async move {
        let call_count = calls.len();

        let mut queued: Vec<_> = calls
            .into_iter()
            .map(|call| Some((call, chain_tool_span(new_execute_tool_span()))))
            .collect();
        // Only unsettled calls block later calls. Keep their footprints even
        // after the scheduler has taken them out of the queue.
        let mut footprints: Vec<_> = queued
            .iter()
            .map(|entry| match entry {
                Some((PendingToolCall::Execute(call), _)) if runner.ordered => {
                    Some(footprint(&tool_snapshot, call.tool_call()))
                }
                _ => None,
            })
            .collect();
        let mut collected: Vec<Option<(ToolAnswer, Option<ToolCall>)>> =
            (0..call_count).map(|_| None).collect();
        let mut first_error: Option<(usize, ErrorReport)> = None;
        let tool_body_ran = AtomicBool::new(false);
        {
            // A scheduled future may not have been polled when a sibling
            // terminates. Only those already past this gate must drain.
            let terminating = AtomicBool::new(false);
            let run = &*run;
            let start = async |index: usize, call: PendingToolCall| {
                if terminating.load(Ordering::SeqCst) {
                    return (index, None);
                }
                let outcome = match call {
                    PendingToolCall::Execute(call) => {
                        let tool_call = call.tool_call();
                        if let Some(live) = &live {
                            report(live, LiveTool::Started(tool_call.clone())).await;
                        }
                        let outcome = run_single_tool(
                            runner,
                            hook_ctx,
                            &tool_snapshot,
                            tool_call,
                            &tool_body_ran,
                        )
                        .await;
                        if let (Some(live), Ok(outcome)) = (&live, &outcome) {
                            report_output(live, tool_call.answer(&outcome.result)).await;
                        }
                        outcome.map(|outcome| (call.answer(outcome.result), outcome.executed))
                    }
                    PendingToolCall::Malformed(call) => {
                        let context = run.malformed_context(&call, hook_ctx.is_streaming());
                        let action = runner
                            .config
                            .hooks
                            .on_invalid_tool_call(hook_ctx, &context)
                            .await;
                        Ok((call.answer(action), None))
                    }
                };
                (index, Some(outcome))
            };
            let mut running = stream::FuturesUnordered::new();
            loop {
                for (index, slot) in queued.iter_mut().enumerate() {
                    if terminating.load(Ordering::SeqCst)
                        || running.len() >= runner.concurrency.max(1)
                    {
                        break;
                    }
                    if slot.is_some()
                        && !waits(&footprints, index)
                        && let Some((call, span)) = slot.take()
                    {
                        running.push(start(index, call).instrument(span));
                    }
                }
                let Some((index, outcome)) = running.next().await else {
                    break;
                };
                if let Some(footprint) = footprints.get_mut(index) {
                    *footprint = None;
                }
                match outcome {
                    None => {}
                    Some(Ok(answered)) => {
                        if answered.0.ends_run() {
                            terminating.store(true, Ordering::SeqCst);
                        }
                        if let Some(slot) = collected.get_mut(index) {
                            *slot = Some(answered);
                        }
                    }
                    Some(Err(err)) => {
                        terminating.store(true, Ordering::SeqCst);
                        if first_error.as_ref().is_none_or(|(i, _)| index < *i) {
                            first_error = Some((index, err));
                        }
                    }
                }
            }
        }
        if tool_body_ran.load(Ordering::SeqCst) {
            run.record_tool_executed();
        }
        // Keep all settled results, but only let a terminating answer win
        // when it precedes the earliest dispatch error.
        let mut ran = Vec::with_capacity(call_count);
        run.answer_all(
            collected
                .into_iter()
                .enumerate()
                .filter_map(|(index, slot)| {
                    let (answer, executed) = slot?;
                    if answer.ends_run() && first_error.as_ref().is_some_and(|(i, _)| *i < index) {
                        return None;
                    }
                    ran.push((answer.index, executed));
                    Some(answer)
                }),
        )?;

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

/// Report `live` and wait until the report is taken. A report nobody
/// receives holds nothing back.
async fn report(sender: &mpsc::UnboundedSender<(LiveTool, oneshot::Sender<()>)>, live: LiveTool) {
    let (taken, wait) = oneshot::channel();
    if sender.unbounded_send((live, taken)).is_ok() {
        let _ = wait.await;
    }
}

/// The output items of `result`: one per element when its content is exactly
/// one JSON array, else one holding all its content.
async fn report_output(
    sender: &mpsc::UnboundedSender<(LiveTool, oneshot::Sender<()>)>,
    mut result: message::ToolResult,
) {
    if let [
        ToolResultContent::Json {
            value: serde_json::Value::Array(elements),
        },
    ] = result.content.as_mut_slice()
    {
        let count = elements.len();
        for (index, value) in std::mem::take(elements).into_iter().enumerate() {
            let tool_result = message::ToolResult {
                call: result.call.clone(),
                name: result.name.clone(),
                is_error: result.is_error,
                content: vec![ToolResultContent::Json { value }],
            };
            report(
                sender,
                LiveTool::Output {
                    tool_result,
                    index,
                    count,
                },
            )
            .await;
        }
    } else {
        report(
            sender,
            LiveTool::Output {
                tool_result: result,
                index: 0,
                count: 1,
            },
        )
        .await;
    }
}

/// Whether call `index` waits for an earlier unsettled call of its batch,
/// started or not, that it conflicts with. A call without a footprint waits
/// for nothing and holds nothing back.
fn waits(footprints: &[Option<Touches>], index: usize) -> bool {
    let earlier = footprints.iter().take(index).flatten();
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

/// Hook interest is fixed for the run, but aggregation starts over each turn.
struct DeltaInterest {
    text: bool,
    reasoning: bool,
    tool_call: bool,
}

/// Aggregated delta buffers and hook dispatch for one streamed model turn.
struct DeltaObserver<'a> {
    hooks: &'a HookStack,
    ctx: &'a HookContext,
    interest: &'a DeltaInterest,
    text: String,
    reasoning: BTreeMap<usize, String>,
    arguments: BTreeMap<usize, String>,
}

impl DeltaObserver<'_> {
    fn any_observed(&self) -> bool {
        self.interest.text || self.interest.reasoning || self.interest.tool_call
    }

    /// Observe one streamed delta through its matching hook, appending to its
    /// aggregated buffer first. Returns the stop reason when a hook cancels.
    async fn observe<'b>(
        &mut self,
        event: &StreamEvent,
        tool_name: impl FnOnce(usize) -> Option<&'b ToolName>,
    ) -> Option<String> {
        let action = match event {
            StreamEvent::Text { text: delta, .. } if self.interest.text => {
                self.text.push_str(delta);
                let event = TextDelta {
                    delta,
                    aggregated: &self.text,
                };
                self.hooks.on_text_delta(self.ctx, event).await
            }
            StreamEvent::Reasoning { part, text: delta } if self.interest.reasoning => {
                let aggregated = self.reasoning.entry(part.index()).or_default();
                aggregated.push_str(delta);
                let event = ReasoningDelta {
                    part: *part,
                    delta,
                    aggregated,
                };
                self.hooks.on_reasoning_delta(self.ctx, event).await
            }
            StreamEvent::Arguments { part, json } if self.interest.tool_call => {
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
        match action {
            HookAction::Continue => None,
            HookAction::Stop(reason) => Some(reason),
            HookAction::Apply(never) => match never {},
        }
    }
}

fn finish_streaming(
    runner: &AgentRunner,
    mut response: PromptResponse,
    choice: Vec<AssistantContent>,
    response_id: Option<String>,
) -> DriveItem {
    response.content = if crate::run::has_tool_calls(&choice) {
        output_content(choice, response.output())
    } else {
        if choice.iter().all(AssistantContent::is_blank) {
            tracing::warn!(
                agent_name = runner.agent_name_or_default(),
                ?response_id,
                "Streaming turn completed without assistant text; final response will be empty"
            );
        }
        choice
    };
    DriveItem::Done(response.with_output_tool_calls(0))
}

/// Resolved outcome of the shared, medium-neutral model-turn hook.
enum ModelTurnDecision {
    /// Accept the turn and advance normally. Carries the content a hook
    /// replaced the turn with, when one did. The streaming surface's final item
    /// follows it.
    Advance {
        replaced: Option<Vec<AssistantContent>>,
    },
    /// The turn was rejected and the run is ready to issue another model call.
    Retried,
}

/// Close an accepted turn with `on_outcome`, then `on_model_turn_finished`.
/// Recovered turns advance with only the driver's observe-only close.
/// Record content on advance or termination, never on retry. Unary telemetry
/// uses the parked choice and streaming telemetry the scope's choice.
async fn settle_model_turn(
    runner: &AgentRunner,
    hook_ctx: &HookContext,
    run: &mut AgentRun,
    scope: &mut CompletionScope,
    max_tokens: Option<u64>,
    recovered: bool,
    chat_span: &tracing::Span,
) -> Result<ModelTurnDecision, PromptError> {
    let record = |run: &AgentRun, scope: &CompletionScope| {
        let enabled = runner.config.record_telemetry_content;
        if hook_ctx.is_streaming() {
            rig_core::telemetry::record_model_output(chat_span, scope.choice(), enabled);
        } else if enabled && let Some(choice) = run.accepted_turn_choice() {
            rig_core::telemetry::record_model_output(chat_span, &choice, true);
        }
    };
    if recovered {
        record(run, scope);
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
                record(run, scope);
                return Err(run.cancel_error(report.message));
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
    if let HookAction::Apply(request) = action {
        run.retry_model_turn(request)?;
        return Ok(ModelTurnDecision::Retried);
    }
    record(run, scope);
    if let HookAction::Stop(reason) = action {
        return Err(run.cancel_error(reason));
    }
    Ok(ModelTurnDecision::Advance { replaced })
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

/// A retry abandons this reply. Otherwise report whether recovery suppressed settlement hooks.
async fn accept_unary_reply(
    hooks: &HookStack,
    ctx: &HookContext,
    run: &mut AgentRun,
    policy: crate::run::TurnPolicy,
    scope: &mut CompletionScope,
    answer: Result<Answered, ErrorReport>,
) -> Result<Option<bool>, PromptError> {
    let response = scope.record_unary(answer)?;
    let mut outcome = run.model_response(ModelTurn::from_policy(response, policy))?;
    loop {
        match outcome {
            ModelTurnOutcome::NeedsResolution(context) => {
                outcome = match hooks.on_invalid_tool_call(ctx, &context).await {
                    Some(action) => run.resolve_invalid_tool_call(action),
                    None => run.resolve_unhandled_invalid_tool_call(),
                }?;
            }
            ModelTurnOutcome::TurnRetried => return Ok(None),
            ModelTurnOutcome::Continue {
                response_hook_suppressed,
            } => return Ok(Some(response_hook_suppressed)),
        }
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
    tool_body_ran: &AtomicBool,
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
                tool_body_ran.store(true, Ordering::SeqCst);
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
    let definition = tool_entry.map(|tool| tool.definition().as_ref());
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

fn turn_retry_delay(
    policy: &rig_core::driver::RetryPolicy,
    err: &PromptError,
    retry_index: u32,
) -> Option<std::time::Duration> {
    let now = rig_core::driver::RetryPolicy::wall_system_time;
    match err {
        PromptError::Provider(provider) if policy.allows(provider.failure_class()) => {
            Some(policy.delay_for(provider, retry_index, now()))
        }
        PromptError::Report(report)
            if !matches!(report.kind, ErrorKind::Cancelled | ErrorKind::Denied)
                && policy.allows(report.failure_class()) =>
        {
            Some(policy.delay_for_report(report, retry_index, now()))
        }
        _ => None,
    }
}
