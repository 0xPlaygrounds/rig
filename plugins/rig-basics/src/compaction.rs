//! Single-call compaction: keeps each agent's conversation inside its model's window
//! and transport limits by summarizing older messages in ONE bounded call.

use std::sync::Arc;

use rig_core::catalog::ModelSpec;
use rig_core::completion::{self, CompletionRequest, Reasoning, UnsupportedOption, tokens_label};
use rig_core::conversation::Change;
use rig_core::error::{ErrorKind, ErrorReport, FailureClass};
use rig_core::serve::{Projection, RequestFit, Serve};
use rig_ecs::commands::{AppCommandsExt, CommandArgs};
use rig_ecs::prelude::*;
use rig_ecs::retry::Verdict;
use rig_ecs::session_log::ConversationChanged;
use rig_harness::AppKeepsExt;
use rig_harness::settings::AppSettingsExt;
use rig_harness::{PluginEntity, ProvidedBy};
use rig_memory::{
    CompactionCut, CompactionSettings, already_compacted, apply_summary, extract_summary,
    find_cut_point, may_keep_from, message_estimate, plan_compaction, plan_compaction_at,
    request_estimate, summary_request,
};
pub use rig_memory::{previous_summary, summarized_prefix, summary_author, summary_in};
use serde::Deserialize;
#[cfg(feature = "tui")]
pub use tui::SummaryLooks;

/// Effect purpose of a compaction summary call.
pub const PURPOSE: &str = "compaction";

const MIN_CHAR_BUDGET: usize = 512;
const PLACEHOLDER_SUMMARY_BYTES: usize = 8_000;

/// Compacts conversations near the model's window, after an overflow, and on `/compact`.
#[derive(Default)]
pub struct CompactionPlugin;

impl Plugin for CompactionPlugin {
    fn build(&self, app: &mut App) {
        app.keeps_saved::<ContextStale>()
            .add_setting::<CompactionDefault>("compaction")
            .add_command(
                "compact",
                "Summarize older messages to free context; /compact <instructions> sets focus",
                |In(args): In<CommandArgs>, mut commands: Commands| {
                    commands.trigger(Compact {
                        entity: args.agent,
                        focus: args.args,
                    });
                },
            )
            .add_observer(on_compact)
            .add_systems(
                AgentPass,
                (
                    (compact_near_the_window, nothing_to_compact).in_set(PrepareSystems::Fit),
                    read_replies.in_set(ReviewSystems::Edit),
                    recover_from_overflow.in_set(ReviewSystems::Act),
                ),
            )
            .add_systems(Update, mark_context_stale)
            .add_observer(on_delivered)
            .add_observer(take_summary)
            .add_observer(follow_successor::<Summarizing>)
            .add_observer(
                |added: On<Add<Summarizing>>,
                 me: Option<Res<PluginEntity<CompactionPlugin>>>,
                 mut commands: Commands| {
                    commands
                        .entity(added.entity)
                        .try_insert_if_new(Recovery::default());
                    if let Some(me) = me {
                        commands
                            .entity(added.entity)
                            .try_insert_if_new(ProvidedBy(me.entity()));
                    }
                },
            );
        #[cfg(feature = "tui")]
        tui::add(app);
    }
}

/// `[compaction]` configuration from `settings.toml`.
#[derive(
    rig_harness::rig_core::schemars::JsonSchema,
    Resource,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Deserialize,
)]
#[schemars(crate = "rig_harness::rig_core::schemars")]
#[serde(transparent)]
pub struct CompactionDefault(pub CompactionSettings);

/// Why a conversation is being compacted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactReason {
    /// Requested explicitly via `/compact`.
    Asked {
        /// Optional focus instructions.
        focus: String,
    },
    /// Automatic compaction before sending a request near or over limits.
    Threshold,
    /// Automatic recovery after a context-overflow refusal.
    Overflow,
}

impl CompactReason {
    /// Trimmed focus instructions, or empty when automatic.
    pub fn focus(&self) -> &str {
        match self {
            Self::Asked { focus } => focus.trim(),
            Self::Threshold | Self::Overflow => "",
        }
    }
}

/// Trigger an immediate `/compact` on `entity` when idle.
#[derive(EntityEvent, Reflect, Clone, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct Compact {
    /// Target agent entity.
    pub entity: Entity,
    /// Optional focus instructions.
    pub focus: String,
}

/// Single-call compaction job attached to its summary model call entity.
#[derive(Component, Clone, Debug)]
pub struct Summarizing {
    /// Why compaction started.
    pub reason: CompactReason,
    /// Exact prefix of `Conversation` to replace on commit.
    pub replaces: Arc<[Arc<completion::Message>]>,
    /// Previous leading summary body carried into update prompts.
    pub previous: Option<String>,
    /// Messages summarized by this call.
    pub messages: Arc<[Arc<completion::Message>]>,
    /// Extracted summary text, editable or cancellable (`None`) in `ReviewSystems::Act`.
    pub summary: Option<String>,
    byte_budget: Option<usize>,
    retried: bool,
}

impl Summarizing {
    /// Plans a compaction keeping roughly `keep_recent_tokens` of newest messages.
    pub fn plan(
        conversation: &rig_core::conversation::Conversation,
        keep_recent_tokens: u64,
        reason: CompactReason,
    ) -> Option<Self> {
        plan_compaction(conversation, keep_recent_tokens).map(|cut| Self::of(cut, reason))
    }

    /// Plans a compaction replacing `messages[..first_kept]`.
    pub fn plan_at(
        conversation: &rig_core::conversation::Conversation,
        first_kept: usize,
        reason: CompactReason,
    ) -> Option<Self> {
        plan_compaction_at(conversation, first_kept).map(|cut| Self::of(cut, reason))
    }

    fn of(cut: CompactionCut, reason: CompactReason) -> Self {
        Self {
            reason,
            replaces: cut.replaces.into(),
            previous: cut.previous,
            messages: cut.messages.into(),
            summary: None,
            byte_budget: None,
            retried: false,
        }
    }

    /// Builds the single bounded summary request for `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`UnsupportedOption`] when `spec` rejects its default options.
    pub fn request(
        &self,
        spec: &ModelSpec,
        reasoning: Option<Reasoning>,
    ) -> Result<CompletionRequest, UnsupportedOption> {
        summary_request(
            &self.messages,
            (self.previous.as_deref(), self.reason.focus()),
            spec,
            reasoning,
            self.byte_budget,
        )
    }
}

#[derive(Component, Clone, Copy, Default)]
struct Tried {
    threshold: bool,
    overflow: bool,
}

#[derive(Component)]
struct Prompt(rig_core::conversation::MessageId);

#[derive(Component)]
#[component(storage = "SparseSet")]
struct SummaryRead;

fn mark_context_stale(mut changed: MessageReader<ConversationChanged>, mut commands: Commands) {
    for ConversationChanged { agent, change } in changed.read() {
        if matches!(change.change, Change::Splice { .. } | Change::Reset { .. })
            && change.by != Some(summary_author())
        {
            commands
                .entity(*agent)
                .try_insert_if_new(ContextStale::default());
        }
    }
}

fn on_delivered(
    delivered: On<Add<DeliveredIn>>,
    messages: Query<(&DeliveredIn, &DeliveredAs, &Incoming)>,
    mut commands: Commands,
) {
    let Ok((&DeliveredIn(turn), &DeliveredAs(id), message)) = messages.get(delivered.entity) else {
        return;
    };
    let mut turn = commands.entity(turn);
    turn.try_insert_if_new(Prompt(id));
    if message.author == Author::user() {
        turn.try_remove::<Tried>();
    }
}

fn prompt_bytes(request: &CompletionRequest) -> usize {
    request
        .chat_history
        .iter()
        .filter_map(|m| m.rag_text())
        .map(|s| s.len())
        .sum()
}

fn fit_single_request(
    mut summarizing: Summarizing,
    connection: &Connection,
    reasoning: Option<Reasoning>,
) -> Result<Option<(Summarizing, CompletionRequest)>, UnsupportedOption> {
    let mut request = summarizing.request(&connection.spec, reasoning)?;
    for _ in 0..8 {
        match connection.handler.0.request_fit(&request, Projection::Cold) {
            RequestFit::Fits => return Ok(Some((summarizing, request))),
            RequestFit::Over { actual, limit, .. } => {
                let cur = summarizing
                    .byte_budget
                    .unwrap_or_else(|| prompt_bytes(&request));
                let scaled = if actual > 0 && limit > 0 {
                    ((cur as u128).saturating_mul(limit as u128) / (actual as u128)) as usize * 85
                        / 100
                } else {
                    cur / 2
                };
                let next = scaled.min(cur.saturating_sub(1)).min(cur * 85 / 100);
                if next < MIN_CHAR_BUDGET {
                    return Ok(None);
                }
                summarizing.byte_budget = Some(next);
                request = summarizing.request(&connection.spec, reasoning)?;
            }
        }
    }
    Ok(None)
}

fn adjust_cut_for_fit(
    conversation: &Conversation,
    base: &CompletionRequest,
    connection: &Connection,
    cut: usize,
    end: usize,
) -> usize {
    let messages = conversation.messages();
    let end = end.min(messages.len());
    let placeholder = Arc::new(completion::Message::user(
        "x".repeat(PLACEHOLDER_SUMMARY_BYTES),
    ));
    let fits_at = |at: usize| {
        let mut probe = base.clone();
        probe.chat_history = std::iter::once(placeholder.clone())
            .chain(messages.get(at..).unwrap_or_default().iter().cloned())
            .collect();
        connection.handler.0.request_fit(&probe, Projection::Cold) == RequestFit::Fits
    };
    if may_keep_from(messages, cut) && fits_at(cut) {
        return cut;
    }
    let legal: Vec<usize> = (cut..=end)
        .filter(|&i| may_keep_from(messages, i))
        .collect();
    legal
        .get(legal.partition_point(|&at| !fits_at(at)))
        .copied()
        .unwrap_or(end)
}

fn pending_end(conversation: &Conversation, prompt: Option<&Prompt>) -> usize {
    let messages = conversation.messages();
    prompt
        .and_then(|&Prompt(id)| conversation.index_of(id))
        .filter(|&at| {
            !messages
                .get(at..)
                .unwrap_or_default()
                .iter()
                .any(|m| matches!(&**m, completion::Message::Assistant(_)))
        })
        .unwrap_or(messages.len())
}

fn plan_automatic(
    conversation: &Conversation,
    base: &CompletionRequest,
    connection: &Connection,
    settings: CompactionSettings,
    end: usize,
    reason: CompactReason,
) -> Option<Summarizing> {
    let messages = conversation.messages();
    let from = summarized_prefix(conversation);
    let initial = find_cut_point(
        messages,
        (from, messages.len()),
        settings.keep_recent_tokens,
    )
    .min(end);
    let cut = adjust_cut_for_fit(conversation, base, connection, initial, end);
    Summarizing::plan_at(conversation, cut, reason.clone())
        .or_else(|| Summarizing::plan_at(conversation, end, reason))
}

fn start(
    commands: &mut Commands,
    notices: &mut MessageWriter<Notice>,
    (agent, turn, hold): (Entity, Option<Entity>, Option<Entity>),
    (route, connection, reasoning): (Option<&Connection>, &Connection, Option<Reasoning>),
    summarizing: Summarizing,
) -> bool {
    let (summarizing, request) = if turn.is_none() && summarizing.messages.is_empty() {
        (
            summarizing,
            CompletionRequest::new(completion::Message::user("Nothing to compact.")),
        )
    } else {
        match fit_single_request(summarizing, connection, reasoning) {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                notices.write(Notice::error(
                    agent,
                    "Cannot compact: the model's window leaves no room for a summary prompt.",
                ));
                return false;
            }
            Err(why) => {
                notices.write(Notice::error(agent, format!("Cannot compact: {why}.")));
                return false;
            }
        }
    };
    let turn = turn.unwrap_or_else(|| commands.spawn(TurnOf(agent)).id());
    let mut call = commands.spawn((
        Name::new("compacting history"),
        summarizing,
        ModelRequest {
            connection: route.cloned(),
            ..ModelRequest::new(request)
        },
        Effect::default().with_purpose(PURPOSE),
        ForAgent(agent),
        CallOf(turn),
    ));
    if let Some(hold) = hold {
        call.insert(HoldOf(hold));
    }
    true
}

fn compact_near_the_window(
    calls: Query<
        (Entity, &ModelRequest, &Adapted, &CallOf, &ForAgent),
        (
            Added<Admitted>,
            With<TurnCall>,
            Without<Started>,
            Without<Outcome>,
            Without<SupersededBy>,
        ),
    >,
    turns: Query<(Option<&Prompt>, Option<&Tried>)>,
    agents: Query<(
        &Conversation,
        &LastUsage,
        Option<&ContextStale>,
        Option<&ReasoningSetting>,
    )>,
    default: Res<CompactionDefault>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let settings = default.0;
    if !settings.enabled {
        return;
    }
    for (call, model, adapted, &CallOf(turn), &ForAgent(agent)) in &calls {
        let Ok((conversation, last, stale, reasoning)) = agents.get(agent) else {
            continue;
        };
        let (prompt, tried) = turns.get(turn).unwrap_or_default();
        let tried = tried.copied().unwrap_or_default();
        if tried.threshold || model.history.is_none() {
            continue;
        }
        let connection = &adapted.0;
        let probe = adapted.sent(model);
        let used = if stale.is_some() {
            0
        } else {
            last.context().unwrap_or(0)
        }
        .max(request_estimate(&probe));
        let over_window = connection
            .spec
            .input_limit()
            .is_some_and(|l| settings.should_compact(used, u64::from(l)));
        let over_fit = !over_window
            && connection
                .handler
                .0
                .request_fit(&probe, Projection::Current)
                != RequestFit::Fits;
        let end = pending_end(conversation, prompt);
        if (over_window || over_fit)
            && let Some(summarizing) = plan_automatic(
                conversation,
                &probe,
                connection,
                settings,
                end,
                CompactReason::Threshold,
            )
        {
            let route = (
                model.connection.as_ref(),
                connection,
                reasoning.and_then(|r| r.0),
            );
            if start(
                &mut commands,
                &mut notices,
                (agent, Some(turn), Some(call)),
                route,
                summarizing,
            ) {
                commands.entity(turn).insert(Tried {
                    threshold: true,
                    ..tried
                });
            }
        }
    }
}

fn nothing_to_compact(
    mut calls: Query<(&mut Decision, &Summarizing, &ForAgent), (Added<Admitted>, ModelCalls)>,
    conversations: Query<&Conversation>,
    mut notices: MessageWriter<Notice>,
) {
    for (mut decision, summarizing, &ForAgent(agent)) in &mut calls {
        if !summarizing.messages.is_empty() {
            continue;
        }
        let (why, notice) = if conversations.get(agent).is_ok_and(|c| already_compacted(c)) {
            (
                "Already compacted",
                Notice::error(agent, "Compaction failed: Already compacted"),
            )
        } else {
            (
                "Nothing to compact yet",
                Notice::info(agent, "Nothing to compact yet."),
            )
        };
        notices.write(notice);
        let why = ErrorReport::new(ErrorKind::Cancelled, why);
        decision.decide(Decider::plugin("rig-basics"), Err(why));
    }
}

fn on_compact(
    compact: On<Compact>,
    agents: Query<
        (
            &Conversation,
            Option<&Connection>,
            Option<&ReasoningSetting>,
            Has<ActiveTurn>,
        ),
        With<Agent>,
    >,
    default: Res<CompactionDefault>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let agent = compact.entity;
    let Ok((conversation, connection, reasoning, busy)) = agents.get(agent) else {
        return;
    };
    if busy {
        notices.write(Notice::turn_running(agent));
        return;
    }
    let Some(connection) = connection else {
        notices.write(Notice::no_model(agent));
        return;
    };
    let reason = CompactReason::Asked {
        focus: compact.focus.clone(),
    };
    let summarizing = Summarizing::plan(conversation, default.0.keep_recent_tokens, reason.clone())
        .unwrap_or(Summarizing {
            reason,
            replaces: Arc::from([]),
            previous: None,
            messages: Arc::from([]),
            summary: None,
            byte_budget: None,
            retried: false,
        });
    start(
        &mut commands,
        &mut notices,
        (agent, None, None),
        (None, connection, reasoning.and_then(|r| r.0)),
        summarizing,
    );
}

fn recover_from_overflow(
    replied: Query<
        (
            Entity,
            &SentTo,
            &ModelRequest,
            &Outcome,
            Option<&RetryVerdict>,
            &CallOf,
            &ForAgent,
        ),
        (ReadyToSettle, With<TurnCall>, Without<SupersededBy>),
    >,
    started: Query<&HoldOf, With<Summarizing>>,
    turns: Query<(Option<&TurnOutcome>, Option<&Tried>, Option<&Prompt>)>,
    agents: Query<(&Conversation, Option<&ReasoningSetting>)>,
    default: Res<CompactionDefault>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    if !default.0.enabled {
        return;
    }
    for (call, SentTo(connection), model, outcome, verdict, &CallOf(turn), &ForAgent(agent)) in
        &replied
    {
        let Ok((ended, tried, prompt)) = turns.get(turn) else {
            continue;
        };
        let tried = tried.copied().unwrap_or_default();
        if (tried.threshold || tried.overflow)
            && outcome.completion().is_some_and(|r| !r.stop().is_failure())
        {
            commands.entity(turn).try_remove::<Tried>();
        }
        if !verdict.is_some_and(|v| v.0 == Verdict::Overflow)
            || ended.is_some_and(|o| !matches!(o, TurnOutcome::Answered(_)))
            || started.iter().any(|&HoldOf(held)| held == call)
        {
            continue;
        }
        let report = outcome.0.as_ref().err().cloned();
        let fail_turn = |commands: &mut Commands, why: String| {
            let report = report
                .clone()
                .unwrap_or_else(|| ErrorReport::new(ErrorKind::Provider, &why));
            let failure = TurnFailure::from_report(why, &report)
                .with_class(FailureClass::Final)
                .keeping_prompt();
            commands
                .entity(turn)
                .try_insert_if_new(TurnOutcome::Failed(failure));
        };
        if tried.overflow {
            fail_turn(
                &mut commands,
                "Context overflow persisted after compaction.".to_owned(),
            );
            continue;
        }
        let Ok((conversation, reasoning)) = agents.get(agent) else {
            continue;
        };
        commands.entity(turn).insert(Tried {
            overflow: true,
            ..tried
        });
        let end = pending_end(conversation, prompt);
        let Some(summarizing) = plan_automatic(
            conversation,
            &model.request,
            connection,
            default.0,
            end,
            CompactReason::Overflow,
        ) else {
            notices.write(Notice::error(
                agent,
                "Context overflow: nothing to compact.",
            ));
            fail_turn(
                &mut commands,
                "Context overflow: nothing to compact.".to_owned(),
            );
            continue;
        };
        let route = (
            model.connection.as_ref(),
            connection,
            reasoning.and_then(|r| r.0),
        );
        if !start(
            &mut commands,
            &mut notices,
            (agent, Some(turn), Some(call)),
            route,
            summarizing,
        ) {
            fail_turn(
                &mut commands,
                "Context overflow recovery could not start.".to_owned(),
            );
        }
    }
}

fn read_replies(
    mut calls: Query<
        (Entity, &mut Summarizing, &Outcome),
        (
            ReadyToSettle,
            ModelCalls,
            Without<TurnCall>,
            Without<SummaryRead>,
        ),
    >,
    mut commands: Commands,
) {
    for (call, mut summarizing, outcome) in &mut calls {
        summarizing.summary = outcome.completion().and_then(|r| extract_summary(r).ok());
        commands.entity(call).try_insert(SummaryRead);
    }
}

fn take_summary(
    settled: On<Add<Settled>>,
    calls: Query<(
        (&CallOf, &ForAgent),
        (&Summarizing, &ModelRequest, &Outcome, Option<&RetryVerdict>),
        Option<&HoldOf>,
    )>,
    held: Query<(&Effect, &Outcome)>,
    ended: Query<&TurnOutcome>,
    mut agents: Query<(
        &mut Conversation,
        Option<&Connection>,
        Option<&ReasoningSetting>,
    )>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok(((&CallOf(turn), &ForAgent(agent)), (summarizing, model, outcome, verdict), hold)) =
        calls.get(settled.entity)
    else {
        return;
    };
    let hold = hold.map(|&HoldOf(call)| call);
    let turn_ended = ended
        .get(turn)
        .is_ok_and(|o| !matches!(o, TurnOutcome::Answered(_)));
    let Ok((mut conversation, connection, reasoning)) = agents.get_mut(agent) else {
        return;
    };

    // Hard cap of 1 opaque-overflow retry: halve char budget once and never loop.
    if !turn_ended
        && !summarizing.retried
        && verdict.is_some_and(|v| v.0 == Verdict::Overflow)
        && let Some(conn) = model.connection.as_ref().or(connection)
    {
        let halved = summarizing
            .byte_budget
            .unwrap_or_else(|| prompt_bytes(&model.request))
            / 2;
        if halved >= MIN_CHAR_BUDGET {
            let mut retry = summarizing.clone();
            retry.summary = None;
            retry.byte_budget = Some(halved);
            retry.retried = true;
            let route = (model.connection.as_ref(), conn, reasoning.and_then(|r| r.0));
            if start(
                &mut commands,
                &mut notices,
                (agent, Some(turn), hold),
                route,
                retry,
            ) {
                return;
            }
        }
    }

    let revision = conversation.revision();
    let tokens = |msgs: &[Arc<completion::Message>]| -> u64 {
        msgs.iter().map(|m| message_estimate(m) as u64).sum()
    };
    let failure =
        if turn_ended {
            Some(None)
        } else if let Err(report) = &outcome.0 {
            Some(Some(format!("Summarization failed: {report}")))
        } else {
            match &summarizing.summary {
                Some(text) if !text.trim().is_empty() => {
                    let older = (summarizing.replaces.len(), tokens(&summarizing.replaces));
                    #[cfg(feature = "tui")]
                    let taken: Vec<_> = (0..summarizing.replaces.len())
                        .filter_map(|i| conversation.entry(i))
                        .collect();
                    match apply_summary(&mut conversation, &summarizing.replaces, text) {
                        Some(spliced) => {
                            let kept_msgs = conversation.messages().get(1..).unwrap_or_default();
                            let kept = (kept_msgs.len(), tokens(kept_msgs));
                            #[cfg(feature = "tui")]
                            tui::keep(&mut commands, agent, &spliced, taken);
                            let _ = spliced;
                            notices.write(Notice::info(
                            agent,
                            format!(
                                "Compacted {} (~{} tokens) into a summary; kept {} (~{} tokens).",
                                older.0, tokens_label(older.1), kept.0, tokens_label(kept.1)
                            ),
                        ));
                            None
                        }
                        None => Some(Some(
                            "the messages it summarized changed meanwhile".to_owned(),
                        )),
                    }
                }
                Some(_) => Some(Some("summary was empty".to_owned())),
                None => match outcome.completion().map(extract_summary) {
                    Some(Ok(_)) => Some(None), // Reviewer cancelled.
                    Some(Err(why)) => Some(Some(why.to_string())),
                    None => Some(Some("no completion reply".to_owned())),
                },
            }
        };

    if let Some(err) = &failure {
        match err {
            None => notices.write(Notice::info(agent, "Compaction cancelled.")),
            Some(why) => notices.write(Notice::error(agent, format!("Compaction failed: {why}"))),
        };
    }
    if conversation.revision() != revision {
        commands.entity(agent).try_insert(ContextStale::default());
    }
    match (hold, failure) {
        (Some(call), Some(why)) if summarizing.reason == CompactReason::Overflow => {
            let msg = format!(
                "Context overflow recovery failed: {}",
                why.unwrap_or_else(|| "cancelled".to_owned())
            );
            let report = held
                .get(call)
                .ok()
                .and_then(|(_, o)| o.0.as_ref().err().cloned())
                .unwrap_or_else(|| ErrorReport::new(ErrorKind::Provider, &msg));
            let fail = TurnFailure::from_report(msg, &report)
                .with_class(FailureClass::Final)
                .keeping_prompt();
            commands
                .entity(turn)
                .try_insert_if_new(TurnOutcome::Failed(fail));
        }
        (Some(call), _) => {
            let parent = held.get(call).ok().and_then(|(e, _)| e.parent);
            commands
                .spawn((
                    TurnCall,
                    Rebuilt,
                    CallOf(turn),
                    ForAgent(agent),
                    Effect::with_parent_id(parent),
                ))
                .add_related::<SupersededBy>(&[call]);
        }
        (None, _) if !turn_ended => {
            commands.trigger(StopTurn::plugin_done(agent, "compaction", "compacted"))
        }
        (None, _) => {}
    }
}

#[cfg(feature = "tui")]
mod tui;

#[cfg(test)]
mod tests;
