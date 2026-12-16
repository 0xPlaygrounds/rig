//! Serializable progress through a sequence of summary calls and one checked splice.

use super::*;
use rig_core::catalog::ModelSpec;
use rig_core::completion::{self, CompletionRequest, Reasoning, UnsupportedOption};
use rig_core::conversation::{Conversation, Spliced};
use rig_core::serve::RequestFit;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Why a conversation is compacted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactReason {
    /// The user asked, with what to focus on, if anything.
    Asked {
        /// What the summary should focus on; may be empty.
        focus: String,
    },
    /// The context leaves less than the reserve of the model's input limit free.
    Threshold,
    /// The model refused the request as too long.
    Overflow,
}

impl CompactReason {
    /// What the user asked the summary to focus on, trimmed; empty when they named nothing or
    /// did not ask.
    pub fn focus(&self) -> &str {
        match self {
            Self::Asked { focus } => focus.trim(),
            Self::Threshold | Self::Overflow => "",
        }
    }
}

/// One summary call and the remaining work. After restoring a run, use [`Self::rebind`]
/// against the restored conversation before continuing. Review each reply before [`Self::next`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactionRun {
    /// Why.
    pub reason: CompactReason,
    /// The messages the summary replaces: the conversation before the first one kept, earlier
    /// summaries included, as it was when planned. A summary that arrives after one of them
    /// changed replaces nothing.
    pub replaces: Arc<[Arc<completion::Message>]>,
    /// The state the summary goes into: its files; the summary is written in once it is taken.
    pub state: SummaryState,
    /// The newest compaction's state, which the update prompt sends with its file lists; `None`
    /// before the first compaction.
    pub previous: Option<SummaryState>,
    /// The messages this call summarizes.
    pub messages: Arc<[Arc<completion::Message>]>,
    /// The earlier part of a turn the cut splits, summarized by the next call.
    pub turn_prefix: Option<Arc<[Arc<completion::Message>]>>,
    /// On the call for a split turn's earlier part, the history summary it follows.
    pub history: Option<String>,
    /// This call's summary, read from the model's reply before review: `None` before,
    /// and when the reply cannot be used. A reviewer after reading it may replace it, or
    /// set it to `None` to cancel the compaction.
    pub summary: Option<String>,
    /// The source of this chunk and the first message not yet sent. Keep it
    /// separate from the public fields a reviewer can edit.
    rest: Option<(Arc<[Arc<completion::Message>]>, usize)>,
    /// After a refusal as too long, the most tokens of messages a request carries: half what the
    /// refused one carried.
    ceiling: Option<u64>,
    opaque: Option<(u64, usize)>,
}

impl CompactionRun {
    /// The first summary call of a compaction of `conversation` for `reason`, keeping about
    /// `keep_recent_tokens`; `None` when nothing would be summarized.
    pub fn plan(
        conversation: &rig_core::conversation::Conversation,
        keep_recent_tokens: u64,
        reason: CompactReason,
    ) -> Option<Self> {
        let overflowed = reason == CompactReason::Overflow;
        let prepared = prepare_compaction(conversation, keep_recent_tokens, overflowed)?;
        Some(Self::of(prepared, reason))
    }

    /// The first summary call of a compaction of `conversation` for `reason` that keeps from
    /// message `first_kept`, as a plugin that cuts its own way plans it; `None` when nothing
    /// would be summarized or a tool result would be kept without its call
    /// ([`prepare_compaction_at`]).
    pub fn plan_at(
        conversation: &rig_core::conversation::Conversation,
        first_kept: usize,
        reason: CompactReason,
    ) -> Option<Self> {
        let prepared = prepare_compaction_at(conversation, first_kept)?;
        Some(Self::of(prepared, reason))
    }

    /// The first summary call of the compaction `prepared` for `reason`.
    pub fn of(prepared: CompactionPreparation, reason: CompactReason) -> Self {
        let previous = prepared.previous;
        let state = SummaryState {
            summary: String::new(),
            read_files: prepared.files.read_files,
            modified_files: prepared.files.modified_files,
        };
        let (messages, turn_prefix, history) = match prepared.to_summarize.is_empty() {
            // Rewrite an existing checkpoint rather than appending another split-turn
            // block verbatim each time a single long turn crosses the window.
            true => {
                let first = previous.is_none() && !prepared.turn_prefix.is_empty();
                (prepared.turn_prefix, None, first.then(|| no_history(None)))
            }
            false => {
                let prefix =
                    (!prepared.turn_prefix.is_empty()).then(|| prepared.turn_prefix.into());
                (prepared.to_summarize, prefix, None)
            }
        };
        Self {
            reason,
            replaces: prepared.replaces.into(),
            state,
            previous,
            messages: messages.into(),
            turn_prefix,
            history,
            summary: None,
            rest: None,
            ceiling: None,
            opaque: None,
        }
    }

    /// Messages in later history chunks.
    pub fn remaining(&self) -> usize {
        self.rest
            .as_ref()
            .map_or(0, |(source, at)| source.len().saturating_sub(*at))
    }
    /// What this call's reply is called in a failure: the history summary or the turn prefix's.
    pub fn label(&self) -> &'static str {
        match self.history {
            Some(_) => "Turn prefix summarization",
            None => "Summarization",
        }
    }

    /// The request of this call to `spec`, with the agent's `reasoning` effort, its messages held
    /// to the room the model leaves a summary and, after a refusal as too long, to half what the
    /// refused request carried.
    ///
    /// # Errors
    ///
    /// When `spec` does not take the request's options.
    pub fn request(
        &self,
        spec: &ModelSpec,
        reasoning: Option<Reasoning>,
    ) -> Result<CompletionRequest, UnsupportedOption> {
        let focus = self.reason.focus();
        // Both request builders already clamp to the model's own budget.
        let budget = self.ceiling;
        match self.history {
            Some(_) => turn_prefix_request(&self.messages, focus, spec, reasoning, budget),
            None => {
                let previous = (self.previous.as_ref(), focus);
                summary_request(&self.messages, previous, spec, reasoning, budget)
            }
        }
    }

    /// The most tokens of serialized messages this call's request carries to `spec`: what the
    /// model takes beside the prompt and a summary's room, and after a refusal as too long, the
    /// [`ceiling`](Self::ceiling) too. `None` when neither is known.
    fn budget(&self, spec: &ModelSpec) -> Option<u64> {
        let focus = self.reason.focus();
        let most = match self.history {
            Some(_) => turn_prefix_budget(focus, spec),
            None => summary_budget((self.previous.as_ref(), focus), spec),
        };
        most.into_iter().chain(self.ceiling).min()
    }

    /// This call cut to the history that fits one request to `spec`, the rest of it left for the
    /// next calls. An oversized split turn updates the history in chunks too.
    fn fit(mut self, spec: &ModelSpec) -> Self {
        let (source, at) = self
            .rest
            .take()
            .unwrap_or_else(|| (self.messages.clone(), 0));
        let pending = source.get(at..).unwrap_or_default();
        let fit =
            |budget: Option<u64>| budget.map_or(pending.len(), |limit| fit_prefix(pending, limit));
        let mut take = fit(self.budget(spec));
        if take < pending.len()
            && let Some(summary) = self.history.take()
        {
            // The update prompt includes the previous checkpoint, so fit it anew.
            self.previous = Some(SummaryState {
                summary,
                ..Default::default()
            });
            take = fit(self.budget(spec));
        }
        if at != 0 || take < pending.len() {
            self.messages = pending.get(..take).unwrap_or(pending).into();
        }
        if take < pending.len() {
            self.rest = Some((source, at + take));
        }
        self
    }

    /// Probe complete requests, including the previous checkpoint and the prompt framing.
    pub fn admitted(
        self,
        spec: &ModelSpec,
        check: impl Fn(&CompletionRequest) -> RequestFit,
        reasoning: Option<Reasoning>,
    ) -> Result<Option<(Self, CompletionRequest)>, UnsupportedOption> {
        let probe = |plan: Self| {
            let chunk = plan.fit(spec);
            let request = chunk.request(spec, reasoning)?;
            let fit = check(&request);
            Ok::<_, UnsupportedOption>((chunk, request, fit))
        };
        let within_opaque = |request: &CompletionRequest| {
            self.opaque.is_none_or(|(tokens, bytes)| {
                let (rt, rb) = measure(&request.chat_history);
                rt <= tokens && rb <= bytes
            })
        };
        let (chunk, request, fit) = probe(self.clone())?;
        if chunk.budget(spec) == Some(0) {
            return Ok(None);
        }
        if fit == RequestFit::Fits && within_opaque(&request) {
            return Ok(Some((chunk, request)));
        }
        let search =
            |use_opaque: bool| -> Result<Option<(Self, CompletionRequest)>, UnsupportedOption> {
                let mut best = None;
                let (mut low, mut high) = (1, chunk.sent(spec));
                while low <= high {
                    let middle = low + (high - low) / 2;
                    let mut plan = self.clone();
                    plan.ceiling = Some(middle);
                    let (candidate, request, fit) = probe(plan)?;
                    let ok = fit == RequestFit::Fits
                        && (!use_opaque || within_opaque(&request))
                        && candidate.budget(spec) != Some(0);
                    if ok {
                        best = Some((candidate, request));
                        low = middle + 1;
                    } else {
                        high = middle - 1;
                    }
                }
                Ok(best)
            };
        let best = search(true)?;
        if best.is_some() || self.opaque.is_none() {
            return Ok(best);
        }
        // A provisional halved opaque bound can fall below fixed prompt framing even when the
        // remote transport still accepts a smaller chunk. Fall back to declared admission only.
        if fit == RequestFit::Fits {
            return Ok(Some((chunk, request)));
        }
        search(false)
    }

    /// The next call to fit, updating this checkpoint or summarizing the split turn.
    pub fn next(&self, summary: &str) -> Option<Self> {
        if self.rest.is_none() && self.turn_prefix.is_none() {
            return None;
        }
        let mut next = self.clone();
        next.summary = None;
        next.ceiling = None;
        if next.rest.is_some() {
            summary.clone_into(&mut next.previous.get_or_insert_default().summary);
        } else {
            next.messages = next.turn_prefix.take()?;
            next.history = Some(summary.into());
        }
        Some(next)
    }

    /// The tokens of the messages this call's request to `spec` carries.
    fn sent(&self, spec: &ModelSpec) -> u64 {
        let text = match (self.history.as_ref(), self.budget(spec)) {
            (Some(_), budget) => serialize_turn_prefix(&self.messages, budget),
            (None, Some(budget)) => serialize_bounded(&self.messages, budget),
            (None, None) => serialize_conversation(&self.messages),
        };
        request_tokens((None, None), &[completion::Message::user(text)], None)
    }

    /// This call again after its request to `spec` was refused as too long, carrying half the
    /// tokens of messages it carried. Stop at zero or when the ceiling no longer decreases.
    pub fn overflowed(&self, spec: &ModelSpec, request: &CompletionRequest) -> Option<Self> {
        let ceiling = self.sent(spec) / 2;
        if ceiling == 0 || self.ceiling.is_some_and(|limit| ceiling >= limit) {
            return None;
        }
        let mut retry = self.clone();
        if let Some((source, at)) = retry.rest.take() {
            retry.messages = self
                .messages
                .iter()
                .chain(source.get(at..)?)
                .cloned()
                .collect();
        }
        // A rejected summary calibrates the next probe in both units. A turn refusal
        // alone cannot justify halving the room available to a protected prompt.
        let (tokens, bytes) = measure(&request.chat_history);
        retry.tighten(tokens / 2, bytes / 2);
        retry.ceiling = Some(ceiling);
        retry.summary = None;
        Some(retry)
    }

    /// Reconnect deserialized prefix pointers only if all the messages still match.
    pub fn rebind(&mut self, conversation: &Conversation) -> bool {
        let Some(prefix) = conversation.messages().get(..self.replaces.len()) else {
            return false;
        };
        if prefix != self.replaces.as_ref() {
            return false;
        }
        self.replaces = prefix.into();
        true
    }

    /// Check that the original messages are still present by identity.
    pub fn unchanged(&self, conversation: &Conversation) -> bool {
        still_reads(conversation, &self.replaces)
    }

    /// Learn provisional bounds from an opaque refusal. A rejected size rules out
    /// that size or larger, but not necessarily half that size.
    pub fn refused(&mut self, messages: &[Arc<completion::Message>]) {
        let (t, b) = measure(messages);
        self.tighten(t.saturating_sub(1), b.saturating_sub(1));
    }

    fn tighten(&mut self, tokens: u64, bytes: usize) {
        let (old_t, old_b) = self.opaque.unwrap_or((u64::MAX, usize::MAX));
        self.opaque = Some((old_t.min(tokens), old_b.min(bytes)));
    }

    /// Apply the final reviewed text or extend an uncommitted cut up to `last`,
    /// the first protected message. `candidate` contains only fixed request framing.
    /// Fails without editing if the source changed, no room is made or no cut fits.
    pub fn finish(
        &self,
        conversation: &mut Conversation,
        text: String,
        last: usize,
        candidate: &CompletionRequest,
        check: impl Fn(&CompletionRequest) -> RequestFit,
    ) -> Result<CompactionProgress, &'static str> {
        const CHANGED: &str = "the messages it summarized changed meanwhile";
        if text.trim().is_empty() || self.rest.is_some() || self.turn_prefix.is_some() {
            return Err("incomplete summary");
        }
        let end = self.replaces.len();
        let older = estimate_tokens(&self.replaces);
        let summary = match &self.history {
            Some(history) => merge_split_turn(history, &text),
            None => text,
        };
        let state = SummaryState {
            summary,
            ..self.state.clone()
        };
        // Automatic compaction must make room. A manual checkpoint can be useful
        // even when it summarizes only a few words.
        if !matches!(self.reason, CompactReason::Asked { .. })
            && let Some(text) = state.message()
            && estimate_tokens(&[completion::Message::user(text)]) >= older
        {
            return Err("the checkpoint would not reduce context");
        }
        if end > last || !self.unchanged(conversation) {
            return Err(CHANGED);
        }
        let fits = |cut| {
            let mut view = conversation.request_view();
            let Some(prefix) = conversation.messages().get(..cut) else {
                return false;
            };
            if apply_summary(&mut view, prefix, &state).is_none() {
                return false;
            }
            let mut request = candidate.clone();
            request.chat_history.extend(view.into_messages());
            check(&request) == RequestFit::Fits
                && (cut == last
                    || self.opaque.is_none_or(|(tokens, bytes)| {
                        let (t, b) = measure(&request.chat_history);
                        t <= tokens && b <= bytes
                    }))
        };
        if !fits(end) {
            if end < last && fits(last) && !matches!(self.reason, CompactReason::Asked { .. }) {
                // Extend only the uncommitted checkpoint. Never summarize the prompt itself.
                let mut low = end;
                let mut high = last;
                while high - low > 1 {
                    let middle = low + (high - low) / 2;
                    if fits(middle) {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                if let Some(mut plan) = Self::plan_at(conversation, high, self.reason.clone()) {
                    plan.messages = plan.replaces.get(end..).unwrap_or_default().into();
                    plan.turn_prefix = None;
                    plan.history = None;
                    plan.previous = Some(state);
                    plan.opaque = self.opaque;
                    return Ok(CompactionProgress::Continue(Box::new(plan)));
                }
            }
            return Err(
                "the reviewed checkpoint and remaining conversation exceed the transport limit",
            );
        }
        apply_summary(conversation, &self.replaces, &state)
            .map(CompactionProgress::Spliced)
            .ok_or(CHANGED)
    }
}

/// Result of reviewing the last chunk.
#[derive(Debug)]
pub enum CompactionProgress {
    /// Summarize the additional prefix before committing.
    Continue(Box<CompactionRun>),
    /// Applied the checkpoint once.
    Spliced(Spliced),
}
fn measure(messages: &[Arc<completion::Message>]) -> (u64, usize) {
    (
        request_tokens((None, None), messages, None),
        // Replay carries full tool results, unlike the bounded summary transcript.
        pi::transcript_parts(messages, usize::MAX)
            .iter()
            .map(String::len)
            .sum(),
    )
}

/// Whether `conversation` still starts with the very messages of `replaces`, as a compaction
/// read them.
fn still_reads(conversation: &Conversation, replaces: &[Arc<completion::Message>]) -> bool {
    let now = conversation.messages().get(..replaces.len());
    now.is_some_and(|now| {
        now.iter()
            .zip(replaces)
            .all(|(now, read)| Arc::ptr_eq(now, read))
    })
}
