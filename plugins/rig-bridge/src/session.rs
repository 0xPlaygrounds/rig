//! A harness kept running for one conversation, and the handler that makes
//! it a model. A session answers one request at a time: it streams what the
//! model says until the model calls a tool or its turn ends. A tool call is
//! handed to Rig as an ordinary tool call and its MCP request stays open; the
//! request that carries the results answers it, and the same harness turn
//! goes on. What the user said meanwhile is given to the harness as a
//! message of the user's, never as tool output: for its running turn if it
//! takes one, and else as its next prompt, answered in the same reply.
//!
//! Rig owns the conversation. A request continues a session only when its
//! history is the one the session answered plus what came since. Any other
//! request starts a new harness: on the session a harness [saved](crate::saved)
//! when its history stood where the request goes on from, and else with the
//! history written out as text.
//!
//! A reply that is dropped stops the harness's turn, not the harness: the
//! session waits for what the user says next.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use rig_harness::prelude::{Notice, Processes};
use rig_harness::rig_core::completion::{
    AssistantContent, CompletionRequest, Effort, FinishReason, Message, Reasoning, ToolDefinition,
    UnsupportedOption, Usage,
};
use rig_harness::rig_core::conversation::STOPPED;
use rig_harness::rig_core::effect::{self, EffectKind, FamilyDescriptor, HandlerDescriptor};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport, FailureClass};
use rig_harness::rig_core::message::{
    Api, DocumentSourceKind, Image, MimeType, Origin, ToolResult, ToolResultContent, UserContent,
};
use rig_harness::rig_core::operation::Finish;
use rig_harness::rig_core::serve::{Dispatch, Projection, Reply, RequestFit, Serve};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::time::Instant;

use crate::commands::BridgeSignal;
use crate::harness::{
    Call, ContextSnapshot, Event, Harness, Launch, Outcome, Part, Prompt, Running, Steer, Vendor,
    failure, lock,
};
use crate::mcp::McpHost;
use crate::saved::{self, Record, Reply as Replied, SessionDir, Stand};

#[cfg(test)]
mod tests;

/// How long a reply stays open after a tool call for the calls made beside
/// it. A harness makes parallel calls one request each, so the first cannot
/// say how many follow; a call that arrives later starts the next reply. A
/// reply also stays open until the inference that made the call is counted.
const SETTLE: Duration = Duration::from_millis(50);

/// Maximum time a pending `Began` counter may delay settling an open tool call.
const COUNT_SETTLE: Duration = Duration::from_secs(2);

/// How long a harness told that the tools changed has to list them again.
const RELIST: Duration = Duration::from_secs(5);

/// How long a harness has to say it took a message for its running turn
/// before the message waits to be its next prompt instead.
const STEER: Duration = Duration::from_secs(10);

/// How long a harness has to end a turn it was asked to stop. One that does
/// not is ended itself.
const STOP: Duration = Duration::from_secs(10);

/// The input limit a new session's opening is held to when the model's is
/// not known ([`replay_budget`]).
const FALLBACK_CONTEXT_TOKENS: u64 = 200_000;

/// Tokens an image of a new session's opening counts for, as Rig estimates
/// an attachment.
const IMAGE_TOKENS: u64 = 1_200;

/// The code of a report that a request does not fit the model's window.
const CONTEXT_OVERFLOW: &str = "context_length_exceeded";

/// Minimum input tokens before consecutive warm prompts with zero cached tokens
/// trigger a cache-drop warning (below this, providers may skip caching).
const CACHE_WARN_MIN_INPUT: u64 = 2048;

/// Per-vendor runtime counters and diagnostics shown by `/bridge status` and
/// `/bridge usage`.
#[derive(Debug, Clone, Default)]
pub(crate) struct VendorStats {
    pub calls: u64,
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
    pub last_model: Option<String>,
    pub last_context_tokens: Option<u64>,
    pub last_context_limit: Option<u32>,
    pub last_note: Option<String>,
}

/// Summary of one warm idle harness process.
#[derive(Debug, Clone)]
pub(crate) struct WarmSession {
    pub vendor: Vendor,
    pub model: String,
    pub effort: Option<Effort>,
    pub turns: u32,
    pub relists: bool,
    pub context_tokens: Option<u64>,
    pub context_limit: Option<u32>,
}

/// Warm sessions and vendor totals shown together by `/bridge status`.
#[derive(Debug, Clone)]
pub(crate) struct BridgeSnapshot {
    /// Where each conversation's directory is kept.
    pub kept_root: PathBuf,
    pub warm: Vec<WarmSession>,
    pub vendors: BTreeMap<Vendor, VendorStats>,
}

/// What the bridge's models share: where harnesses run and the sessions
/// waiting for their next request.
pub(crate) struct Bridge {
    pub(crate) runtime: tokio::runtime::Handle,
    pub(crate) processes: Processes,
    mcp: McpHost,
    /// Waiting sessions, the most recently used last.
    waiting: Mutex<VecDeque<Session>>,
    /// How many sessions may wait. The least recently used is ended first.
    limit: usize,
    /// The project Rig works in, when it is known.
    project: Option<PathBuf>,
    /// Disk-backed root directory where the probes' scratch dirs live.
    pub(crate) scratch_root: PathBuf,
    /// Where each session's directory is, and stays once its conversation
    /// can go on from it.
    kept_root: PathBuf,
    /// Requests being answered, each identified by its reply channel.
    flights: Mutex<Vec<Flown>>,
    /// Told when one of them is answered or given up.
    landed: Notify,
    /// Per-vendor usage and diagnostic state.
    stats: Mutex<BTreeMap<Vendor, VendorStats>>,
    /// A handler built before a window update still needs it for its next cold replay.
    windows: Mutex<BTreeMap<(Vendor, String), u32>>,
    /// Optional channel for notices and runtime context window updates.
    signals: Option<mpsc::UnboundedSender<BridgeSignal>>,
}

struct Flown {
    setup: Setup,
    history: Vec<Arc<Message>>,
    written: mpsc::UnboundedSender<Wrote>,
}

/// A request being answered, until it is dropped.
struct Flight<'a> {
    bridge: &'a Bridge,
    out: &'a mpsc::UnboundedSender<Wrote>,
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        lock(&self.bridge.flights).retain(|flight| !flight.written.same_channel(self.out));
        self.bridge.landed.notify_waiters();
    }
}

impl Bridge {
    pub(crate) fn new(
        runtime: tokio::runtime::Handle,
        processes: Processes,
        limit: usize,
        project: Option<PathBuf>,
        scratch_root: PathBuf,
        kept_root: PathBuf,
    ) -> Self {
        Self {
            project,
            runtime,
            processes,
            mcp: McpHost::default(),
            waiting: Mutex::default(),
            limit,
            scratch_root,
            kept_root,
            flights: Mutex::default(),
            landed: Notify::new(),
            stats: Mutex::default(),
            windows: Mutex::default(),
            signals: None,
        }
    }

    pub(crate) fn with_signals(mut self, signals: mpsc::UnboundedSender<BridgeSignal>) -> Self {
        self.signals = Some(signals);
        self
    }

    pub(crate) fn signal(&self, signal: BridgeSignal) {
        // Publish window changes in the same order replay observes them.
        let mut windows;
        if let BridgeSignal::Window {
            vendor,
            model,
            limit,
        } = &signal
        {
            windows = lock(&self.windows);
            windows.insert((*vendor, model.clone()), *limit);
        }
        if let Some(signals) = &self.signals {
            let _ = signals.send(signal);
        }
    }

    /// Marks a request for `history` under `setup`, answered into `out`, as
    /// being answered, once the requests it goes on from whose replies were
    /// dropped are given up: the turn of one is being stopped, and its
    /// session is the one to go on in once it waits.
    async fn fly<'a>(
        &'a self,
        setup: &Setup,
        history: &[Arc<Message>],
        out: &'a mpsc::UnboundedSender<Wrote>,
    ) -> Flight<'a> {
        let earlier = |flight: &Flown| {
            flight.written.is_closed()
                && flight.setup.fits(setup, true)
                && flight.history.len() < history.len()
                && history_matches(&flight.history, history)
        };
        let landed = async {
            loop {
                let landed = self.landed.notified();
                tokio::pin!(landed);
                landed.as_mut().enable();
                if !lock(&self.flights).iter().any(earlier) {
                    return;
                }
                landed.await;
            }
        };
        let _ = tokio::time::timeout(STOP.saturating_mul(2), landed).await;
        lock(&self.flights).push(Flown {
            setup: setup.clone(),
            history: history.to_vec(),
            written: out.clone(),
        });
        Flight { bridge: self, out }
    }

    /// The kept directory of a saved session that `history` goes on from,
    /// with its saved stand and what to send it. The session is one of the
    /// same model and system prompt, and of the same tools unless a saved
    /// session takes others (`retools`).
    fn saved(
        &self,
        vendor: Vendor,
        retools: bool,
        setup: &Setup,
        history: &[Arc<Message>],
    ) -> Option<(SessionDir, Resumed, Vec<Part>)> {
        let system = saved::digest(&setup.system);
        let tools = setup.tools_digest();
        let keys = std::cell::OnceCell::new();
        let (dir, name, (seen, parts, last_reply)) =
            saved::find(&self.kept_root, |record, stands| {
                if (record.vendor.as_str(), &record.model, &record.system)
                    != (vendor.as_str(), &setup.model, &system)
                    || (!retools && record.tools != tools)
                {
                    return None;
                }
                let keys =
                    keys.get_or_init(|| saved::prefixes(history.iter().map(|m| digested(m))));
                if keys.get(stands.seen) != Some(&stands.key) {
                    return None;
                }
                let (seen, after) = history.split_at_checked(stands.seen)?;
                let (Next::Prompt(parts), previous) =
                    continuation(after, 0, &stands.said, |key, reply| *key == reply.digest())?
                else {
                    return None;
                };
                Some((seen, parts, previous))
            })?;
        let resumed = Resumed {
            name,
            seen: seen.to_vec(),
            last_reply,
        };
        Some((dir, resumed, parts))
    }

    /// Stops every warm idle harness process. What each saved stays.
    pub(crate) fn reset(&self) -> usize {
        let ended = std::mem::take(&mut *lock(&self.waiting));
        ended.len()
    }

    /// Removes idle saved sessions from disk, leaving any held by a live
    /// session intact.
    pub(crate) fn prune(&self) -> usize {
        saved::prune(&self.kept_root)
    }

    /// Current warm sessions and per-vendor counters.
    pub(crate) fn snapshot(&self) -> BridgeSnapshot {
        let warm = lock(&self.waiting)
            .iter()
            .map(|session| WarmSession {
                vendor: session.vendor,
                model: session.setup.model.clone(),
                effort: session.setup.effort,
                turns: session.turns,
                relists: session.running.tools.relists(),
                context_tokens: session.last_context_tokens,
                context_limit: session.context_limit,
            })
            .collect();
        BridgeSnapshot {
            kept_root: self.kept_root.clone(),
            warm,
            vendors: self.vendor_stats(),
        }
    }

    pub(crate) fn vendor_stats(&self) -> BTreeMap<Vendor, VendorStats> {
        lock(&self.stats).clone()
    }

    fn record_usage(&self, vendor: Vendor, model: &str, usage: &Usage, context_limit: Option<u32>) {
        let mut stats = lock(&self.stats);
        let entry = stats.entry(vendor).or_default();
        entry.calls = entry.calls.saturating_add(1);
        if entry.last_model.as_deref() != Some(model) {
            entry.last_context_tokens = None;
            entry.last_context_limit = None;
            entry.last_model = Some(model.to_owned());
        }
        entry.input_tokens = entry
            .input_tokens
            .saturating_add(usage.input_tokens.unwrap_or(0));
        entry.cached_input_tokens = entry
            .cached_input_tokens
            .saturating_add(usage.cached_input_tokens.unwrap_or(0));
        entry.output_tokens = entry
            .output_tokens
            .saturating_add(usage.output_tokens.unwrap_or(0));
        if let Some(ctx) = usage.context_tokens().filter(|tokens| *tokens > 0) {
            entry.last_context_tokens = Some(ctx);
            entry.last_context_limit = context_limit;
        }
    }

    fn record_note(&self, vendor: Vendor, note: String) {
        lock(&self.stats).entry(vendor).or_default().last_note = Some(note);
    }

    /// The waiting session `history` continues, with what to send it.
    /// Any idle session whose harness has already exited is pruned so the
    /// conversation transparently starts a fresh process.
    fn resume(
        &self,
        setup: &Setup,
        history: &[Arc<Message>],
    ) -> Result<(Session, Next), &'static str> {
        let mut reason = "no matching warm session";
        let (found, dead) = {
            let mut waiting = lock(&self.waiting);
            let (alive, dead): (VecDeque<_>, VecDeque<_>) = waiting
                .drain(..)
                .partition(|session| !session.running.prompts.is_closed());
            *waiting = alive;
            let found = waiting
                .iter()
                .enumerate()
                .rev()
                .find_map(|(index, session)| {
                    if !session
                        .setup
                        .fits(setup, session.changes_effort && session.open.is_empty())
                    {
                        return None;
                    }
                    reason = "history or pending results did not match";
                    session.next(history).map(|next| (index, next))
                })
                .and_then(|(index, next)| waiting.remove(index).map(|session| (session, next)));
            (found, dead)
        };
        drop(dead);
        found.ok_or(reason)
    }

    /// Keeps `session` for its next request, ending those past the limit.
    fn keep(&self, mut session: Session) {
        if session.compacted {
            return;
        }
        // An open tool call leaves the saved conversation mid-turn.
        if session.open.is_empty() {
            session.record(true);
        }
        // At most one session is over the limit. Drop it outside the lock.
        let _ended = {
            let mut waiting = lock(&self.waiting);
            waiting.push_back(session);
            if waiting.len() > self.limit {
                waiting.pop_front()
            } else {
                None
            }
        };
    }
}

/// What a session was started with. A request with another setup needs
/// another session.
#[derive(Clone, PartialEq)]
struct Setup {
    program: PathBuf,
    model: String,
    effort: Option<Effort>,
    system: String,
    tools: Arc<[Arc<ToolDefinition>]>,
}

impl Setup {
    /// Whether a session with this setup can serve `other`: the same in
    /// all but the tools (which a running harness can be given anew) and,
    /// when `changes_effort` is true, the reasoning effort.
    fn fits(&self, other: &Self, changes_effort: bool) -> bool {
        (&self.program, &self.model, &self.system) == (&other.program, &other.model, &other.system)
            && (changes_effort || self.effort == other.effort)
    }

    /// The digest of the tools' names, descriptions, and schemas, for the
    /// record of a saved session.
    fn tools_digest(&self) -> String {
        let items: Vec<_> = self
            .tools
            .iter()
            .map(|tool| (tool.name.as_str(), &tool.description, &tool.parameters))
            .collect();
        saved::digest(&serde_json::to_string(&items).unwrap_or_default())
    }
}

/// A harness's model as an effect handler.
#[derive(Clone)]
pub(crate) struct Model {
    pub bridge: Arc<Bridge>,
    pub harness: Arc<dyn Harness>,
    /// The harness's program.
    pub program: PathBuf,
    /// The catalog vendor the model is filed under.
    pub vendor: Vendor,
    /// The model's id, as the harness names it.
    pub model: String,
    /// The model's catalog input limit, when known.
    pub context_limit: Option<u32>,
}

impl Serve for Model {
    fn restore_window(&self, limit: u32) -> Option<u32> {
        Some(
            *lock(&self.bridge.windows)
                .entry((self.vendor, self.model.clone()))
                .or_insert(limit),
        )
    }

    fn request_fit(&self, request: &CompletionRequest, projection: Projection) -> RequestFit {
        let (setup, history) = self.project(request);
        if projection == Projection::Current {
            for session in lock(&self.bridge.waiting).iter().rev() {
                if !session.running.prompts.is_closed()
                    && session
                        .setup
                        .fits(&setup, session.changes_effort && session.open.is_empty())
                    && let Some(next) = session.next(&history)
                {
                    return match next {
                        Next::Prompt(parts) => self.prompt_fit(session.queued.iter().chain(&parts)),
                        Next::Results { .. } => RequestFit::Fits,
                    };
                }
            }
            if let Some((_, _, parts)) =
                self.bridge
                    .saved(self.vendor, self.harness.retools_saved(), &setup, &history)
            {
                return self.prompt_fit(parts.iter());
            }
        }
        self.cold_fit(&setup, &opening(&history))
    }

    fn descriptor(&self) -> HandlerDescriptor {
        let label = format!("{}/{}", self.vendor, self.model);
        HandlerDescriptor {
            key: effect::model_key(&label),
            family: FamilyDescriptor::Completion {
                model: label.into(),
                capabilities: Default::default(),
            },
            layers: Vec::new(),
        }
    }

    /// Answers a completion on the session its history continues, or a new
    /// one. Dropping the reply ends the harness.
    async fn serve(&self, kind: EffectKind, _dispatch: Dispatch) -> Reply {
        let EffectKind::Completion { request, .. } = kind else {
            return Reply::Outcome(Err(ErrorReport::new(
                ErrorKind::Internal,
                format!("a model was sent {}", kind.name()),
            )));
        };
        let (out, mut written) = mpsc::unbounded_channel();
        self.bridge.runtime.spawn(self.clone().run(request, out));
        let origin = Origin::new(
            Api::from_static("bridge"),
            self.vendor.as_str(),
            self.model.clone(),
        );
        Reply::written(origin, |mut writer| async move {
            while let Some(wrote) = written.recv().await {
                let sent = match wrote {
                    Wrote::Text(text) => writer.text(text).await,
                    Wrote::Reasoning(text) => writer.reasoning(text).await,
                    Wrote::Call { name, arguments } => writer.tool_call(name, arguments).await,
                    Wrote::Finish(finish) => {
                        let _ = writer.finish(*finish).await;
                        return;
                    }
                    Wrote::Failed(why) => {
                        let _ = writer.error(why).await;
                        return;
                    }
                };
                if sent.is_err() {
                    return;
                }
            }
        })
    }

    /// A harness takes a prompt, a model and an effort: the sampling,
    /// length, tool choice, output schema and reasoning budget of a request
    /// are left out.
    fn check(&self, kind: &EffectKind) -> Vec<UnsupportedOption> {
        let EffectKind::Completion { request, .. } = kind else {
            return Vec::new();
        };
        let budgeted = matches!(request.options.reasoning, Some(Reasoning::Budget { .. }));
        [
            ("temperature", request.temperature.is_some()),
            ("max_tokens", request.max_tokens.is_some()),
            ("tool_choice", request.tool_choice.is_some()),
            ("output_schema", request.output_schema.is_some()),
            ("reasoning", budgeted),
        ]
        .into_iter()
        .filter_map(|(option, set)| set.then_some(option))
        .map(|option| {
            UnsupportedOption::new(
                option,
                self.vendor.as_str(),
                self.model.clone(),
                "the program takes no such option",
            )
        })
        .collect()
    }
}

/// What a step writes into its reply.
enum Wrote {
    Text(String),
    Reasoning(String),
    Call { name: String, arguments: Value },
    Finish(Box<Finish>),
    Failed(ErrorReport),
}

impl Model {
    fn project(&self, request: &CompletionRequest) -> (Setup, Vec<Arc<Message>>) {
        let (mut system, history) = split(&request.chat_history);
        // Grok retains its discovery tools with an empty Rig tool set. Include
        // that distinction in the session key so a later grant gets a fresh note.
        if self.vendor == Vendor::GrokBuild && request.tools.is_empty() {
            if !system.is_empty() {
                system.push_str("\n\n");
            }
            system
                .push_str("Rig offers no tools here. Answer directly without searching for tools.");
        }
        let setup = Setup {
            program: self.program.clone(),
            model: self.model.clone(),
            effort: match request.options.reasoning {
                Some(Reasoning::Effort(effort)) => Some(effort),
                _ => None,
            },
            system,
            tools: request.tools.iter().cloned().collect(),
        };
        (setup, history)
    }

    fn input_limit(&self) -> Option<u32> {
        lock(&self.bridge.windows)
            .get(&(self.vendor, self.model.clone()))
            .copied()
            .or(self.context_limit)
    }

    async fn run(self, request: Arc<CompletionRequest>, out: mpsc::UnboundedSender<Wrote>) {
        let _ = out.send(match self.answer(&request, &out).await {
            Ok(Some(finish)) => Wrote::Finish(Box::new(finish)),
            Err(why) => Wrote::Failed(why),
            Ok(None) => return,
        });
    }

    /// Streams one reply into `out` and keeps the session for the next.
    /// `None` when the reply was dropped: the turn it answered is stopped,
    /// and its session waits for what the user says next.
    async fn answer(
        &self,
        request: &CompletionRequest,
        out: &mpsc::UnboundedSender<Wrote>,
    ) -> Result<Option<Finish>, ErrorReport> {
        let (setup, history) = self.project(request);
        let _flight = self.bridge.fly(&setup, &history, out).await;
        // A reply dropped meanwhile is seen below, with a session to stop:
        // one dropped here would be ended in the middle of its turn.
        let (mut session, mut retry) = self.open(setup, &history).await?;
        // Collect what this reply says separately so a refused prompt leaves
        // `session.last_reply` untouched.
        let mut said = None;
        let finish = loop {
            // A reply that is dropped is stopped, whatever of it is ready.
            let streamed = tokio::select! {
                biased;
                () = out.closed() => None,
                streamed = session.answer(&mut said, out, &self.bridge) => Some(streamed),
            };
            match streamed {
                None => {
                    let stopped = session.stop().await;
                    let note = match stopped {
                        true => "stopped a turn: its session waits for what is said next",
                        false => "a turn could not be stopped: its session was ended",
                    };
                    self.bridge.record_note(self.vendor, note.to_owned());
                    if stopped {
                        session.seen = history;
                        session.last_reply = Replied::Cut(said.unwrap_or_default().text);
                        self.bridge.keep(session);
                    }
                    return Ok(None);
                }
                Some(Ok(finish)) => break finish,
                // The harness is as it was before the prompt: its session
                // waits, where it last stood, for what is said next. One
                // that answered nothing yet has nowhere to stand.
                Some(Err(Failed::Refused(why))) => {
                    if !session.seen.is_empty() {
                        session.queued = std::mem::take(&mut session.unread);
                        session.prompts = session.prompts.saturating_sub(1);
                        self.bridge.keep(session);
                    }
                    return Err(why);
                }
                Some(Err(Failed::Ended(why))) => {
                    let Some(setup) = retry.take().filter(|_| said.is_none() && reopens(&why))
                    else {
                        return Err(why);
                    };
                    self.bridge.record_note(
                        self.vendor,
                        format!("restarted warm session after error before output: {why}"),
                    );
                    drop(session);
                    session = self.start(setup, &history).await?;
                }
            }
        };
        session.turns = session.turns.saturating_add(1);
        if let Some(ctx) = finish.usage.context_tokens().filter(|tokens| *tokens > 0) {
            session.last_context_tokens = Some(ctx);
        }
        self.bridge.record_usage(
            self.vendor,
            &self.model,
            &finish.usage,
            session.context_limit,
        );
        let (health, cache_note) = session.cache_health.observe(session.prompts, &finish.usage);
        session.cache_health = health;
        if let Some(note) = cache_note {
            self.bridge.record_note(self.vendor, note.clone());
            self.bridge.signal(BridgeSignal::Notice {
                notice: Notice::warn(
                    None,
                    format!("rig-bridge ({}/{}): {note}", self.vendor, self.model),
                ),
                release: None,
            });
        }
        session.seen = history;
        session.last_reply = Replied::Whole(said.unwrap_or_default());
        self.bridge.keep(session);
        Ok(Some(finish))
    }

    /// Send the continuation or start cold. Only a resumed prompt keeps its
    /// setup for a single cold retry. A tool handoff cannot be retried.
    async fn open(
        &self,
        setup: Setup,
        history: &[Arc<Message>],
    ) -> Result<(Session, Option<Setup>), ErrorReport> {
        // A session that cannot take what is next, its harness gone or a
        // call given up, is ended: the conversation goes on in a new one.
        let mut reason = match self.bridge.resume(&setup, history) {
            Err(reason) => reason,
            Ok((mut session, next)) => {
                let is_prompt = matches!(next, Next::Prompt(_));
                if let Next::Prompt(parts) = &next
                    && let Err(why) = admit(self.prompt_fit(session.queued.iter().chain(parts)))
                {
                    self.bridge.keep(session);
                    return Err(why);
                }
                if is_prompt {
                    session.setup.effort = setup.effort;
                }
                // The harness is told of other tools before it goes on, or is
                // ended when it cannot take them.
                if !session.retool(&setup.tools).await {
                    "tool list could not be refreshed"
                } else if session.send(next).await.is_err() {
                    "warm session could not accept the continuation"
                } else {
                    return Ok((session, is_prompt.then_some(setup)));
                }
            }
        };
        let retools = self.harness.retools_saved();
        if let Some((dir, resumed, prompt)) =
            self.bridge.saved(self.vendor, retools, &setup, history)
        {
            admit(self.prompt_fit(prompt.iter()))?;
            if let Ok(session) = self.launch(setup.clone(), dir, Some(resumed), prompt).await {
                let note = "went on from a saved session".to_owned();
                self.bridge.record_note(self.vendor, note);
                return Ok((session, Some(setup)));
            }
            reason = "saved session failed to start";
        }
        let session = self.start(setup, history).await?;
        if history.len() > 1 {
            let count = history.len();
            self.bridge.record_note(
                self.vendor,
                format!("cold start with {count} messages: {reason}"),
            );
        }
        Ok((session, None))
    }

    fn prompt_fit<'a>(&self, parts: impl Iterator<Item = &'a Part>) -> RequestFit {
        let (limit, unit, measure): (_, _, fn(&str) -> usize) =
            match self.harness.opening_prompt_bytes() {
                Some(bytes) => (bytes, "bytes", str::len),
                None if self.vendor == Vendor::Codex => {
                    (1_048_576, "characters", |text| text.chars().count())
                }
                None => return RequestFit::Fits,
            };
        let size = parts
            .map(|part| match part {
                Part::Text { text } => measure(text),
                Part::Image { .. } => 0,
            })
            .fold(0usize, usize::saturating_add);
        if size > limit {
            RequestFit::Over {
                actual: size as u64,
                limit: limit as u64,
                unit,
            }
        } else {
            RequestFit::Fits
        }
    }

    fn cold_fit(&self, setup: &Setup, prompt: &[Part]) -> RequestFit {
        let fit = self.prompt_fit(prompt.iter());
        if fit != RequestFit::Fits {
            return fit;
        }
        let actual = opening_tokens((&self.system(setup), &setup.tools), prompt);
        let limit = replay_budget(self.input_limit());
        if actual > limit {
            RequestFit::Over {
                actual,
                limit,
                unit: "estimated tokens",
            }
        } else {
            RequestFit::Fits
        }
    }

    /// Refuse before launch without omitting any history.
    async fn start(&self, setup: Setup, history: &[Arc<Message>]) -> Result<Session, ErrorReport> {
        let prompt = opening(history);
        admit(self.cold_fit(&setup, &prompt))?;
        let dir = SessionDir::create(&self.bridge.kept_root)
            .map_err(|why| failure(format!("could not make a directory: {why}")))?;
        self.launch(setup, dir, None, prompt).await.map_err(failure)
    }

    /// A session in `dir`, sent `prompt`: on the session the harness saved
    /// there as `resumed`, or on a new one.
    async fn launch(
        &self,
        setup: Setup,
        dir: SessionDir,
        resumed: Option<Resumed>,
        prompt: Vec<Part>,
    ) -> Result<Session, String> {
        let system = self.system(&setup);
        let (saved, seen, last_reply) = match resumed {
            Some(resumed) => (Some(resumed.name), resumed.seen, resumed.last_reply),
            None => (None, Vec::new(), Replied::Whole(Said::default())),
        };
        let running = self.harness.start(Launch {
            command: self.bridge.processes.launcher().command(&setup.program),
            dir: dir.path(),
            resume: saved.as_deref(),
            system: &system,
            model: &setup.model,
            effort: setup.effort,
            mcp: &self.bridge.mcp,
            tools: &setup.tools,
        })?;
        let mut session = Session {
            vendor: self.vendor,
            setup,
            changes_effort: self.harness.changes_effort(),
            turns: 0,
            prompts: 0,
            sent: 0,
            cache_health: CacheHealth::Healthy,
            last_context_tokens: None,
            context_limit: self.input_limit(),
            compacted: false,
            seen,
            last_reply,
            open: Vec::new(),
            queued: Vec::new(),
            unread: Vec::new(),
            running,
            saved,
            dir,
        };
        session.send(Next::Prompt(prompt)).await?;
        Ok(session)
    }

    /// The system prompt a session of `setup` starts with: Rig's, then the
    /// harness's note.
    fn system(&self, setup: &Setup) -> String {
        if self.vendor == Vendor::GrokBuild && setup.tools.is_empty() {
            return setup.system.clone();
        }
        let note = self.harness.note(self.bridge.project.as_deref());
        match (setup.system.as_str(), note.as_str()) {
            (system, "") => system.to_owned(),
            ("", note) => note.to_owned(),
            (system, note) => format!("{system}\n\n{note}"),
        }
    }
}

/// A request's system prompt and the conversation after it.
fn split(messages: &[Arc<Message>]) -> (String, Vec<Arc<Message>>) {
    let mut system = String::new();
    let mut history = Vec::with_capacity(messages.len());
    for message in messages {
        match &**message {
            Message::System { content } => {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str(content);
            }
            Message::User { .. } | Message::Assistant(_) => history.push(message.clone()),
        }
    }
    (system, history)
}

/// A probe's private directory, removed with it.
pub(crate) struct Dir(PathBuf);

impl Dir {
    pub(crate) fn create(root: &Path) -> std::io::Result<Self> {
        Ok(Self(saved::private_dir(root)?))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Removes leftover `rig-bridge-<pid>-*` directories whose owning process is
/// no longer alive.
pub(crate) fn reap_stale_dirs(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let me = std::process::id();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(pid) = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(saved::bridge_pid)
        else {
            continue;
        };
        if pid == me || process_alive(pid) {
            continue;
        }
        let _ = std::fs::remove_dir_all(&path);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn process_alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

#[cfg(target_os = "macos")]
pub(crate) fn process_alive(pid: u32) -> bool {
    std::process::Command::new("/bin/kill")
        .env_clear()
        .args(["-0", &pid.to_string()])
        .output()
        .map_or(true, |output| {
            output.status.success()
                || String::from_utf8_lossy(&output.stderr).contains("Operation not permitted")
        })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) fn process_alive(_pid: u32) -> bool {
    true
}

/// Whether a warm session's failure before any output may be its own stale
/// state, which a new session clears: a broken connection, a timeout of its
/// own, or a failure no code or status classifies. One that names its
/// meaning (a rate limit, an overload, a spent quota, rejected credentials,
/// a refusal, a cancellation, an overflow, a timeout the provider answered
/// with its status) meets a new session the same way, and the kernel's
/// retry and compaction own it.
fn reopens(why: &ErrorReport) -> bool {
    match why.failure_class() {
        FailureClass::Transport => true,
        FailureClass::Timeout => why.http_status.is_none(),
        FailureClass::Final => why.code.is_none() && why.http_status.is_none(),
        _ => false,
    }
}

/// Why a reply failed whose turn the harness says was stopped, not by Rig.
const STOPPED_TURN: &str = "the turn was stopped";

/// Why a session did not answer.
enum Failed {
    /// The harness did not take the request's prompt and is as it was
    /// before it: the session can take the next.
    Refused(ErrorReport),
    /// The session cannot go on.
    Ended(ErrorReport),
}

impl Failed {
    /// The session cannot go on, for `why`, which classifies nothing.
    fn ended(why: &str) -> Self {
        Self::Ended(failure(why))
    }
}

/// A saved session ready to reopen from disk, at the stand it left off on.
struct Resumed {
    name: String,
    seen: Vec<Arc<Message>>,
    last_reply: Replied<Said>,
}

/// Tracks consecutive warm prompts with zero cached tokens to warn once on prefix drift.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CacheHealth {
    #[default]
    Healthy,
    ZeroOnce(u32),
    Warned,
}

impl CacheHealth {
    fn observe(self, prompt: u32, usage: &Usage) -> (Self, Option<String>) {
        let input = usage.input_tokens.unwrap_or(0);
        match (self, usage.cached_input_tokens) {
            (Self::Warned, _) | (_, None) => (self, None),
            _ if prompt < 2 => (self, None),
            (_, Some(1..)) => (Self::Healthy, None),
            _ if input < CACHE_WARN_MIN_INPUT => (self, None),
            (Self::Healthy, _) => (Self::ZeroOnce(prompt), None),
            (Self::ZeroOnce(prev), _) if prev == prompt => (self, None),
            (Self::ZeroOnce(_), _) => (
                Self::Warned,
                Some(format!(
                    "2 consecutive warm prompts reported 0 cached tokens ({input} input); prompt prefix may have changed"
                )),
            ),
        }
    }
}

/// Whether every message in `prefix` matches the corresponding head of `full`.
fn history_matches(prefix: &[Arc<Message>], full: &[Arc<Message>]) -> bool {
    prefix
        .iter()
        .zip(full)
        .all(|(then, now)| Arc::ptr_eq(then, now) || then == now)
}

/// What a waiting session is sent to go on.
#[derive(Debug, PartialEq)]
enum Next {
    /// The next prompt.
    Prompt(Vec<Part>),
    /// The results of its open calls, in the calls' order, and what the
    /// user said beside them.
    Results {
        outcomes: Vec<Outcome>,
        said: Vec<Part>,
    },
}

/// The text and tool calls of a reply.
#[derive(Default, PartialEq)]
struct Said {
    text: String,
    calls: Vec<(String, serde_json::Map<String, Value>)>,
}

impl Said {
    /// The digest of it, for the record of a saved session.
    fn digest(&self) -> String {
        saved::digest(&json!([self.text, self.calls]).to_string())
    }
}

/// A running harness and where its conversation stands.
struct Session {
    vendor: Vendor,
    setup: Setup,
    /// Whether the harness can change reasoning effort between prompts.
    changes_effort: bool,
    /// How many steps this process has completed.
    turns: u32,
    /// How many user prompts (`Next::Prompt`) have been sent to this process.
    prompts: u32,
    /// How many prompts the harness was sent, the session's own among
    /// them: the number of the one it answers, by which its turn is stopped.
    sent: u64,
    /// Cache-hit tracking across warm user prompts.
    cache_health: CacheHealth,
    /// Context tokens reported on the last completed reply.
    last_context_tokens: Option<u64>,
    /// Input/context limit known from the catalog or reported by the harness.
    context_limit: Option<u32>,
    compacted: bool,
    /// The history of the last request this session answered. The reply to
    /// it is the message after.
    seen: Vec<Arc<Message>>,
    /// What the last reply said, and whether the user stopped it.
    last_reply: Replied<Said>,
    /// The tool calls Rig is running, in the order the reply made them.
    open: Vec<oneshot::Sender<Outcome>>,
    /// What the user said beside tool results that the harness did not take
    /// for its running turn: its next prompt, once that turn ends.
    queued: Vec<Part>,
    /// What of `queued` went with the last prompt: queued again if the
    /// harness refuses that prompt.
    unread: Vec<Part>,
    running: Running,
    /// The harness's name for the session it saves, once it said it.
    saved: Option<String>,
    dir: SessionDir,
}

impl Session {
    /// What to send this session for `history`, if `history` is the one it
    /// answered, its reply, and then only what answers that reply: the
    /// results of its open calls, or else the next user messages.
    fn next(&self, history: &[Arc<Message>]) -> Option<Next> {
        let (seen, after) = history.split_at_checked(self.seen.len())?;
        if !history_matches(&self.seen, seen) {
            return None;
        }
        continuation(after, self.open.len(), &self.last_reply, Said::eq).map(|(next, _)| next)
    }

    /// Whether the harness acknowledged `said` in time for this turn.
    async fn steer(&mut self, said: &[Part]) -> bool {
        let Some(steers) = &self.running.steers else {
            return false;
        };
        let (taken, held) = oneshot::channel();
        let steer = Steer {
            parts: said.to_vec(),
            taken,
        };
        steers.send(steer).is_ok()
            && matches!(tokio::time::timeout(STEER, held).await, Ok(Ok(Ok(()))))
    }

    /// Offers `tools` in place of the session's, if they differ: whether
    /// the harness now has them. It has once it listed the tools again
    /// after being told they changed; one that is not told, or does not
    /// list them in time, has not.
    async fn retool(&mut self, tools: &Arc<[Arc<ToolDefinition>]>) -> bool {
        if self.setup.tools == *tools {
            return true;
        }
        let Some(mut listed) = self.running.tools.retool(tools.clone()) else {
            return false;
        };
        if !matches!(
            tokio::time::timeout(RELIST, listed.changed()).await,
            Ok(Ok(()))
        ) {
            return false;
        }
        self.setup.tools = tools.clone();
        true
    }

    /// Writes where the conversation stands beside what the harness saved
    /// of it, so a later process can go on from there: at the history this
    /// session saw and its reply, or nowhere (`stands` false) while the
    /// harness answers, and while it has not been given all the user said.
    /// Whether it is written, where there is something to write: nothing is
    /// before the harness named what it saves.
    fn record(&mut self, stands: bool) -> bool {
        let Some(session) = self.saved.clone() else {
            return true;
        };
        let stands = (stands && self.queued.is_empty()).then(|| Stand {
            seen: self.seen.len(),
            key: saved::prefixes(self.seen.iter().map(|message| digested(message)))
                .pop()
                .unwrap_or_default(),
            said: match &self.last_reply {
                Replied::Whole(said) => Replied::Whole(said.digest()),
                Replied::Cut(text) => Replied::Cut(text.clone()),
            },
        });
        if stands.is_none() && !self.dir.is_kept() {
            return true;
        }
        self.dir.keep(&Record {
            vendor: self.vendor.as_str().to_owned(),
            model: self.setup.model.clone(),
            system: saved::digest(&self.setup.system),
            tools: self.setup.tools_digest(),
            session,
            stands,
        })
    }

    /// Has the harness end the turn it answers, the reply to which was
    /// dropped: whether the harness can go on from there. It can when the
    /// turn was stopped in time, or was over before it could be; not when
    /// the turn failed, or the harness is gone. The calls it has open are
    /// given up, and so is one it makes meanwhile.
    async fn stop(&mut self) -> bool {
        let sent = self.running.stops.send(self.sent);
        self.open.clear();
        if sent.is_err() {
            return false;
        }
        let ended = async {
            loop {
                tokio::select! {
                    event = self.running.events.recv() => match event {
                        Some(Event::Stopped | Event::Done(Ok(_))) => return true,
                        Some(Event::Done(Err(_)) | Event::Refused(_)) | None => return false,
                        Some(Event::Compacted) => self.compacted = true,
                        Some(Event::Saved(name)) => self.saved = Some(name),
                        Some(_) => {}
                    },
                    Some(_) = self.running.tools.recv() => {}
                }
            }
        };
        let ended = tokio::time::timeout(STOP, ended).await.unwrap_or(false);
        self.running.tools.drain_buffered();
        ended && !self.running.prompts.is_closed()
    }

    /// Sends the session what is next. What the user said beside tool
    /// results goes first, as a message for the running turn, so the model
    /// reads it with the results. A harness that takes no such message, or
    /// does not say in time that it took this one, gets it as its next
    /// prompt when the turn ends.
    async fn send(&mut self, next: Next) -> Result<(), String> {
        // What the harness saved is ahead of Rig's history from here on: a
        // record that still said otherwise would have the user's next
        // message sent to it twice.
        if !self.record(false) {
            return Err("where the session stands could not be recorded".to_owned());
        }
        match next {
            Next::Prompt(parts) => {
                // What the user said that the harness has not read is first.
                let mut asked = std::mem::take(&mut self.queued);
                self.unread.clone_from(&asked);
                asked.extend(parts);
                self.sent += 1;
                self.prompts = self.prompts.saturating_add(1);
                // A call that comes before the prompt is of a turn that is
                // over: nothing waits for its answer.
                self.running.tools.drain_buffered();
                self.running
                    .prompts
                    .send(Prompt {
                        parts: asked,
                        effort: self.setup.effort,
                    })
                    .map_err(|_| "the harness is gone".to_owned())
            }
            Next::Results { outcomes, said } => {
                if !said.is_empty() && !self.steer(&said).await {
                    self.queued.extend(said);
                }
                let mut given_up = false;
                for (answer, outcome) in self.open.drain(..).zip(outcomes) {
                    given_up |= answer.send(outcome).is_err();
                }
                if given_up {
                    return Err("the harness gave up a tool call".to_owned());
                }
                Ok(())
            }
        }
    }

    /// Streams the harness into `out` until its turn ends or it calls
    /// tools, which stay open. A turn that ends with a message of the
    /// user's waiting goes on into the turn that answers it. `said` starts
    /// on the first output, even reasoning or empty text. A prompt the
    /// harness refuses is [`Failed::Refused`] when it is the request's own
    /// and nothing was forwarded.
    async fn answer(
        &mut self,
        said: &mut Option<Said>,
        out: &mpsc::UnboundedSender<Wrote>,
        bridge: &Bridge,
    ) -> Result<Finish, Failed> {
        let mut usage = TurnUsage::default();
        let mut settle = SettleState::default();
        let initial_prompt = self.sent;
        // Whether the next text starts the answer to a waiting message,
        // after text of the turn before it.
        let mut apart = false;
        loop {
            tokio::select! {
                event = self.running.events.recv() => match event {
                    Some(Event::Text(mut text)) => {
                        if std::mem::take(&mut apart) {
                            text.insert_str(0, "\n\n");
                        }
                        said.get_or_insert_default().text.push_str(&text);
                        let _ = out.send(Wrote::Text(text));
                    }
                    Some(Event::Reasoning(text)) => {
                        said.get_or_insert_default();
                        drop(out.send(Wrote::Reasoning(text)));
                    }
                    Some(Event::Compacted) => {
                        self.compacted = true;
                        bridge.record_note(self.vendor, "native compaction changed the session; next request will replay Rig's history".to_owned());
                    }
                    Some(Event::Began) => settle = settle.began(Instant::now()),
                    Some(Event::Saved(name)) => self.saved = Some(name),
                    Some(Event::Metered {usage: counted, total}) => {
                        usage.metered(counted, total);
                        settle = settle.counted();
                    }
                    Some(Event::Usage(counted)) => {
                        usage.count(counted);
                        settle = settle.counted();
                    }
                    Some(Event::Context(ContextSnapshot { used, window })) => {
                        if let Some(tokens) = window
                            && self.context_limit != Some(tokens)
                        {
                            self.context_limit = Some(tokens);
                            bridge.signal(BridgeSignal::Window {
                                vendor: self.vendor,
                                model: self.setup.model.clone(),
                                limit: tokens,
                            });
                        }
                        usage.context_used = used.filter(|tokens| *tokens > 0).or(usage.context_used);
                    }
                    // A turn that ends with calls open gave them up: Rig
                    // must not run them for a harness that no longer waits.
                    Some(Event::Done(Ok(_))) if !self.open.is_empty() => {
                        return Err(Failed::ended("the harness ended its turn before its tools answered"));
                    }
                    Some(Event::Done(Ok(_))) if !self.queued.is_empty() => {
                        self.send(Next::Prompt(Vec::new())).await.map_err(|why| Failed::ended(&why))?;
                        apart = said.as_ref().is_some_and(|said| !said.text.is_empty());
                        // An inference of the turn that ended is not one
                        // of the next.
                        settle = SettleState::default();
                    }
                    Some(Event::Done(Ok(reason))) => {
                        return Ok(finish(usage.total(), reason));
                    }
                    Some(Event::Refused(why)) if said.is_none() && self.sent == initial_prompt => {
                        return Err(Failed::Refused(why));
                    }
                    Some(Event::Done(Err(why)) | Event::Refused(why)) => return Err(Failed::Ended(why)),
                    Some(Event::Stopped) => {
                        return Err(Failed::Ended(ErrorReport::new(ErrorKind::Cancelled, STOPPED_TURN)));
                    }
                    None => return Err(Failed::ended("the harness exited before it answered")),
                },
                call = self.running.tools.recv() => {
                    let Some(Call { name, arguments, answer }) = call else {
                        // Rig's side of the session went away: not the session's state.
                        return Err(Failed::Ended(ErrorReport::new(ErrorKind::Cancelled, "the tool server closed")));
                    };
                    said.get_or_insert_default().calls.push((name.clone(), arguments.clone()));
                    let _ = out.send(Wrote::Call { name, arguments: Value::Object(arguments) });
                    self.open.push(answer);
                    settle = settle.called(Instant::now());
                }
                () = async {
                    match settle.deadline() {
                        Some(at) => tokio::time::sleep_until(at).await,
                        None => std::future::pending().await,
                    }
                } => return Ok(finish(usage.total(), FinishReason::ToolCalls)),
            }
        }
    }
}

/// The first open call and the first inference still awaiting counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SettleState {
    call: Option<Instant>,
    counting: Option<Instant>,
}

impl SettleState {
    fn began(mut self, now: Instant) -> Self {
        self.counting.get_or_insert(now);
        self
    }

    fn counted(mut self) -> Self {
        self.counting = None;
        self
    }

    fn called(mut self, now: Instant) -> Self {
        self.call.get_or_insert(now);
        self
    }

    /// The counter timeout starts when both conditions first hold. A usage
    /// report restores the original call deadline, even if it has passed.
    fn deadline(self) -> Option<Instant> {
        let call = self.call?;
        Some(match self.counting {
            Some(began) => call.max(began) + COUNT_SETTLE,
            None => call + SETTLE,
        })
    }
}

/// The counters of one reply, summed over its inferences.
#[derive(Debug, Default)]
struct TurnUsage {
    last_total: Option<u64>,
    usage: Usage,
    reports: u32,
    /// The context fill of the last inference that reported one.
    last_inference_context: Option<u64>,
    /// The context fill the harness last reported by itself.
    context_used: Option<u64>,
}

impl TurnUsage {
    /// Cumulative totals identify reports only within this reply. A new reply can
    /// report the same context fill and still needs to advance the usage anchor.
    fn metered(&mut self, usage: Usage, total: u64) {
        if self.last_total.is_none_or(|last| total > last) {
            self.last_total = Some(total);
            self.count(usage);
        }
    }

    /// Adds the counters of one inference.
    fn count(&mut self, counted: Usage) {
        let context = counted.context_tokens().filter(|tokens| *tokens > 0);
        self.last_inference_context = context.or(self.last_inference_context);
        self.reports = self.reports.saturating_add(1);
        self.usage += counted;
    }

    /// The sum, whose `total_tokens` (read by Rig's `LastUsage::context()`
    /// and compaction) is the latest inference's context fill rather than a
    /// sum across inferences or tool-call rounds.
    fn total(&self) -> Usage {
        let mut usage = self.usage;
        let last = self.last_inference_context.filter(|_| self.reports > 1);
        usage.total_tokens = self.context_used.or(last).or(usage.total_tokens);
        usage
    }
}

/// Validate the same suffix for a warm or saved session. Saved whole replies
/// match by digest; return their actual content for subsequent warm comparisons.
fn continuation<T>(
    after: &[Arc<Message>],
    open: usize,
    previous: &Replied<T>,
    matches: impl FnOnce(&T, &Said) -> bool,
) -> Option<(Next, Replied<Said>)> {
    let (first, rest) = after.split_first()?;
    let (reply, since) = match first.as_ref() {
        Message::Assistant(reply) => (Some(reply), rest),
        Message::User { .. } if matches!(previous, Replied::Cut(_)) => (None, after),
        _ => return None,
    };
    let calls: Vec<_> = reply
        .into_iter()
        .flat_map(|reply| reply.tool_calls())
        .collect();
    if calls.len() != open || since.is_empty() {
        return None;
    }
    let text = reply.map_or_else(String::new, |reply| reply.text());
    let last = match previous {
        Replied::Whole(expected) => {
            let said = Said {
                text,
                calls: calls
                    .iter()
                    .map(|call| {
                        (
                            call.function.name.as_str().to_owned(),
                            call.function.arguments.clone(),
                        )
                    })
                    .collect(),
            };
            if !matches(expected, &said) {
                return None;
            }
            Replied::Whole(said)
        }
        // Rig retains at most a prefix of a stopped reply and no calls.
        Replied::Cut(full) => {
            if open != 0
                || !full.starts_with(&text)
                || !matches!(since.first()?.as_ref(), Message::User { content }
                if matches!(content.as_slice(), [UserContent::Text(note)] if note.text == STOPPED))
            {
                return None;
            }
            Replied::Cut(full.clone())
        }
    };
    let mut outcomes = vec![None; open];
    let mut said = Vec::new();
    for message in since {
        let Message::User { content } = message.as_ref() else {
            return None;
        };
        for item in content {
            if let UserContent::ToolResult(result) = item {
                let index = calls.iter().position(|call| call.id == result.call)?;
                let slot = outcomes.get_mut(index)?;
                if slot.is_some() {
                    return None;
                }
                *slot = Some(outcome(result));
            } else {
                said.push(user_part(item)?);
            }
        }
    }
    let next = if open == 0 {
        if said.is_empty() {
            return None;
        }
        Next::Prompt(said)
    } else {
        Next::Results {
            outcomes: outcomes.into_iter().collect::<Option<_>>()?,
            said,
        }
    };
    Some((next, last))
}

/// A message as text for the digest of a history: all of it, each part in
/// its place, as Rig saves it.
fn digested(message: &Message) -> String {
    serde_json::to_string(message).unwrap_or_else(|_| format!("{message:?}"))
}

fn finish(usage: Usage, reason: FinishReason) -> Finish {
    Finish {
        usage,
        reason: Some(reason),
        ..Finish::default()
    }
}

fn outcome(result: &ToolResult) -> Outcome {
    Outcome {
        content: tool_parts(result, true).collect(),
        is_error: result.is_error,
    }
}

fn tool_parts(result: &ToolResult, inline: bool) -> impl Iterator<Item = Part> {
    result.content.iter().map(move |part| match part {
        ToolResultContent::Image(image) if inline => picture(image),
        other => Part::text(other.to_text("[an image]")),
    })
}

/// An image as a part, or a note in its place when its bytes are elsewhere.
fn picture(image: &Image) -> Part {
    let missing = || Part::text("[an image that could not be sent]");
    let Some(media_type) = &image.media_type else {
        return missing();
    };
    let data = match &image.data {
        DocumentSourceKind::Base64(data) => data.clone(),
        DocumentSourceKind::Raw(bytes) => base64::engine::general_purpose::STANDARD.encode(bytes),
        _ => return missing(),
    };
    Part::Image {
        media_type: media_type.to_mime_type().to_owned(),
        data,
    }
}

/// Tool results are delivered separately, never as a user's prompt.
fn user_part(content: &UserContent) -> Option<Part> {
    Some(match content {
        UserContent::Text(text) => Part::text(&text.text),
        UserContent::Image(image) => picture(image),
        UserContent::ToolResult(_) => return None,
        UserContent::Audio(_) => Part::text("[audio that could not be sent]"),
        UserContent::Video(_) => Part::text("[a video that could not be sent]"),
        UserContent::Document(_) => Part::text("[a document that could not be sent]"),
    })
}

/// Write a transcript entry. Only active inputs have a destination for images.
fn render_message(
    message: &Message,
    out: &mut String,
    mut images: Option<&mut Vec<Part>>,
    unanswered: bool,
) {
    match message {
        Message::User { content } => {
            let mut append = |out: &mut String, part| {
                match (part, images.as_deref_mut()) {
                    (Part::Text { text }, _) => out.push_str(&text),
                    (image, Some(prompt)) => {
                        if !out.trim().is_empty() {
                            prompt.push(Part::text(std::mem::take(out)));
                        }
                        prompt.push(image);
                    }
                    (_, None) => out.push_str("[an image]"),
                }
                out.push('\n');
            };
            let mut users = false;
            for item in content {
                if let UserContent::ToolResult(result) = item {
                    users = false;
                    let error = if result.is_error { ", an error" } else { "" };
                    let _ = writeln!(out, "## Tool result of `{}`{error}", result.name.as_str());
                    for part in tool_parts(result, unanswered) {
                        append(out, part);
                    }
                    out.push('\n');
                } else if let Some(part) = user_part(item) {
                    if !std::mem::replace(&mut users, true) {
                        out.push_str("## User\n");
                    }
                    append(out, part);
                }
            }
            out.push('\n');
        }
        Message::Assistant(reply) => {
            out.push_str("## Assistant\n");
            for item in &reply.content {
                match item {
                    AssistantContent::Text(said) => {
                        let _ = writeln!(out, "{}", said.text);
                    }
                    AssistantContent::ToolCall(call) => {
                        let _ = writeln!(
                            out,
                            "[called `{}` with {}]",
                            call.function.name.as_str(),
                            Value::Object(call.function.arguments.clone())
                        );
                    }
                    _ => {}
                }
            }
            out.push('\n');
        }
        Message::System { .. } => {}
    }
}

/// Keep user attachments from the current turn and the unanswered tool batch
/// inline, but do not reattach every historical screenshot.
pub(crate) fn opening(history: &[Arc<Message>]) -> Vec<Part> {
    let is_plain_user = |m: &Arc<Message>| matches!(&**m, Message::User { content } if !content.iter().any(|c| matches!(c, UserContent::ToolResult(_))));
    let latest_count = history
        .iter()
        .rev()
        .take_while(|m| is_plain_user(m))
        .count();
    let (before, latest) = history.split_at(history.len().saturating_sub(latest_count));
    let mut prompt = Vec::new();
    if !before.is_empty() {
        let mut text = String::from(
            "The conversation so far follows between the markers. Continue it: the tool calls \
             in it were yours.\n\n<conversation>\n",
        );
        let answered = before
            .iter()
            .rposition(|message| matches!(&**message, Message::Assistant(_)))
            .map_or(0, |index| index + 1);
        let active = before.iter().rposition(|message| {
            matches!(&**message, Message::Assistant(reply) if reply.tool_calls().next().is_none())
        }).map_or(0, |index| index + 1);
        for (index, message) in before.iter().enumerate() {
            let images = (index >= active).then_some(&mut prompt);
            render_message(message, &mut text, images, index >= answered);
        }
        text.push_str(match latest.is_empty() {
            true => "</conversation>\n\nGo on from where the conversation stops.",
            false => "</conversation>\n",
        });
        prompt.push(Part::Text { text });
    }
    for message in latest {
        if let Message::User { content } = message.as_ref() {
            prompt.extend(content.iter().filter_map(user_part));
        }
    }
    prompt
}

/// The tokens a new session's first input costs as Rig estimates them: its
/// `system` prompt, its `tools` (their definitions as JSON) and its
/// `prompt`, 3.5 UTF-16 code units of text a token, each rounded up, and
/// [`IMAGE_TOKENS`] an image.
fn opening_tokens((system, tools): (&str, &[Arc<ToolDefinition>]), prompt: &[Part]) -> u64 {
    let text = |text: &str| {
        rig_harness::rig_core::completion::projected_tokens(text.encode_utf16().count() as u64)
    };
    let tools = serde_json::to_string(tools).unwrap_or_default();
    prompt
        .iter()
        .map(|part| match part {
            Part::Text { text: prompt } => text(prompt),
            Part::Image { .. } => IMAGE_TOKENS,
        })
        .fold(
            text(system).saturating_add(text(&tools)),
            u64::saturating_add,
        )
}

/// The most tokens a new session's opening replays for a model whose input
/// limit is `context_limit`, or [`FALLBACK_CONTEXT_TOKENS`] when that is
/// not known or zero.
pub(crate) fn replay_budget(context_limit: Option<u32>) -> u64 {
    context_limit
        .filter(|&limit| limit > 0)
        .map_or(FALLBACK_CONTEXT_TOKENS, u64::from)
}

fn admit(fit: RequestFit) -> Result<(), ErrorReport> {
    match fit {
        RequestFit::Fits => Ok(()),
        RequestFit::Over {
            actual,
            limit,
            unit,
        } => Err(failure(format!(
            "the conversation is too long: {actual} {unit}, over the limit of {limit}"
        ))
        .with_code(CONTEXT_OVERFLOW)),
    }
}
