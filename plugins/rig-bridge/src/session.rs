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
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use rig_harness::prelude::Processes;
use rig_harness::rig_core::completion::{
    AssistantContent, AssistantMessage, CompletionRequest, Effort, FinishReason, Message,
    Reasoning, ToolDefinition, UnsupportedOption, Usage,
};
use rig_harness::rig_core::conversation::STOPPED;
use rig_harness::rig_core::effect::{self, EffectKind, FamilyDescriptor, HandlerDescriptor};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport, FailureClass};
use rig_harness::rig_core::message::{
    Api, CallId, DocumentSourceKind, Image, MimeType, Origin, ToolResult, ToolResultContent,
    UserContent,
};
use rig_harness::rig_core::operation::Finish;
use rig_harness::rig_core::serve::{Dispatch, Reply, Serve};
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

/// Characters a token of a replayed conversation counts for, as Rig
/// estimates it.
const CHARS_PER_TOKEN: u64 = 4;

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

/// Point-in-time snapshot of the bridge for `/bridge status` and `/bridge usage`.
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
    runtime: tokio::runtime::Handle,
    processes: Processes,
    mcp: McpHost,
    /// Waiting sessions, the most recently used last.
    waiting: Mutex<VecDeque<Session>>,
    /// How many sessions may wait. The least recently used is ended first.
    limit: usize,
    /// The project Rig works in, when it is known.
    project: Option<PathBuf>,
    /// Disk-backed root directory where the probes' scratch dirs live.
    scratch_root: PathBuf,
    /// Where each session's directory is, and stays once its conversation
    /// can go on from it.
    kept_root: PathBuf,
    /// The requests being answered, each under a number: what a session
    /// for it is set up with, its history, and where its reply is written.
    flights: Mutex<(u64, Vec<Flown>)>,
    /// Told when one of them is answered or given up.
    landed: Notify,
    /// Per-vendor usage and diagnostic state.
    stats: Mutex<BTreeMap<Vendor, VendorStats>>,
    /// A handler built before a window update still needs it for its next cold replay.
    windows: Mutex<BTreeMap<(Vendor, String), u32>>,
    /// Optional channel for notices and runtime context window updates.
    signals: Option<mpsc::UnboundedSender<BridgeSignal>>,
}

type Flown = (u64, Setup, Vec<Arc<Message>>, mpsc::UnboundedSender<Wrote>);

/// A request being answered, until it is dropped.
struct Flight<'a>(&'a Bridge, u64);

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        lock(&self.0.flights)
            .1
            .retain(|(number, ..)| *number != self.1);
        self.0.landed.notify_waiters();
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

    pub(crate) fn scratch_root(&self) -> &Path {
        &self.scratch_root
    }

    pub(crate) fn runtime(&self) -> &tokio::runtime::Handle {
        &self.runtime
    }

    fn signal(&self, signal: BridgeSignal) {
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
    async fn fly(
        &self,
        setup: &Setup,
        history: &[Arc<Message>],
        out: &mpsc::UnboundedSender<Wrote>,
    ) -> Flight<'_> {
        let earlier = |(_, set_up, flown, written): &Flown| {
            written.is_closed()
                && set_up.fits(setup, true)
                && flown.len() < history.len()
                && history_matches(flown, history)
        };
        let landed = async {
            loop {
                let landed = self.landed.notified();
                tokio::pin!(landed);
                landed.as_mut().enable();
                if !lock(&self.flights).1.iter().any(earlier) {
                    return;
                }
                landed.await;
            }
        };
        let _ = tokio::time::timeout(STOP.saturating_mul(2), landed).await;
        let mut flights = lock(&self.flights);
        flights.0 = flights.0.wrapping_add(1);
        let number = flights.0;
        flights
            .1
            .push((number, setup.clone(), history.to_vec(), out.clone()));
        Flight(self, number)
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
        let asked = |stands: &Stand| {
            let keys = keys.get_or_init(|| saved::prefixes(history.iter().map(|m| digested(m))));
            if keys.get(stands.seen) != Some(&stands.key) {
                return None;
            }
            let after = history.get(stands.seen..)?;
            match &stands.said {
                Replied::Whole(said) => asked(after, false, |reply| {
                    Said::of(&reply.content).digest() == *said
                }),
                Replied::Cut(said) => {
                    asked(after, true, |reply| Said::of(&reply.content).starts(said))
                }
            }
        };
        let (dir, record) = saved::find(&self.kept_root, |record, stands| {
            (record.vendor.as_str(), &record.model, &record.system)
                == (vendor.as_str(), &setup.model, &system)
                && (retools || record.tools == tools)
                && asked(stands).is_some()
        })?;
        let stands = record.stands.as_ref()?;
        let parts = asked(stands)?;
        let seen = history.get(..stands.seen)?.to_vec();
        let last_reply =
            LastReply::from_saved(&stands.said, history.get(stands.seen).map(Arc::as_ref))?;
        Some((
            dir,
            Resumed {
                name: record.session,
                seen,
                last_reply,
            },
            parts,
        ))
    }

    /// Stops every warm idle harness process. What each saved stays.
    pub(crate) fn reset(&self) -> usize {
        let ended: Vec<Session> = lock(&self.waiting).drain(..).collect();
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
            vendors: lock(&self.stats).clone(),
        }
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
    fn keep(&self, session: Session) {
        let ended: Vec<Session> = {
            let mut waiting = lock(&self.waiting);
            waiting.push_back(session);
            let over = waiting.len().saturating_sub(self.limit);
            waiting.drain(..over).collect()
        };
        drop(ended);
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
        left_out(request)
            .into_iter()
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

/// The options of `request` a harness has no way to take.
fn left_out(request: &CompletionRequest) -> Vec<&'static str> {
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
    .collect()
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
    fn input_limit(&self) -> Option<u32> {
        lock(&self.bridge.windows)
            .get(&(self.vendor, self.model.clone()))
            .copied()
            .or(self.context_limit)
    }

    async fn run(self, request: Arc<CompletionRequest>, out: mpsc::UnboundedSender<Wrote>) {
        let _ = out.send(match self.answer(&request, &out).await {
            Some(Ok(finish)) => Wrote::Finish(Box::new(finish)),
            Some(Err(why)) => Wrote::Failed(why),
            None => return,
        });
    }

    /// Streams one reply into `out` and keeps the session for the next.
    /// `None` when the reply was dropped: the turn it answered is stopped,
    /// and its session waits for what the user says next.
    async fn answer(
        &self,
        request: &CompletionRequest,
        out: &mpsc::UnboundedSender<Wrote>,
    ) -> Option<Result<Finish, ErrorReport>> {
        let (system, history) = split(&request.chat_history);
        let setup = Setup {
            program: self.program.clone(),
            model: self.model.clone(),
            effort: effort(request),
            system,
            tools: request.tools.iter().cloned().collect(),
        };
        let _flight = self.bridge.fly(&setup, &history, out).await;
        // A reply dropped meanwhile is seen below, with a session to stop:
        // one dropped here would be ended in the middle of its turn.
        let (mut session, mut warm) = match self.open(&setup, &history).await {
            Ok(opened) => opened,
            Err(why) => return Some(Err(why)),
        };
        // Collect what this reply says separately so a refused prompt leaves
        // `session.last_reply` untouched.
        let mut said = Said::default();
        let mut emitted = false;
        let finish = loop {
            // A reply that is dropped is stopped, whatever of it is ready.
            let streamed = tokio::select! {
                biased;
                () = out.closed() => None,
                streamed = session.answer(&mut said, out, &self.bridge, &mut emitted) => Some(streamed),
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
                        session.last_reply = LastReply::Cut(said.text);
                        session.stand();
                        self.bridge.keep(session);
                    }
                    return None;
                }
                Some(Ok(finish)) => break finish,
                // The harness is as it was before the prompt: its session
                // waits, where it last stood, for what is said next. One
                // that answered nothing yet has nowhere to stand.
                Some(Err(Failed::Refused(why))) => {
                    if !session.seen.is_empty() {
                        session.queued = std::mem::take(&mut session.unread);
                        session.prompts = session.prompts.saturating_sub(1);
                        session.stand();
                        self.bridge.keep(session);
                    }
                    return Some(Err(why));
                }
                // Transparently recover once if a session that was gone on
                // in fails before streaming any output (e.g. corrupt session
                // state or sudden exit).
                Some(Err(Failed::Ended(why))) if warm && !emitted && reopens(&why) => {
                    self.bridge.record_note(
                        self.vendor,
                        format!("restarted warm session after error before output: {why}"),
                    );
                    drop(session);
                    warm = false;
                    said = Said::default();
                    session = match self.start(setup.clone(), &history).await {
                        Ok(session) => session,
                        Err(why) => return Some(Err(why)),
                    };
                }
                Some(Err(Failed::Ended(why))) => return Some(Err(why)),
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
                agent: None,
                warn: true,
                text: format!("rig-bridge ({}/{}): {note}", self.vendor, self.model),
                release: None,
            });
        }
        session.seen = history;
        session.last_reply = LastReply::Whole(said);
        // With a call open the harness is in a turn: nothing goes on from
        // what it saved until the turn ends.
        if session.open.is_empty() {
            session.stand();
        }
        self.bridge.keep(session);
        Some(Ok(finish))
    }

    /// A session sent what `history` goes on with, and whether it went on
    /// in one that was there: a waiting session, else one a harness saved,
    /// else a new one, sent the whole of `history`.
    async fn open(
        &self,
        setup: &Setup,
        history: &[Arc<Message>],
    ) -> Result<(Session, bool), ErrorReport> {
        // A session that cannot take what is next, its harness gone or a
        // call given up, is ended: the conversation goes on in a new one.
        let mut reason = match self.bridge.resume(setup, history) {
            Err(reason) => reason,
            Ok((mut session, next)) => {
                let is_prompt = matches!(next, Next::Prompt(_));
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
                    if is_prompt {
                        session.prompts = session.prompts.saturating_add(1);
                    }
                    return Ok((session, is_prompt));
                }
            }
        };
        let retools = self.harness.retools_saved();
        if let Some((dir, resumed, prompt)) =
            self.bridge.saved(self.vendor, retools, setup, history)
        {
            if let Ok(session) = self.launch(setup.clone(), dir, Some(resumed), prompt).await {
                let note = "went on from a saved session".to_owned();
                self.bridge.record_note(self.vendor, note);
                return Ok((session, true));
            }
            reason = "saved session failed to start";
        }
        let session = self.start(setup.clone(), history).await?;
        if history.len() > 1 {
            let count = history.len();
            self.bridge.record_note(
                self.vendor,
                format!("cold start with {count} messages: {reason}"),
            );
        }
        Ok((session, false))
    }

    /// A new session, sent the whole of `history` as its first prompt. One
    /// that would not fit the model ([`replay_budget`]) or the harness's
    /// single-prompt byte limit ([`Harness::opening_prompt_bytes`]) is refused
    /// as an overflow before any harness starts: none of it is left out.
    async fn start(&self, setup: Setup, history: &[Arc<Message>]) -> Result<Session, ErrorReport> {
        let prompt = opening(history);
        if let Some(max_bytes) = self.harness.opening_prompt_bytes() {
            let bytes = opening_bytes(&prompt);
            if bytes > max_bytes {
                return Err(too_long_bytes(bytes, max_bytes));
            }
        }
        let tokens = opening_tokens((&self.system(&setup), &setup.tools), &prompt);
        let budget = replay_budget(self.input_limit());
        if tokens > budget {
            return Err(too_long(tokens, budget));
        }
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
            None => (None, Vec::new(), LastReply::Whole(Said::default())),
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
            prompts: 1,
            sent: 0,
            cache_health: CacheHealth::Healthy,
            last_context_tokens: None,
            context_limit: self.input_limit(),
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
        let note = self.harness.note(self.bridge.project.as_deref());
        match (setup.system.as_str(), note.as_str()) {
            (system, "") => system.to_owned(),
            ("", note) => note.to_owned(),
            (system, note) => format!("{system}\n\n{note}"),
        }
    }
}

/// The reasoning effort a request asks for.
fn effort(request: &CompletionRequest) -> Option<Effort> {
    match request.options.reasoning {
        Some(Reasoning::Effort(effort)) => Some(effort),
        Some(Reasoning::Off | Reasoning::Budget { .. }) | None => None,
        Some(_) => None,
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
    last_reply: LastReply,
}

/// What the harness last replied with, and whether the user cut it short.
enum LastReply {
    Whole(Said),
    /// The reply was stopped; Rig keeps at most a prefix of its text and no calls.
    Cut(String),
}

impl LastReply {
    fn is_cut(&self) -> bool {
        matches!(self, Self::Cut(_))
    }

    fn matches(&self, reply: &AssistantMessage) -> bool {
        let reply = Said::of(&reply.content);
        match self {
            Self::Whole(said) => reply == *said,
            Self::Cut(text) => reply.starts(text),
        }
    }

    fn to_saved(&self) -> Replied {
        match self {
            Self::Whole(said) => Replied::Whole(said.digest()),
            Self::Cut(text) => Replied::Cut(text.clone()),
        }
    }

    fn from_saved(saved: &Replied, next: Option<&Message>) -> Option<Self> {
        match saved {
            Replied::Whole(_) => match next {
                Some(Message::Assistant(reply)) => Some(Self::Whole(Said::of(&reply.content))),
                _ => None,
            },
            Replied::Cut(text) => Some(Self::Cut(text.clone())),
        }
    }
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
        if matches!(self, Self::Warned) || prompt < 2 {
            return (self, None);
        }
        let Some(cached) = usage.cached_input_tokens else {
            return (self, None);
        };
        if cached > 0 {
            return (Self::Healthy, None);
        }
        let input = usage.input_tokens.unwrap_or(0);
        if input < CACHE_WARN_MIN_INPUT {
            return (self, None);
        }
        match self {
            Self::Healthy => (Self::ZeroOnce(prompt), None),
            Self::ZeroOnce(prev) if prev == prompt => (self, None),
            Self::ZeroOnce(_) => (
                Self::Warned,
                Some(format!(
                    "2 consecutive warm prompts reported 0 cached tokens ({input} input); prompt prefix may have changed"
                )),
            ),
            Self::Warned => (Self::Warned, None),
        }
    }
}

/// Placeholder text written by request-level screenshot elision passes
/// when omitting older `ToolResultContent::Image` blocks.
const ELIDED_SCREENSHOT_MARKER: &str =
    "[earlier hidden-desktop screenshot omitted to save context]";

/// Whether every message in `prefix` matches the corresponding head of `full`,
/// tolerating request-level screenshot elision on already-seen tool results.
fn history_matches(prefix: &[Arc<Message>], full: &[Arc<Message>]) -> bool {
    prefix.len() <= full.len()
        && prefix
            .iter()
            .zip(full)
            .all(|(then, now)| message_matches(then, now))
}

/// Whether two messages are equal or differ only where an earlier
/// `ToolResultContent::Image` was replaced with [`ELIDED_SCREENSHOT_MARKER`].
fn message_matches(then: &Arc<Message>, now: &Arc<Message>) -> bool {
    if Arc::ptr_eq(then, now) || then == now {
        return true;
    }
    let (Message::User { content: left }, Message::User { content: right }) = (&**then, &**now)
    else {
        return false;
    };
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(l, r)| user_content_matches(l, r))
}

/// Whether two user content items match, allowing screenshot elision inside
/// matching tool results.
fn user_content_matches(left: &UserContent, right: &UserContent) -> bool {
    if left == right {
        return true;
    }
    let (UserContent::ToolResult(l), UserContent::ToolResult(r)) = (left, right) else {
        return false;
    };
    l.call == r.call
        && l.name == r.name
        && l.is_error == r.is_error
        && l.content.len() == r.content.len()
        && l.content
            .iter()
            .zip(&r.content)
            .all(|(lp, rp)| tool_result_part_matches(lp, rp))
}

/// Whether two tool result parts match, treating an image and
/// [`ELIDED_SCREENSHOT_MARKER`] as equivalent across prefix checks.
fn tool_result_part_matches(left: &ToolResultContent, right: &ToolResultContent) -> bool {
    if left == right {
        return true;
    }
    matches!(
        (left, right),
        (ToolResultContent::Image(_), ToolResultContent::Text(text))
            | (ToolResultContent::Text(text), ToolResultContent::Image(_))
            if text.text == ELIDED_SCREENSHOT_MARKER
    )
}

/// Flattens a slice of user-only messages into their content items, returning
/// `None` if any message is not a `Message::User`.
fn trailing_user_content(messages: &[Arc<Message>]) -> Option<Vec<&UserContent>> {
    let mut contents = Vec::new();
    for message in messages {
        let Message::User { content } = &**message else {
            return None;
        };
        contents.extend(content);
    }
    Some(contents)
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
    /// What an assistant message in a history says.
    fn of(content: &[AssistantContent]) -> Self {
        let mut said = Self::default();
        for content in content {
            match content {
                AssistantContent::Text(text) => said.text.push_str(&text.text),
                AssistantContent::ToolCall(call) => said.calls.push((
                    call.function.name.as_str().to_owned(),
                    call.function.arguments.clone(),
                )),
                _ => {}
            }
        }
        said
    }

    /// Whether this is what Rig kept of a reply the user stopped after
    /// `text` was said: the start of that text, and no tool call, which Rig
    /// keeps none of.
    fn starts(&self, text: &str) -> bool {
        self.calls.is_empty() && text.starts_with(&self.text)
    }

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
    /// The history of the last request this session answered. The reply to
    /// it is the message after.
    seen: Vec<Arc<Message>>,
    /// What the last reply said, and whether the user stopped it.
    last_reply: LastReply,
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
        let replied = |reply: &AssistantMessage| self.last_reply.matches(reply);
        if self.open.is_empty() {
            return asked(after, self.last_reply.is_cut(), replied).map(Next::Prompt);
        }
        let (reply, since) = after.split_first()?;
        let Message::Assistant(reply) = &**reply else {
            return None;
        };
        if since.is_empty() || !replied(reply) {
            return None;
        }
        let contents = trailing_user_content(since)?;
        let calls: Vec<&CallId> = reply
            .content
            .iter()
            .filter_map(|content| match content {
                AssistantContent::ToolCall(call) => Some(&call.id),
                _ => None,
            })
            .collect();
        if calls.len() != self.open.len() {
            return None;
        }
        let mut outcomes: Vec<Option<Outcome>> = vec![None; calls.len()];
        let mut said = Vec::new();
        for content in contents {
            match content {
                UserContent::ToolResult(result) => {
                    let index = calls.iter().position(|call| **call == result.call)?;
                    let slot = outcomes.get_mut(index)?;
                    if slot.is_some() {
                        return None;
                    }
                    *slot = Some(outcome(result));
                }
                other => said.push(other),
            }
        }
        let outcomes = outcomes.into_iter().collect::<Option<Vec<_>>>()?;
        Some(Next::Results {
            outcomes,
            said: parts(said),
        })
    }

    /// Offers the harness `said` as a message for its running turn: what
    /// tells whether it took it, if it takes such messages at all.
    fn steer(&self, said: &[Part]) -> Option<oneshot::Receiver<Result<(), String>>> {
        let (taken, held) = oneshot::channel();
        let steer = Steer {
            parts: said.to_vec(),
            taken,
        };
        self.running.steers.as_ref()?.send(steer).ok()?;
        Some(held)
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
            said: self.last_reply.to_saved(),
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

    /// Records that the conversation stands where this session last saw
    /// it, its turn ended.
    fn stand(&mut self) {
        self.record(true);
    }

    /// Has the harness end the turn it answers, the reply to which was
    /// dropped: whether the harness can go on from there. It can when the
    /// turn was stopped in time, or was over before it could be; not when
    /// the turn failed, or the harness is gone. The calls it has open are
    /// given up, and so is one it makes meanwhile.
    async fn stop(&mut self) -> bool {
        if self.running.stops.send(self.sent).is_err() {
            self.open.clear();
            return false;
        }
        self.open.clear();
        let ended = async {
            loop {
                tokio::select! {
                    event = self.running.events.recv() => match event {
                        Some(Event::Stopped | Event::Done(Ok(_))) => return true,
                        Some(Event::Done(Err(_)) | Event::Refused(_)) | None => return false,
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
                if !said.is_empty() {
                    let taken = match self.steer(&said) {
                        Some(held) => tokio::time::timeout(STEER, held).await,
                        None => Ok(Ok(Err(String::new()))),
                    };
                    if !matches!(taken, Ok(Ok(Ok(())))) {
                        self.queued.extend(said);
                    }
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
    /// user's waiting goes on into the turn that answers it. Sets `emitted`
    /// once any output or tool call is forwarded to `out`. A prompt the
    /// harness refuses is [`Failed::Refused`] when it is the request's own
    /// and nothing was forwarded.
    async fn answer(
        &mut self,
        said: &mut Said,
        out: &mpsc::UnboundedSender<Wrote>,
        bridge: &Bridge,
        emitted: &mut bool,
    ) -> Result<Finish, Failed> {
        let mut usage = TurnUsage::default();
        let mut settle = SettleState::Idle { counting: false };
        // Whether a turn of this reply ended and the harness was prompted
        // again, with a message that waited.
        let mut went_on = false;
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
                        *emitted = true;
                        said.text.push_str(&text);
                        let _ = out.send(Wrote::Text(text));
                    }
                    Some(Event::Reasoning(text)) => {
                        *emitted = true;
                        drop(out.send(Wrote::Reasoning(text)));
                    }
                    Some(Event::Began) => settle = settle.began(Instant::now()),
                    Some(Event::Saved(name)) => self.saved = Some(name),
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
                        self.prompts = self.prompts.saturating_add(1);
                        apart = !said.text.is_empty();
                        went_on = true;
                        // An inference of the turn that ended is not one
                        // of the next.
                        settle = SettleState::Idle { counting: false };
                    }
                    Some(Event::Done(Ok(reason))) => {
                        return Ok(finish(usage.total(), reason));
                    }
                    Some(Event::Refused(why)) if !*emitted && !went_on => {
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
                    *emitted = true;
                    said.calls.push((name.clone(), arguments.clone()));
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

/// When a reply with tool calls open is over. A call with no deadline to
/// wait for cannot be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettleState {
    /// No call is open. `counting` says an inference began whose counters
    /// have not arrived: a harness may call a tool before it finishes
    /// reading the message.
    Idle { counting: bool },
    /// Calls are open and every inference is counted: over at `at`.
    Waiting { at: Instant },
    /// Calls are open beside an inference not yet counted: over at
    /// `count_deadline`, or at `at` once it is counted.
    Counting {
        at: Instant,
        count_deadline: Instant,
    },
}

impl SettleState {
    /// An inference began at `now`.
    fn began(self, now: Instant) -> Self {
        let count_deadline = now + COUNT_SETTLE;
        match self {
            Self::Idle { .. } => Self::Idle { counting: true },
            Self::Waiting { at } => Self::Counting { at, count_deadline },
            counting @ Self::Counting { .. } => counting,
        }
    }

    /// The counters of the inference that began arrived.
    fn counted(self) -> Self {
        match self {
            Self::Idle { .. } => Self::Idle { counting: false },
            Self::Waiting { at } | Self::Counting { at, .. } => Self::Waiting { at },
        }
    }

    /// A tool call came at `now`.
    fn called(self, now: Instant) -> Self {
        let (at, count_deadline) = (now + SETTLE, now + COUNT_SETTLE);
        match self {
            Self::Idle { counting: false } => Self::Waiting { at },
            Self::Idle { counting: true } => Self::Counting { at, count_deadline },
            open => open,
        }
    }

    /// When the reply is over, if a call is open.
    fn deadline(self) -> Option<Instant> {
        match self {
            Self::Idle { .. } => None,
            Self::Waiting { at } => Some(at),
            Self::Counting { count_deadline, .. } => Some(count_deadline),
        }
    }
}

/// The counters of one reply, summed over its inferences.
#[derive(Debug, Default)]
struct TurnUsage {
    usage: Usage,
    reports: u32,
    /// The context fill of the last inference that reported one.
    last_inference_context: Option<u64>,
    /// The context fill the harness last reported by itself.
    context_used: Option<u64>,
}

impl TurnUsage {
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

/// What the user said after a reply, as the next prompt: `after` is the
/// reply, which `replied` knows, and then the user's messages, with no tool
/// result among them. Where the user `cut` the reply off, Rig may have kept
/// none of it, and its note that the reply was stopped comes next: a
/// history without the note is of a conversation whose reply was whole,
/// which a harness that has part of it cannot go on.
fn asked(
    after: &[Arc<Message>],
    cut: bool,
    replied: impl FnOnce(&AssistantMessage) -> bool,
) -> Option<Vec<Part>> {
    let (first, since) = after.split_first()?;
    let since = match &**first {
        Message::Assistant(reply) if replied(reply) => since,
        Message::User { .. } if cut => after,
        _ => return None,
    };
    let stopped = |message: &Arc<Message>| {
        matches!(&**message, Message::User { content }
            if matches!(content.as_slice(), [UserContent::Text(text)] if text.text == STOPPED))
    };
    if cut && !since.first().is_some_and(stopped) {
        return None;
    }
    let contents = trailing_user_content(since)?;
    let results = |content: &&UserContent| matches!(content, UserContent::ToolResult(_));
    let asks = !contents.is_empty() && !contents.iter().any(results);
    asks.then(|| parts(contents))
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

/// A tool result as domain content parts.
fn outcome(result: &ToolResult) -> Outcome {
    let content = result
        .content
        .iter()
        .map(|content| match content {
            ToolResultContent::Text(text) => Part::Text(text.text.clone()),
            ToolResultContent::Image(image) => picture(image),
            ToolResultContent::Json { value } => Part::Text(value.to_string()),
        })
        .collect();
    Outcome {
        content,
        is_error: result.is_error,
    }
}

/// An image as a part, or a note in its place when its bytes are elsewhere.
fn picture(image: &Image) -> Part {
    let data = match &image.data {
        DocumentSourceKind::Base64(data) => Some(data.clone()),
        DocumentSourceKind::Raw(bytes) => {
            Some(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
        _ => None,
    };
    match (data, &image.media_type) {
        (Some(data), Some(media_type)) => Part::Image {
            media_type: media_type.to_mime_type().to_owned(),
            data,
        },
        _ => Part::Text("[an image that could not be sent]".to_owned()),
    }
}

/// User content as prompt parts. Content with no text form is named.
fn parts<'a>(contents: impl IntoIterator<Item = &'a UserContent>) -> Vec<Part> {
    contents
        .into_iter()
        .map(|content| match content {
            UserContent::Text(text) => Part::Text(text.text.clone()),
            UserContent::Image(image) => picture(image),
            UserContent::ToolResult(result) => Part::Text(told(result)),
            UserContent::Audio(_) => Part::Text("[audio that could not be sent]".to_owned()),
            UserContent::Video(_) => Part::Text("[a video that could not be sent]".to_owned()),
            UserContent::Document(_) => {
                Part::Text("[a document that could not be sent]".to_owned())
            }
        })
        .collect()
}

/// A tool result as transcript text.
fn told(result: &ToolResult) -> String {
    format!("[{}]\n{}", result_title(result), returned(result))
}

/// What a tool result is a result of, and whether it is an error.
fn result_title(result: &ToolResult) -> String {
    let error = if result.is_error { ", an error" } else { "" };
    format!("result of `{}`{error}", result.name.as_str())
}

/// What a tool returned, as text.
fn returned(result: &ToolResult) -> String {
    result
        .content
        .iter()
        .map(|content| match content {
            ToolResultContent::Text(said) => format!("{}\n", said.text),
            ToolResultContent::Image(_) => "[an image]\n".to_owned(),
            ToolResultContent::Json { value } => format!("{value}\n"),
        })
        .collect()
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
            let mut users = false;
            for item in content {
                let parts = match item {
                    UserContent::ToolResult(result) => {
                        users = false;
                        out.push_str(&format!("## Tool {}\n", result_title(result)));
                        if !unanswered {
                            out.push_str(&returned(result));
                            out.push('\n');
                            continue;
                        }
                        outcome(result).content
                    }
                    other => {
                        if !std::mem::replace(&mut users, true) {
                            out.push_str("## User\n");
                        }
                        parts([other])
                    }
                };
                for part in parts {
                    match (part, images.as_deref_mut()) {
                        (Part::Text(said), _) => out.push_str(&said),
                        (image, Some(prompt)) => {
                            if !out.trim().is_empty() {
                                prompt.push(Part::Text(std::mem::take(out)));
                            }
                            prompt.push(image);
                        }
                        (_, None) => out.push_str("[an image]"),
                    }
                    out.push('\n');
                }
                if !users {
                    out.push('\n');
                }
            }
            out.push('\n');
        }
        Message::Assistant(reply) => {
            let body: String = reply
                .content
                .iter()
                .filter_map(|content| match content {
                    AssistantContent::Text(said) => Some(format!("{}\n", said.text)),
                    AssistantContent::ToolCall(call) => Some(format!(
                        "[called `{}` with {}]\n",
                        call.function.name.as_str(),
                        Value::Object(call.function.arguments.clone()),
                    )),
                    _ => None,
                })
                .collect();
            out.push_str(&format!("## Assistant\n{body}\n"));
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
        prompt.push(Part::Text(text));
    }
    prompt.extend(latest.iter().flat_map(|message| match &**message {
        Message::User { content } => parts(content),
        _ => Vec::new(),
    }));
    prompt
}

/// The tokens a new session's first input costs as Rig estimates them: its
/// `system` prompt, its `tools` (their definitions as JSON) and its
/// `prompt`, four UTF-16 code units of text a token, each rounded up, and
/// [`IMAGE_TOKENS`] an image.
fn opening_tokens((system, tools): (&str, &[Arc<ToolDefinition>]), prompt: &[Part]) -> u64 {
    let text = |text: &str| (text.encode_utf16().count() as u64).div_ceil(CHARS_PER_TOKEN);
    let tools: Vec<&ToolDefinition> = tools.iter().map(|tool| &**tool).collect();
    let tools = serde_json::to_string(&tools).unwrap_or_default();
    prompt
        .iter()
        .map(|part| match part {
            Part::Text(prompt) => text(prompt),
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

/// JSON framing bytes of an inline ACP image content block
/// (`{"type":"image","mimeType":"","data":""}`).
const IMAGE_BLOCK_FRAMING_BYTES: usize = 39;

/// Total payload bytes carried by an opening prompt, including inline
/// base64 image blocks serialized into the opening request.
fn opening_bytes(prompt: &[Part]) -> usize {
    prompt
        .iter()
        .map(|part| match part {
            Part::Text(text) => text.len(),
            Part::Image { media_type, data } => IMAGE_BLOCK_FRAMING_BYTES
                .saturating_add(media_type.len())
                .saturating_add(data.len()),
        })
        .fold(0usize, usize::saturating_add)
}

/// The refusal of an opening whose text exceeds a harness's single-prompt byte
/// ceiling: an overflow, which compaction answers by shortening the
/// conversation before the call is sent again.
fn too_long_bytes(bytes: usize, max_bytes: usize) -> ErrorReport {
    failure(format!(
        "the conversation is too long to open a new session with: {bytes} bytes, over \
         the harness's single-prompt limit of {max_bytes}"
    ))
    .with_code(CONTEXT_OVERFLOW)
}

/// The refusal of an opening of about `tokens` over the `budget`: an
/// overflow, which compaction answers by shortening the conversation before
/// the call is sent again.
fn too_long(tokens: u64, budget: u64) -> ErrorReport {
    failure(format!(
        "the conversation is too long to open a new session with: about {tokens} tokens, over \
         the model's {budget}"
    ))
    .with_code(CONTEXT_OVERFLOW)
}
