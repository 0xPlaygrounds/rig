//! Native Rig as a window onto live session owners.
//!
//! The window executes nothing: each session's owner runs its agents and
//! keeps its history. This module holds only what belongs to the window —
//! connections, the latest visible state of each, addressed drafts, panes,
//! and the outcomes of its own requests — all in memory. Nothing here is
//! written to disk, so dropping a session's connection drops every trace of
//! it from the window.
//!
//! [`Client`] is pure and synchronous; the Bevy glue in [`plugin`] polls it
//! and draws it through the real `rig-tui` view.

pub mod draft;
pub mod keys;
pub mod link;
pub mod ops;
pub mod overview;
pub mod panes;
pub mod picker;
pub mod plugin;
pub mod project;
pub mod prompt;
mod reload;

use rig_session_protocol::{Agent, Op, State};

use draft::{DraftError, DraftId, Drafts, Recipient};
use link::{Event, Outcome, OwnerLink, RequestId, SessionId, SessionInfo};
use ops::Action;
use panes::{Buffer, Panes};

/// One attached session.
pub struct Slot {
    /// What discovery said of it.
    pub info: SessionInfo,
    link: Box<dyn OwnerLink>,
    /// The owner run the state is from.
    pub incarnation: Option<String>,
    /// The state's sequence number.
    pub seq: u64,
    /// The latest visible state.
    pub state: Option<State>,
    /// Why the connection is stale, while it is.
    pub stale: Option<String>,
    /// The selected iroh path, if known.
    pub relayed: Option<bool>,
}

impl Slot {
    pub(crate) fn is_remote(&self) -> bool {
        self.info.host != "local"
    }

    /// The agent `id`.
    pub fn agent(&self, id: &str) -> Option<&Agent> {
        self.state.as_ref()?.agents.iter().find(|a| a.id == id)
    }

    /// The main agent.
    pub fn main_agent(&self) -> Option<&Agent> {
        let agents = &self.state.as_ref()?.agents;
        agents.iter().find(|a| a.main).or_else(|| agents.first())
    }
}

/// A request this window made, with what is known of it.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// Its id.
    pub id: RequestId,
    /// The session it went to.
    pub session: SessionId,
    /// The owner run it was meant for.
    pub incarnation: Option<String>,
    /// What it was, for a person.
    pub summary: String,
    /// Where it stands.
    pub outcome: Outcome,
}

/// Why the window refused to send something.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SendError {
    /// The draft operation failed.
    Draft(DraftError),
    /// The session is not attached.
    NoSession(SessionId),
    /// The connection is stale; nothing is queued or replayed.
    Stale(String),
    /// The owner has no such agent now.
    NoAgent(String),
    /// Nothing to send.
    Empty,
    /// Not a client operation nor one of the owner's commands.
    UnknownCommand(String),
    /// A bare name matched two independent operations.
    AmbiguousCommand(String),
    /// A typed operation was stale, unavailable or malformed.
    Operation(rig_session_protocol::InvokeError),
}

impl std::fmt::Display for SendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Draft(err) => err.fmt(f),
            Self::NoSession(id) => write!(f, "session {id} is not attached"),
            Self::Stale(why) => write!(f, "connection lost ({why}); nothing was sent"),
            Self::NoAgent(id) => write!(f, "the session has no agent {id}"),
            Self::Operation(e) => e.fmt(f),
            Self::Empty => f.write_str("nothing to send"),
            Self::AmbiguousCommand(name) => write!(f, "choose :client:{name} or :owner:{name}"),
            Self::UnknownCommand(name) => write!(f, "no command {name}"),
        }
    }
}

/// Keyboard mode. Speech never depends on it.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Keys type into the editor.
    #[default]
    Insert,
    /// Keys navigate (Evil).
    Normal,
}

/// The window's whole client state.
#[derive(Default)]
pub struct Client {
    slots: Vec<Slot>,
    pub(crate) reload: Option<bool>,
    pub(crate) dev_target: Option<Recipient>,
    pub(crate) dev_incarnation: Option<String>,
    pub(crate) report: Option<String>,
    /// A detach must remain observable even if the same peer is reattached
    /// before the next voice update. No remote identifiers need to be kept.
    pub(crate) remote_detach_epoch: u64,
    active: usize,
    /// Addressed drafts.
    pub drafts: Drafts,
    /// The pane tree, once a session is attached.
    pub panes: Option<Panes>,
    /// This window's requests, newest last, bounded.
    pub requests: Vec<Request>,
    /// Keyboard mode.
    pub mode: Mode,
    /// Lines for the status line, newest last, bounded.
    pub notes: Vec<String>,
    /// Slow work for the glue to run off the frame, oldest first.
    pub jobs: Vec<Job>,
    /// Requests for the voice subsystem, oldest first.
    pub voice: Vec<VoiceOp>,
    /// The (session, agent) desktops whose live image is on screen now.
    pub(crate) desktops_shown: std::collections::BTreeSet<(String, String)>,
    /// The session whose first state the focused overview pane waits on,
    /// to show its main agent once known. Any other overview stays.
    awaiting: Option<SessionId>,
    /// Whether the overview was opened beside the first transcript once a
    /// second session attached. Offered once per window run.
    overview_offered: bool,
}

/// Slow, blocking work the window must not do on its frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Job {
    /// Attach every attachable local session; spawn one in `spawn_in` when
    /// there are none.
    Discover {
        /// Where to start a session if none runs.
        spawn_in: Option<std::path::PathBuf>,
    },
    /// Start a session in `project`, on `host` when given, and attach.
    Spawn {
        /// A peer address or alias; local when `None`.
        host: Option<String>,
        /// The project directory on that host.
        project: std::path::PathBuf,
    },
    /// Attach every session on a host.
    Connect {
        /// A key, `key@ip:port` or an alias.
        address: String,
    },
}

/// What the window asks of the voice subsystem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceOp {
    /// Listening on or off.
    Toggle,
    /// Switch live provider.
    Provider(String),
    /// Browse the voice runtime's retained, sealed utterances.
    RecentSpeech,
    /// Place a boundary after the last sealed utterance.
    MarkSpeech,
    /// Stop playback now.
    Hush,
}

impl Job {
    /// `:new` arguments: empty is the working directory, `host:path`
    /// remote, anything else a local path.
    pub fn spawn_from(args: &str, cwd: &std::path::Path) -> Self {
        let args = args.trim();
        if args.is_empty() {
            return Self::Spawn {
                host: None,
                project: cwd.to_path_buf(),
            };
        }
        match args.split_once(':') {
            Some((host, path)) if !host.is_empty() && !host.contains('/') => Self::Spawn {
                host: Some(host.to_owned()),
                project: std::path::PathBuf::from(if path.is_empty() { "." } else { path }),
            },
            _ => Self::Spawn {
                host: None,
                project: cwd.join(args),
            },
        }
    }
}

const KEEP_REQUESTS: usize = 64;
const KEEP_NOTES: usize = 16;

impl Client {
    /// Attaches `link` to `info`'s session, focusing it.
    pub fn attach(&mut self, info: SessionInfo, link: Box<dyn OwnerLink>) {
        let id = info.id.clone();
        self.slots.push(Slot {
            info,
            link,
            incarnation: None,
            seq: 0,
            state: None,
            stale: None,
            relayed: None,
        });
        self.active = self.slots.len() - 1;
        self.show_session(&id);
        self.offer_overview();
    }

    /// Once several sessions are attached, a lone pane gains the overview
    /// on its left, once per run; focus stays where the user types.
    fn offer_overview(&mut self) {
        if self.overview_offered || self.slots.len() < 2 {
            return;
        }
        let Some(panes) = &mut self.panes else {
            return;
        };
        // A lone pane still waiting for a first state is retargeted to a
        // transcript when it arrives; offer then.
        if self.awaiting.is_some()
            && panes.panes().len() == 1
            && panes
                .focused()
                .is_some_and(|p| p.buffer == Buffer::Sessions)
        {
            return;
        }
        self.overview_offered = true;
        if panes.panes().len() > 1 || panes.showing(&Buffer::Sessions).is_some() {
            return;
        }
        let focus = panes.focus();
        let id = panes.open_left(Buffer::Sessions);
        panes.focus_pane(focus);
        let target = self.focused_agent();
        self.select_in(id, target);
    }

    /// Shows the overview: focuses a pane that already shows it, else opens
    /// it on the left of the focused pane. Its point starts on the agent
    /// that was in focus. Pressed again in the overview, closes it.
    pub fn show_overview(&mut self) {
        let target = self.focused_agent();
        let Some(panes) = &mut self.panes else {
            self.notes.push("no sessions yet".to_owned());
            return;
        };
        if panes
            .focused()
            .is_some_and(|p| p.buffer == Buffer::Sessions)
        {
            if !panes.close() {
                panes.jump_back();
            }
            return;
        }
        if let Some(id) = panes.showing(&Buffer::Sessions) {
            panes.focus_pane(id);
            return;
        }
        let id = panes.open_left(Buffer::Sessions);
        self.select_in(id, target);
    }

    /// Puts overview pane `id`'s point on `target`'s row, or the first row.
    fn select_in(&mut self, id: panes::PaneId, target: Option<Recipient>) {
        let rows = overview::rows(self);
        let line = target
            .and_then(|t| overview::row_of(&rows, &t))
            .unwrap_or(0);
        if let Some(pane) = self.panes.as_mut().and_then(|p| p.pane_mut_by_id(id)) {
            pane.cursor = Some(line);
        }
    }

    /// The row at the focused overview pane's point.
    pub fn overview_row(&self) -> Option<overview::Row> {
        let pane = self.panes.as_ref()?.focused()?;
        if pane.buffer != Buffer::Sessions {
            return None;
        }
        let rows = overview::rows(self);
        rows.get(pane.point(rows.len())).cloned()
    }

    /// Opens what overview row `row` names: a session's main agent or an
    /// agent's transcript (or desktop), switching session if needed. With
    /// a pane right of the overview it opens there and takes focus;
    /// alone, in the overview's own pane (`Ctrl-o` returns).
    pub fn open_row(&mut self, row: &overview::Row, desktop: bool) -> bool {
        let to = match row {
            overview::Row::Agent { to, .. } => to.clone(),
            overview::Row::Session(session) | overview::Row::Omitted(session) => {
                match self.slot(session).and_then(Slot::main_agent) {
                    Some(main) => Recipient {
                        session: session.clone(),
                        agent: main.id.clone(),
                    },
                    None => return false,
                }
            }
        };
        if self
            .slot(&to.session)
            .and_then(|s| s.agent(&to.agent))
            .is_none()
        {
            return false;
        }
        if let Some(index) = self.slots.iter().position(|s| s.info.id == to.session) {
            self.active = index;
        }
        let buffer = if desktop {
            Buffer::Desktop {
                session: to.session,
                agent: to.agent,
            }
        } else {
            Buffer::Transcript {
                session: to.session,
                agent: to.agent,
            }
        };
        if let Some(panes) = &mut self.panes {
            if panes
                .focused()
                .is_some_and(|p| p.buffer == Buffer::Sessions)
            {
                panes.move_focus(panes::Dir::Right);
            }
            panes.visit(buffer);
        }
        self.awaiting = None;
        true
    }

    /// Stops `to`'s turn `turn` as the user saw it; the owner refuses if
    /// that turn already ended, so a later turn is never stopped.
    pub fn stop_agent(
        &mut self,
        to: &Recipient,
        turn: Option<String>,
    ) -> Result<RequestId, SendError> {
        let op = Op::Stop {
            agent: to.agent.clone(),
            turn,
        };
        let summary = format!("stop {}", self.agent_label(to));
        self.request(to, op, summary)
    }

    /// Drops `session`'s connection and every window-local trace of it:
    /// drafts, panes, history, requests. The session keeps running.
    /// Returns how many drafts with text were discarded.
    pub fn detach(&mut self, session: &str) -> usize {
        self.notes.clear();
        if self.slot(session).is_some_and(Slot::is_remote) {
            self.remote_detach_epoch = self.remote_detach_epoch.wrapping_add(1);
        }
        if self
            .dev_target
            .as_ref()
            .is_some_and(|r| r.session == session)
        {
            self.dev_target = None;
            self.dev_incarnation = None;
            self.report = None;
        }
        self.slots.retain(|slot| slot.info.id != session);
        if self.awaiting.as_deref() == Some(session) {
            self.awaiting = None;
        }
        self.requests.retain(|request| request.session != session);
        if let Some(panes) = &mut self.panes {
            panes.forget_session(session);
        }
        self.active = self.active.min(self.slots.len().saturating_sub(1));
        self.drafts.discard_session(session)
    }

    /// The attached sessions, in attach order.
    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    /// The session in focus.
    pub fn active(&self) -> Option<&Slot> {
        self.slots.get(self.active)
    }

    /// The session `id`.
    pub fn slot(&self, id: &str) -> Option<&Slot> {
        self.slots.iter().find(|slot| slot.info.id == id)
    }

    /// Drains every link; whether anything changed.
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        for index in 0..self.slots.len() {
            while let Some(event) = self.slots.get(index).and_then(|slot| slot.link.try_recv()) {
                changed = true;
                self.apply(index, event);
            }
        }
        changed
    }

    fn apply(&mut self, index: usize, event: Event) {
        let Some(slot) = self.slots.get_mut(index) else {
            return;
        };
        let session = slot.info.id.clone();
        match event {
            Event::Welcome { incarnation, .. } => {
                if slot.incarnation.as_ref() != Some(&incarnation) {
                    let old = slot.incarnation.replace(incarnation.clone());
                    slot.seq = 0;
                    if old.is_some() {
                        // A new owner run knows nothing of the old one's requests.
                        for request in &mut self.requests {
                            if request.session == session
                                && request.incarnation.as_ref() != Some(&incarnation)
                                && !request.outcome.is_final()
                            {
                                request.outcome = Outcome::Unknown;
                            }
                        }
                    }
                }
                slot.stale = Some("waiting for current state".into());
            }
            Event::State {
                incarnation,
                seq,
                state,
            } => {
                let same = slot.incarnation.as_ref() == Some(&incarnation);
                if same && seq < slot.seq && slot.state.is_some() {
                    return;
                }
                let before = overview::rows(self);
                let Some(slot) = self.slots.get_mut(index) else {
                    return;
                };
                slot.incarnation = Some(incarnation);
                slot.seq = seq;
                slot.state = Some(state);
                slot.stale = None;
                let main = slot.main_agent().map(|agent| agent.id.clone());
                self.keep_overview_points(&before);
                self.retarget_empty_panes(&session, main);
                self.offer_overview();
            }
            Event::Outcome { request, result } => {
                let focused = self.focused_agent().is_some_and(|r| r.session == session);
                if let Some(known) = self
                    .requests
                    .iter_mut()
                    .rev()
                    .find(|r| r.session == session && r.id == request)
                {
                    if focused && let Outcome::Refused(why) | Outcome::Failed(why) = &result {
                        let note = format!("{}: {} ({why})", known.summary, result.label());
                        push_bounded(&mut self.notes, note, KEEP_NOTES);
                    }
                    known.outcome = result;
                }
            }
            Event::Path { relayed } => slot.relayed = relayed,
            Event::Stale { reason } => {
                slot.relayed = None;
                slot.stale = Some(reason);
            }
            Event::Resynced => {}
        }
    }

    /// Overview points stay on the row they were on when rows above them
    /// appear or go, so a selection never slides onto another agent.
    fn keep_overview_points(&mut self, before: &[overview::Row]) {
        let after = overview::rows(self);
        if after == before {
            return;
        }
        let Some(panes) = &mut self.panes else {
            return;
        };
        let ids: Vec<panes::PaneId> = panes
            .panes()
            .iter()
            .filter(|p| p.buffer == Buffer::Sessions && p.cursor.is_some())
            .map(|p| p.id)
            .collect();
        for id in ids {
            let Some(pane) = panes.pane_mut_by_id(id) else {
                continue;
            };
            let Some(row) = before.get(pane.point(before.len())) else {
                continue;
            };
            let moved = after.iter().position(|r| r == row).or_else(|| {
                // A vanished agent's point falls back to its session.
                after
                    .iter()
                    .position(|r| *r == overview::Row::Session(row.session().to_owned()))
            });
            pane.cursor = Some(moved.unwrap_or(0).min(after.len().saturating_sub(1)));
        }
    }

    /// The focused pane, if it shows the overview only while waiting for
    /// this session's first agent, now shows that main agent.
    fn retarget_empty_panes(&mut self, session: &str, main: Option<String>) {
        if self.awaiting.as_deref() != Some(session) {
            return;
        }
        let (Some(panes), Some(main)) = (&mut self.panes, main) else {
            return;
        };
        self.awaiting = None;
        if let Some(pane) = panes.focused()
            && pane.buffer == Buffer::Sessions
        {
            panes.visit(Buffer::Transcript {
                session: session.to_owned(),
                agent: main,
            });
        }
    }

    fn show_session(&mut self, session: &str) {
        self.notes.clear();
        let buffer =
            self.slot(session)
                .and_then(Slot::main_agent)
                .map(|agent| Buffer::Transcript {
                    session: session.to_owned(),
                    agent: agent.id.clone(),
                });
        self.awaiting = buffer.is_none().then(|| session.to_owned());
        let buffer = buffer.unwrap_or(Buffer::Sessions);
        match &mut self.panes {
            Some(panes) => panes.visit(buffer),
            None => self.panes = Some(Panes::new(buffer)),
        }
    }

    /// The (session, agent) the focused pane shows.
    pub fn focused_agent(&self) -> Option<Recipient> {
        match &self.panes.as_ref()?.focused()?.buffer {
            Buffer::Transcript { session, agent } | Buffer::Desktop { session, agent } => {
                Some(Recipient {
                    session: session.clone(),
                    agent: agent.clone(),
                })
            }
            Buffer::Draft(id) => self.drafts.get(*id).map(|d| d.recipient.clone()),
            Buffer::Sessions => {
                // The overview addresses the agent on its point; a session
                // header addresses that session's main agent.
                if let Some(row) = self.overview_row() {
                    return match row {
                        overview::Row::Agent { to, .. } => Some(to),
                        other => {
                            let slot = self.slot(other.session())?;
                            Some(Recipient {
                                session: slot.info.id.clone(),
                                agent: slot.main_agent()?.id.clone(),
                            })
                        }
                    };
                }
                let slot = self.active()?;
                Some(Recipient {
                    session: slot.info.id.clone(),
                    agent: slot.main_agent()?.id.clone(),
                })
            }
        }
    }

    /// Watch the addressed agent without sending any input to its desktop.
    pub fn show_desktop(&mut self, recipient: &Recipient) {
        if let Some(panes) = &mut self.panes {
            panes.visit(Buffer::Desktop {
                session: recipient.session.clone(),
                agent: recipient.agent.clone(),
            });
        }
    }

    /// Focuses the session `offset` away, cyclically.
    pub fn cycle_session(&mut self, offset: isize) {
        let len = self.slots.len();
        if len == 0 {
            return;
        }
        let len = len as isize;
        self.active = (self.active as isize + offset).rem_euclid(len) as usize;
        if let Some(id) = self.active().map(|slot| slot.info.id.clone()) {
            self.show_session(&id);
        }
    }

    /// Focuses the session `id`.
    pub fn switch_session(&mut self, id: &str) -> bool {
        let Some(index) = self.slots.iter().position(|slot| slot.info.id == id) else {
            return false;
        };
        self.active = index;
        self.show_session(id);
        true
    }

    /// Shows `agent` of the active session in the focused pane.
    pub fn show_agent(&mut self, agent: &str) -> bool {
        let Some(session) = self
            .active()
            .filter(|slot| slot.agent(agent).is_some())
            .map(|slot| slot.info.id.clone())
        else {
            return false;
        };
        if let Some(panes) = &mut self.panes {
            panes.visit(Buffer::Transcript {
                session,
                agent: agent.to_owned(),
            });
        }
        true
    }

    /// The draft for the focused agent, made if none.
    pub fn draft_for_focus(&mut self) -> Option<DraftId> {
        let recipient = self.focused_agent()?;
        Some(match self.drafts.for_recipient(&recipient) {
            Some(draft) => draft.id,
            None => self.drafts.create(recipient, None),
        })
    }

    /// Discard the draft and return its views to the addressed transcript.
    pub(crate) fn discard_draft(&mut self, id: DraftId) -> bool {
        let Some(draft) = self.drafts.discard(id) else {
            return false;
        };
        if let Some(panes) = &mut self.panes {
            panes.retire_draft(id, &draft.recipient);
        }
        true
    }

    /// Sends draft `id` as made against `revision`, literally, to its own
    /// recipient. The draft is consumed only once the request is queued.
    pub fn send_draft(&mut self, id: DraftId, revision: u64) -> Result<RequestId, SendError> {
        let draft = self
            .drafts
            .get(id)
            .ok_or(SendError::Draft(DraftError::Missing(id)))?;
        if draft.text.trim().is_empty() {
            return Err(SendError::Empty);
        }
        if draft.revision != revision {
            return Err(SendError::Draft(DraftError::Stale {
                expected: revision,
                actual: draft.revision,
            }));
        }
        let recipient = draft.recipient.clone();
        let op = Op::Message {
            agent: recipient.agent.clone(),
            text: draft.text.clone(),
            literal: draft.literal,
            mode: rig_session_protocol::Mode::Steer,
        };
        let summary = format!("message to {}", self.agent_label(&recipient));
        let request = self.request(&recipient, op, summary)?;
        self.drafts.take(id, revision).map_err(SendError::Draft)?;
        if let Some(panes) = &mut self.panes {
            panes.retire_draft(id, &recipient);
        }
        Ok(request)
    }

    /// Resolve against the focused pane, which may differ from the last activated session.
    pub fn focused_state(&self) -> Option<&State> {
        let target = self.focused_agent()?;
        self.slot(&target.session)?.state.as_ref()
    }

    /// Bare names are shorthand only when unambiguous. Explicit scopes never fall through.
    pub fn command_line(&mut self, line: &str) -> Result<CommandLine, SendError> {
        self.notes.clear();
        let line = line.trim().trim_start_matches([':', '/']);
        if let Some(text) = line.strip_prefix("invoke ") {
            let recipient = self.focused_agent().ok_or(SendError::Empty)?;
            let op = self
                .focused_state()
                .ok_or(SendError::Empty)?
                .invoke(&recipient.agent, text)
                .map_err(SendError::Operation)?;
            let summary = text
                .split_whitespace()
                .next()
                .unwrap_or("operation")
                .to_owned();
            return self
                .request(&recipient, op, summary)
                .map(CommandLine::Owner);
        }
        let local_only = line.starts_with("client:");
        let owner_only = line.starts_with("owner:");
        let line = line
            .strip_prefix("client:")
            .or_else(|| line.strip_prefix("owner:"))
            .unwrap_or(line);
        let (name, args) = line.split_once(' ').unwrap_or((line, ""));
        if name.is_empty() {
            return Err(SendError::Empty);
        }
        let local = ops::by_name(name).filter(|_| !owner_only);
        let known = !local_only
            && self
                .focused_state()
                .is_some_and(|state| state.commands.iter().any(|c| c.name == name));
        match (local, known) {
            (Some(_), true) => return Err(SendError::AmbiguousCommand(name.to_owned())),
            (Some(entry), false) => {
                return Ok(CommandLine::Client(entry.action, args.trim().to_owned()));
            }
            (None, false) => return Err(SendError::UnknownCommand(name.to_owned())),
            (None, true) => {}
        }
        let recipient = self.focused_agent().ok_or(SendError::Empty)?;
        let op = Op::Command {
            agent: recipient.agent.clone(),
            line: line.to_owned(),
        };
        let summary = format!("/{name}");
        self.request(&recipient, op, summary)
            .map(CommandLine::Owner)
    }

    /// Stops the focused agent's running turn, naming it.
    pub fn stop_focused(&mut self) -> Result<RequestId, SendError> {
        let recipient = self.focused_agent().ok_or(SendError::Empty)?;
        let turn = self
            .slot(&recipient.session)
            .and_then(|slot| slot.agent(&recipient.agent))
            .and_then(|agent| agent.turn.clone());
        let op = Op::Stop {
            agent: recipient.agent.clone(),
            turn,
        };
        let summary = format!("stop {}", self.agent_label(&recipient));
        self.request(&recipient, op, summary)
    }

    /// Answers the active session's picker `picker` as seen at `revision`.
    pub fn pick(
        &mut self,
        picker: &str,
        revision: u64,
        items: Vec<usize>,
        text: Option<String>,
    ) -> Result<RequestId, SendError> {
        let session = self
            .active()
            .map(|s| s.info.id.clone())
            .ok_or(SendError::Empty)?;
        self.pick_in(&session, picker, revision, items, text)
    }

    /// Answers `session`'s picker `picker` as seen at `revision`.
    pub fn pick_in(
        &mut self,
        session: &str,
        picker: &str,
        revision: u64,
        items: Vec<usize>,
        text: Option<String>,
    ) -> Result<RequestId, SendError> {
        let op = Op::Pick {
            picker: picker.to_owned(),
            revision,
            items,
            text,
        };
        self.send_to(session, op, "answer".to_owned())
    }

    /// Closes `session`'s picker `picker` as seen at `revision`, unanswered.
    pub fn close_picker(
        &mut self,
        session: &str,
        picker: &str,
        revision: u64,
    ) -> Result<RequestId, SendError> {
        let op = Op::ClosePicker {
            picker: picker.to_owned(),
            revision,
        };
        self.send_to(session, op, "close question".to_owned())
    }

    pub(crate) fn request(
        &mut self,
        recipient: &Recipient,
        op: Op,
        summary: String,
    ) -> Result<RequestId, SendError> {
        let slot = self
            .slot(&recipient.session)
            .ok_or_else(|| SendError::NoSession(recipient.session.clone()))?;
        if slot.state.is_some() && slot.agent(&recipient.agent).is_none() {
            return Err(SendError::NoAgent(recipient.agent.clone()));
        }
        self.send_to(&recipient.session, op, summary)
    }

    fn send_to(&mut self, session: &str, op: Op, summary: String) -> Result<RequestId, SendError> {
        let slot = self
            .slot(session)
            .ok_or_else(|| SendError::NoSession(session.to_owned()))?;
        if let Some(why) = &slot.stale {
            return Err(SendError::Stale(why.clone()));
        }
        let id = slot.link.send(op);
        let incarnation = slot.incarnation.clone();
        let request = Request {
            id: id.clone(),
            session: session.to_owned(),
            incarnation,
            summary,
            outcome: Outcome::Accepted,
        };
        push_bounded(&mut self.requests, request, KEEP_REQUESTS);
        Ok(id)
    }

    fn agent_label(&self, recipient: &Recipient) -> String {
        let slot = self.slot(&recipient.session);
        let agent = slot
            .and_then(|slot| slot.agent(&recipient.agent))
            .map_or(recipient.agent.as_str(), |agent| agent.name.as_str());
        let session = slot.map_or(recipient.session.as_str(), |slot| slot.info.label.as_str());
        format!("{agent}@{session}")
    }

    /// The outcome of request `id`, only if unambiguous across links.
    pub fn outcome(&self, id: &str) -> Option<&Outcome> {
        let mut matches = self.requests.iter().filter(|r| r.id == id);
        let request = matches.next()?;
        matches.next().is_none().then_some(&request.outcome)
    }
}

/// What a `:` line resolved to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandLine {
    /// A client operation and its argument text, for the caller to run.
    Client(Action, String),
    /// An owner command, sent as this request.
    Owner(RequestId),
}

fn push_bounded<T>(list: &mut Vec<T>, item: T, keep: usize) {
    list.push(item);
    if list.len() > keep {
        list.drain(..list.len() - keep);
    }
}

#[cfg(test)]
mod tests;
