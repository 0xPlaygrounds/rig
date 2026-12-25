//! One ACP session in a rig process of its own (`rig acp-session`, which
//! `rig acp` starts in the session's directory): a typed ACP v1 agent on
//! stdin and stdout for the one session `RIG_SESSION` names, driving its
//! main agent. A front nobody sits at: it answers questions through the
//! client, and the client's prompts go to the main agent.
//!
//! The app does not start before the client's request that opens the
//! session arrived, as the client's MCP servers ([`AddMcpServer`]) must be
//! named before `Startup`, when the files' servers start. The request is
//! answered once the session is restored and each MCP server's first attempt
//! ended; a loaded session's history goes first. Updates made before that
//! answer wait for it, as a client drops updates of a session it was not
//! told about yet.

mod options;
mod output;
mod questions;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::{Duration, Instant};

use agent_client_protocol::schema::v1 as acp;
use agent_client_protocol::{Agent, Client, ConnectionTo, Error};
use async_channel::{Receiver, Sender};
use bevy_ecs::system::SystemParam;
use rig_basics::models::{FirstPick, FirstPickSettled, FirstPickSystems, TypedChoices};
use rig_harness::harness_protocol::SessionId;
use rig_harness::host::pipes::Writer;
use rig_harness::host::signals;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::session_log::{SessionRestored, SessionStore};
use rig_harness::rig_ecs::{Persist, StopTurnsOnExit, WriteLogs};
use rig_harness::rig_memory::summarized_in_log;
use rig_harness::run::RunStartSystems;
use rig_harness::services::WorkDir;
use rig_mcp_client::{AddMcpServer, ServerSpec};

use rig_harness::rig_core::completion::message::{Message as Said, StopReason as Stop};

use crate::router::GRACE;
use crate::{Reply, translate};

#[cfg(test)]
mod tests;

/// The command that runs a session, which `rig acp` starts.
pub(crate) const FRONT: &str = "acp-session";

/// How long the process waits for the request that opens its session.
const OPENING: Duration = Duration::from_secs(60);

/// How often that wait looks for the request, and for a signal.
const WAIT: Duration = Duration::from_millis(5);

/// The most requests that wait for the app; the connection waits for room.
const REQUESTS: usize = 64;

/// The connection and the two choices the client's capabilities settle.
pub(crate) struct Editor {
    cx: ConnectionTo<Client>,
    forms: bool,
    /// Only a client without notices needs notes saved for the next prompt.
    notes: Option<Vec<String>>,
}

/// What the ACP connection hands the app.
pub(crate) enum Request {
    Init(Editor),
    Open(Vec<acp::McpServer>, Opening),
    Prompt(acp::PromptRequest, Reply<acp::PromptResponse>),
    /// A close also cancels, but must be answered after the prompt.
    Cancel(Option<Reply<acp::CloseSessionResponse>>),
    Config(
        acp::SetSessionConfigOptionRequest,
        Reply<acp::SetSessionConfigOptionResponse>,
    ),
    /// The client answered the question on `Entity`, or closed it.
    Answered(Entity, Option<Answer>),
    /// The connection ended.
    Ended,
}

/// Only a load needs the history as it stood at restoration, before any
/// resumed work. Keep that snapshot with the reply that consumes it.
pub(crate) enum Opening {
    New(Reply<acp::NewSessionResponse>),
    Load(
        Reply<acp::LoadSessionResponse>,
        Option<Vec<acp::SessionUpdate>>,
    ),
    Resume(Reply<acp::ResumeSessionResponse>),
}

impl Opening {
    fn answer(self, session: &mut Session, config: Result<Vec<acp::SessionConfigOption>, Error>) {
        match self {
            Self::New(reply) => reply.send(config.map(|options| {
                acp::NewSessionResponse::new(session.id.clone()).config_options(options)
            })),
            Self::Load(reply, replay) => {
                if config.is_ok() {
                    for update in replay.into_iter().flatten() {
                        session.send(update);
                    }
                }
                reply.send(
                    config.map(|options| acp::LoadSessionResponse::new().config_options(options)),
                );
            }
            Self::Resume(reply) => reply.send(
                config.map(|options| acp::ResumeSessionResponse::new().config_options(options)),
            ),
        }
    }
}

/// The session as the app serves it.
#[derive(Resource)]
pub(crate) struct Session {
    id: acp::SessionId,
    client: Editor,
    /// The request that opened it, or opens it again, until answered.
    opening: Option<Opening>,
    /// The client's MCP servers it opened with, as rig runs them
    /// ([`running`]).
    servers: BTreeMap<String, Result<ServerSpec, String>>,
    /// Whether an opening was answered once: only the first says why no
    /// model can be reached.
    chose: bool,
    /// The options the client was last told of.
    advertised: Vec<acp::SessionConfigOption>,
    /// Updates made before the answer, sent after it.
    held: Vec<acp::SessionUpdate>,
    prompt: Option<Pending>,
    /// Requests that came before the session opened, carried out first.
    early: VecDeque<Request>,
    /// The ACP id of each running call the client was shown, or sees
    /// settle, by the call's entity.
    calls: HashMap<Entity, String>,
    changing: Option<options::Changing>,
    requests: Receiver<Request>,
    sender: Sender<Request>,
    runtime: tokio::runtime::Handle,
    wake: Wake,
    /// The writer of stdout: while it is behind, the agent's work waits.
    writer: Writer,
    /// Dropped once every request is answered, which lets the connection
    /// end, after what it was handed is sent.
    done: Option<tokio::sync::oneshot::Sender<()>>,
    /// The connection, done once it ended.
    served: Option<tokio::task::JoinHandle<()>>,
}

/// The prompt the app works on.
struct Pending {
    reply: Reply<acp::PromptResponse>,
    progress: Progress,
}

/// Client cancellation overrides every turn, including ones still to settle.
/// Only a cancelled prompt can be holding close responses.
enum Progress {
    Following(Option<Result<acp::StopReason, Error>>),
    Cancelled(Vec<Reply<acp::CloseSessionResponse>>),
}

impl Progress {
    fn ended(&mut self, outcome: &TurnOutcome) {
        if let Self::Following(last) = self {
            *last = Some(stop_reason(outcome));
        }
    }

    fn cancel(&mut self, close: Option<Reply<acp::CloseSessionResponse>>) {
        match self {
            Self::Following(_) => *self = Self::Cancelled(close.into_iter().collect()),
            Self::Cancelled(held) => held.extend(close),
        }
    }

    fn finish(
        self,
        no_turn: acp::StopReason,
    ) -> (
        Result<acp::StopReason, Error>,
        Vec<Reply<acp::CloseSessionResponse>>,
    ) {
        match self {
            Self::Following(last) => (last.unwrap_or(Ok(no_turn)), Vec::new()),
            Self::Cancelled(held) => (Ok(acp::StopReason::Cancelled), held),
        }
    }
}

/// On the message a prompt sent.
#[derive(Component)]
struct Prompted;

impl Session {
    fn cancellation(&self) -> Option<&[Reply<acp::CloseSessionResponse>]> {
        match &self.prompt.as_ref()?.progress {
            Progress::Cancelled(held) => Some(held),
            Progress::Following(_) => None,
        }
    }

    /// A close defaults to success when dropped, after the prompt it cancelled.
    fn finish_prompt(&mut self, no_turn: acp::StopReason) -> bool {
        let Some(prompt) = self.prompt.take() else {
            return false;
        };
        let (answer, closing) = prompt.progress.finish(no_turn);
        prompt.reply.send(answer.map(acp::PromptResponse::new));
        !closing.is_empty()
    }

    /// Sends `update` now, or once the session is open.
    fn send(&mut self, update: acp::SessionUpdate) {
        if self.opening.is_some() {
            self.held.push(update);
        } else {
            let notification = acp::SessionNotification::new(self.id.clone(), update);
            self.client.cx.send_notification(notification).ok();
        }
    }

    /// Takes `current` as the options the client knows, first telling it
    /// when `tell` and they differ from those it was last told of.
    fn advertise(&mut self, current: Vec<acp::SessionConfigOption>, tell: bool) {
        if tell && current != self.advertised {
            let update = acp::ConfigOptionUpdate::new(current.clone());
            self.send(acp::SessionUpdate::ConfigOptionUpdate(update));
        }
        self.advertised = current;
    }

    /// Says `text` to the user: in the reply while a prompt runs, else as a
    /// notice, else in the next reply.
    fn note(&mut self, text: String, level: NoticeLevel) {
        if self.prompt.is_some() {
            let chunk = acp::ContentChunk::new(acp::ContentBlock::from(in_reply(&text)));
            self.send(acp::SessionUpdate::AgentMessageChunk(chunk));
        } else if let Some(notes) = &mut self.client.notes {
            notes.push(text);
        } else {
            let severity = match level {
                NoticeLevel::Info => acp::NoticeSeverity::Info,
                NoticeLevel::Warn => acp::NoticeSeverity::Warning,
                NoticeLevel::Error => acp::NoticeSeverity::Error,
            };
            self.send(acp::SessionUpdate::Notice(acp::Notice::new(severity, text)));
        }
    }

    /// Hands `request` from a task to the app, once there is room, and wakes
    /// it. A request the app no longer takes is dropped, and its reply
    /// answers that the session ended.
    async fn post(sender: &Sender<Request>, wake: &Wake, request: Request) {
        sender.send(request).await.ok();
        wake.wake();
    }
}

/// A note as a paragraph of the reply, which clients show as Markdown: one
/// of several lines, such as `/help`'s, as preformatted text.
fn in_reply(text: &str) -> String {
    match text.contains('\n') {
        true => format!("\n\n```text\n{text}\n```\n\n"),
        false => format!("\n\n{text}\n\n"),
    }
}

/// Waits for `Init` and `Open` on `requests` until `deadline` or `signalled`.
/// Returns `Err(ExitReason::Signal)` if interrupted by a signal, else
/// `Err(ExitReason::Quit)` if the wait ends before both requests arrive.
fn wait_for_open(
    requests: &Receiver<Request>,
    signalled: &(impl Fn() -> bool + ?Sized),
    deadline: Instant,
) -> Result<(Editor, (Vec<acp::McpServer>, Opening), VecDeque<Request>), ExitReason> {
    let (mut init, mut opening, mut early) = (None, None, VecDeque::new());
    while (init.is_none() || opening.is_none()) && Instant::now() < deadline && !signalled() {
        // `finish` runs within rig's runtime, which it cannot block on.
        match requests.try_recv() {
            Ok(Request::Init(client)) => init = Some(client),
            Ok(Request::Open(servers, open)) => opening = Some((servers, open)),
            Ok(Request::Ended) | Err(async_channel::TryRecvError::Closed) => break,
            // Such as a close sent before the session opened: kept for when
            // it has.
            Ok(request) => early.push_back(request),
            Err(async_channel::TryRecvError::Empty) => std::thread::sleep(WAIT),
        }
    }
    match (init, opening) {
        (Some(client), Some(opening)) => Ok((client, opening, early)),
        _ => Err(if signalled() {
            ExitReason::Signal
        } else {
            ExitReason::Quit
        }),
    }
}

/// Makes this app the session's process: serves ACP on stdio, waits for the
/// request that opens the session, and names its client's MCP servers.
pub(crate) fn install(app: &mut App) {
    let world = app.world();
    let (Some(runtime), Some(wake)) = (
        world.get_resource::<TokioRuntime>(),
        world.get_resource::<Wake>(),
    ) else {
        app.refuse_run("rig acp-session needs rig's tokio runtime".to_owned());
        return;
    };
    let (runtime, wake) = (runtime.0.clone(), wake.clone());
    let id = match SessionId::from_env() {
        Ok(Some(id)) => acp::SessionId::new(id.as_str().to_owned()),
        _ => {
            app.refuse_run(
                "rig acp-session runs the session RIG_SESSION names; rig acp starts it".to_owned(),
            );
            return;
        }
    };
    let (sender, requests) = async_channel::bounded(REQUESTS);
    let interrupted = signals::interruption(app.world());
    let writer = Writer::spawn(
        std::io::stdout(),
        std::io::stderr(),
        wake.clone(),
        interrupted,
    );
    let (done, finished) = tokio::sync::oneshot::channel();
    let limit = crate::LineLimit::of(app.world());
    let served = runtime.spawn(serve(
        sender.clone(),
        wake.clone(),
        writer.clone(),
        limit,
        finished,
    ));
    // A signal or the router gone ends the wait; the first frame then exits.
    let signalled = signals::interruption(app.world());
    let opened = wait_for_open(&requests, &signalled, Instant::now() + OPENING);
    let (client, (servers, opening), early) = match opened {
        Ok(opened) => opened,
        Err(reason) => {
            drop(done);
            served.abort();
            writer.finish();
            app.add_systems(Startup, move |mut commands: Commands| {
                commands.trigger(Exit(reason.clone()));
            });
            return;
        }
    };
    let mut named = BTreeMap::new();
    let mut renamed = Vec::new();
    let servers: Vec<_> = servers
        .iter()
        .filter_map(mcp_server)
        .map(|(asked, server)| {
            let name = &server.name;
            if asked != name {
                renamed.push(format!(
                    "MCP server \"{asked}\" is `{name}` in rig: its tools are `{name}__<tool>`."
                ));
            }
            named
                .entry(name.clone())
                .or_insert_with(|| server.spec.clone());
            server
        })
        .collect();
    // The editor sets the model of every session, so none typed here is
    // the user's default.
    app.insert_resource(TypedChoices(ChoiceKind::ForThisRun));
    // The person at the editor answers what it shows them.
    let front = PhysicalFront::claim(app, Surface::Client);
    app.insert_resource(Session {
        id,
        client,
        opening: Some(opening),
        servers: named,
        chose: false,
        advertised: Vec::new(),
        held: Vec::new(),
        prompt: None,
        early,
        calls: HashMap::new(),
        changing: None,
        requests,
        sender,
        runtime,
        wake,
        writer,
        done: Some(done),
        served: Some(served),
    })
    .insert_resource(questions::ClientFront(front))
    // The agent's work waits while the router is behind reading it.
    .configure_sets(Update, AgentLoop.run_if(has_room))
    .add_systems(PreStartup, move |mut commands: Commands| {
        for server in &servers {
            commands.trigger(server.clone());
        }
    })
    .add_systems(
        Update,
        (requests_in, open.after(FirstPickSystems), stop_cancelled)
            .chain()
            .after(PollTasks)
            .after(RunStartSystems)
            .before(AgentLoop),
    )
    .add_systems(
        Update,
        (output::notices, options::changed, settle)
            .chain()
            .after(AgentLoop)
            .after(CurrentAgentSystems),
    )
    .init_resource::<output::Read>()
    .init_resource::<ProjectWorkspace>()
    .add_systems(PostUpdate, output::stream)
    .add_observer(output::call_asked)
    .add_observer(output::started)
    .add_observer(output::settled)
    .add_observer(ended)
    .add_systems(
        Last,
        answer_open
            .after(StopTurnsOnExit)
            .in_set(OnAppExitSystems)
            .run_if(on_message::<AppExit>),
    )
    // After the logs are written, so the session log is written before
    // output may wait.
    .add_systems(
        Persist,
        finish_output.after(WriteLogs).run_if(on_message::<AppExit>),
    );
    let mut session = app.world_mut().resource_mut::<Session>();
    for note in renamed {
        session.note(note, NoticeLevel::Info);
    }
    app.world_mut().spawn(Answerer::default());
}

/// The servers rig runs for the client's list `servers`: by name, the first
/// of a name, as rig-mcp-client keeps it. The list's order and the order of
/// a server's variables or headers start the same servers, so they are not
/// part of it; a server's arguments keep their order.
fn running(servers: &[acp::McpServer]) -> BTreeMap<String, Result<ServerSpec, String>> {
    let mut running = BTreeMap::new();
    for (_, server) in servers.iter().filter_map(mcp_server) {
        running.entry(server.name).or_insert(server.spec);
    }
    running
}

/// One of the client's MCP servers as rig-mcp-client takes it, with the
/// name the client gave it; `None` for one of a kind ACP may add later.
fn mcp_server(server: &acp::McpServer) -> Option<(&str, AddMcpServer)> {
    let (name, spec) = match server {
        acp::McpServer::Stdio(stdio) => {
            // An environment's names are alike in any case on Windows.
            let mut env = BTreeMap::new();
            for var in &stdio.env {
                // Keep the spelling of the last occurrence, too.
                if cfg!(windows) {
                    env.retain(|name: &String, _| !name.eq_ignore_ascii_case(&var.name));
                }
                env.insert(var.name.clone(), var.value.clone());
            }
            let spec = ServerSpec::Stdio {
                command: stdio.command.to_string_lossy().into_owned(),
                args: stdio.args.clone(),
                env,
                cwd: None,
            };
            (stdio.name.as_str(), Ok(spec))
        }
        acp::McpServer::Http(http) => {
            // Header names are alike in any case, and go out lowercase: a
            // later header of a name replaces an earlier one.
            let headers = http.headers.iter().map(|header| {
                let name = header.name.to_ascii_lowercase();
                (name, header.value.clone())
            });
            let spec = ServerSpec::Http {
                url: http.url.clone(),
                headers: headers.collect(),
            };
            (http.name.as_str(), Ok(spec))
        }
        acp::McpServer::Sse(sse) => {
            let why = "rig speaks MCP over stdio and streamable HTTP, not SSE".to_owned();
            (sse.name.as_str(), Err(why))
        }
        _ => return None,
    };
    let server = AddMcpServer {
        name: server_name(name),
        spec,
    };
    Some((name, server))
}

/// A name the client gave a server, for people ("GitHub MCP"), as a name
/// rig gives its tools: letters, digits, `_` and `-`, the rest `-`, no
/// `__`, no `_` at its end, starting with a letter or `_`.
fn server_name(given: &str) -> String {
    let allowed = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let mut name: String = given
        .chars()
        .map(|c| if allowed(c) { c } else { '-' })
        .collect();
    while name.contains("__") {
        name = name.replace("__", "_");
    }
    let name = name.trim_end_matches('_');
    match name.chars().next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => name.to_owned(),
        Some(_) => format!("_{name}"),
        None => "server".to_owned(),
    }
}

/// Serves ACP on stdio, handing each request to the app, until the app
/// answered every request and dropped `done`: the end of stdin is a request
/// too ([`Request::Ended`]), so the answers the exit owes still go out.
async fn serve(
    sender: Sender<Request>,
    wake: Wake,
    writer: Writer,
    limit: usize,
    done: tokio::sync::oneshot::Receiver<()>,
) {
    let post = async |request| {
        Session::post(&sender, &wake, request).await;
        Ok(())
    };
    let result = Agent
        .builder()
        .name("rig-acp-session")
        .on_receive_request(
            async |request: acp::InitializeRequest, responder, cx: ConnectionTo<Client>| {
                let caps = request.client_capabilities;
                let forms = caps
                    .elicitation
                    .as_ref()
                    .is_some_and(acp::ElicitationCapabilities::supports_form);
                let notices = caps.session.is_some_and(|s| s.notices.is_some());
                let client = Editor {
                    cx,
                    forms,
                    notes: (!notices).then(Vec::new),
                };
                post(Request::Init(client)).await?;
                responder.respond(crate::initialized())
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::NewSessionRequest, responder, _| {
                let reply = Reply::new(responder);
                post(Request::Open(request.mcp_servers, Opening::New(reply))).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::LoadSessionRequest, responder, _| {
                let reply = Reply::new(responder);
                post(Request::Open(
                    request.mcp_servers,
                    Opening::Load(reply, None),
                ))
                .await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::ResumeSessionRequest, responder, _| {
                let reply = Reply::new(responder);
                post(Request::Open(request.mcp_servers, Opening::Resume(reply))).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::PromptRequest, responder, _| {
                post(Request::Prompt(request, Reply::new(responder))).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_notification(
            async |_: acp::CancelNotification, _| post(Request::Cancel(None)).await,
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async |request: acp::SetSessionConfigOptionRequest, responder, _| {
                post(Request::Config(request, Reply::new(responder))).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |_: acp::CloseSessionRequest, responder, _| {
                post(Request::Cancel(Some(Reply::close(responder)))).await
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(
            crate::stdio::stdio(std::io::stdin(), writer.clone(), limit, "rig acp-session"),
            async |cx: ConnectionTo<Client>| {
                // The router left: it closed stdin, or stopped reading.
                let mut done = done;
                tokio::select! {
                    () = cx.incoming_closed() => {}
                    () = writer.gone() => {}
                    _ = &mut done => return Ok(()),
                }
                tokio::select! {
                    _ = post(Request::Ended) => { done.await.ok(); }
                    _ = &mut done => {}
                }
                Ok(())
            },
        )
        .await;
    if let Err(error) = result {
        let said = format!("rig acp-session: {error}\n");
        writer.write(rig_harness::host::pipes::Stream::Err, said.into_bytes());
        post(Request::Ended).await.ok();
    }
}

/// Whether the session's work goes on: while the router keeps up reading
/// what it writes, and once the session exits, whose exit is an effect of
/// the agent loop.
fn has_room(session: Res<Session>, exiting: Option<Res<ExitReason>>) -> bool {
    exiting.is_some() || session.writer.has_room()
}

/// The main agent, and what a request reads and changes of the app.
#[derive(SystemParam)]
struct Requested<'w, 's> {
    session: ResMut<'w, Session>,
    primary: MainAgentQuery<'w, 's>,
    agents: Query<'w, 's, (Has<Connection>, Option<&'static ModelRefused>)>,
    front: Res<'w, questions::ClientFront>,
    commands: Commands<'w, 's>,
}

/// Carries out what the client asked since the last frame. While a change
/// of an option waits for its answer, the requests after it wait too, so
/// they see it.
fn requests_in(mut requested: Requested, mut options: options::Options) {
    while requested.session.changing.is_none() {
        let early = requested.session.early.pop_front();
        let Some(request) = early.or_else(|| requested.session.requests.try_recv().ok()) else {
            break;
        };
        match request {
            Request::Prompt(prompt, reply) => requested.prompt(prompt, reply),
            Request::Cancel(close) => requested.cancel(close),
            Request::Config(change, reply) => match options.set(&change) {
                Ok(asked) => {
                    requested.session.changing = Some(options::Changing { reply, asked });
                }
                Err(why) => reply.send(Err(why)),
            },
            Request::Answered(ask, answer) => {
                requested
                    .front
                    .answer_with(&mut requested.commands, ask, answer);
            }
            Request::Ended => requested.commands.trigger(Exit(ExitReason::Quit)),
            Request::Open(servers, opening) => requested.reopen(&servers, opening),
            Request::Init(..) => {}
        }
    }
}

impl Requested<'_, '_> {
    /// Sends the prompt to the main agent, or says why not.
    fn prompt(&mut self, prompt: acp::PromptRequest, reply: Reply<acp::PromptResponse>) {
        if self.session.opening.is_some() || self.session.prompt.is_some() {
            let why = "the session is busy: one prompt runs at a time";
            return reply.send(Err(crate::error(Error::invalid_request(), why)));
        }
        let parts = match translate::prompt(&prompt.prompt) {
            Ok(parts) => parts,
            Err(why) => {
                return reply.send(Err(crate::error(Error::invalid_params(), why.to_string())));
            }
        };
        let Some(agent) = main_agent(&self.primary) else {
            return reply.send(Err(crate::error(
                Error::internal_error(),
                "the session has no agent",
            )));
        };
        let mut message = Incoming::new("", DeliveryMode::Steer);
        message.parts = parts;
        // The command as rig reads it: the line's first word after `/`.
        let command = message.command().map(|line| line.split_whitespace().next());
        if command == Some(Some("quit")) {
            let why = "an editor's session ends when the editor closes it, not with /quit";
            return reply.send(Err(crate::error(Error::invalid_request(), why)));
        }
        let (connected, refused) = self.agents.get(agent).unwrap_or((false, None));
        if command.is_none() && !connected {
            let why = refused.map_or(
                "no model can be reached: sign in with `rig` in a terminal (`/login`), then open a \
                 new session here",
                |ModelRefused(why)| why.as_str(),
            );
            return reply.send(Err(crate::error(Error::auth_required(), why.to_owned())));
        }
        self.commands.spawn((message, ForAgent(agent), Prompted));
        self.session.prompt = Some(Pending {
            reply,
            progress: Progress::Following(None),
        });
        if let Some(notes) = &mut self.session.client.notes {
            for note in std::mem::take(notes) {
                self.session.note(note, NoticeLevel::Info);
            }
        }
    }

    /// Opens the session again for a client that has it open, which [`open`]
    /// answers as it answered the first opening: a load with the history
    /// first. A load waits for no prompt, as its history would lack the
    /// running turn's part, and other MCP servers would need another start.
    fn reopen(&mut self, servers: &[acp::McpServer], opening: Opening) {
        let session = &*self.session;
        let refused = if session.opening.is_some() {
            Some("the session is still opening".to_owned())
        } else if session.cancellation().is_some_and(|held| !held.is_empty()) {
            Some("the session is closing".to_owned())
        } else if session.prompt.is_some() && matches!(opening, Opening::Load(..)) {
            Some(
                "the session is busy: load it once its prompt is answered, or resume it".to_owned(),
            )
        } else if running(servers) != session.servers {
            Some(format!(
                "session {} is open with other MCP servers: close it, then load it with these",
                session.id
            ))
        } else {
            None
        };
        match refused {
            Some(why) => opening.answer(
                &mut self.session,
                Err(crate::error(Error::invalid_params(), why)),
            ),
            None => self.session.opening = Some(opening),
        }
    }

    /// Marks the prompt cancelled, which stops its work ([`stop_cancelled`]),
    /// and stops the main agent at once, which also ends work that is no
    /// turn, such as a sign-in.
    fn cancel(&mut self, close: Option<Reply<acp::CloseSessionResponse>>) {
        let Some(prompt) = self.session.prompt.as_mut() else {
            if let Some(reply) = close {
                drop(reply);
                self.commands.trigger(Exit(ExitReason::Quit));
            }
            return;
        };
        prompt.progress.cancel(close);
        if let Some(agent) = main_agent(&self.primary) {
            self.commands.trigger(StopTurn::new(agent));
        }
    }
}

/// What answering the opening request reads.
#[derive(SystemParam)]
struct Opened<'w, 's> {
    session: ResMut<'w, Session>,
    restored: Option<Res<'w, SessionRestored>>,
    start: ResMut<'w, RunStart>,
    primary: MainAgentQuery<'w, 's>,
    agents: Query<
        'w,
        's,
        (
            &'static AgentId,
            &'static Conversation,
            Option<&'static ModelChoice>,
            Option<&'static WorkDir>,
        ),
    >,
    store: Option<Res<'w, SessionStore>>,
    root: Res<'w, ProjectRoot>,
    workspace: Res<'w, ProjectWorkspace>,
    slash: Query<'w, 's, (&'static Name, &'static SlashCommand)>,
    models: Res<'w, Models>,
    first_pick: Res<'w, FirstPickSettled>,
    options: options::Options<'w, 's>,
    notices: MessageWriter<'w, Notice>,
    commands: Commands<'w, 's>,
}

/// Answers the opening request once the session is restored and the run's
/// start is over, no MCP server's first attempt still out: a loaded
/// session's history first, then the answer, the updates held meanwhile,
/// the commands and options. A start refused for `--tools` refuses the
/// opening with why, and the session's process exits.
fn open(mut opened: Opened) {
    if let Some(why) = opened.start.take_refusal() {
        if let Some(opening) = opened.session.opening.take() {
            opening.answer(
                &mut opened.session,
                Err(crate::error(Error::invalid_params(), &why)),
            );
        }
        opened.commands.trigger(Exit(ExitReason::Refused(why)));
        return;
    }
    let restored = opened.restored.is_some() && opened.session.opening.is_some();
    let agent = main_agent(&opened.primary).filter(|_| restored);
    let Some(agent) = agent else {
        return;
    };
    let Ok((id, conversation, chosen, work)) = opened.agents.get(agent) else {
        return;
    };
    // The history as restored, before a turn the session carries on adds
    // to it: what that turn adds reaches the client as it happens.
    if let Some(Opening::Load(_, replay @ None)) = &mut opened.session.opening {
        let replaced = opened
            .store
            .as_ref()
            .and_then(|store| summarized_in_log(&*store.0, &id.0).ok())
            .unwrap_or_default();
        let cwd = translate::cwd_of(work, &opened.root);
        *replay = Some(translate::replay(
            &id.0,
            conversation,
            &replaced,
            cwd,
            &*opened.workspace.0,
        ));
    }
    if !opened.start.is_over() {
        return;
    }
    // The answer lists the models the client can pick, so it waits until
    // each sign-in knows what its account offers, and the agent's, so it
    // waits until the first pick is settled.
    let first = FirstPick::of(&opened.models);
    if first == FirstPick::Checking || !opened.first_pick.is_settled() {
        return;
    }
    let picks = !opened.session.chose && chosen.is_none();
    if picks && let FirstPick::Nothing(Some(why)) = first {
        let why = format!("No model can be reached: {why}.");
        opened.notices.write(Notice::error(agent, why));
    }
    opened.session.chose = true;
    let config = opened.options.of(agent);
    let mut listed: Vec<_> = opened
        .slash
        .iter()
        .filter_map(|(name, command)| {
            let name = name.as_str().strip_prefix('/')?;
            let shown = !LEFT_OUT.contains(&name);
            shown.then(|| acp::AvailableCommand::new(name.to_owned(), command.help.clone()))
        })
        .collect();
    listed.sort_by(|a, b| a.name.cmp(&b.name));
    let session = &mut *opened.session;
    let Some(opening) = session.opening.take() else {
        return;
    };
    session.advertised = config.clone();
    opening.answer(session, Ok(config));
    for update in std::mem::take(&mut session.held) {
        session.send(update);
    }
    let commands = acp::AvailableCommandsUpdate::new(listed);
    session.send(acp::SessionUpdate::AvailableCommandsUpdate(commands));
}

/// The commands the client is not offered: they start another session,
/// reload rig or end it, which an ACP session does not do, or show another
/// agent, while ACP shows the main one.
const LEFT_OUT: [&str; 8] = [
    "new", "resume", "reload", "plugins", "quit", "fork", "tree", "agents",
];

/// Stops a cancelled prompt's work: its message, declined if no turn took
/// it yet, and while any work goes on, the main agent and those below it.
fn stop_cancelled(
    session: Res<Session>,
    primary: MainAgentQuery,
    work: Work,
    mut messages: Query<&mut Decision, (With<Prompted>, Without<Started>)>,
    mut commands: Commands,
) {
    let cancelled = session.cancellation().is_some();
    let Some(agent) = main_agent(&primary).filter(|_| cancelled) else {
        return;
    };
    for mut decision in &mut messages {
        decision.decide(Decider::plugin("rig-acp"), Outcome::custom("cancelled"));
    }
    // Stopping the main agent stops the agents below it, idle or not, and
    // work that is no turn, such as a sign-in, however late it started.
    if !work.idle() {
        commands.trigger(StopTurn::new(agent));
    }
}

/// Notes how the main agent's turn ended, for the prompt it answers.
fn ended(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    primary: MainAgentQuery,
    mut session: ResMut<Session>,
) {
    let Ok((outcome, ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    if Some(*agent) == main_agent(&primary)
        && let Some(prompt) = session.prompt.as_mut()
    {
        prompt.progress.ended(outcome);
    }
}

/// What the main agent's last turn answers unless the client cancels.
fn stop_reason(ended: &TurnOutcome) -> Result<acp::StopReason, Error> {
    match ended {
        TurnOutcome::Stopped(stop) => Ok(stopped(stop.cause())),
        TurnOutcome::Failed(why) => Err(crate::error(Error::internal_error(), why)),
        TurnOutcome::Answered(Said::Assistant(reply)) if reply.stop == Some(Stop::Length) => {
            Ok(acp::StopReason::MaxTokens)
        }
        _ => Ok(acp::StopReason::EndTurn),
    }
}

/// How a prompt whose turn was stopped ends: a plugin's stop, as `/compact`
/// makes, is no cancel; any other is.
fn stopped(cause: &StopCause) -> acp::StopReason {
    match cause {
        StopCause::Plugin { .. } => acp::StopReason::EndTurn,
        _ => acp::StopReason::Cancelled,
    }
}

/// As the app exits, after the exit stopped the turns (each cut call's
/// update is out already): sends the text streamed and answers the prompt
/// `cancelled` unless its turn ended otherwise; every other request owed
/// or still queued answers as it is dropped ([`Reply`]): a close that it
/// closed, the rest that the session ended. Then it lets the connection
/// end ([`finish_output`] waits for it).
fn answer_open(mut out: output::Out, asking: Query<&questions::ClientAsk>) {
    out.stream();
    let session = &mut *out.session;
    session.finish_prompt(acp::StopReason::Cancelled);
    for asking in &asking {
        asking.0.abort();
    }
    session.changing.take();
    session.requests.close();
    session.early.clear();
    while session.requests.try_recv().is_ok() {}
    session.opening.take();
    session.done.take();
}

/// As the app exits, after the session log was written: waits (within
/// [`GRACE`]) until the connection sent what it was handed, and until the
/// writer wrote it.
fn finish_output(mut session: ResMut<Session>) {
    if let Some(served) = session.served.take() {
        session
            .runtime
            .block_on(async { tokio::time::timeout(GRACE, served).await.ok() });
    }
    session.writer.finish();
}

/// Answers the prompt once the work it started settled.
fn settle(work: Work, mut out: output::Out, mut commands: Commands) {
    if !work.idle() || out.session.prompt.is_none() {
        return;
    }
    // The turn's last text goes before its answer.
    out.stream();
    if out.session.finish_prompt(acp::StopReason::EndTurn) {
        commands.trigger(Exit(ExitReason::Quit));
    }
}
