//! The outside world of a test, scripted: the models, the tools and any
//! other service a plugin asks, each of which answers when the test says so,
//! and the transcript of all that is seen from outside. It outlives the app,
//! so a restart goes on with it.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::channel::{mpsc, oneshot};
use rig_core::completion::{CompletionRequest, CompletionResponse, FinishReason, Usage};
use rig_core::effect::{Answered, EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{AssistantContent, Origin, ToolCall, ToolFunction, ToolName};
use rig_core::serve::{Dispatch, Reply as Served, Serve};
use rig_core::streaming::{Item, Part, PartKind, Relayed, StreamEvent};
use rig_core::tool::{ToolExecutionError, ToolOutput, ToolResult};
use serde_json::Value;

use super::plain::{Asked, End, Reply};

/// Where something asked of the outside stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    Open,
    Answered,
    /// Whoever asked no longer waits, such as after a stop.
    GivenUp,
    /// The app went while it was open.
    Lost,
}

/// A request a model got.
struct Request {
    asked: Asked,
    to: mpsc::UnboundedSender<Result<Relayed, ErrorReport>>,
    streamed: String,
    state: State,
}

/// Work a tool or another service was asked for.
struct Job {
    of: String,
    what: String,
    /// `None` for one that is not the test's to answer.
    to: Option<oneshot::Sender<Result<String, String>>>,
    state: State,
}

#[derive(Default)]
struct Inner {
    log: Vec<String>,
    clock: Duration,
    requests: Vec<Request>,
    scripts: HashMap<String, VecDeque<Reply>>,
    jobs: Vec<Job>,
    /// What answers a tool's calls at once, from their arguments.
    at_once: HashMap<String, Arc<dyn Fn(&str) -> String + Send + Sync>>,
    /// The agent each effect of this app works for.
    works_for: HashMap<u64, String>,
    /// The names agents go by here, by their ids.
    names: HashMap<String, String>,
    call_ids: u32,
    /// The app exits: another thread runs what is left, which says nothing.
    leaving: bool,
    dir: PathBuf,
}

/// The outside world, shared by the test, the app and its handlers.
#[derive(Clone, Default)]
pub(super) struct Desk(Arc<Mutex<Inner>>);

impl Desk {
    pub(super) fn new(dir: PathBuf) -> Self {
        let desk = Self::default();
        desk.with(|desk| desk.dir = dir);
        desk
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(super) fn log(&self, line: impl AsRef<str>) {
        self.with(|desk| desk.log(line.as_ref()));
    }

    /// How much was seen so far.
    pub(super) fn seen(&self) -> usize {
        self.with(|desk| desk.log.len())
    }

    pub(super) fn transcript(&self) -> String {
        self.with(|desk| desk.log.join("\n"))
    }

    pub(super) fn pass(&self, time: Duration) {
        self.with(|desk| desk.clock += time);
    }

    pub(super) fn answer_at_once(
        &self,
        tool: &str,
        with: Arc<dyn Fn(&str) -> String + Send + Sync>,
    ) {
        self.with(|desk| desk.at_once.insert(tool.to_owned(), with));
    }

    /// What the agent `id`, named `name` in the app, goes by here: `main`
    /// for one without a name, and a number after a name taken.
    pub(super) fn name(&self, id: &str, name: &str) -> String {
        self.with(|desk| {
            if let Some(known) = desk.names.get(id) {
                return known.clone();
            }
            let name = if name == "agent" { "main" } else { name };
            let taken = |it: &String| desk.names.values().any(|known| known == it);
            let mut free = name.to_owned();
            for nth in 2.. {
                if !taken(&free) {
                    break;
                }
                free = format!("{name} {nth}");
            }
            desk.names.insert(id.to_owned(), free.clone());
            free
        })
    }

    pub(super) fn works_for(&self, effect: u64, agent: &str) {
        self.with(|desk| desk.works_for.insert(effect, agent.to_owned()));
    }

    /// The app is about to go, by an exit of its own.
    pub(super) fn leave(&self) {
        self.with(|desk| desk.leaving = true);
    }

    /// The app is gone, and with it whoever waited.
    pub(super) fn gone(&self, forget_agents: bool) {
        self.with(|desk| {
            desk.leaving = false;
            desk.works_for.clear();
            if forget_agents {
                desk.names.clear();
            }
            let requests = desk.requests.iter_mut().map(|it| &mut it.state);
            let states = requests.chain(desk.jobs.iter_mut().map(|it| &mut it.state));
            for state in states.filter(|state| **state == State::Open) {
                *state = State::Lost;
            }
        });
    }

    /// Notes what nobody waits for any more; how much still waits.
    pub(super) fn sweep(&self) -> usize {
        self.with(|desk| {
            if desk.leaving {
                return 0;
            }
            let mut dropped = Vec::new();
            for (at, request) in desk.requests.iter_mut().enumerate() {
                if request.state == State::Open && request.to.is_closed() {
                    request.state = State::GivenUp;
                    dropped.push(format!("request {} is given up", at + 1));
                }
            }
            for job in &mut desk.jobs {
                let waits = job.to.as_ref().is_some_and(|to| !to.is_canceled());
                if job.state == State::Open && !waits {
                    job.state = State::GivenUp;
                    dropped.push(format!("{} {} is cancelled", job.of, job.what));
                }
            }
            dropped.iter().for_each(|line| desk.log(line));
            let requests = desk.requests.iter().map(|it| it.state);
            let states = requests.chain(desk.jobs.iter().map(|it| it.state));
            states.filter(|state| *state == State::Open).count()
        })
    }

    pub(super) fn requests(&self) -> Vec<(Asked, State)> {
        self.with(|desk| {
            let requests = desk.requests.iter();
            requests.map(|it| (it.asked.clone(), it.state)).collect()
        })
    }

    pub(super) fn jobs(&self, of: &str) -> Vec<(String, State)> {
        self.with(|desk| {
            let jobs = desk.jobs.iter().filter(|job| job.of == of);
            jobs.map(|job| (job.what.clone(), job.state)).collect()
        })
    }

    /// The replies `model` gives to its next requests, at once.
    pub(super) fn script(&self, model: &str, replies: Vec<Reply>) {
        self.with(|desk| {
            let script = desk.scripts.entry(model.to_owned());
            script.or_default().extend(replies);
        });
    }

    /// Answers the oldest request of `model` in `state` that says `about`;
    /// `false` when there is none.
    pub(super) fn reply(&self, model: &str, about: &str, state: State, reply: &Reply) -> bool {
        self.with(|desk| {
            let at = desk.find(model, about, state);
            if let Some(at) = at {
                desk.reply(at, reply);
            }
            at.is_some()
        })
    }

    /// Sends a piece of text of the reply to that request.
    pub(super) fn stream(&self, model: &str, text: &str) -> bool {
        self.with(|desk| {
            let Some(at) = desk.find(model, "", State::Open) else {
                return false;
            };
            desk.log(&format!("{model} streams, to request {}: {text}", at + 1));
            if let Some(request) = desk.requests.get_mut(at) {
                request.stream(text);
            }
            true
        })
    }

    /// Ends the oldest open work of `of` that says `about`.
    pub(super) fn finish(&self, of: &str, about: &str, with: Result<&str, &str>) -> bool {
        self.with(|desk| {
            let wanted = |job: &&mut Job| {
                job.of == of && job.state == State::Open && job.what.contains(about)
            };
            let Some(job) = desk.jobs.iter_mut().find(wanted) else {
                return false;
            };
            job.state = State::Answered;
            if let Some(to) = job.to.take() {
                to.send(with.map(str::to_owned).map_err(str::to_owned)).ok();
            }
            let line = match with {
                Ok(said) => format!("{of} {} answers: {said}", job.what),
                Err(why) => format!("{of} {} fails: {why}", job.what),
            };
            desk.log(&line);
            true
        })
    }

    /// Work the test does not answer, such as a file tool's.
    pub(super) fn ran(&self, tool: &str, what: &str, agent: &str) {
        self.with(|desk| {
            desk.log(&format!("{tool} {what} starts, for {agent}"));
            desk.jobs.push(Job {
                of: tool.to_owned(),
                what: what.to_owned(),
                to: None,
                state: State::Answered,
            });
        });
    }

    /// Asks `of` for `what`, and waits until the test answers.
    async fn ask(&self, of: &str, what: &str, agent: Option<u64>) -> Result<String, String> {
        let (to, answer) = oneshot::channel();
        let at_once = self.with(|desk| {
            let of_agent = agent.and_then(|id| desk.works_for.get(&id));
            let of_agent = of_agent.map(|name| format!(", for {name}"));
            desk.log(&format!(
                "{of} {what} starts{}",
                of_agent.unwrap_or_default()
            ));
            let at_once = desk.at_once.get(of).cloned();
            desk.jobs.push(Job {
                of: of.to_owned(),
                what: what.to_owned(),
                state: match at_once {
                    Some(_) => State::Answered,
                    None => State::Open,
                },
                to: at_once.is_none().then_some(to),
            });
            at_once
        });
        match at_once {
            Some(with) => Ok(with(what)),
            None => answer.await.unwrap_or_else(|_| Err("gone".to_owned())),
        }
    }
}

impl Inner {
    fn log(&mut self, line: &str) {
        let time = self.clock.as_secs_f32();
        let line = line.replace('\n', "\n           ");
        self.log.push(format!("[{time:7.1}s] {line}"));
    }

    fn find(&self, model: &str, about: &str, state: State) -> Option<usize> {
        self.requests.iter().position(|it| {
            it.asked.model == model
                && it.state == state
                && (about.is_empty() || it.asked.has(about))
        })
    }

    /// Takes in a request, and answers it when its reply is scripted.
    fn asked(&mut self, asked: Asked) -> mpsc::UnboundedReceiver<Result<Relayed, ErrorReport>> {
        let mut earlier = self.requests.iter().map(|it| &it.asked).rev();
        let last = earlier.find(|it| it.agent == asked.agent && it.model == asked.model);
        let nth = self.requests.len() + 1;
        let mut said = format!("request {nth} to {}, for {}", asked.model, asked.agent);
        if last.is_none_or(|last| last.system != asked.system) {
            for section in &asked.system {
                let _ = write!(said, "\n  system {:?}: {}", section.name, section.text);
            }
        }
        if last.is_none_or(|last| last.tools != asked.tools) {
            let _ = write!(said, "\n  tools: {}", asked.tools.join(", "));
        }
        let known = last.filter(|last| asked.messages.starts_with(&last.messages));
        let known = known.map_or(0, |last| last.messages.len());
        if known > 0 {
            let _ = write!(said, "\n  after the {known} messages it had before:");
        }
        for line in asked.messages.iter().skip(known) {
            let _ = write!(said, "\n  {line}");
        }
        self.log(&said);
        let script = self.scripts.get_mut(&asked.model);
        let scripted = script.and_then(VecDeque::pop_front);
        let (to, from) = mpsc::unbounded();
        self.requests.push(Request {
            asked,
            to,
            streamed: String::new(),
            state: State::Open,
        });
        if let Some(reply) = scripted {
            self.reply(nth - 1, &reply);
        }
        from
    }

    fn reply(&mut self, at: usize, reply: &Reply) {
        let mut said = format!("request {} is answered: {}", at + 1, reply.text);
        for (tool, arguments, whole) in &reply.calls {
            let cut = if *whole { "" } else { " (cut)" };
            let _ = write!(said, "\n  call {tool} {arguments}{cut}");
        }
        match &reply.end {
            End::Normally => {}
            End::AtTheLimit => said.push_str("\n  (cut at the output limit)"),
            End::Unsaid => said.push_str("\n  (no reason given)"),
            End::Failed(why, status, _) => {
                let _ = write!(said, "\n  fails: {why} ({status})");
            }
        }
        self.log(&said);
        let first_id = self.call_ids;
        self.call_ids += u32::try_from(reply.calls.len()).unwrap_or_default();
        let Some(request) = self.requests.get_mut(at) else {
            return;
        };
        if request.state == State::Open {
            request.state = State::Answered;
        }
        request.stream(&reply.text);
        request.end(reply, first_id);
        // Dropped, the sender ends the stream.
        request.to = mpsc::unbounded().0;
    }
}

impl Request {
    fn send(&self, event: StreamEvent) {
        let item = Ok(Relayed::Item(Item::Event(event)));
        // A stopped request has nobody to read it.
        self.to.unbounded_send(item).ok();
    }

    fn stream(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let part = Part::new(0);
        if self.streamed.is_empty() {
            let (kind, name) = (PartKind::Text, None);
            self.send(StreamEvent::Start { part, kind, name });
        }
        self.streamed.push_str(text);
        let text = text.to_owned();
        self.send(StreamEvent::Text { part, text });
    }

    fn end(&self, reply: &Reply, first_id: u32) {
        let mut choice = Vec::new();
        if !self.streamed.is_empty() {
            let content = AssistantContent::text(self.streamed.clone());
            choice.push(content.clone());
            let part = Part::new(0);
            self.send(StreamEvent::End { part, content });
        }
        let mut unfinished = Vec::new();
        for (nth, (tool, json, whole)) in (1..).zip(&reply.calls) {
            let Ok(name) = ToolName::new(tool.as_str()) else {
                continue;
            };
            let id = format!("call-{}", first_id + nth);
            let call = ToolCall::from_wire(id, ToolFunction::parse(name.clone(), json));
            if !whole {
                unfinished.push(call.id.clone());
            }
            let part = Part::new(nth);
            self.send(StreamEvent::Start {
                part,
                kind: PartKind::ToolCall,
                name: Some(name),
            });
            let json = json.clone();
            self.send(StreamEvent::Arguments { part, json });
            let content = AssistantContent::ToolCall(call);
            choice.push(content.clone());
            self.send(StreamEvent::End { part, content });
        }
        let reason = match &reply.end {
            End::Failed(why, status, again) => {
                let kind = match again {
                    true => ErrorKind::Provider,
                    false => ErrorKind::ProviderResponse,
                };
                let failure = ErrorReport::new(kind, why.as_str());
                let failure = failure.with_retryable(*again).with_http_status(*status);
                self.to.unbounded_send(Err(failure)).ok();
                return;
            }
            End::Normally => Some(FinishReason::Stop),
            End::AtTheLimit => Some(FinishReason::Length),
            End::Unsaid => None,
        };
        let (input, output) = reply.tokens;
        let usage = Usage::new().input_tokens(input).output_tokens(output);
        let usage = usage.total_tokens(input + output);
        let origin = Origin::new("kit.api", "kit", self.asked.model.as_str());
        let whole = CompletionResponse::new(choice, usage, origin, Value::Null);
        let mut whole = whole.with_unfinished_calls(unfinished);
        if let Some(reason) = reason {
            whole = whole.with_finish_reason(reason);
        }
        let done = Relayed::Done(Arc::new(whole));
        self.to.unbounded_send(Ok(done)).ok();
    }
}

/// Something outside that a plugin asks and the test answers
/// ([`Run::finish`](super::Run::finish)), such as an issue tracker.
#[derive(Clone)]
pub(crate) struct Outside {
    pub(super) name: String,
    pub(super) desk: Desk,
}

impl Outside {
    /// The answer to `what`, or why there is none.
    pub(crate) async fn ask(self, what: String) -> Result<String, String> {
        self.desk.ask(&self.name, &what, None).await
    }
}

/// The handler of a scripted model or tool.
pub(super) struct Scripted {
    pub(super) is: HandlerDescriptor,
    pub(super) name: String,
    pub(super) desk: Desk,
}

impl Scripted {
    pub(super) fn model(name: &str, desk: &Desk) -> Self {
        let family = FamilyDescriptor::Custom {
            kind: format!("kit:{name}"),
        };
        Self {
            is: HandlerDescriptor {
                key: HandlerKey::from(name),
                family,
                layers: Vec::new(),
            },
            name: name.to_owned(),
            desk: desk.clone(),
        }
    }
}

impl Serve for Scripted {
    fn descriptor(&self) -> HandlerDescriptor {
        self.is.clone()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Served {
        let (id, name) = (dispatch.id().as_u64(), self.name.as_str());
        if self.desk.with(|desk| desk.leaving) {
            return std::future::pending().await;
        }
        let what = match kind {
            EffectKind::Completion { request, .. } => {
                let request: &CompletionRequest = &request;
                let reply = self.desk.with(|desk| {
                    let agent = desk.works_for.get(&id).cloned();
                    let agent = agent.unwrap_or_else(|| "nobody".to_owned());
                    desk.asked(Asked::new(name, agent, request))
                });
                return Served::Stream(Box::pin(reply));
            }
            EffectKind::ToolCall { args, .. } => args,
            _ => String::new(),
        };
        let said = self.desk.ask(name, &what, Some(id)).await;
        if name == "shell" && said.is_ok() {
            self.desk.with(|desk| desk.remove_files(&what));
        }
        let result = match said {
            Ok(said) => ToolResult::success(ToolOutput::text(said)),
            Err(why) => ToolResult::failed(ToolExecutionError::other(why)),
        };
        Served::Outcome(Ok(Answered::ToolResult { result }))
    }
}

impl Inner {
    /// Carries out a shell call whose command is `rm` and file names.
    fn remove_files(&self, arguments: &str) {
        let arguments: Value = serde_json::from_str(arguments).unwrap_or_default();
        let command = arguments.get("command").and_then(Value::as_str);
        let files = command.and_then(|it| it.strip_prefix("rm "));
        for file in files.into_iter().flat_map(str::split_whitespace) {
            fs::remove_file(self.dir.join(file)).ok();
        }
    }
}
