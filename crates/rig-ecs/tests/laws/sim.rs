//! What a run's parts share: the script, the timeline, and the model and
//! the tools, which do only what the case releases.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::channel::{mpsc, oneshot};
use rig_core::completion::message::Origin;
use rig_core::completion::{CompletionResponse, FinishReason, Usage};
use rig_core::effect::{Answered, EffectKind, HandlerDescriptor};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{ToolFunction, ToolName};
use rig_core::serve::{Dispatch, Reply as Served, Serve};
use rig_core::streaming::{Item, Relayed};
use rig_core::tool::ToolOutput;
use rig_ecs::prelude::*;

use crate::case::{Act, At, Case, Deed, On as Aim, Reply, Tool as Named};
use crate::timeline::{Ends, Fact, Id, Planned, Timeline, words};

/// A reply the model streams as the case releases it.
struct Streaming {
    id: Id,
    fails: bool,
    left: std::vec::IntoIter<Result<Relayed, ErrorReport>>,
    to: mpsc::UnboundedSender<Result<Relayed, ErrorReport>>,
}

/// A deed not done yet, with the matches it saw.
struct Pending {
    act: Act,
    seen: Vec<Entity>,
    done: bool,
}

#[derive(Default)]
pub(crate) struct Inner {
    replies: std::vec::IntoIter<Reply>,
    plugins: Vec<Vec<Pending>>,
    streams: Vec<Streaming>,
    tools: Vec<oneshot::Sender<bool>>,
    /// What waits for the person's answer.
    pub(crate) asks: Vec<Entity>,
    /// The effect each entity is.
    pub(crate) ids: HashMap<Entity, Id>,
    /// Which app of the run this is, from 1.
    pub(crate) epoch: u32,
    /// The app exits: another thread runs the handlers now, which do and
    /// say nothing more.
    pub(crate) leaving: bool,
    /// The time of the plugins' clock.
    pub(crate) now: Duration,
    /// Numbers the words, so each is said by one thing only.
    words: u32,
    pub(crate) run: Timeline,
}

/// The run, shared by the driver, the probes, the plugins and the handlers.
#[derive(Resource, Clone, Default)]
pub(crate) struct Sim(Arc<Mutex<Inner>>);

impl Sim {
    pub(crate) fn new(case: &Case) -> Self {
        let sim = Self::default();
        sim.with(|sim| {
            sim.replies = case.replies.clone().into_iter();
            let pending = |act: &Act| Pending {
                act: *act,
                seen: Vec::new(),
                done: false,
            };
            let plugins = case.plugins.iter();
            sim.plugins = plugins
                .map(|acts| acts.iter().map(pending).collect())
                .collect();
        });
        sim
    }

    /// No caller may touch the world inside: a hook could come back here.
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn note(&self, fact: Fact) {
        self.with(|sim| sim.run.facts.push(fact));
    }

    /// A word of this kind that nothing else says, such as `m4;`.
    pub(crate) fn word(&self, kind: char) -> String {
        self.with(|sim| sim.word(kind))
    }

    /// A plugin's deed took effect.
    pub(crate) fn did(&self, deed: Deed) {
        self.with(|sim| *sim.run.done.entry(format!("{deed:?}")).or_default() += 1);
    }

    pub(crate) fn id(&self, entity: Entity) -> Option<Id> {
        self.with(|sim| sim.ids.get(&entity).copied())
    }
}

impl Inner {
    fn word(&mut self, kind: char) -> String {
        self.words += 1;
        format!("{kind}{};", self.words)
    }

    /// The places where each plugin has something to do.
    pub(crate) fn places(&self) -> Vec<Vec<At>> {
        let places = self.plugins.iter().map(|acts| {
            let at = |at: &At| acts.iter().any(|pending| pending.act.at == *at);
            At::ALL.into_iter().filter(at).collect()
        });
        places.collect()
    }

    /// What plugin `who` does at `at` now, given what is there, in order.
    pub(crate) fn due(
        &mut self,
        who: usize,
        at: At,
        there: &[(Aim, Entity)],
    ) -> Vec<(Deed, Aim, Entity)> {
        let mut due = Vec::new();
        for pending in self.plugins.get_mut(who).into_iter().flatten() {
            let Act { on, does, skip, .. } = pending.act;
            if pending.done || pending.act.at != at || !does.may(at, on) {
                continue;
            }
            for &(aim, entity) in there {
                if aim != on || pending.seen.contains(&entity) {
                    continue;
                }
                pending.seen.push(entity);
                if pending.seen.len() > usize::from(skip) {
                    pending.done = true;
                    due.push((does, aim, entity));
                    break;
                }
            }
        }
        due
    }

    /// An app went: entities mean something else in the next.
    pub(crate) fn forget(&mut self) {
        self.epoch += 1;
        self.leaving = false;
        self.ids.clear();
        self.asks.clear();
        for pending in self.plugins.iter_mut().flatten() {
            // What it skipped it does not see again.
            let seen = u8::try_from(pending.seen.len()).unwrap_or(u8::MAX);
            pending.act.skip = pending.act.skip.saturating_sub(seen);
            pending.seen.clear();
        }
    }

    /// The model's next reply, to be released item by item, and what it says.
    fn reply(
        &mut self,
        id: Id,
    ) -> (
        Planned,
        mpsc::UnboundedReceiver<Result<Relayed, ErrorReport>>,
    ) {
        let reply = self.replies.next().unwrap_or(Reply::Say);
        let (mut choice, mut items) = (Vec::new(), Vec::new());
        let mut asks = Vec::new();
        let text = match reply {
            Reply::Short => String::new(),
            _ => self.word('a'),
        };
        let mut streams = String::new();
        if matches!(reply, Reply::Short | Reply::Whole) {
            let thought = AssistantContent::reasoning("hm");
            items.extend(
                StreamEvent::whole(Part::new(0), &thought)
                    .into_iter()
                    .map(event),
            );
            choice.push(thought);
            if !text.is_empty() {
                choice.push(AssistantContent::text(text.clone()));
            }
        } else {
            streams.clone_from(&text);
            let plan = &text;
            choice.push(AssistantContent::text(plan.clone()));
            // The words come in two pieces.
            let part = Part::new(0);
            items.push(event(StreamEvent::Start {
                part,
                kind: PartKind::Text,
                name: None,
            }));
            for text in [plan.trim_end_matches(';'), ";"] {
                let text = text.to_owned();
                items.push(event(StreamEvent::Text { part, text }));
            }
            let content = AssistantContent::text(plan.clone());
            items.push(event(StreamEvent::End { part, content }));
        }
        if let Reply::Call(tools) | Reply::Twins(tools) = &reply {
            for (at, tool) in (1..).zip(tools) {
                let word = self.word('c');
                let Ok(name) = ToolName::new(tool.name()) else {
                    continue;
                };
                let mut arguments = serde_json::json!({ "n": word });
                if *tool == Named::Wrong
                    && let Some(arguments) = arguments.as_object_mut()
                {
                    arguments.insert("wrong".to_owned(), true.into());
                }
                asks.push((word.clone(), tool.asked_as()));
                let id = match &reply {
                    Reply::Twins(_) => "twin".to_owned(),
                    _ => word,
                };
                let function = ToolFunction::new(name, arguments);
                let call = AssistantContent::ToolCall(ToolCall::from_wire(id, function));
                let part = Part::new(at);
                items.extend(StreamEvent::whole(part, &call).into_iter().map(event));
                choice.push(call);
            }
        }
        let failed = |kind, why: &str| ErrorReport::new(kind, why);
        let ends = match reply {
            Reply::Transient | Reply::Cut => Ends::Again(Duration::from_millis(1500)),
            Reply::Later => Ends::Again(Duration::from_secs(20)),
            Reply::Fatal | Reply::Overflow | Reply::Never | Reply::Short => Ends::Lost,
            Reply::Say | Reply::Whole | Reply::Call(_) | Reply::Twins(_) => Ends::Well,
        };
        match reply {
            Reply::Say | Reply::Whole | Reply::Call(_) | Reply::Twins(_) => {
                items.push(Ok(Relayed::Done(completion(choice))));
            }
            Reply::Short => {
                let short = completion(choice).as_ref().clone();
                let short = short.with_finish_reason(FinishReason::Length);
                items.push(Ok(Relayed::Done(Arc::new(short))));
            }
            Reply::Transient => items.push(Err(
                failed(ErrorKind::Provider, "try again").with_retryable(true)
            )),
            Reply::Later => items.push(Err(
                failed(ErrorKind::Provider, "try again in 20s").with_retryable(true)
            )),
            Reply::Never => items.push(Err(
                failed(ErrorKind::Provider, "try again in 900s").with_retryable(true)
            )),
            Reply::Fatal => items.push(Err(failed(ErrorKind::Provider, "never again"))),
            Reply::Overflow => items.push(Err(
                failed(ErrorKind::ProviderResponse, "too long").with_http_status(413)
            )),
            Reply::Cut => {}
        }
        let (to, from) = mpsc::unbounded();
        self.streams.push(Streaming {
            id,
            fails: ends != Ends::Well,
            left: items.into_iter(),
            to,
        });
        let plan = Planned {
            streams,
            asks,
            ends,
        };
        (plan, from)
    }

    /// Sends `many` more items of the `which`th reply still streaming.
    pub(crate) fn stream(&mut self, which: u8, many: usize) {
        self.streams.retain(|reply| !reply.to.is_closed());
        let at = usize::from(which) % self.streams.len().max(1);
        let Some(reply) = self.streams.get_mut(at) else {
            return;
        };
        for item in reply.left.by_ref().take(many) {
            // Closed by now: the kernel dropped the call.
            if reply.to.unbounded_send(item).is_err() {
                break;
            }
        }
        // A reply that said all ends its stream.
        if reply.left.len() == 0 {
            let Streaming { id, fails, .. } = self.streams.remove(at);
            if fails {
                self.run.facts.push(Fact::Lapsed { id, at: self.now });
            }
        }
    }

    /// Ends the `which`th tool still running.
    pub(crate) fn finish(&mut self, which: u8, well: bool) {
        self.tools.retain(|tool| !tool.is_canceled());
        if !self.tools.is_empty() {
            let at = usize::from(which) % self.tools.len();
            self.tools.remove(at).send(well).ok();
        }
    }

    /// Whether a handler still waits for the case.
    pub(crate) fn open_work(&mut self) -> bool {
        self.streams.retain(|reply| !reply.to.is_closed());
        self.tools.retain(|tool| !tool.is_canceled());
        !self.streams.is_empty() || !self.tools.is_empty()
    }
}

/// A handler that does as the case says: a model, or a tool.
pub(crate) struct Scripted {
    pub(crate) name: &'static str,
    pub(crate) is: HandlerDescriptor,
    pub(crate) sim: Sim,
}

impl Serve for Scripted {
    fn descriptor(&self) -> HandlerDescriptor {
        self.is.clone()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Served {
        let (epoch, leaving) = self.sim.with(|sim| (sim.epoch, sim.leaving));
        if leaving {
            return std::future::pending().await;
        }
        let id = Id(epoch, dispatch.id().as_u64());
        if let EffectKind::Completion { request, .. } = &kind {
            let reply = self.sim.with(|sim| {
                let (plan, reply) = sim.reply(id);
                sim.run.facts.push(Fact::Sent {
                    id,
                    nth: sim.run.requests.len(),
                    mind: self.name,
                    at: sim.now,
                    reply: plan,
                });
                sim.run.requests.push(request.clone());
                reply
            });
            return Served::Stream(Box::pin(reply));
        }
        let arguments = match kind {
            EffectKind::ToolCall { args, .. } => args,
            _ => String::new(),
        };
        let call = words(&arguments, 'c').concat();
        let (says, ended) = self.sim.with(|sim| {
            let (end, ended) = oneshot::channel();
            sim.tools.push(end);
            sim.run.facts.push(Fact::Ran {
                id,
                tool: self.name,
                call: call.clone(),
                given: words(&arguments, 'g'),
            });
            (sim.word('r'), ended)
        });
        let well = ended.await;
        self.sim.with(|sim| {
            if !sim.leaving {
                sim.run.facts.push(Fact::Returned {
                    id,
                    says: says.clone(),
                });
            }
        });
        let result = match well {
            Ok(true) => ToolResult::success(ToolOutput::text(says)),
            _ => ToolResult::failed(ToolExecutionError::other(says)),
        };
        Served::Outcome(Ok(Answered::ToolResult { result }))
    }
}

fn event(event: StreamEvent) -> Result<Relayed, ErrorReport> {
    Ok(Relayed::Item(Item::Event(event)))
}

/// A whole reply holding `choice`.
pub(crate) fn completion(choice: Vec<AssistantContent>) -> Arc<CompletionResponse> {
    let origin = Origin::new("test.api", "test", "model");
    let raw = serde_json::Value::Null;
    Arc::new(CompletionResponse::new(
        choice,
        Usage::default(),
        origin,
        raw,
    ))
}
