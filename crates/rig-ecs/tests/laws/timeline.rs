//! What a run did, as the laws read it: facts in the order they came, and
//! what was left at the end. Nothing in it depends on the clock of the
//! machine, a random id or an entity, so the same case gives the same one.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use rig_core::completion::{CompletionRequest, Message};
use rig_core::conversation::{CallRef, Conversation};
use rig_core::message::{AssistantContent, UserContent};

use crate::case::Mode;

/// An effect: which app of the run it was in, and its effect id there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Id(pub(crate) u32, pub(crate) u64);

/// A turn: its agent, and its number there.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TurnKey(pub(crate) String, pub(crate) u64);

/// A call a reply asked for: its agent, and its place there.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Slot(pub(crate) String, pub(crate) CallRef);

/// What an effect is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    Message,
    Model,
    Tool,
    /// A plugin's own.
    Other,
}

/// The reply a model was given to say.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Planned {
    /// Those of its words that stream.
    pub(crate) streams: String,
    /// The calls it asks for: each one's word and tool.
    pub(crate) asks: Vec<(String, &'static str)>,
    pub(crate) ends: Ends,
}

/// How a reply ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Ends {
    Well,
    /// With a failure worth another try after this wait, at the soonest.
    Again(Duration),
    /// With a failure that ends the turn.
    Lost,
}

/// How a turn ended.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum End {
    Answered,
    /// For this reason.
    Failed(String),
    /// For this cause.
    Stopped(String),
}

/// The stages a failing system closes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Closed {
    Prepare,
    Gate,
    Review,
}

/// Words are made for one thing each: `m4;` is said by one message, `a5;`
/// by one reply, `d6;` by one decision, `x7;` by one edit.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Fact {
    /// An app opened the session, for the first time or again; whether a
    /// plugin of it lets a turn that was cut short carry on.
    Opened {
        carries: bool,
    },
    /// It went, by an exit or by a crash.
    Gone {
        exit: bool,
    },
    /// A frame ended, and all it wrote was read.
    Frame {
        epoch: u32,
    },
    /// A pass over the stages began.
    Pass,
    /// A plugin's system failed.
    Broke(Closed),
    /// A plugin put a new effect in the place of this one.
    Replaced {
        id: Id,
    },
    /// A plugin called this agent's model again though the turn was about
    /// to end.
    Urged(String),
    /// Someone sent this word to an agent.
    Said {
        word: String,
        to: String,
        mode: Mode,
    },
    /// The views got this text back from an agent.
    Recalled {
        agent: String,
        text: String,
    },
    Compacted(String),
    /// The agent was retired.
    Retired(String),

    Spawned {
        id: Id,
        kind: Kind,
        /// The agent it works for.
        agent: String,
        /// A message's text, a tool's name.
        text: String,
        /// The word in a tool call's arguments.
        call: Option<String>,
        /// What a restart left half done.
        restored: bool,
    },
    /// It is this call of a reply, or took its place.
    Asked {
        id: Id,
        slot: Slot,
    },
    /// It was admitted, and a model call's request built.
    Admitted {
        id: Id,
        turn: Option<TurnKey>,
    },
    /// Something holds it now.
    Held {
        id: Id,
    },
    /// Another effect took its place.
    Superseded {
        id: Id,
        by: Option<Id>,
    },
    /// A plugin put this word after a message's own.
    Reworded {
        word: String,
        with: String,
    },
    /// A plugin put this word in the arguments of this tool call.
    Rewritten {
        id: Id,
        word: String,
    },
    /// A plugin failed this turn, for this reason.
    Failing {
        turn: TurnKey,
        why: String,
    },
    /// A plugin sent this model call to the other model.
    Rerouted {
        id: Id,
    },
    /// A reviewer changed its answer, to one that says this.
    Edited {
        id: Id,
        says: String,
    },
    /// It started, with what stood against that.
    Started {
        id: Id,
        turn: Option<TurnKey>,
        restored: bool,
        against: Vec<&'static str>,
    },
    /// A tool was called.
    Ran {
        id: Id,
        tool: &'static str,
        /// The word in its arguments.
        call: String,
        /// The words plugins put in them.
        given: Vec<String>,
    },
    /// That tool answered with this word.
    Returned {
        id: Id,
        says: String,
    },
    /// That model failed, as it was to.
    Lapsed {
        id: Id,
        at: Duration,
    },
    /// A model was called.
    Sent {
        id: Id,
        /// Which of the run's requests it got.
        nth: usize,
        mind: &'static str,
        at: Duration,
        reply: Planned,
    },
    /// Someone decided it, before it had an answer: whether the decision
    /// was taken, and a word only that decision says.
    Decided {
        id: Id,
        by: String,
        won: bool,
        says: String,
    },
    /// Its text went to the views.
    Told {
        id: Id,
        text: String,
    },
    /// It settled.
    Settled {
        id: Id,
        held: bool,
        superseded: bool,
        /// A stop or a cancellation settled it.
        cut: bool,
        /// Whether the kernel has a record for an effect of its kind.
        known: bool,
        /// Its answer in words; for a message, what became of it, `None`
        /// when it was taken over or refused.
        says: Option<String>,
    },
    /// Its entity went.
    Despawned {
        id: Id,
        known: bool,
    },
    Recorded {
        id: Id,
        by: Option<String>,
    },

    Began(TurnKey),
    Ended {
        turn: TurnKey,
        how: End,
        held: bool,
    },
    /// The loop of the exit frame is over, and the exit stops what is left.
    Leaving,
    /// Someone asked for a stop: the turns that ran where it reaches, and
    /// the agents it must tell.
    StopAsked {
        cause: String,
        /// Whether the turn may carry on instead.
        done: bool,
        running: Vec<TurnKey>,
        tells: Vec<String>,
    },
    /// An agent was told that it was stopped.
    Reached {
        agent: String,
        cause: String,
    },
    /// This was still there when nothing was left to do.
    Unrest(String),
}

/// A run, once it is over.
#[derive(Clone, Debug, Default)]
pub(crate) struct Timeline {
    pub(crate) facts: Vec<Fact>,
    /// Every request a model got, as it got it.
    pub(crate) requests: Vec<Arc<CompletionRequest>>,
    /// The agents that are left, by name, with their conversations.
    pub(crate) agents: Vec<(String, Conversation)>,
    /// How often each deed was done.
    pub(crate) done: BTreeMap<String, u32>,
}

impl Timeline {
    /// All of it as text, to compare two runs by and to show.
    pub(crate) fn lines(&self) -> Vec<String> {
        let facts = self.facts.iter().map(|fact| {
            let request = match fact {
                Fact::Sent { nth, .. } => self.requests.get(*nth),
                _ => None,
            };
            let heard = request.iter().flat_map(|request| &request.chat_history);
            let heard: String = heard
                .map(|message| format!("\n        {}", shown(message)))
                .collect();
            format!("{fact:?}{heard}")
        });
        let said = self.agents.iter().flat_map(|(name, log)| {
            log.messages()
                .iter()
                .map(move |message| format!("{name}: {}", shown(message)))
        });
        facts.chain(said).collect()
    }

    /// Whether `agent` was retired, and its work with it.
    pub(crate) fn retired(&self, agent: &str) -> bool {
        self.facts
            .iter()
            .any(|fact| matches!(fact, Fact::Retired(name) if name == agent))
    }

    pub(crate) fn has(&self, is: impl Fn(&Fact) -> bool) -> bool {
        self.facts.iter().any(is)
    }

    /// Whether another effect took the place of `id`.
    pub(crate) fn superseded(&self, id: Id) -> bool {
        self.has(|fact| matches!(fact, Fact::Superseded { id: of, .. } if *of == id))
    }

    /// The word of the tool call that `id` is.
    pub(crate) fn call(&self, id: Id) -> Option<&str> {
        self.facts.iter().find_map(|fact| match fact {
            Fact::Spawned { id: of, call, .. } if *of == id => call.as_deref(),
            _ => None,
        })
    }

    /// The agent that `id` works for.
    pub(crate) fn agent(&self, id: Id) -> &str {
        let agent = self.facts.iter().find_map(|fact| match fact {
            Fact::Spawned { id: of, agent, .. } if *of == id => Some(agent.as_str()),
            _ => None,
        });
        agent.unwrap_or("nobody")
    }

    pub(crate) fn is(&self, id: Id, kind: Kind) -> bool {
        self.spawned(id).is_some_and(|(of, _)| of == kind)
    }

    /// What the effect `id` was spawned as.
    pub(crate) fn spawned(&self, id: Id) -> Option<(Kind, &str)> {
        self.facts.iter().find_map(|fact| match fact {
            Fact::Spawned {
                id: of, kind, text, ..
            } if *of == id => Some((*kind, text.as_str())),
            _ => None,
        })
    }
}

/// The words of this kind in `text`, in order: `m4` in `so m4;`.
pub(crate) fn words(text: &str, kind: char) -> Vec<String> {
    let pieces = text
        .split_inclusive(';')
        .filter_map(|piece| piece.strip_suffix(';'));
    pieces
        .filter_map(|piece| {
            let (_, number) = piece.rsplit_once(kind)?;
            let digits = !number.is_empty() && number.bytes().all(|it| it.is_ascii_digit());
            digits.then(|| format!("{kind}{number};"))
        })
        .collect()
}

/// The text of `message` that is neither a call nor a result.
pub(crate) fn text(message: &Message) -> String {
    match message {
        Message::User { content } => {
            let texts = content.iter().filter_map(|part| match part {
                UserContent::Text(text) => Some(text.text.as_str()),
                _ => None,
            });
            texts.collect::<Vec<_>>().join("\n")
        }
        Message::Assistant(reply) => reply.text(),
        Message::System { .. } => String::new(),
    }
}

/// The text of a system message, empty for any other.
pub(crate) fn prompt(message: &Message) -> String {
    match message {
        Message::System { content } => content.clone(),
        _ => String::new(),
    }
}

/// `message` as a line, without the ids rig issues at random.
fn shown(message: &Message) -> String {
    let said = text(message);
    let parts: Vec<String> = match message {
        Message::System { .. } => vec![format!("system {:?}", prompt(message))],
        Message::User { .. } => {
            let results = message.results().map(|result| {
                let text: String = result.content.iter().map(|it| it.to_text("")).collect();
                format!("result {text:?}")
            });
            let said = (!said.is_empty()).then(|| format!("user {said:?}"));
            results.chain(said).collect()
        }
        Message::Assistant(reply) => {
            let calls = reply.content.iter().filter_map(|part| match part {
                AssistantContent::ToolCall(call) => Some(format!(
                    "call {} {}",
                    call.function.name.as_str(),
                    call.function.raw_arguments()
                )),
                _ => None,
            });
            std::iter::once(format!("model {said:?}"))
                .chain(calls)
                .collect()
        }
    };
    parts.join(", ")
}
