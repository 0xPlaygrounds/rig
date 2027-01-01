//! The companion over the node protocol, for the first crossing.
//!
//! [`Crossing`] turns what [`Companion`] wants sent into requests, and matches
//! each reply to the target and the voice context it was asked in. The caller
//! owns the connection. README.md has what the protocol cannot say yet.
//!
//! ```
//! use rig_node_companion::{Input, Target};
//! use rig_nodes_companion::Crossing;
//!
//! let mut crossing = Crossing::new("run-7f3a");
//! crossing.step(Input::Pin(Target::new("node", "session", "agent")));
//! assert_eq!(crossing.reads(), []);
//! ```

use std::collections::{BTreeMap, VecDeque};

use rig_node_companion::{CommandId, Companion, Effect, Epoch, Input, Sound, Target};
use rig_nodes_transport::{self as wire, Event, Op, Reject, Reply, Request};

const NO_TOOLS: &str = "This companion cannot run tools. Nothing was done.";
const UNKNOWN: &str = "It is not known what the agent took in. Look there before you repeat it.";
const LOST_TRACK: &str = "The answer cannot be told apart here. It is in the agent's conversation.";

/// The most words that wait for a reply or for the person, and the longest.
/// More are not sent, and the person is told.
pub const UNSETTLED_LIMIT: usize = 16;
pub const TEXT_LIMIT: usize = 16 * 1024;

/// What the caller does next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    /// For this computer alone. [`Effect::Record`] and [`Effect::Revoked`] are
    /// among these: the protocol has no message for them.
    Local(Effect),
    /// Send this, once, and give what comes of it to [`Crossing::reply`].
    Send(Ticket, Request),
}

/// What a request was for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    target: Target,
    /// The context that asked. None when the microphone was closed already.
    epoch: Option<Epoch>,
    command: CommandId,
    read: bool,
}

/// Words that no reply settled yet. They outlive the context they were said in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsettled {
    pub target: Target,
    pub text: String,
    /// No reply came, or the owner does not know. Until then they are on their
    /// way.
    pub uncertain: bool,
}

/// Words sent in the open context, until their turn ends.
#[derive(Debug)]
struct Asked {
    target: Target,
    epoch: Epoch,
    /// The last event seen, from the prompt on. None until it was accepted.
    after: Option<u64>,
}

/// A [`Companion`] whose agents are reached by the node protocol.
#[derive(Debug)]
pub struct Crossing {
    companion: Companion,
    run: String,
    asked: BTreeMap<CommandId, Asked>,
    unsettled: BTreeMap<CommandId, Unsettled>,
}

impl Crossing {
    /// `run` starts the id of every command. The caller makes it new for each
    /// process, so that no id is used twice for different words.
    pub fn new(run: impl Into<String>) -> Self {
        Self {
            companion: Companion::default(),
            run: run.into(),
            asked: BTreeMap::new(),
            unsettled: BTreeMap::new(),
        }
    }

    pub fn companion(&self) -> &Companion {
        &self.companion
    }

    /// What to show as pending or uncertain, oldest first. Nothing of it is
    /// sent again.
    pub fn unsettled(&self) -> impl Iterator<Item = (CommandId, &Unsettled)> {
        self.unsettled
            .iter()
            .map(|(command, words)| (*command, words))
    }

    /// The person has dealt with uncertain words. Those on their way stay.
    pub fn dismiss(&mut self, command: CommandId) {
        self.unsettled
            .retain(|it, words| *it != command || !words.uncertain);
    }

    /// Offers sound of a reply: see [`Companion::sound`].
    pub fn sound(&mut self, epoch: Epoch, reply: u64, samples: &[i16]) -> Sound {
        self.companion.sound(epoch, reply, samples)
    }

    /// Offers the loudspeaker what waits: see [`Companion::play`].
    pub fn play(&mut self, speaker: impl FnMut(&[i16]) -> usize) {
        self.companion.play(speaker);
    }

    /// Takes what the person, the voice or the connection did.
    pub fn step(&mut self, input: Input) -> Vec<Act> {
        let mut out = Vec::new();
        let mut inputs = VecDeque::from([input]);
        while let Some(input) = inputs.pop_front() {
            for effect in self.companion.step(input) {
                match effect {
                    Effect::Submit {
                        command,
                        target,
                        text,
                    } => out.push(self.submit(command, target, text)),
                    // The model must not take silence for success.
                    Effect::Invoke {
                        command, target, ..
                    } => inputs.push_back(Input::Answered {
                        command,
                        target,
                        output: NO_TOOLS.to_owned(),
                    }),
                    effect => out.push(Act::Local(effect)),
                }
            }
        }
        let open = self.companion.epoch();
        self.asked.retain(|_, asked| Some(asked.epoch) == open);
        out
    }

    fn submit(&mut self, command: CommandId, target: Target, text: String) -> Act {
        let why = if text.len() > TEXT_LIMIT {
            Some("That was too long and was not sent.")
        } else if self.unsettled.len().max(self.asked.len()) >= UNSETTLED_LIMIT {
            Some("Too much is unanswered. That was not sent.")
        } else {
            None
        };
        if let Some(why) = why {
            return Act::Local(Effect::Show(why.to_owned()));
        }
        let epoch = self.companion.epoch();
        if let Some(epoch) = epoch {
            let asked = Asked {
                target: target.clone(),
                epoch,
                after: None,
            };
            self.asked.insert(command, asked);
        }
        let words = Unsettled {
            target: target.clone(),
            text: text.clone(),
            uncertain: false,
        };
        self.unsettled.insert(command, words);
        let op = Op::Submit {
            id: format!("{}-{}", self.run, command.number()),
            text,
        };
        let request = request(&target, op);
        let ticket = Ticket {
            target,
            epoch,
            command,
            read: false,
        };
        Act::Send(ticket, request)
    }

    /// The reads that would move the open context on, each as [`Act::Send`].
    /// Empty when nothing is waited for. Asking again is harmless.
    pub fn reads(&self) -> Vec<Act> {
        let accepted = self
            .asked
            .iter()
            .filter_map(|(command, asked)| Some((command, asked, asked.after?)));
        let read = |(command, asked, after): (&CommandId, &Asked, u64)| {
            let after = Some(after);
            let ticket = Ticket {
                target: asked.target.clone(),
                epoch: Some(asked.epoch),
                command: *command,
                read: true,
            };
            Act::Send(ticket, request(&asked.target, Op::Read { after }))
        };
        accepted.map(read).collect()
    }

    /// Takes what came of the request of `ticket`: the reply, or None if none
    /// came. A request without a reply is not sent again, since its words may
    /// have been taken, or would start work long after they were said.
    pub fn reply(&mut self, ticket: Ticket, reply: Option<Reply>) -> Vec<Act> {
        let current = ticket.epoch == self.companion.epoch()
            && self.companion.target() == Some(&ticket.target);
        let reject = match reply {
            Some(Reply::Accepted { through }) => {
                self.unsettled.remove(&ticket.command);
                if let Some(asked) = self.asked.get_mut(&ticket.command) {
                    asked.after.get_or_insert(through);
                }
                return Vec::new();
            }
            Some(
                Reply::Delta { through, events }
                | Reply::Snapshot {
                    through, events, ..
                },
            ) => return self.follow(ticket.command, through, events),
            Some(Reply::Rejected(reject)) => Some(reject),
            None => None,
        };
        if !ticket.read {
            match (&reject, self.unsettled.get_mut(&ticket.command)) {
                (None | Some(Reject::Uncertain), Some(words)) => words.uncertain = true,
                _ => {
                    self.unsettled.remove(&ticket.command);
                }
            }
        }
        let (gone, why) = match reject {
            Some(Reject::Missing) => (true, "The agent is closed."),
            Some(Reject::Denied) => (true, "This computer may not speak to the agent."),
            None if ticket.read => (true, "The agent cannot be reached."),
            None | Some(Reject::Uncertain) => (true, UNKNOWN),
            // The owner has too much to do, and is asked again.
            Some(Reject::Busy) if ticket.read => return Vec::new(),
            Some(Reject::Busy) => (false, "The agent is at work and did not take that in."),
            Some(_) if ticket.read => (false, LOST_TRACK),
            Some(_) => (false, "The agent did not take that in."),
        };
        let why = why.to_owned();
        if gone && current {
            let target = ticket.target;
            return self.step(Input::Gone { target, why });
        }
        // An old failure says nothing of the agent now. Words that were not
        // taken are not forgotten in silence, and neither is a wait that ends.
        let waited = self.asked.remove(&ticket.command).is_some();
        match waited || !ticket.read {
            true => vec![Act::Local(Effect::Show(why))],
            false => Vec::new(),
        }
    }

    /// Follows the turn of `command` to its end through `events`. Only its own
    /// answer is told to the voice. Without one the person is shown why.
    fn follow(&mut self, command: CommandId, through: u64, events: Vec<Event>) -> Vec<Act> {
        let mut out = Vec::new();
        let asked = self.asked.get_mut(&command);
        let Some((target, after)) =
            asked.and_then(|asked| Some((asked.target.clone(), asked.after.as_mut()?)))
        else {
            return out;
        };
        let mut end = None::<Result<String, &str>>;
        for event in events {
            if event.seq <= *after {
                continue;
            }
            // Another prompt means that this turn ended unseen.
            if event.seq != *after + 1 || event.kind == "prompt" {
                end = Some(Err(LOST_TRACK));
                break;
            }
            *after = event.seq;
            end = match event.kind.as_str() {
                "answer" => Some(Ok(event.text)),
                "failed" => Some(Err("The agent's turn failed.")),
                "cancelled" => Some(Err("The agent's turn was cancelled.")),
                "approval" => {
                    let why = "The agent asks for approval. Answer it where you can read it.";
                    out.push(Act::Local(Effect::Show(why.to_owned())));
                    None
                }
                _ => None,
            };
            if end.is_some() {
                break;
            }
        }
        if end.is_none() && through > *after {
            end = Some(Err(LOST_TRACK));
        }
        let Some(end) = end else {
            return out;
        };
        self.asked.remove(&command);
        match end {
            Ok(output) => out.extend(self.step(Input::Answered {
                command,
                target,
                output,
            })),
            Err(why) => out.push(Act::Local(Effect::Show(why.to_owned()))),
        }
        out
    }
}

fn request(target: &Target, op: Op) -> Request {
    let target = wire::Target {
        node: target.node.clone(),
        session: target.session.clone(),
        agent: target.agent.clone(),
    };
    Request { target, op }
}

#[cfg(test)]
mod tests;
