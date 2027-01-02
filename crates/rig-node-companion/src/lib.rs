//! Which agent the desktop companion speaks to, and what may still reach it.
//!
//! [`Companion`] takes what the person, the voice provider and the network do
//! as [`Input`] and answers with the [`Effect`]s to carry out, in order. It
//! opens no device and no connection. CONTRACT.md has the rules it keeps.
//!
//! ```
//! use rig_node_companion::{Companion, Effect, Input, Target};
//!
//! let agent = Target::new("laptop", "s1", "main");
//! let mut companion = Companion::default();
//! companion.step(Input::Pin(agent.clone()));
//! let effects = companion.step(Input::Talk(true));
//! assert!(matches!(effects.as_slice(), [Effect::Open { target, .. }] if *target == agent));
//! ```

pub mod traces;

use std::collections::{BTreeMap, HashMap, VecDeque};

/// The most samples that wait for the loudspeaker: two seconds at 24 kHz.
pub const SOUND_LIMIT: usize = 48_000;

/// An agent, wherever it runs. The parts are opaque here.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Target {
    pub node: String,
    pub session: String,
    pub agent: String,
}

impl Target {
    pub fn new(
        node: impl Into<String>,
        session: impl Into<String>,
        agent: impl Into<String>,
    ) -> Self {
        Self {
            node: node.into(),
            session: session.into(),
            agent: agent.into(),
        }
    }
}

/// One live voice context. Never used again once closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Epoch(u64);

/// One thing asked of a target. Unique within a [`Companion`]; whoever sends
/// it adds what makes it unique across restarts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CommandId(u64);

impl CommandId {
    /// The commands of a [`Companion`] count up from 1.
    pub fn number(self) -> u64 {
        self.0
    }
}

/// One permission to use this computer. Never granted again once ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lease(u64);

/// What a voice context tells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Voice {
    /// The person said this, whole.
    Heard(String),
    /// The person began to speak, over a reply if one plays.
    PersonStarted,
    /// The model begins a reply. Only sound of the last one begun is played:
    /// see [`Companion::sound`].
    Replying(u64),
    /// The live model calls a tool.
    Call {
        call: u64,
        name: String,
        arguments: String,
    },
    /// The provider ended the context, and why.
    Ended(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// The person chose whom to speak to.
    Pin(Target),
    /// The person wants the microphone open, or closed.
    Talk(bool),
    /// The person wants silence. The context goes on.
    Hush,
    Voice {
        epoch: Epoch,
        event: Voice,
    },
    /// The devices of a closed context are closed.
    Released(Epoch),
    /// `target` answered a command, as the network says.
    Answered {
        command: CommandId,
        target: Target,
        output: String,
    },
    /// An agent cannot be reached, and why.
    Gone {
        target: Target,
        why: String,
    },
    /// It can be reached again.
    Back(Target),
    /// The person lets an agent use this computer.
    Allow(Target),
    /// An agent acts on this computer.
    Act {
        lease: Lease,
        act: String,
    },
    /// The person used the mouse or keyboard, or pressed stop.
    Touched,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Open the devices and a voice context that knows nothing of earlier ones.
    Open {
        epoch: Epoch,
        target: Target,
    },
    /// Stop both, tell what was still heard, then say [`Input::Released`].
    Close(Epoch),
    /// Drop what the device itself still holds. What waited here is gone.
    Silence(Epoch),
    /// Give the agent the person's words.
    Submit {
        command: CommandId,
        target: Target,
        text: String,
    },
    /// Keep what the person said to an agent they left. It starts no work.
    Record {
        target: Target,
        text: String,
    },
    /// Run a tool for the live model.
    Invoke {
        command: CommandId,
        target: Target,
        name: String,
        arguments: String,
    },
    /// Give the live model the agent's answer.
    Tell {
        epoch: Epoch,
        text: String,
    },
    /// Give the live model the output of its call.
    Output {
        epoch: Epoch,
        call: u64,
        output: String,
    },
    /// The agent may use this computer under `lease`.
    Arm {
        lease: Lease,
        target: Target,
    },
    Perform {
        lease: Lease,
        act: String,
    },
    /// Release all that is held, now.
    Disarm(Lease),
    /// Tell the agent's node that the lease ended. Nothing waits for it.
    Revoked {
        lease: Lease,
        target: Target,
    },
    /// Show the person why nothing is sent.
    Show(String),
    /// Something came too late or from the wrong place, and was dropped. Says
    /// what it was, never what was in it.
    Discarded(&'static str),
}

/// What became of sound that was offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum Sound {
    /// It will play.
    Taken,
    /// Only the first `taken` samples will. Offer the rest, and nothing after
    /// it, once [`Companion::play`] made room.
    Full { taken: usize },
    /// It is of a closed context or a reply that was cut off. Drop it.
    Stale,
}

/// All that belongs to one voice context, so that it ends as one.
#[derive(Debug)]
struct Live {
    epoch: Epoch,
    /// The reply that may sound: the last begun, until the person cuts in.
    reply: Option<u64>,
    /// What the loudspeaker did not take yet, at most [`SOUND_LIMIT`].
    sound: VecDeque<i16>,
    /// What the target was asked, each with the live model's call if it was one.
    waiting: BTreeMap<CommandId, Option<u64>>,
}

/// A context that ended and whose devices are not released yet.
#[derive(Debug)]
struct Closing {
    epoch: Epoch,
    target: Target,
    /// The person only closed the microphone, so their last words count.
    finished: bool,
}

/// The state of the companion: see [`Companion::step`]. An [`Epoch`], a
/// [`CommandId`] or a [`Lease`] means nothing to another one.
#[derive(Debug, Default)]
pub struct Companion {
    target: Option<Target>,
    /// Who cannot be reached, and why.
    gone: HashMap<Target, String>,
    /// The person wants the microphone open.
    wanted: bool,
    live: Option<Live>,
    closing: Option<Closing>,
    armed: Option<(Lease, Target)>,
    epochs: u64,
    commands: u64,
    leases: u64,
}

impl Companion {
    /// Whom the person speaks to. A target that is gone stays the target.
    pub fn target(&self) -> Option<&Target> {
        self.target.as_ref()
    }

    /// The context that is open, if one is.
    pub fn epoch(&self) -> Option<Epoch> {
        self.live.as_ref().map(|live| live.epoch)
    }

    /// Offers sound of `reply`, the only way any gets to the loudspeaker. It
    /// never waits: when it is full the caller pauses the sound alone, and
    /// [`Companion::step`] goes on. An offer repeated after a switch or an
    /// interruption is [`Sound::Stale`].
    pub fn sound(&mut self, epoch: Epoch, reply: u64, samples: &[i16]) -> Sound {
        let live = self.live.as_mut().filter(|live| live.epoch == epoch);
        let Some(live) = live.filter(|live| live.reply == Some(reply)) else {
            return Sound::Stale;
        };
        let taken = samples.len().min(SOUND_LIMIT - live.sound.len());
        live.sound.extend(samples.iter().take(taken));
        match taken == samples.len() {
            true => Sound::Taken,
            false => Sound::Full { taken },
        }
    }

    /// Offers the loudspeaker what waits, in order, until it takes less than it
    /// is offered. `speaker` says how many samples it took from the front.
    /// Those are never offered again.
    pub fn play(&mut self, mut speaker: impl FnMut(&[i16]) -> usize) {
        let Some(live) = &mut self.live else { return };
        loop {
            let (front, _) = live.sound.as_slices();
            let offered = front.len();
            if offered == 0 {
                return;
            }
            let took = speaker(front).min(offered);
            live.sound.drain(..took);
            if took < offered {
                return;
            }
        }
    }

    /// Takes `input` and returns what to do, which the caller does in order.
    #[must_use]
    pub fn step(&mut self, input: Input) -> Vec<Effect> {
        let mut out = Vec::new();
        match input {
            Input::Pin(target) => {
                if self.target.as_ref() != Some(&target) {
                    self.shut(false, &mut out);
                    self.unfinish();
                    self.target = Some(target);
                }
                self.open(&mut out);
            }
            Input::Talk(true) => {
                self.wanted = true;
                self.open(&mut out);
            }
            Input::Talk(false) => {
                self.wanted = false;
                self.shut(true, &mut out);
            }
            Input::Hush => self.interrupt(&mut out),
            Input::Voice { epoch, event } => self.voice(epoch, event, &mut out),
            Input::Released(epoch) => {
                if self.closing.as_ref().is_some_and(|it| it.epoch == epoch) {
                    self.closing = None;
                    self.open(&mut out);
                }
            }
            Input::Answered {
                command,
                target,
                output,
            } => out.push(self.answered(command, &target, output)),
            Input::Gone { target, why } => {
                if self.armed.as_ref().is_some_and(|(_, held)| *held == target) {
                    self.disarm(&mut out);
                }
                if self.target.as_ref() == Some(&target) {
                    self.wanted = false;
                    self.shut(false, &mut out);
                    self.unfinish();
                    out.push(Effect::Show(why.clone()));
                }
                self.gone.insert(target, why);
            }
            Input::Back(target) => {
                self.gone.remove(&target);
            }
            Input::Allow(target) => {
                if let Some(why) = self.gone.get(&target) {
                    out.push(Effect::Show(why.clone()));
                } else {
                    self.disarm(&mut out);
                    self.leases += 1;
                    let lease = Lease(self.leases);
                    self.armed = Some((lease, target.clone()));
                    out.push(Effect::Arm { lease, target });
                }
            }
            Input::Act { lease, act } => {
                let held = self.armed.as_ref().is_some_and(|(held, _)| *held == lease);
                out.push(match held {
                    true => Effect::Perform { lease, act },
                    false => Effect::Discarded("an act without a lease"),
                });
            }
            Input::Touched => self.disarm(&mut out),
        }
        out
    }

    /// Opens a context if one is wanted, its agent is there and the devices
    /// are free. What stands in the way is shown, except a device on its way.
    fn open(&mut self, out: &mut Vec<Effect>) {
        if !self.wanted || self.live.is_some() {
            return;
        }
        let Some(target) = self.target.clone() else {
            self.wanted = false;
            return out.push(Effect::Show("No agent is chosen.".to_owned()));
        };
        if let Some(why) = self.gone.get(&target) {
            self.wanted = false;
            return out.push(Effect::Show(why.clone()));
        }
        if self.closing.is_some() {
            return;
        }
        self.epochs += 1;
        let epoch = Epoch(self.epochs);
        self.live = Some(Live {
            epoch,
            reply: None,
            sound: VecDeque::new(),
            waiting: BTreeMap::new(),
        });
        out.push(Effect::Open { epoch, target });
    }

    /// Ends the context and all that waits in it. Silence comes first.
    fn shut(&mut self, finished: bool, out: &mut Vec<Effect>) {
        if let Some((live, target)) = self.live.take().zip(self.target.clone()) {
            self.closing = Some(Closing {
                epoch: live.epoch,
                target,
                finished,
            });
            out.extend([Effect::Silence(live.epoch), Effect::Close(live.epoch)]);
        }
    }

    /// Words still to come from the closing context start no work any more.
    fn unfinish(&mut self) {
        if let Some(closing) = &mut self.closing {
            closing.finished = false;
        }
    }

    fn interrupt(&mut self, out: &mut Vec<Effect>) {
        if let Some(live) = &mut self.live {
            live.reply = None;
            live.sound.clear();
            out.push(Effect::Silence(live.epoch));
        }
    }

    fn disarm(&mut self, out: &mut Vec<Effect>) {
        if let Some((lease, target)) = self.armed.take() {
            out.extend([Effect::Disarm(lease), Effect::Revoked { lease, target }]);
        }
    }

    fn voice(&mut self, epoch: Epoch, event: Voice, out: &mut Vec<Effect>) {
        let live = self.live.as_mut().filter(|live| live.epoch == epoch);
        let (Some(live), Some(target)) = (live, self.target.clone()) else {
            let what = match event {
                Voice::Heard(text) => return self.heard_late(epoch, text, out),
                Voice::Replying(_) => "a reply of a closed context",
                Voice::PersonStarted => "an interruption of a closed context",
                Voice::Call { .. } => "a tool call of a closed context",
                Voice::Ended(_) => "the end of a closed context",
            };
            return out.push(Effect::Discarded(what));
        };
        match event {
            Voice::Heard(text) if text.trim().is_empty() => {}
            Voice::Heard(text) => {
                self.commands += 1;
                let command = CommandId(self.commands);
                live.waiting.insert(command, None);
                out.push(Effect::Submit {
                    command,
                    target,
                    text,
                });
            }
            Voice::Call {
                call,
                name,
                arguments,
            } => {
                self.commands += 1;
                let command = CommandId(self.commands);
                live.waiting.insert(command, Some(call));
                out.push(Effect::Invoke {
                    command,
                    target,
                    name,
                    arguments,
                });
            }
            Voice::Replying(reply) => live.reply = Some(reply),
            Voice::PersonStarted => self.interrupt(out),
            Voice::Ended(why) => {
                self.wanted = false;
                self.shut(false, out);
                out.push(Effect::Show(why));
            }
        }
    }

    /// Words of a context that closed are for the agent it was with, or nobody.
    fn heard_late(&mut self, epoch: Epoch, text: String, out: &mut Vec<Effect>) {
        let closing = self.closing.as_ref().filter(|it| it.epoch == epoch);
        let there = closing.filter(|it| !self.gone.contains_key(&it.target));
        let Some(Closing {
            target, finished, ..
        }) = there
        else {
            return out.push(Effect::Discarded("speech of a closed context"));
        };
        let target = target.clone();
        if text.trim().is_empty() {
        } else if *finished {
            self.commands += 1;
            let command = CommandId(self.commands);
            out.push(Effect::Submit {
                command,
                target,
                text,
            });
        } else {
            out.push(Effect::Record { target, text });
        }
    }

    /// An answer goes to the context that asked, or nowhere.
    fn answered(&mut self, command: CommandId, target: &Target, output: String) -> Effect {
        if self.target.as_ref() != Some(target) {
            return Effect::Discarded("an answer of another agent");
        }
        let Some(live) = &mut self.live else {
            return Effect::Discarded("an answer with no context open");
        };
        let epoch = live.epoch;
        match live.waiting.remove(&command) {
            Some(Some(call)) => Effect::Output {
                epoch,
                call,
                output,
            },
            Some(None) => Effect::Tell {
                epoch,
                text: output,
            },
            None => Effect::Discarded("an answer this context does not wait for"),
        }
    }
}

#[cfg(test)]
mod tests;
