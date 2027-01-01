//! The voice companion beside the person, over the node protocol.
//!
//! A reply's words stand in for its sound: one sample holds one byte, and a
//! word is played whole.

use rig_node_companion::{Effect, Epoch, Input, Sound, Target as Agent, Voice};
use rig_nodes_companion::{Act, Crossing};
use rig_nodes_conformance::{Outcome, Speaker};
use rig_nodes_transport::{Reject, Reply, Request, Target};

/// The microphone, the loudspeaker and the agent they are turned to.
pub(super) struct VoiceDesk {
    crossing: Crossing,
    speaker: Speaker,
    /// The start of a word whose end the loudspeaker was not offered yet.
    device: Vec<i16>,
    /// What the companion had no room for, of the reply it is of. No more is
    /// read until it is taken.
    rest: Option<(Epoch, u64, Vec<i16>)>,
    /// The person lets the microphone be used.
    enabled: bool,
    /// The turn waits for the person's approval, so reading on is no work.
    asking: bool,
    replies: u64,
    /// The companion wanted what this desk has not got. Nothing is said or
    /// played from then on.
    unsupported: bool,
}

impl VoiceDesk {
    pub(super) fn new(speaker: Speaker) -> Self {
        Self {
            crossing: Crossing::new(uuid::Uuid::new_v4().to_string()),
            speaker,
            device: Vec::new(),
            rest: None,
            enabled: true,
            asking: false,
            replies: 0,
            unsupported: false,
        }
    }

    /// Turns to `target`. What was still to be heard of another agent is
    /// dropped first. An agent that is gone can be chosen, but not spoken to.
    pub(super) fn pin(&mut self, target: Target) -> Outcome {
        if self.unsupported {
            return Outcome::Unsupported;
        }
        self.input_step(Input::Pin(agent(&target)));
        if self.enabled {
            self.input_step(Input::Talk(true));
        }
        match self.unsupported {
            true => Outcome::Unsupported,
            false => Outcome::Done,
        }
    }

    /// Says `text` to the agent, once. Without a clear receipt the outcome is
    /// [`Outcome::Unknown`], since the words may have been taken.
    pub(super) fn say(
        &mut self,
        text: &str,
        mut send: impl FnMut(Request) -> Option<Reply>,
    ) -> Outcome {
        if self.unsupported {
            return Outcome::Unsupported;
        }
        if !self.enabled {
            return Outcome::Refused;
        }
        // A context that was lost opens again only as the person speaks.
        self.input_step(Input::Talk(true));
        let Some(epoch) = self.crossing.companion().epoch() else {
            return Outcome::Refused;
        };
        let event = Voice::Heard(text.to_owned());
        let mut outcome = Outcome::Refused;
        for act in self.crossing.step(Input::Voice { epoch, event }) {
            match act {
                Act::Send(ticket, request) => {
                    // A reply of another kind is no receipt.
                    let reply = send(request)
                        .filter(|it| matches!(it, Reply::Accepted { .. } | Reply::Rejected(_)));
                    outcome = match &reply {
                        Some(Reply::Accepted { .. }) => Outcome::Done,
                        None | Some(Reply::Rejected(Reject::Uncertain)) => Outcome::Unknown,
                        Some(_) => Outcome::Refused,
                    };
                    if outcome == Outcome::Done {
                        self.asking = false;
                    }
                    let acts = self.crossing.reply(ticket, reply);
                    self.carry_out(acts);
                }
                Act::Local(effect) => self.carry_out(vec![Act::Local(effect)]),
            }
        }
        // What was sent stays so, whatever this desk lacks.
        match self.unsupported && outcome == Outcome::Refused {
            true => Outcome::Unsupported,
            false => outcome,
        }
    }

    /// Reads on in the turn that is waited for, and plays what the loudspeaker
    /// takes. Says whether the turn still runs. A turn that waits for approval
    /// and a full loudspeaker wait for something outside, so they are no work,
    /// and neither is a turn that `waits`.
    pub(super) fn step(
        &mut self,
        mut send: impl FnMut(Request) -> Option<Reply>,
        waits: impl Fn(&Target) -> bool,
    ) -> bool {
        if self.unsupported {
            return false;
        }
        self.play();
        let open = self.crossing.companion().epoch();
        for act in self.crossing.reads() {
            // An earlier reply may have ended the context these belong to.
            if self.rest.is_some() || self.crossing.companion().epoch() != open {
                break;
            }
            let Act::Send(ticket, request) = act else {
                self.fail();
                return false;
            };
            // A receipt does not answer a read.
            let reply = send(request).filter(|it| !matches!(it, Reply::Accepted { .. }));
            if let Some(Reply::Delta { events, .. } | Reply::Snapshot { events, .. }) = &reply
                && let Some(last) = events.last()
            {
                self.asking = last.kind == "approval";
            }
            let acts = self.crossing.reply(ticket, reply);
            self.carry_out(acts);
        }
        self.play();
        let blocked = self.unsupported || self.asking || self.rest.is_some();
        let mut reads = self.crossing.reads().into_iter();
        !blocked
            && reads.any(|act| match act {
                Act::Send(_, request) => !waits(&request.target),
                Act::Local(_) => true,
            })
    }

    /// `target` cannot be reached. What was still to be heard of it is dropped.
    pub(super) fn gone(&mut self, target: &Target) {
        self.input_step(Input::Gone {
            target: agent(target),
            why: "The agent cannot be reached.".to_owned(),
        });
    }

    /// `target` can be reached again. Nothing said before is sent again.
    pub(super) fn back(&mut self, target: &Target) {
        self.input_step(Input::Back(agent(target)));
    }

    /// Gives the microphone, or takes it away with all that waits to be heard.
    pub(super) fn input(&mut self, enabled: bool) {
        self.enabled = enabled;
        // Without an agent there is nothing to open yet.
        if !enabled || self.crossing.companion().target().is_some() {
            self.input_step(Input::Talk(enabled));
        }
    }

    fn input_step(&mut self, input: Input) {
        if !self.unsupported {
            let acts = self.crossing.step(input);
            self.carry_out(acts);
        }
    }

    /// Carries out what stays on this computer, in order.
    fn carry_out(&mut self, acts: Vec<Act>) {
        for act in acts {
            // Only `say` and `step` may send.
            let Act::Local(effect) = act else {
                return self.fail();
            };
            match effect {
                // What is shown or was dropped is in the agent's conversation
                // or in the outcome.
                Effect::Open { .. } | Effect::Show(_) | Effect::Discarded(_) => {}
                Effect::Silence(_) => self.silence(),
                // There is no device that takes time to close.
                Effect::Close(epoch) => self.input_step(Input::Released(epoch)),
                Effect::Tell { epoch, text } => {
                    self.replies += 1;
                    let reply = self.replies;
                    let event = Voice::Replying(reply);
                    self.input_step(Input::Voice { epoch, event });
                    // The line's end ends its last word.
                    let samples = text.bytes().chain([b'\n']).map(i16::from).collect();
                    self.rest = Some((epoch, reply, samples));
                }
                Effect::Submit { .. }
                | Effect::Record { .. }
                | Effect::Invoke { .. }
                | Effect::Output { .. }
                | Effect::Arm { .. }
                | Effect::Perform { .. }
                | Effect::Disarm(_)
                | Effect::Revoked { .. } => return self.fail(),
            }
        }
    }

    /// Plays until nothing waits or the loudspeaker is full.
    fn play(&mut self) {
        loop {
            let (speaker, device) = (&self.speaker, &mut self.device);
            let mut broken = false;
            self.crossing.play(|samples| {
                let end = samples.iter().rposition(|it| ends_word(*it));
                let (whole, start) = samples.split_at(end.map_or(0, |end| end + 1));
                if !whole.is_empty() {
                    let Some(text) = words(&[device.as_slice(), whole].concat()) else {
                        broken = true;
                        return 0;
                    };
                    if !speaker.play(&text) {
                        return 0;
                    }
                    device.clear();
                }
                device.extend_from_slice(start);
                samples.len()
            });
            if broken {
                return self.fail();
            }
            if !self.offer() {
                return;
            }
        }
    }

    /// Offers the companion what it had no room for. Says whether it took any.
    fn offer(&mut self) -> bool {
        let Some((epoch, reply, mut samples)) = self.rest.take() else {
            return false;
        };
        match self.crossing.sound(epoch, reply, &samples) {
            Sound::Taken => true,
            Sound::Stale => false,
            Sound::Full { taken } => {
                samples.drain(..taken);
                self.rest = Some((epoch, reply, samples));
                taken > 0
            }
        }
    }

    fn silence(&mut self) {
        self.device.clear();
        self.rest = None;
    }

    /// Ends the voice for good. What the companion still holds is not played.
    fn fail(&mut self) {
        self.unsupported = true;
        self.silence();
    }
}

fn agent(target: &Target) -> Agent {
    Agent::new(&target.node, &target.session, &target.agent)
}

fn ends_word(sample: i16) -> bool {
    u8::try_from(sample).is_ok_and(|byte| byte.is_ascii_whitespace())
}

/// The words a piece of sound stands for. None if it is no such sound.
fn words(samples: &[i16]) -> Option<String> {
    let bytes = samples.iter().map(|sample| u8::try_from(*sample).ok());
    String::from_utf8(bytes.collect::<Option<_>>()?).ok()
}
