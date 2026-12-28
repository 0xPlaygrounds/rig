//! The alphabet: all that can happen in a run. A case is plain data, so a
//! failing one can be cut down, printed as Rust and kept.

use std::path::PathBuf;

use rig_core::tool::{Scope, Touches};

/// One run: what the model says, what the plugins do, and what happens in
/// which order. Work it leaves open is finished at its end.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Case {
    /// The model's replies, in order. It only talks once they ran out.
    pub(crate) replies: Vec<Reply>,
    /// The plugins, in the order their systems run at each place.
    pub(crate) plugins: Vec<Vec<Act>>,
    pub(crate) steps: Vec<Step>,
    /// Whether a plugin lets every turn a crash cut short carry on.
    pub(crate) carries: bool,
}

/// What the person or the world outside does next. A number picks one of
/// what is there, counted round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    /// The person writes to the first agent.
    Say(Mode),
    /// The person stops the first agent's turn, and all below it.
    Stop,
    /// As many frames pass.
    Pass(u8),
    /// The model streams this many more items of a reply.
    Stream(u8, u8),
    /// A running tool ends, well or not.
    Finish(u8, bool),
    /// The person answers a question, of a tool or of a plugin.
    Reply(u8),
    /// Ten seconds pass at once.
    Wait,
    /// Someone starts an agent below the first one, with work to do.
    Child,
    /// The newest agent below the first one is retired.
    Retire,
    /// The app is gone between two frames, and a new one opens the session.
    Crash,
    /// The app exits, and a new one opens the session.
    Exit,
}

impl Step {
    /// Everything the person or the world does that is not pacing.
    pub(crate) const PERSON: &[Self] = &[
        Self::Say(Mode::Steer),
        Self::Say(Mode::AfterCalls),
        Self::Say(Mode::Queue),
        Self::Say(Mode::Inform),
        Self::Stop,
        Self::Wait,
        Self::Child,
        Self::Retire,
        Self::Crash,
        Self::Exit,
    ];
}

/// How a message goes to a busy agent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Mode {
    Steer,
    AfterCalls,
    Queue,
    Inform,
}

/// A reply of the model. All but `Short` begin with some words.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Reply {
    /// An answer in words.
    Say,
    /// Calls of these tools.
    Call(Vec<Tool>),
    /// Calls of these tools that all carry the same id.
    Twins(Vec<Tool>),
    /// A failure worth another try.
    Transient,
    /// A failure that comes again.
    Fatal,
    /// The request does not fit the model.
    Overflow,
    /// A failure that asks for a wait of twenty seconds.
    Later,
    /// A failure that asks for a longer wait than anyone gives.
    Never,
    /// An answer that comes whole at the end, after some reasoning.
    Whole,
    /// The stream ends in the middle.
    Cut,
    /// The output limit came before any answer.
    Short,
}

/// The tools the model knows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Tool {
    /// Reads anything.
    Look,
    /// Writes one file.
    Edit,
    /// Writes another file.
    Paint,
    /// May change anything.
    Run,
    /// Asks the person, who may take long.
    Ask,
    /// Is not there.
    Missing,
    /// Is `Look`, called with an argument it does not have.
    Wrong,
}

impl Tool {
    /// The name the model calls it by.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Look | Self::Wrong => "look",
            Self::Edit => "edit",
            Self::Paint => "paint",
            Self::Run => "run",
            Self::Ask => "ask",
            Self::Missing => "missing",
        }
    }

    /// As [`name`](Self::name), but for a call that must not run.
    pub(crate) const fn asked_as(self) -> &'static str {
        match self {
            Self::Wrong | Self::Missing => "no such tool",
            tool => tool.name(),
        }
    }

    /// What it is registered to touch. A tool that says nothing may change
    /// anything.
    pub(crate) fn touches(self) -> Touches {
        let file = |path| Touches::Writes(Scope::Paths(vec![PathBuf::from(path)]));
        match self {
            Self::Look | Self::Wrong => Touches::Reads(Scope::Anything),
            Self::Edit => file("/work/a"),
            Self::Paint => file("/work/b"),
            Self::Run | Self::Ask | Self::Missing => Touches::default(),
        }
    }
}

/// One thing a plugin does, once: at this place, to the first match after
/// `skip` others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Act {
    pub(crate) at: At,
    pub(crate) on: On,
    pub(crate) skip: u8,
    pub(crate) does: Deed,
}

/// Where a plugin's system runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum At {
    /// `Update`, before the loop, on what runs.
    Early,
    /// `ReviewSystems::Edit`, on what is ready to settle.
    Review,
    /// `ReviewSystems::Act`, on the same.
    React,
    /// `PrepareSystems::Edit`, on what was just admitted.
    Prepare,
    /// `Stage::Gate`, on what is ready to start.
    Gate,
    /// `GateSystems::After`, on the same.
    After,
}

impl At {
    pub(crate) const ALL: [Self; 6] = [
        Self::Early,
        Self::Review,
        Self::React,
        Self::Prepare,
        Self::Gate,
        Self::After,
    ];
}

/// What a plugin acts on. What a deed does to an agent or a turn, it does
/// to that of its match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum On {
    Message,
    Model,
    Tool,
    /// A turn whose end is proposed, at `Review` and `React`.
    End,
}

impl On {
    pub(crate) const ALL: [Self; 4] = [Self::Message, Self::Model, Self::Tool, Self::End];
}

/// How a plugin stops a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Stop {
    /// With all below it.
    Tree,
    /// That turn alone.
    Alone,
    /// That turn alone, unless messages carry it on.
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Deed {
    /// Decides a refusal, whatever others decided.
    Refuse,
    /// Decides an answer, whatever others decided.
    Answer,
    /// Holds it for as many frames.
    Hold(u8),
    /// Asks the person, and holds it until they answer.
    Ask,
    /// Sends a model call to the other model.
    Reroute,
    /// Calls the model again though the turn is about to end.
    Again,
    /// Changes the request, or the answer at `Review` and `React`.
    Edit,
    /// Puts a new effect in its place.
    Replace,
    /// Fails its own system.
    Break,
    /// Fails the turn.
    Fail,
    Stop(Stop),
    /// Writes to the agent.
    Say(Mode),
    /// Puts a summary in the place of the older half of the conversation.
    Compact,
    /// Starts an agent below this one, with work to do.
    Child,
}

impl Deed {
    /// Every deed, once per value that does something else.
    pub(crate) const ALL: &[Self] = &[
        Self::Refuse,
        Self::Answer,
        Self::Hold(1),
        Self::Hold(3),
        // Longer than most of a case, so the app ends while it lasts.
        Self::Hold(40),
        Self::Ask,
        Self::Reroute,
        Self::Again,
        Self::Edit,
        Self::Replace,
        Self::Break,
        Self::Fail,
        Self::Stop(Stop::Tree),
        Self::Stop(Stop::Alone),
        Self::Stop(Stop::Done),
        Self::Say(Mode::Steer),
        Self::Say(Mode::AfterCalls),
        Self::Say(Mode::Queue),
        Self::Say(Mode::Inform),
        Self::Compact,
        Self::Child,
    ];
}

impl Deed {
    /// Whether a plugin may do this at this place, on this. What it does to
    /// an agent or a turn it may do on anything of theirs.
    pub(crate) fn may(self, at: At, on: On) -> bool {
        let review = matches!(at, At::Review | At::React);
        let gate = matches!(at, At::Gate | At::After);
        let call = matches!(on, On::Model | On::Tool);
        if on == On::End && !review {
            return false;
        }
        match self {
            Self::Refuse | Self::Answer => on != On::End && (gate || at == At::Early),
            Self::Ask => call && gate,
            Self::Reroute => on == On::Model && at == At::Prepare,
            Self::Again => on == On::End,
            Self::Edit => match at {
                At::Prepare => matches!(on, On::Message | On::Tool),
                _ => on != On::Message && review,
            },
            Self::Replace => call,
            Self::Break => at != At::Early,
            // It is for a turn whose work is done.
            Self::Stop(Stop::Done) => on == On::End,
            _ => true,
        }
    }
}
