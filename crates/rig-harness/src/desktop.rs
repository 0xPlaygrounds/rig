//! What a desktop plugin and a voice front share, neither knowing the other:
//! the agent one speaks to for the other, and what the overlay shows of the
//! voice.

use bevy_ecs::prelude::*;

/// The command that gives the user's desktop operator work: `/operate <task>`.
/// `/desktop` is the hidden desktops' own.
pub const OPERATE: &str = "operate";

/// On the agent that works on the user's desktop. `/operate <task>` gives it
/// work. It has no number: the user speaks of the desktop, not of an agent.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DesktopOperator;

/// What the voice front hears and plays now.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Voice {
    /// Whether the microphone is open to a live model.
    pub open: bool,
    /// How loud the person is, in steps from 0 to [`LOUDEST`].
    pub level: u8,
}

/// The highest [`Voice::level`].
pub const LOUDEST: u8 = 6;

/// Something said aloud, whole.
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub struct Spoken {
    /// Whether the person said it, or the voice did.
    pub by_person: bool,
    /// The words.
    pub text: String,
}

/// What the person asks of the voice front from outside it.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceAsk {
    /// Open the microphone, or close it.
    Toggle,
    /// Stop talking.
    Hush,
}
