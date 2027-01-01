//! Whom the person talks to through the fox and the voice: agent 33, or an
//! agent they picked, on any of their machines.
//!
//! The fox and the voice spawn [`Words`] for a picked agent. Whatever reaches
//! that agent sends them and keeps the [`Reply`] beside them up to date.
//!
//! ```
//! use rig_harness::companion::{Companion, Partner, Reply, Words};
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.init_resource::<Companion>();
//! let mut companion = app.world_mut().resource_mut::<Companion>();
//! assert_eq!(companion.words("hello"), None, "agent 33");
//! companion.pick(Some(Partner::default()));
//! let words: Option<Words> = companion.words("hello");
//! let words = app.world_mut().spawn(words.unwrap()).id();
//! assert_eq!(app.world().get::<Reply>(words), Some(&Reply::Waiting));
//! ```

use crate::prelude::*;

/// An agent the person picked.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
pub struct Partner {
    /// What its machine is known by here, its session there, and its own id. A
    /// machine that is paired again is known by something else.
    pub node: String,
    pub session: String,
    pub agent: String,
    /// What the person calls it, with its machine.
    pub name: String,
}

/// Whom the person talks to. None is agent 33 of this session. Saved with the
/// session by the plugin that reaches other machines: after a restart nothing
/// said to the picked agent may go to 33.
///
/// A copy says whom something was begun for, such as a recording.
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Resource, Saved, Default)]
pub struct Companion {
    partner: Option<Partner>,
    /// How often that changed since the start, so that an agent which is picked
    /// again is told from before.
    #[reflect(ignore)]
    changes: u64,
}

impl Companion {
    /// The agent they picked. None is 33.
    pub fn partner(&self) -> Option<&Partner> {
        self.partner.as_ref()
    }

    /// Whether nobody else is picked.
    pub fn is_33(&self) -> bool {
        self.partner.is_none()
    }

    /// Turns to `partner`, or to 33.
    pub fn pick(&mut self, partner: Option<Partner>) {
        if self.partner != partner {
            self.partner = partner;
            self.changes += 1;
        }
    }

    /// `text` as said to the picked agent. None if that is 33.
    pub fn words(&self, text: impl Into<String>) -> Option<Words> {
        Some(Words {
            to: self.partner.clone()?,
            text: text.into(),
            changes: self.changes,
        })
    }

    /// Whether `words` were begun since the person last turned to the agent that
    /// is picked.
    pub fn has_begun(&self, words: &Words) -> bool {
        self.changes == words.changes && self.partner.as_ref() == Some(&words.to)
    }
}

/// What the person said or wrote to a picked agent, from [`Companion::words`].
/// They are for `to`, whoever is picked by now.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
#[require(Reply)]
pub struct Words {
    pub to: Partner,
    pub text: String,
    changes: u64,
}

/// What came of [`Words`]. Nothing more comes of them once another agent is
/// picked, but that they may not have arrived.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub enum Reply {
    #[default]
    Waiting,
    /// Nothing yet, for longer than usual, and why. It goes on.
    Delayed(String),
    /// The answer so far. It only grows.
    Saying(String),
    /// The whole answer.
    Said(String),
    /// There is no answer, and why, for the person to read.
    Failed(String),
}

impl Reply {
    /// Whether nothing more comes.
    pub fn is_over(&self) -> bool {
        matches!(self, Self::Said(_) | Self::Failed(_))
    }
}
