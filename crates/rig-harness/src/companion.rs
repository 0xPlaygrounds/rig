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
//! assert_eq!(app.world().resource::<Companion>().0, None, "agent 33");
//! let (to, text) = (Partner::default(), "hello".to_owned());
//! let words = app.world_mut().spawn(Words { to, text }).id();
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
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Resource, Saved, Default)]
pub struct Companion(pub Option<Partner>);

impl Companion {
    /// Whether nobody else is picked.
    pub fn is_33(&self) -> bool {
        self.0.is_none()
    }
}

/// What the person said or wrote to a picked agent. They are for `to`, whoever
/// is picked by now.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
#[require(Reply)]
pub struct Words {
    pub to: Partner,
    pub text: String,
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
