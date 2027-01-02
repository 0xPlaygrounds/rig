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
    /// The agent of this session that it is where nobody is picked, once known.
    #[reflect(ignore)]
    near: Option<AgentId>,
}

/// Finds whom the person talks to in this session where nobody of another one is
/// picked, before anything of a frame needs it: the agent that the node of this machine
/// has as picked, if it is one of this session. Else the one of a session from when it
/// was always the agent "orchestrator". Else the first ordinary agent. It is never the one
/// on the screen, which may be watched without talking to it.
pub fn add_near(app: &mut App) {
    if !app.world().contains_resource::<Kept>() {
        app.init_resource::<Companion>()
            .init_resource::<Kept>()
            .add_systems(First, find_near);
    }
}

/// What the node had as picked, and when that was written.
#[derive(Resource, Default)]
struct Kept(Option<(std::time::SystemTime, Option<AgentId>)>);

/// The agent of this session in the file of the node's pick.
fn kept(world: &mut World) -> Option<AgentId> {
    let home = world.get_resource::<RigHome>()?.0.node().join("pick");
    let written = std::fs::metadata(&home).and_then(|it| it.modified()).ok()?;
    if let Some((when, agent)) = &world.resource::<Kept>().0
        && *when == written
    {
        return agent.clone();
    }
    let own = world.get_resource::<SessionPaths>().and_then(|it| it.id());
    let own = own.map(|id| id.to_string());
    let pick: Option<serde_json::Value> =
        (std::fs::read(home).ok()).and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let target = pick.as_ref().and_then(|pick| pick.get("target"));
    let part = |name: &str| target?.get(name)?.as_str();
    let here = part("node") == Some("local") && own.is_some() && part("session") == own.as_deref();
    let agent = part("agent").filter(|_| here);
    let agent = agent.map(|id| AgentId(id.to_owned()));
    world.resource_mut::<Kept>().0 = Some((written, agent.clone()));
    agent
}

fn find_near(world: &mut World) {
    let picked = kept(world);
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let before = AgentId("orchestrator".to_owned());
    let mut known = [picked, Some(before)].into_iter().flatten();
    let known = known.find_map(|id| id.find_in(agents.iter(world)));
    let near = known.or_else(|| crate::roster::first_ordinary(world));
    let near = near.and_then(|agent| world.get::<AgentId>(agent).cloned());
    let mut companion = world.resource_mut::<Companion>();
    if companion.near != near {
        // The first time nobody turned to anybody.
        let turns = companion.near.is_some() && companion.partner.is_none();
        companion.changes += u64::from(turns);
        companion.near = near;
    }
}

impl Companion {
    /// The agent of this session that it is, where they picked none of another.
    pub fn near<'a>(
        &self,
        agents: impl IntoIterator<Item = (Entity, &'a AgentId)>,
    ) -> Option<Entity> {
        self.near.as_ref()?.find_in(agents)
    }

    /// Whether `agent` is the near one.
    pub fn is_near(&self, agent: &AgentId) -> bool {
        self.near.as_ref() == Some(agent)
    }

    /// Whether the person turned to nobody else since `other`.
    pub fn is_still(&self, other: &Self) -> bool {
        self.changes == other.changes && self.partner == other.partner
    }

    /// The agent they picked. None is the near one.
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

#[cfg(test)]
mod tests;
