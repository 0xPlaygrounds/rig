//! Choices for the user that any front shows and answers: a plugin's
//! [`Picker`], a filterable list on an entity of the plugin's. Inserting a
//! new `Picker` replaces what it shows, and despawning it closes it. A
//! front that shows pickers (`Query<(Entity, &Picker)>`) triggers [`Pick`]
//! on the one the user picked from, or closed: the harness then runs the
//! item's command, for the picker's agent or else the agent the user is
//! looking at ([`ShownAgent`]), triggers [`Picked`] on
//! it, and despawns it. A refused command shows why and puts nothing in
//! the input ([`run_chosen`]). A picker may take several items
//! ([`Picker::multiple`]): the harness runs each one's command in list
//! order. A [`Chosen`] holds the items picked and the text typed, either
//! or both. A front answers an open [`Ask`] the same way: a `Pick` on it
//! decides the answer, a question's choices with the note typed on them.
//! In a run whose front shows no pickers
//! ([`Front::shows_pickers`](crate::host::cli::Front::shows_pickers)), such
//! as `-p`, the harness closes each picker a command opens at once, with an
//! error notice that says what to type instead, which refuses the command,
//! unless a plugin shows pickers itself ([`ShowsPickers`]).
//!
//! ```no_run
//! use rig_harness::pick::{Chosen, Picked, Picker};
//! use rig_harness::prelude::*;
//!
//! /// Asks which branch to check out, or a new one's name.
//! fn pick_branch(mut commands: Commands) {
//!     let picker = Picker::new("Branch").item("main", "").item("dev", "").free_text();
//!     commands.spawn(picker).observe(|picked: On<Picked>, mut notices: MessageWriter<Notice>| {
//!         let Some(chosen) = &picked.chosen else {
//!             return;
//!         };
//!         let branch = match (chosen.items.first(), &chosen.text) {
//!             (Some(0), _) => "main".to_owned(),
//!             (Some(_), _) => "dev".to_owned(),
//!             (None, Some(name)) => name.clone(),
//!             (None, None) => return,
//!         };
//!         notices.write(Notice::info(None, format!("checking out {branch}")));
//!     });
//! }
//! ```

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use rig_core::conversation::{Conversation, MessageId};
use rig_core::effect::Decider;
use rig_ecs::AppPluginExt;
use rig_ecs::agent::Notice;
use rig_ecs::stage::{Decision, Outcome, Settled};

use crate::ask::{Answer, Ask, Attestation, PHYSICAL_REQUIRED, requires_physical_command};
use crate::host::cli::Cli;
use crate::main_agent::{CurrentAgentPlugin, ShownAgent};
use rig_ecs::commands::{CommandRuns, run_chosen};

/// One choice of a picker: what it shows, and the command line, without
/// its `/`, that choosing it runs for the agent, such as
/// `model openai/gpt-5`; an empty one runs nothing.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Clone, Debug, Default, PartialEq)]
pub struct PickItem {
    /// What it shows.
    pub label: String,
    /// The command line it runs.
    pub command: String,
    /// What a front shows beside the label, kept whole where the label is
    /// shortened to fit, such as a session's age or why a model cannot be
    /// used.
    pub detail: Option<String>,
    /// What a front shows when the user asks for more, such as a session's
    /// full folder; a front falls back to the detail.
    pub more: Option<String>,
    /// Whether it is ticked at first, in a picker of several items.
    pub checked: bool,
    /// The position of the item it sits under, listed before it, in a
    /// picker with a tree. An item others sit under is a branch, which a
    /// front shows folded at first. In a picker of several answered with its
    /// ticks ([`Ticked`]), a branch's tick is a switch over its items:
    /// unticked, they are off whatever their own ticks, and none of their
    /// commands runs. An item picked by itself runs its command.
    pub parent: Option<usize>,
}

impl PickItem {
    /// An item showing `label` that runs `command` (empty: nothing).
    pub fn new(label: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            command: command.into(),
            ..Self::default()
        }
    }

    /// The same item, `detail` shown beside its label.
    pub fn detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }
}

/// A filterable list for the user to choose one item, or several, from, on
/// an entity of the plugin's. See [`pick`](crate::pick).
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Clone, Debug, Default, PartialEq)]
pub struct Picker {
    /// The agent an item's command runs for; `None` for the shown agent.
    pub agent: Option<Entity>,
    /// What is picked.
    pub title: String,
    /// More about it, shown above the list; may be empty.
    pub body: String,
    /// The choices.
    pub items: Vec<PickItem>,
    /// The position of the choice selected at first.
    pub selected: usize,
    /// Open every branch when the picker first appears.
    pub open_all: bool,
    /// Whether what the user types may be the answer itself
    /// ([`Chosen`]'s `text`), besides filtering the items.
    pub free_text: bool,
    /// Whether the user may tick several items.
    pub multiple: bool,
    /// Whether what the user types is a secret, such as an API key: a front
    /// hides it as it is typed. It reaches the plugin only in [`Picked`].
    pub secret: bool,
}

impl Picker {
    /// An empty picker titled `title`.
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Self::default()
        }
    }

    /// The same picker, its items' commands run for `agent`.
    pub fn for_agent(mut self, agent: Entity) -> Self {
        self.agent = Some(agent);
        self
    }

    /// The same picker, about `body`.
    pub fn body(mut self, body: impl Into<String>) -> Self {
        self.body = body.into();
        self
    }

    /// The same picker with an item showing `label` that runs `command`
    /// (empty: nothing).
    pub fn item(mut self, label: impl Into<String>, command: impl Into<String>) -> Self {
        self.items.push(PickItem::new(label, command));
        self
    }

    /// The same picker, taking several items.
    pub fn multiple(mut self) -> Self {
        self.multiple = true;
        self
    }

    /// The same picker, also answered by what the user types.
    pub fn free_text(mut self) -> Self {
        self.free_text = true;
        self
    }

    /// The same picker, answered by a secret the user types, which a front
    /// hides as it is typed.
    pub fn secret(mut self) -> Self {
        self.secret = true;
        self.free_text = true;
        self
    }
}

/// What the user chose: the items or choices picked and the text typed,
/// either or both, such as a question's choice with a note on it.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Clone, Debug, Default, PartialEq)]
pub struct Chosen {
    /// The positions of the [`Picker`]'s items, or the [`Ask`]'s choices,
    /// picked: one, or any number for one that takes several; none for an
    /// answer only typed.
    pub items: Vec<usize>,
    /// What the user typed, where free text is taken: alone, or a note on
    /// the items.
    pub text: Option<String>,
}

impl Chosen {
    /// The item, or choice, at `index`.
    pub fn item(index: usize) -> Self {
        Self::items([index])
    }

    /// The items, or choices, at `indices`.
    pub fn items(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            items: indices.into_iter().collect(),
            text: None,
        }
    }

    /// What the user typed, `text`.
    pub fn text(text: impl Into<String>) -> Self {
        Self::default().with_text(text)
    }

    /// The same choice, with `text` typed as its note.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }

    /// The positions chosen, in list order, each once.
    fn positions(&self) -> Vec<usize> {
        let mut positions = self.items.clone();
        positions.sort_unstable();
        positions.dedup();
        positions
    }
}

/// The position of the item a front highlights in a [`Picker`], set by the
/// front on the picker's entity as the highlight moves, so a plugin can
/// preview that item ([`PickPreview`]).
#[derive(Component, Reflect, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Clone, Debug, Default, PartialEq)]
pub struct Highlighted(pub usize);

/// How a tick box shows an item of a tree, or an item its own tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickBox {
    /// Ticked, and every item under it on.
    On,
    /// Some items under it on, some off.
    Mixed,
    /// Unticked, or every item under it off.
    Off,
}

impl TickBox {
    /// How the item at `index` shows with `ticked`, among items each under
    /// the one `parents` gives ([`PickItem::parent`]), which is listed
    /// before it: an item its tick; a branch unticked is off, else as the
    /// items under it are, each on while it and the branches between are
    /// ticked.
    pub fn of(parents: &[Option<usize>], index: usize, ticked: &[usize]) -> Self {
        let on = |index: usize| ticked.contains(&index);
        if !on(index) {
            return Self::Off;
        }
        let parent = |item: usize| parents.get(item).copied().flatten().filter(|up| *up < item);
        let branches = |item: usize| std::iter::successors(parent(item), move |up| parent(*up));
        let is_branch = |item: usize| (0..parents.len()).any(|other| parent(other) == Some(item));
        let items: Vec<bool> = (0..parents.len())
            .filter(|item| branches(*item).any(|branch| branch == index))
            .filter(|item| !is_branch(*item))
            .map(|item| on(item) && branches(item).take_while(|up| *up != index).all(on))
            .collect();
        match (items.iter().all(|on| *on), items.iter().any(|on| *on)) {
            (true, _) => Self::On,
            (false, true) => Self::Mixed,
            (false, false) => Self::Off,
        }
    }
}

/// The positions of the items ticked in a [`Picker`] of several, in list
/// order, branches among them ([`PickItem::parent`]), set by the front on
/// the picker's entity as the user ticks, so a plugin can show what changed
/// before the picker closes.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Clone, Debug, Default, PartialEq)]
pub struct Ticked(pub Vec<usize>);

/// What a front shows beside a [`Picker`] of the plugin's, previewing the
/// highlighted item ([`Highlighted`]): text, or a conversation drawn as a
/// transcript, scrolled to entry `at` when given. Any plugin sets it on its
/// picker and replaces it as the highlight moves.
#[derive(Component, Clone, Debug, PartialEq)]
pub enum PickPreview {
    /// Plain text.
    Text(String),
    /// A conversation, such as a saved session's line.
    Conversation {
        conversation: Conversation,
        /// The entry to show first; the end with `None`.
        at: Option<MessageId>,
    },
}

/// A front triggers it on a [`Picker`] or an open [`Ask`] when the user
/// picks, or with `None` closes it, with [`Pick::person`]; a plugin that
/// answers a question itself names itself, with [`Pick::plugin`]. The harness
/// carries out the choice, and the question's record names who answered it.
/// Only [`PhysicalFront::pick`](crate::ask::PhysicalFront::pick) makes one
/// that attests the person's own hands; a clone of it does not.
#[derive(EntityEvent, Reflect, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct Pick {
    /// The picker or question.
    pub entity: Entity,
    /// What was chosen, or `None` when it was closed.
    pub chosen: Option<Chosen>,
    /// Who picked: [`Decider::Person`] from a front, else a plugin by name.
    /// Reflection leaves it out and reads it as a person.
    #[reflect(ignore, default = "person")]
    pub by: Decider,
    /// That the person picked on a surface they touch.
    #[reflect(ignore)]
    attestation: Option<Attestation>,
}

impl Clone for Pick {
    fn clone(&self) -> Self {
        Self {
            entity: self.entity,
            chosen: self.chosen.clone(),
            by: self.by.clone(),
            attestation: None,
        }
    }
}

/// [`Decider::Person`], for reflection.
fn person() -> Decider {
    Decider::Person
}

impl Pick {
    /// What the user chose on `entity` through a front.
    pub fn person(entity: Entity, chosen: Option<Chosen>) -> Self {
        Self {
            entity,
            chosen,
            by: Decider::Person,
            attestation: None,
        }
    }

    /// What the plugin `by` chose on `entity` itself.
    pub fn plugin(entity: Entity, chosen: Option<Chosen>, by: impl Into<String>) -> Self {
        Self {
            by: Decider::plugin(by.into()),
            ..Self::person(entity, chosen)
        }
    }

    /// What the person chose on `entity`, as `attestation` says.
    pub(crate) fn attested(
        entity: Entity,
        chosen: Option<Chosen>,
        attestation: Attestation,
    ) -> Self {
        Self {
            attestation: Some(attestation),
            ..Self::person(entity, chosen)
        }
    }

    /// Whether the person picked on `entity` with their own hands.
    fn is_attested(&self) -> bool {
        (self.attestation.as_ref()).is_some_and(|proof| proof.verifies(self.entity))
    }
}

/// Triggered on a [`Picker`]'s entity when the user picked, or with `None`
/// closed it, after its item's command was asked for and before it is
/// despawned.
#[derive(EntityEvent, Reflect, Clone, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct Picked {
    /// The picker.
    pub entity: Entity,
    /// What was chosen, or `None` when the picker was closed.
    pub chosen: Option<Chosen>,
}

/// Carries out [`Pick`]s.
pub struct PickPlugin;

impl Plugin for PickPlugin {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(CurrentAgentPlugin);
        app.add_observer(pick).add_observer(refuse_unshown);
    }
}

/// How many of a picker's commands a refusal lists.
const PICKS: usize = 10;

/// While any entity has it, something besides the run's front shows and
/// answers pickers, such as a client attached to the session: no picker is
/// refused.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ShowsPickers;

/// Closes a picker a command opened that nothing shows, saying what to do
/// instead in an error notice about its agent, which refuses the command.
/// A picker a plugin opens by itself is left to it.
fn refuse_unshown(
    added: On<Add<Picker>>,
    pickers: Query<&Picker>,
    (cli, command): (Option<Res<Cli>>, Option<Res<CommandRuns>>),
    shows: Query<(), With<ShowsPickers>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let front = cli.as_deref().and_then(Cli::chosen);
    let shown = front.is_none_or(|front| front.pickers) || !shows.is_empty() || command.is_none();
    if let (false, Ok(picker)) = (shown, pickers.get(added.entity)) {
        notices.write(Notice::error(picker.agent, unshown(picker)));
        commands.trigger(Pick::person(added.entity, None));
    }
}

/// What to do instead of picking from `picker` where no front shows it:
/// type a secret, such as an API key, in rig at a terminal, which hides it;
/// else type one of the commands of its items, or the command with what
/// to pick.
fn unshown(picker: &Picker) -> String {
    let title = &picker.title;
    if picker.secret {
        return format!(
            "{title}: rig cannot hide what you type here. Type it in `rig` in a terminal, with \
             this agent's RIG_HOME; a running session does not read what is saved meanwhile."
        );
    }
    let mut commands = picker.items.iter().filter(|item| !item.command.is_empty());
    let shown: Vec<_> = commands
        .by_ref()
        .take(PICKS)
        .map(|item| item.command.as_str())
        .collect();
    if shown.is_empty() {
        return format!(
            "{title}: rig cannot show a list to pick from here; give the command what to pick, \
             or use `rig` in a terminal."
        );
    }
    let more = if commands.next().is_some() {
        ", …"
    } else {
        ""
    };
    format!(
        "{title}: rig cannot show a list to pick from here; type one of: /{}{more}",
        shown.join(", /")
    )
}

/// Runs the chosen items' commands, in list order, for the picker's agent,
/// else the one shown, but not those an unticked branch switches off
/// ([`PickItem::parent`]), and triggers [`Picked`] with every item chosen
/// before despawning the picker; answers a question, a closed one refused.
/// A command only the person may run is left out of a pick nobody attested.
fn pick(
    pick: On<Pick>,
    pickers: Query<(&Picker, Option<&Ticked>)>,
    mut asks: Query<(&Ask, &mut Decision), (Without<Outcome>, Without<Settled>)>,
    shown: Res<ShownAgent>,
    mut commands: Commands,
) {
    let entity = pick.entity;
    let chosen = pick.chosen.as_ref();
    if let Ok((picker, ticked)) = pickers.get(entity) {
        let items = chosen.map(Chosen::positions).unwrap_or_default();
        let from_ticks = picker.multiple && ticked.is_some_and(|ticked| ticked.0 == items);
        // Bounded, so a parent that loops ends.
        let switched_on = |item: &PickItem| {
            !from_ticks
                || std::iter::successors(item.parent, |branch| picker.items.get(*branch)?.parent)
                    .take(picker.items.len())
                    .all(|branch| items.binary_search(&branch).is_ok())
        };
        let items = (items.iter())
            .filter_map(|index| picker.items.get(*index))
            .filter(|item| switched_on(item));
        if let Some(agent) = picker.agent.or(shown.0) {
            let attested = pick.is_attested();
            for item in items.filter(|item| !item.command.is_empty()) {
                let line = item.command.clone();
                commands.queue(move |world: &mut World| {
                    if attested || !requires_physical_command(world, &line) {
                        run_chosen(agent, line).apply(world);
                        return;
                    }
                    let why = format!("/{line} needs the person's own hands: {PHYSICAL_REQUIRED}");
                    world.write_message(Notice::error(agent, why));
                });
            }
        }
        commands.trigger(Picked {
            entity,
            chosen: pick.chosen.clone(),
        });
        commands.entity(entity).try_despawn();
        return;
    }
    let Ok((ask, mut decision)) = asks.get_mut(entity) else {
        return;
    };
    let outcome = match chosen {
        Some(chosen) => {
            let choices = chosen
                .positions()
                .into_iter()
                .map(|index| Some(ask.choices.get(index)?.id.clone()))
                .collect::<Option<Vec<_>>>();
            let Some(choices) = choices else { return };
            let answer = Answer {
                choices,
                text: chosen.text.clone(),
            };
            if ask.check(&answer).is_err() {
                return;
            }
            answer.outcome()
        }
        None => Outcome::refused("The user closed the question."),
    };
    if decision.is_decided() {
        return;
    }
    // Only with the decision it proves: an earlier one stays unproven.
    if let Some(proof) = pick.attestation.as_ref().filter(|_| pick.is_attested()) {
        commands.entity(entity).try_insert(proof.again());
    }
    decision.decide(pick.by.clone(), outcome);
}

#[cfg(test)]
mod tests;
