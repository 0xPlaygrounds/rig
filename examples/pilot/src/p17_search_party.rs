//! Search party: `search_party` sends a searcher to each of several places.
//! They work on beyond the turn, and what each `report`s reaches the agent
//! with its next request, without leaving a call it runs behind. `redirect` gives one new instructions, `call_off` ends one. The
//! user's stop ends them all, and after a restart none goes on by itself.
//! `[search_party] model` is their model, else they have the agent's.

use bevy_ecs::system::SystemParam;
use rig_ecs::StartupSystems;
use rig_ecs::turn::BackgroundWork;
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

const NAME: &str = "search_party";
const REPORT: &str = "report";
const PROMPT: &str = "You are one of several searchers, each in a place of its own. You can read \
    but not change anything. Call `report` with each thing you find as soon as you find it. Your \
    last answer is a report too: end with what else there is to say.";

/// The most places of a call.
const PLACES: usize = 5;

/// `[search_party]` in `settings.toml`.
#[derive(Resource, Deserialize, Clone, Default)]
#[serde(default, deny_unknown_fields)]
struct PartySettings {
    /// The searchers' model, as `vendor/model`.
    model: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct SearchParty {
    /// What to look for, in full: a searcher knows nothing else.
    question: String,
    /// Where to look, one searcher each, at most 5.
    places: Vec<String>,
}

#[derive(Deserialize, JsonSchema)]
struct Report {
    /// What you found, and where.
    text: String,
}

#[derive(Deserialize, JsonSchema)]
struct Redirect {
    /// The searcher's name.
    name: String,
    /// What it should do now. It keeps what it knows.
    text: String,
}

#[derive(Deserialize, JsonSchema)]
struct CallOff {
    /// The searcher's name.
    name: String,
}

/// On a searcher, whose parent is the agent that sent it.
#[derive(Component, Reflect, Clone, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
struct Searcher {
    name: String,
    /// Whether its last word is still to come.
    working: bool,
    /// What it said that its agent has not taken in yet. The kernel saves a
    /// message only from then on, and another plugin may hold it before.
    unread: Vec<String>,
}

/// On a message to an agent: the searcher that said this.
#[derive(Component)]
struct FromSearcher(Entity, String);

/// Adds the tools of a search party.
#[derive(Default)]
pub struct SearchPartyPlugin;

impl Plugin for SearchPartyPlugin {
    fn build(&self, app: &mut App) {
        // They touch no file, so they wait for no other call of their reply.
        let options = || ToolOptions {
            footprint: Some(Touches::Writes(Scope::Paths(Vec::new()))),
        };
        app.add_setting::<PartySettings>(NAME)
            .register_type::<Searcher>()
            .add_open_tool(
                NAME,
                "Send searchers to look in several places at once, one each. They work while \
                 you go on or end your turn, and each reports to you as it finds something.",
                options(),
                send,
            )
            .add_open_tool(
                "redirect",
                "Give a searcher new instructions, also one that is done.",
                options(),
                redirect,
            )
            .add_open_tool(
                "call_off",
                "End a searcher's work. What it reported stays.",
                options(),
                call_off,
            )
            .add_open_tool(
                REPORT,
                "Tell the agent that sent you what you found, and go on searching.",
                options(),
                report,
            )
            .add_systems(Startup, interrupted.before(StartupSystems::Reconcile))
            .add_systems(AgentPass, hide_report.in_set(PrepareSystems::Edit))
            .add_observer(taken_in)
            .add_observer(ended)
            .add_observer(stopped);
    }
}

/// The searchers, and what is said to and about them.
#[derive(SystemParam)]
struct Party<'w, 's> {
    searchers: Query<
        'w,
        's,
        (
            Entity,
            &'static mut Searcher,
            &'static SpawnedBy,
            &'static AgentId,
        ),
    >,
    decisions: Query<'w, 's, &'static mut Decision>,
    commands: Commands<'w, 's>,
}

impl Party<'_, '_> {
    fn answer(&mut self, call: Entity, result: Result<String, String>) {
        let result = match result {
            Ok(said) => ToolResult::success(said.into()),
            Err(why) => ToolResult::failed(ToolExecutionError::other(why)),
        };
        if let Ok(mut decision) = self.decisions.get_mut(call) {
            decision.decide(Decider::plugin(NAME), result);
        }
    }

    /// The names of the searchers of `agent`.
    fn names(&self, agent: Entity) -> Vec<String> {
        let own = self.searchers.iter().filter(|it| it.2.parent() == agent);
        own.map(|(_, searcher, ..)| searcher.name.clone()).collect()
    }

    /// The searcher `name` of `agent`, or what to answer when there is none.
    fn find(&mut self, agent: Entity, name: &str) -> Result<(Entity, Mut<'_, Searcher>), String> {
        let names = self.names(agent).join(", ");
        let mut all = self.searchers.iter_mut();
        let found = all.find(|it| it.2.parent() == agent && it.1.name == name);
        found
            .map(|(entity, searcher, ..)| (entity, searcher))
            .ok_or_else(|| format!("No searcher is called `{name}`. There are: {names}."))
    }

    /// Tells the agent of `searcher` something under the searcher's name.
    fn tell(&mut self, searcher: Entity, text: impl Into<String>, mode: DeliveryMode) {
        if let Ok((_, mut state, parent, id)) = self.searchers.get_mut(searcher) {
            let text = text.into();
            state.unread.push(text.clone());
            let message = Incoming::new(text.as_str(), mode).with_author(author(id, &state));
            let to = ForAgent(parent.parent());
            let from = FromSearcher(searcher, text);
            self.commands.spawn((message, to, from));
        }
    }
}

/// A searcher as the author of what it says.
fn author(id: &AgentId, searcher: &Searcher) -> Author {
    Author::agent(id.0.as_str(), None).titled(searcher.name.as_str())
}

/// Sends a searcher to each place.
fn send(
    called: On<ToolCalled<SearchParty>>,
    agents: Query<&ToolAccess>,
    tools: Query<(&ToolDef, &Footprint)>,
    settings: Res<PartySettings>,
    mut spawner: Spawner,
    mut party: Party,
) {
    let SearchParty { question, places } = &called.args;
    if places.is_empty() || places.len() > PLACES {
        let why = format!("Give 1 to {PLACES} places, not {}.", places.len());
        party.answer(called.call, Err(why));
        return;
    }
    let access = agents.get(called.agent).cloned().unwrap_or_default();
    let names = tools.iter().filter_map(|(tool, touches)| {
        let name = tool.0.name.as_str();
        let reads = touches.0.reads_only() && access.keeps(name);
        (reads || name == REPORT).then(|| name.to_owned())
    });
    let names: Vec<_> = names.collect();
    let mut taken = party.names(called.agent);
    let mut sent = Vec::new();
    for place in places {
        let numbered = (2..).map(|nth| format!("{place} {nth}"));
        let mut free = std::iter::once(place.clone()).chain(numbered);
        let name = free.find(|name| !taken.contains(name)).unwrap_or_default();
        let spec = AgentSpec {
            name: name.clone(),
            model: settings.model.clone(),
            tools: Some(names.clone()),
            system_prompt: Some(PROMPT.to_owned()),
            under: Some(called.effect),
            ..AgentSpec::default()
        };
        let mut searcher = match spawner.spawn(Origin::ChildOf(called.agent), spec) {
            Ok(searcher) => searcher,
            Err(why) => {
                party.answer(called.call, Err(why.to_string()));
                return;
            }
        };
        let working = true;
        taken.push(name.clone());
        sent.push(name.clone());
        let unread = Vec::new();
        searcher.insert(Searcher {
            name,
            working,
            unread,
        });
        let ask = format!("{question}\n\nLook in: {place}");
        let ask = Deliver::new(searcher.id(), ask, DeliveryMode::Steer);
        let author = Author::agent(called.agent_id.0.as_str(), None);
        searcher.commands().trigger(ask.with_author(author));
    }
    let said = format!("Searching: {}. They report to you.", sent.join(", "));
    party.answer(called.call, Ok(said));
}

/// Passes a find on.
fn report(called: On<ToolCalled<Report>>, mut party: Party) {
    let result = match party.searchers.contains(called.agent) {
        true => Ok("Reported. Go on.".to_owned()),
        false => Err("Only a searcher reports.".to_owned()),
    };
    party.tell(
        called.agent,
        called.args.text.as_str(),
        DeliveryMode::AfterCalls,
    );
    party.answer(called.call, result);
}

/// Sends a searcher on with new instructions.
fn redirect(called: On<ToolCalled<Redirect>>, mut party: Party) {
    let Redirect { name, text } = &called.args;
    let found = party.find(called.agent, name).map(|(entity, mut it)| {
        it.working = true;
        entity
    });
    let result = found.map(|searcher| {
        let text = format!("Go on with your search, now with this: {text}");
        let author = Author::agent(called.agent_id.0.as_str(), None);
        let message = Deliver::new(searcher, text, DeliveryMode::Steer).with_author(author);
        party.commands.trigger(message);
        format!("{name} reads it with its next request.")
    });
    party.answer(called.call, result);
}

/// Ends a searcher's work.
fn call_off(called: On<ToolCalled<CallOff>>, mut party: Party) {
    let name = &called.args.name;
    let found = party.find(called.agent, name).map(|(entity, mut it)| {
        let worked = std::mem::replace(&mut it.working, false);
        (entity, worked)
    });
    let result = found.map(|(searcher, worked)| {
        if !worked {
            return format!("{name} was not working any more.");
        }
        let stop = StopTurn::plugin(searcher, NAME, "the agent called it off");
        party.commands.trigger(stop);
        format!("{name} is called off.")
    });
    party.answer(called.call, result);
}

/// Offers `report` to searchers alone. The others must keep it all the same,
/// as no agent has a tool that its parent has not.
fn hide_report(
    mut requests: Query<(&mut ModelRequest, &ForAgent), Added<Admitted>>,
    searchers: Query<(), With<Searcher>>,
) {
    for (mut request, &ForAgent(agent)) in &mut requests {
        if !searchers.contains(agent) {
            let tools = &mut request.request_mut().tools;
            tools.retain(|tool| tool.name.as_str() != REPORT);
        }
    }
}

/// Forgets what the agent has taken in, or another plugin took over.
fn taken_in(
    message: On<Add<(Started, Settled)>>,
    messages: Query<&FromSearcher>,
    mut searchers: Query<&mut Searcher>,
) {
    if let Ok(FromSearcher(searcher, text)) = messages.get(message.entity)
        && let Ok(mut searcher) = searchers.get_mut(*searcher)
        && let Some(at) = searcher.unread.iter().position(|it| it == text)
    {
        searcher.unread.remove(at);
    }
}

/// Tells the agent how a searcher's work ended, unless a call it left
/// running still owes it a result, which starts another turn.
fn ended(
    settled: On<Add<Settled>>,
    turns: Query<(&ForAgent, &TurnOutcome)>,
    background: BackgroundWork,
    mut party: Party,
) {
    let Ok((&ForAgent(agent), outcome)) = turns.get(settled.entity) else {
        return;
    };
    let mut text = match outcome {
        TurnOutcome::Answered(_) if background.awaiting(agent) => return,
        TurnOutcome::Answered(message::Message::Assistant(reply)) => {
            format!("Done. {}", reply.text())
        }
        TurnOutcome::Answered(_) => "Done.".to_owned(),
        TurnOutcome::Failed(why) => format!("Failed: {why}"),
        TurnOutcome::Stopped(stop) if stop.alone() => format!("Stopped: {}.", stop.cause()),
        // A stop that reaches the agent says so itself.
        TurnOutcome::Stopped(_) => return,
    };
    let Ok((_, mut searcher, parent, _)) = party.searchers.get_mut(agent) else {
        return;
    };
    if !std::mem::replace(&mut searcher.working, false) {
        return;
    }
    let parent = parent.parent();
    let mut party_of = party.searchers.iter().filter(|it| it.2.parent() == parent);
    if !party_of.any(|(_, searcher, ..)| searcher.working) {
        text.push_str("\n\nNo searcher is working any more.");
    }
    party.tell(agent, text, DeliveryMode::AfterCalls);
}

/// Has a stopped agent read what its searchers said without waking it, and
/// tells the agent of a stopped searcher.
fn stopped(
    stop: On<StopReached>,
    mut unread: Query<(&mut Incoming, &ForAgent), (With<FromSearcher>, Without<Outcome>)>,
    mut idle: Query<&mut Conversation, Without<ActiveTurn>>,
    mut party: Party,
) {
    let agent = stop.event_target();
    for (mut message, _) in unread.iter_mut().filter(|(_, to)| to.0 == agent) {
        message.mode = DeliveryMode::Inform;
    }
    let Ok((_, mut searcher, parent, id)) = party.searchers.get_mut(agent) else {
        return;
    };
    if !std::mem::replace(&mut searcher.working, false) {
        return;
    }
    let text = format!("Stopped: {}.", stop.cause());
    // Written down at once where it can be: a plugin that keeps messages
    // until a stop would keep this one until the next.
    if let Ok(mut conversation) = idle.get_mut(parent.parent()) {
        let author = author(id, &searcher);
        let text = format!("{}\n{text}", author.header().unwrap_or_default());
        conversation.push(Entry::new(message::Message::user(text)).by(author));
        conversation.halt(Halt::Kept);
    } else {
        party.tell(agent, text, DeliveryMode::Inform);
    }
}

/// Tells each agent what it had not read, and which of its searchers a
/// restart interrupted.
fn interrupted(mut party: Party) {
    let mut said = Vec::new();
    for (entity, mut searcher, ..) in &mut party.searchers {
        let name = Name::new(searcher.name.clone());
        party.commands.entity(entity).insert(name);
        let unread = std::mem::take(&mut searcher.unread);
        said.extend(unread.into_iter().map(|text| (entity, text)));
        if std::mem::replace(&mut searcher.working, false) {
            let text = "Interrupted by a restart. `redirect` lets it go on.";
            said.push((entity, text.to_owned()));
        }
    }
    for (searcher, text) in said {
        party.tell(searcher, text, DeliveryMode::Inform);
    }
}

#[cfg(test)]
mod tests;
