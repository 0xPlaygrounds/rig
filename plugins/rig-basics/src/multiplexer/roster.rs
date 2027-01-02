//! Session numbers name roots, not entities. Only the view selects one.

pub use crate::multiplexer::selected;
use crate::multiplexer::{self, root, roots};
use rig_harness::prelude::*;
use rig_harness::roster::RosterPlugin;
pub(crate) use rig_harness::roster::Seats;

use crate::orchestrator::tools::{head, question, tail};

/// The last successful voice dispatch, even if that agent has since closed.
/// Historical label only; never a routing default.
#[derive(Resource, Reflect)]
#[reflect(Resource, Saved)]
// Sessions saved before the roster moved here hold it by this name.
#[type_path = "rig_voice::roster"]
pub struct LastSent(pub String);

pub fn install(app: &mut App) {
    app.ensure_plugin(RosterPlugin)
        .ensure_plugin(rig_harness::activity::ActivityPlugin)
        .register_type::<LastSent>()
        .register_type::<LastQuestion>()
        .init_resource::<LastQuestion>()
        .add_observer(number_question)
        .init_resource::<ProjectRoot>()
        .add_systems(PostStartup, restore_titles)
        .add_command(
            "agent",
            "List agents, show a number, or put one first with /agent first NUMBER or off",
            change,
        );
}

fn restore_titles(world: &mut World) {
    // Name itself is not saved. Restore root titles even when the optional
    // subagents plugin (which normally does this) is absent.
    let mut titles =
        world.query_filtered::<(&AgentTitle, &mut Name), (With<Agent>, Without<SpawnedBy>)>();
    for (title, mut name) in titles.iter_mut(world) {
        if name.as_str() == "agent" {
            *name = Name::new(title.0.clone());
        }
    }
}

pub fn label(world: &World, agent: Entity) -> Option<String> {
    let number = multiplexer::number(world, agent)?;
    let name = world.get::<Name>(agent)?;
    Some(format!("agent {number} ({name})"))
}

/// `agent` as news and answers name it, a sub-agent with the agent it is under.
pub fn who(world: &World, agent: Entity) -> String {
    if let Some(label) = label(world, agent) {
        return label;
    }
    let name = world.get::<Name>(agent).map_or("agent", Name::as_str);
    match root(world, agent).and_then(|top| label(world, top)) {
        Some(top) => format!("sub-agent {name} of {top}"),
        None => name.to_owned(),
    }
}

/// `text` with its first letter a capital.
pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|c| c.to_ascii_uppercase());
    first.into_iter().chain(letters).collect()
}

/// The sub-agent `wanted` names below `agent`, by name or id.
pub fn sub_agent(world: &World, agent: Entity, wanted: &str) -> Result<Entity, String> {
    let below = multiplexer::tree(world, agent).into_iter().skip(1);
    let below: Vec<_> = below
        .filter_map(|agent| {
            let id = world.get::<AgentId>(agent)?;
            Some((agent, id, world.get::<Name>(agent)?.as_str()))
        })
        .collect();
    let named = |(_, id, name): &&(Entity, &AgentId, &str)| {
        id.0 == wanted || id.short() == wanted || name.eq_ignore_ascii_case(wanted)
    };
    let mut found = below.iter().filter(named);
    if let (Some((agent, ..)), None) = (found.next(), found.next()) {
        return Ok(*agent);
    }
    let all: Vec<_> = below
        .iter()
        .map(|(_, id, name)| format!("{name} (id {})", id.short()))
        .collect();
    let all = if all.is_empty() {
        "none".to_owned()
    } else {
        all.join(", ")
    };
    let who = who(world, agent);
    Err(format!(
        "No single sub-agent of {who} is `{wanted}`. Its sub-agents: {all}."
    ))
}

pub fn selection(world: &World) -> String {
    match selected(world).and_then(|agent| label(world, agent)) {
        Some(who) => format!("Selected: {who}."),
        None => "No agent selected.".into(),
    }
}

pub fn resolve(world: &mut World, number: Option<usize>) -> Result<Entity, String> {
    match number {
        Some(number) => multiplexer::resolve(world, number).ok_or_else(|| unknown(world, number)),
        None => selected(world).ok_or_else(|| format!("No agent selected.\n{}", roster(world))),
    }
}

pub fn unknown(world: &mut World, number: impl std::fmt::Display) -> String {
    format!("Unknown or closed agent {number}.\n{}", roster(world))
}

pub fn create(
    world: &mut World,
    directory: &str,
    name: &str,
    model: &str,
) -> Result<String, String> {
    let agent = multiplexer::create(world, directory, name, model)?;
    let who = label(world, agent).ok_or("The new agent is gone.")?;
    Ok(format!("Created {who}. {}", selection(world)))
}

pub fn switch(world: &mut World, number: usize) -> Result<String, String> {
    let entity = multiplexer::select(world, number).ok_or_else(|| unknown(world, number))?;
    let who = label(world, entity).ok_or("The agent is gone.")?;
    let open = questions(world);
    let state = state(world, entity, &open);
    Ok(format!("Selected: {who} — {state}."))
}

pub fn close(world: &mut World, number: usize) -> Result<String, String> {
    multiplexer::close(world, number)?;
    Ok(format!(
        "Closed agent {number}. History retained. {}",
        selection(world)
    ))
}

/// Send `text` to the top-level agent `number` without moving the view.
pub(crate) fn send(world: &mut World, number: usize, text: &str) -> Result<String, String> {
    let agent = multiplexer::resolve(world, number).ok_or_else(|| unknown(world, number))?;
    multiplexer::send(world, agent, text).map_err(|why| format!("Not sent: {why}."))?;
    let who = label(world, agent).unwrap_or_default();
    Ok(format!("Sent to {who}."))
}

/// Rename the top-level agent `number`, wherever the view is.
pub fn rename(world: &mut World, number: usize, name: &str) -> Result<String, String> {
    let agent = multiplexer::resolve(world, number).ok_or_else(|| unknown(world, number))?;
    let name =
        rig_harness::agent_title::rename(world, agent, name).map_err(|why| why.to_string())?;
    Ok(format!("Renamed agent {number} to {name}."))
}

/// Rename the agent on screen, which may be a sub-agent.
pub(crate) fn rename_shown(world: &mut World, name: &str) -> Result<String, String> {
    let shown = world.resource::<ShownAgent>().0;
    let agent = shown.ok_or("No agent is shown.")?;
    if root(world, agent) == Some(agent)
        && let Some(number) = world
            .get::<AgentId>(agent)
            .and_then(|id| world.resource::<Seats>().number(id))
    {
        return rename(world, number, name);
    }
    let name =
        rig_harness::agent_title::rename(world, agent, name).map_err(|why| why.to_string())?;
    Ok(format!("Renamed this sub-agent to {name}."))
}

/// Dispatcher effect IDs start over on reload. Numbers told to a model must not.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
#[type_path = "rig_voice::roster"]
struct LastQuestion(u64);

#[derive(Component)]
struct QuestionNumber(u64);

fn number_question(added: On<Add<Ask>>, mut last: ResMut<LastQuestion>, mut commands: Commands) {
    if let Some(number) = last.0.checked_add(1) {
        last.0 = number;
        commands
            .entity(added.entity)
            .try_insert(QuestionNumber(number));
    }
}

pub struct Question {
    pub entity: Entity,
    pub id: String,
    pub agent: Option<Entity>,
    pub root: Option<Entity>,
}

impl Question {
    pub fn who(&self, world: &World) -> String {
        match self.root.and_then(|entity| label(world, entity)) {
            Some(who) => who.replacen("agent", "Agent", 1),
            None => "Rig".into(),
        }
    }

    pub fn describe(&self, world: &World) -> String {
        let ask = world
            .get::<Ask>(self.entity)
            .map(question)
            .unwrap_or_default();
        format!("{} asks question {}: {ask}", self.who(world), self.id)
    }
}

pub fn questions(world: &mut World) -> Vec<Question> {
    let mut open = world.query_filtered::<(Entity, &QuestionNumber, &Decision, Option<&ForAgent>),
        (With<Ask>, Without<Outcome>, Without<SupersededBy>)>();
    open.iter(world)
        .filter(|(_, _, decision, _)| !decision.is_decided())
        .map(|(entity, number, _, owner)| {
            let agent = owner.map(|of| of.0);
            Question {
                entity,
                id: format!("q{}", number.0),
                agent,
                root: agent.and_then(|agent| root(world, agent)),
            }
        })
        .collect()
}

/// What `agent` is doing, or that it or one below it asks something.
pub(crate) fn state(world: &World, agent: Entity, open: &[Question]) -> String {
    let asks = |q: &Question| q.agent == Some(agent) || q.root == Some(agent);
    if open.iter().any(asks) {
        return "waiting on a question".into();
    }
    match world.get::<Activity>(agent) {
        Some(activity) if activity.is_busy() => activity.to_string(),
        // Such as a result on its way to it.
        _ if multiplexer::works(world, agent) => "working in the background".into(),
        _ => "idle".into(),
    }
}

fn describe(world: &mut World, agent: Entity, open: &[Question]) -> String {
    let who = capital(&who(world, agent));
    let selected = if selected(world) == Some(agent) {
        " [selected]"
    } else {
        ""
    };
    let dir = world
        .get::<WorkDir>(agent)
        .map_or(&world.resource::<ProjectRoot>().0, |dir| &dir.0);
    let model = world
        .get::<ModelChoice>(agent)
        .map_or("no model", |model| model.0.as_str());
    let state_here = state(world, agent, open);
    let mut lines = vec![format!(
        "{who}{selected} — {state_here} · {model} · {}",
        dir.display()
    )];
    for child in multiplexer::tree(world, agent).into_iter().skip(1) {
        let (Some(name), Some(id)) = (world.get::<Name>(child), world.get::<AgentId>(child)) else {
            continue;
        };
        let state = state(world, child, open);
        lines.push(format!("  Sub-agent {name}: {state} · id {}", id.short()));
    }
    lines.extend(
        open.iter()
            .filter(|q| q.root == Some(agent))
            .map(|q| q.describe(world)),
    );
    lines.join("\n")
}

pub fn roster(world: &mut World) -> String {
    let open = questions(world);
    let mut lines = vec!["Agents:".to_owned()];
    for (_, agent) in roots(world) {
        lines.push(describe(world, agent, &open));
    }
    lines.extend(
        open.iter()
            .filter(|q| q.root.is_none())
            .map(|q| q.describe(world)),
    );
    if let Some(LastSent(who)) = world.get_resource::<LastSent>() {
        lines.push(format!("Last task you sent: to {who}."));
    }
    lines.join("\n")
}

fn tool(call: &ToolCall) -> String {
    let args = serde_json::to_string(&call.function.arguments).unwrap_or_default();
    format!("{} {}", call.function.name, head(&args, 160))
}

pub fn status(world: &mut World, agent: Entity) -> String {
    let open = questions(world);
    let mut lines = vec![describe(world, agent, &open)];
    let mut calls = world.query_filtered::<(&ToolRequest, &ForAgent), Without<Outcome>>();
    let running: Vec<_> = calls
        .iter(world)
        .filter(|(_, of)| of.0 == agent)
        .map(|(request, _)| tool(&request.call))
        .collect();
    let mut replies = world.query_filtered::<(&Partial, &ForAgent), Without<Outcome>>();
    let streaming = replies
        .iter(world)
        .find(|(reply, of)| of.0 == agent && !reply.text.is_empty())
        .map(|(reply, _)| reply.text.clone());
    if let Some(log) = world.get::<Conversation>(agent) {
        let task = log.entries().rev().find_map(|entry| {
            let sent = crate::orchestrator::tools::non_user_author(entry);
            if sent.is_some_and(|author| author.kind != AuthorKind::Agent) {
                return None;
            }
            let message::Message::User { content } = entry.message else {
                return None;
            };
            let text = content
                .iter()
                .filter_map(UserContent::as_text)
                .collect::<Vec<_>>()
                .join(" ");
            // What another agent sent has a line above it that names it.
            let work = sent.and_then(|_| text.split_once('\n'));
            let work = work.map(|(_, work)| work.to_owned());
            let text = work.unwrap_or(text);
            (!text.is_empty()).then_some(text)
        });
        if let Some(task) = task {
            lines.push(format!("Last task: {}", head(&task, 500)));
        }
        let replies = log
            .messages()
            .iter()
            .rev()
            .filter_map(|message| match &**message {
                message::Message::Assistant(reply) => Some(reply),
                _ => None,
            });
        if !running.is_empty() {
            lines.push(format!("Open tools: {}", running.join(", ")));
        } else if let Some(reply) = replies
            .clone()
            .find(|reply| reply.tool_calls().next().is_some())
        {
            let last: Vec<_> = reply.tool_calls().map(tool).collect();
            lines.push(format!("Last tools: {}", last.join(", ")));
        }
        let latest = streaming.or_else(|| {
            replies
                .flat_map(|reply| reply.content.iter().rev())
                .find_map(AssistantContent::as_text)
                .map(str::to_owned)
        });
        if let Some(text) = latest {
            lines.push(format!("Latest text: {}", tail(&text, 800)));
        }
    }
    lines.join("\n")
}

fn list(In(args): In<CommandArgs>, world: &mut World) {
    let text = roster(world);
    world.write_message(Notice::info(args.agent, text));
}

fn change(In(args): In<CommandArgs>, world: &mut World) {
    // Alone, the command lists the agents.
    if args.args.trim().is_empty() {
        return list(In(args), world);
    }
    let words: Vec<_> = args.args.split_whitespace().collect();
    let result = match words.as_slice() {
        // An action with what it acts on.
        ["new", rest @ ..] if rest.len() <= 3 => {
            let arg = |n: usize| rest.get(n).copied().unwrap_or_default();
            create(world, arg(0), arg(1), arg(2))
        }
        ["first", "off"] => {
            world.resource_mut::<Seats>().stand_first(None);
            Ok("Agents in number order.".into())
        }
        ["first", number] => match number.parse::<usize>() {
            Ok(n)
                if super::resolve(world, n).is_some()
                    && world.resource_mut::<Seats>().stand_first(Some(n)) =>
            {
                Ok(format!("Agent {n} stands first."))
            }
            _ => Err(unknown(world, number)),
        },
        ["close", number] => number
            .parse()
            .map_err(|_| unknown(world, number))
            .and_then(|n| close(world, n)),
        // A leading number is an address only when a name follows it.
        ["rename", number, name @ ..] if !name.is_empty() && number.parse::<usize>().is_ok() => {
            let name = name.join(" ");
            number
                .parse()
                .map_err(|_| unknown(world, number))
                .and_then(|n| rename(world, n, &name))
        }
        ["rename", name @ ..] if !name.is_empty() => rename_shown(world, &name.join(" ")),
        ["send", number, _, ..] => {
            // The text as typed, not its words joined again.
            let rest = args.args.trim_start();
            let rest = rest.strip_prefix("send").unwrap_or(rest).trim_start();
            let text = rest.strip_prefix(number).unwrap_or(rest).trim_start();
            number
                .parse()
                .map_err(|_| unknown(world, number))
                .and_then(|n| send(world, n, text))
        }
        [word] => match (word.parse::<usize>(), super::menu::named(word)) {
            (Ok(number), _) => switch(world, number),
            // An action alone, as its key does it: what it asks next shows
            // in the corner, and what it says in the bar.
            (Err(_), Some(action)) => {
                let next = super::menu::act(world, action);
                match world.get_resource_mut::<super::menu::Menu>() {
                    Some(mut menu) => {
                        menu.0 = next;
                        return;
                    }
                    None if next.is_none() => return,
                    None => Err(format!(
                        "Say what /agent {word} acts on: {}.",
                        super::menu::usage()
                    )),
                }
            }
            (Err(_), None) => Err(unknown(world, word)),
        },
        _ => Err(format!("Use /agent {}.", super::menu::usage())),
    };
    match result {
        Ok(text) => world.write_message(Notice::info(world.resource::<ShownAgent>().0, text)),
        Err(why) => world.write_message(Notice::error(args.agent, why)),
    };
}
