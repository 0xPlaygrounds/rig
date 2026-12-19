//! Session numbers name roots, not entities. Only the view selects one.

pub use crate::workspaces::selected;
use crate::workspaces::{self, root, roots};
use rig_harness::host::session::{MarkSaved, ResumeWithoutMessages};
use rig_harness::prelude::*;

use crate::tools::{head, question, tail};

/// The last successful voice dispatch, even if that agent has since closed.
/// Historical label only; never a routing default.
#[derive(Resource, Reflect)]
#[reflect(Resource, Saved)]
pub struct LastSent(pub String);

/// One-based, append only: a retired agent leaves its number occupied.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
pub struct Seats(pub(crate) Vec<Option<AgentId>>);

impl Seats {
    pub(crate) fn number(&self, id: &AgentId) -> Option<usize> {
        self.0
            .iter()
            .position(|known| known.as_ref() == Some(id))
            .map(|index| index + 1)
    }

    fn assign(&mut self, id: &AgentId) {
        if self.number(id).is_none() {
            self.0.push(Some(id.clone()));
        }
    }

    pub fn label(&self, id: &AgentId, name: &Name) -> Option<String> {
        let number = self.number(id)?;
        Some(format!("agent {number} ({name})"))
    }
}

/// Restore spawns agents first and links children afterwards. Preserve arrival
/// order, but wait for those links before assigning startup seats.
#[derive(Resource, Default)]
struct Arrivals(Vec<Entity>);

pub fn install(app: &mut App) {
    app.register_type::<Seats>()
        .init_resource::<Seats>()
        .register_type::<LastSent>()
        .register_type::<LastQuestion>()
        .init_resource::<LastQuestion>()
        .add_observer(number_question)
        .init_resource::<Arrivals>()
        .init_resource::<ProjectRoot>()
        .add_observer(arrived)
        .add_systems(PostStartup, startup)
        .add_systems(
            rig_harness::rig_ecs::Persist,
            keep_workspace_session
                .before(MarkSaved)
                .run_if(resource_changed::<Seats>),
        )
        .add_command("orchestrators", "List numbered orchestrators", list)
        .add_command(
            "orchestrator",
            "Show N, next, prev, last, attention, tab-next, tab-prev, send N TEXT, close [N], \
             rename [N] NAME or new [dir] [name] [model]",
            change,
        );
}

// A new session with only the initial agent still follows Rig's normal policy.
// Seat assignments survive reload even when no model has been called yet.
fn keep_workspace_session(seats: Res<Seats>, mut commands: Commands) {
    if seats.0.len() > 1 {
        commands.insert_resource(ResumeWithoutMessages);
    }
}

fn arrived(
    added: On<Add<Agent>>,
    roots: Query<&AgentId, Without<SpawnedBy>>,
    pending: Option<ResMut<Arrivals>>,
    mut seats: ResMut<Seats>,
) {
    if let Some(mut pending) = pending {
        pending.0.push(added.entity);
    } else if let Ok(id) = roots.get(added.entity) {
        seats.assign(id);
    }
}

fn startup(world: &mut World) {
    // Name itself is not saved. Restore root titles even when the optional
    // subagents plugin (which normally does this) is absent.
    let mut titles =
        world.query_filtered::<(&AgentTitle, &mut Name), (With<Agent>, Without<SpawnedBy>)>();
    for (title, mut name) in titles.iter_mut(world) {
        if name.as_str() == "agent" {
            *name = Name::new(title.0.clone());
        }
    }
    let pending = world.remove_resource::<Arrivals>().unwrap_or_default();
    let mut roots = world.query_filtered::<(Entity, &AgentId), (With<Agent>, Without<SpawnedBy>)>();
    world.resource_scope(|world, mut seats: Mut<Seats>| {
        // Include agents already present when the plugin was installed.
        for (entity, id) in roots.iter(world) {
            if !pending.0.contains(&entity) {
                seats.assign(id);
            }
        }
        for entity in pending.0 {
            if let Ok((_, id)) = roots.get(world, entity) {
                seats.assign(id);
            }
        }
    });
}

pub fn label(world: &World, agent: Entity) -> Option<String> {
    world
        .resource::<Seats>()
        .label(world.get::<AgentId>(agent)?, world.get::<Name>(agent)?)
}

pub fn selection(world: &World) -> String {
    match selected(world).and_then(|agent| label(world, agent)) {
        Some(who) => format!("Selected: {who}."),
        None => "No orchestrator selected.".into(),
    }
}

pub fn resolve(world: &mut World, number: Option<usize>) -> Result<Entity, String> {
    match number {
        Some(number) => workspaces::resolve(world, number).ok_or_else(|| unknown(world, number)),
        None => {
            selected(world).ok_or_else(|| format!("No orchestrator selected.\n{}", roster(world)))
        }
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
    let agent = workspaces::create(world, directory, name, model)?;
    let who = label(world, agent).ok_or("The new orchestrator is gone.")?;
    Ok(format!("Created {who}. {}", selection(world)))
}

pub fn switch(world: &mut World, number: usize) -> Result<String, String> {
    let entity = workspaces::select(world, number).ok_or_else(|| unknown(world, number))?;
    let who = label(world, entity).ok_or("The orchestrator is gone.")?;
    let open = questions(world);
    let state = state(world, entity, &open);
    Ok(format!("Selected: {who} — {state}."))
}

pub fn close(world: &mut World, number: usize) -> Result<String, String> {
    workspaces::close(world, number)?;
    Ok(format!(
        "Closed agent {number}. History retained. {}",
        selection(world)
    ))
}

/// Send `text` to the orchestrator `number` without moving the view.
fn send(world: &mut World, number: usize, text: &str) -> Result<String, String> {
    let agent = workspaces::resolve(world, number).ok_or_else(|| unknown(world, number))?;
    workspaces::send(world, agent, text).map_err(|why| format!("Not sent: {why}."))?;
    let who = label(world, agent).unwrap_or_default();
    Ok(format!("Sent to {who}."))
}

/// Rename the orchestrator `number`, wherever the view is.
pub fn rename(world: &mut World, number: usize, name: &str) -> Result<String, String> {
    let agent = workspaces::resolve(world, number).ok_or_else(|| unknown(world, number))?;
    let name = workspaces::rename(world, agent, name)?;
    Ok(format!("Renamed agent {number} to {name}."))
}

/// Rename the agent on screen, which may be a sub-agent.
fn rename_shown(world: &mut World, name: &str) -> Result<String, String> {
    let shown = world.resource::<ShownAgent>().0;
    let agent = shown.ok_or("No agent is shown.")?;
    if root(world, agent) == Some(agent)
        && let Some(number) = world
            .get::<AgentId>(agent)
            .and_then(|id| world.resource::<Seats>().number(id))
    {
        return rename(world, number, name);
    }
    let name = workspaces::rename(world, agent, name)?;
    Ok(format!("Renamed this sub-agent to {name}."))
}

/// Rows carry stable addresses, not positions: recheck liveness and work on Enter.
fn close_picker(world: &mut World) {
    let mut picker = rig_harness::pick::Picker::new("Close an agent · Esc cancels")
        .body("Closes the agent and its idle sub-agents. Saved conversations stay in history.");
    let current = selected(world);
    let open = questions(world);
    for (number, agent) in roots(world) {
        if current == Some(agent) {
            picker.selected = picker.items.len();
        }
        let who = label(world, agent).unwrap_or_default();
        picker = picker.item(
            format!("{who} · {}", state(world, agent, &open)),
            format!("orchestrator close {number}"),
        );
    }
    world.spawn(picker);
}

/// Dispatcher effect IDs start over on reload. Numbers in the voice log must not.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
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

fn state(world: &World, entity: Entity, open: &[Question]) -> &'static str {
    if open
        .iter()
        .any(|q| q.agent == Some(entity) || q.root == Some(entity))
    {
        "waiting on a question"
    } else if workspaces::background(world, entity) {
        "working in the background"
    } else if world.get::<ActiveTurn>(entity).is_some() {
        "working"
    } else {
        "idle"
    }
}

fn describe(world: &mut World, agent: Entity, open: &[Question]) -> String {
    let who = label(world, agent)
        .unwrap_or_default()
        .replacen("agent", "Agent", 1);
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
    let mut children = world.query_filtered::<(Entity, &Name), (With<Agent>, With<SpawnedBy>)>();
    for (child, name) in children.iter(world) {
        if root(world, child) == Some(agent) {
            lines.push(format!("  Sub-agent {name}: {}", state(world, child, open)));
        }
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
    let mut lines = vec!["Orchestrators:".to_owned()];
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
            if crate::tools::non_user_author(entry).is_some() {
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
    let words: Vec<_> = args.args.split_whitespace().collect();
    let result = match words.as_slice() {
        ["new", rest @ ..] if rest.len() <= 3 => {
            let arg = |n: usize| rest.get(n).copied().unwrap_or_default();
            create(world, arg(0), arg(1), arg(2))
        }
        ["close"] => return close_picker(world),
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
        ["rename", name @ ..] => rename_shown(world, &name.join(" ")),
        [way @ ("next" | "prev")] => {
            workspaces::cycle(world, *way == "next");
            return;
        }
        // Moving the view says where it went by showing it.
        ["last"] => match workspaces::last(world) {
            Ok(_) => return,
            Err(why) => Err(why),
        },
        ["attention"] => match workspaces::attention(world) {
            Ok(_) => return,
            Err(why) => Err(why),
        },
        [way @ ("tab-next" | "tab-prev")] => match workspaces::cycle_tab(world, *way == "tab-next")
        {
            Ok(_) => return,
            Err(why) => Err(why),
        },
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
        [number] => number
            .parse()
            .map_err(|_| unknown(world, number))
            .and_then(|n| switch(world, n)),
        _ => Err(
            "Use /orchestrator N|next|prev|last|attention|tab-next|tab-prev|send N TEXT|close \
             [N]|rename [N] NAME or /orchestrator new [dir] [name] [model]."
                .into(),
        ),
    };
    match result {
        Ok(text) => world.write_message(Notice::info(world.resource::<ShownAgent>().0, text)),
        Err(why) => world.write_message(Notice::error(args.agent, why)),
    };
}
