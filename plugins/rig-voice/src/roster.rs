//! Session numbers name roots, not entities. Only the view selects one.

use rig_harness::prelude::*;
use rig_harness::rig_ecs::spawn::spawn;
use rig_tui::ShowAgent;
use serde_json::Value;

use crate::tools::{head, question, tail};

/// The last successful voice dispatch, even if that agent has since closed.
/// Historical label only; never a routing default.
#[derive(Resource, Reflect)]
#[reflect(Resource, Saved)]
pub struct LastSent(pub String);

/// One-based, append only: a retired agent leaves its number occupied.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
pub struct Seats(Vec<AgentId>);

impl Seats {
    fn assign(&mut self, id: &AgentId) {
        if !self.0.contains(id) {
            self.0.push(id.clone());
        }
    }

    pub fn label(&self, id: &AgentId, name: &Name) -> Option<String> {
        let number = self.0.iter().position(|known| known == id)? + 1;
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
        .add_command("orchestrators", "List numbered orchestrators", list)
        .add_command(
            "orchestrator",
            "Show N or create: new [dir] [name] [model]",
            change,
        );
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

fn root(world: &World, mut entity: Entity) -> Option<Entity> {
    while let Some(parent) = world.get::<SpawnedBy>(entity) {
        entity = parent.parent();
    }
    world.get::<Agent>(entity).map(|_| entity)
}

pub fn selected(world: &World) -> Option<Entity> {
    root(world, world.resource::<ShownAgent>().0?)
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

fn roots(world: &mut World) -> Vec<(usize, Entity)> {
    let mut agents =
        world.query_filtered::<(Entity, &AgentId), (With<Agent>, Without<SpawnedBy>)>();
    let seats = world.resource::<Seats>();
    let mut roots = agents
        .iter(world)
        .filter_map(|(entity, id)| {
            let number = seats.0.iter().position(|known| known == id)? + 1;
            Some((number, entity))
        })
        .collect::<Vec<_>>();
    roots.sort_unstable();
    roots
}

pub fn resolve(world: &mut World, number: Option<&Value>) -> Result<Entity, String> {
    let agent = match number {
        None => selected(world),
        Some(value) => roots(world)
            .into_iter()
            .find(|(n, _)| Some(*n as u64) == value.as_u64())
            .map(|(_, agent)| agent),
    };
    agent.ok_or_else(|| {
        let why = match number {
            Some(value) => format!("Unknown or closed agent {value}."),
            None => "No orchestrator selected.".to_owned(),
        };
        format!("{why}\n{}", roster(world))
    })
}

pub fn create(
    world: &mut World,
    directory: &str,
    name: &str,
    model: &str,
) -> Result<String, String> {
    let Some((_, main)) = roots(world).first().copied() else {
        return Err("No orchestrator to copy.".into());
    };
    let dir = if directory.is_empty() {
        world.get::<WorkDir>(main).cloned()
    } else {
        let path = match std::path::Path::new(directory).strip_prefix("~") {
            Ok(rest) => std::env::home_dir()
                .ok_or("No home directory for ~.")?
                .join(rest),
            Err(_) => world.resource::<ProjectRoot>().0.join(directory),
        };
        let dir = path
            .canonicalize()
            .ok()
            .filter(|path| path.is_dir())
            .ok_or_else(|| format!("Not a directory: {}.", path.display()))?;
        Some(WorkDir(dir))
    };
    let spec = AgentSpec {
        name: name.into(),
        model: (!model.is_empty()).then(|| model.into()),
        ..Default::default()
    };
    let agent = spawn(world, Origin::Like(main), spec).map_err(|why| why.to_string())?;
    if let Some(dir) = dir {
        world.entity_mut(agent).insert(dir);
    }
    if !name.is_empty() {
        world.entity_mut(agent).insert(AgentTitle(name.into()));
    }
    // Initial components and saved resources alone don't start an unused
    // log. Record creation even on empty roots, without a model message.
    for (_, entity) in roots(world) {
        if let Some(mut log) = world.get_mut::<Conversation>(entity)
            && log.messages().is_empty()
            && !log.asides().any(|(_, aside)| aside.saved)
        {
            log.add_aside(Aside::new(
                "voice.orchestrator",
                Author::plugin("rig-voice"),
                Value::Null,
            ));
        }
    }
    let who = label(world, agent).ok_or("The new orchestrator is gone.")?;
    Ok(format!("Created {who}. {}", selection(world)))
}

pub fn switch(world: &mut World, number: &Value) -> Result<String, String> {
    let entity = resolve(world, Some(number))?;
    world.trigger(ShowAgent { entity });
    world
        .resource_mut::<ShownAgent>()
        .set_if_neq(ShownAgent(Some(entity)));
    let who = label(world, entity).ok_or("The orchestrator is gone.")?;
    let open = questions(world);
    let state = state(world, entity, &open);
    Ok(format!("Selected: {who} — {state}."))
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
            if entry
                .author
                .is_some_and(|author| author.kind != AuthorKind::User)
            {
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
        [number] => switch(
            world,
            &number
                .parse::<u64>()
                .map(Value::from)
                .unwrap_or(Value::Null),
        ),
        _ => Err("Use /orchestrator N or /orchestrator new [dir] [name] [model].".into()),
    };
    match result {
        Ok(text) => world.write_message(Notice::info(world.resource::<ShownAgent>().0, text)),
        Err(why) => world.write_message(Notice::error(args.agent, why)),
    };
}
