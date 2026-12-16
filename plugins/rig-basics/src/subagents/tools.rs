//! The `task`, `message` and `wait` tools.

use schemars::JsonSchema;
use serde::Deserialize;

use super::lifecycle::{AgentDataItem, Agents};
use super::spawn::{Brief, SpawnSubagent, TaskCall};
use super::{
    Awaiting, Awaits, Lifecycle, ORIGIN, Peers, SubagentDefaults, SubagentsPlugin, Subtask,
    answered, refused,
};
use rig_harness::prelude::*;

/// The tool that starts a subagent.
pub const TASK: &str = "task";

/// The tool that sends a subagent or a peer a request, or an asker a
/// report.
pub const MESSAGE: &str = "message";

/// The tool that waits for an agent's message without ending the turn.
pub const WAIT: &str = "wait";

const TASK_DESCRIPTION: &str = "Start a subagent: a new agent with a conversation of its own, \
    which sees only `prompt` and `environment`, works in your directory unless given `cwd`, \
    and reports back. It suits a large, separable part of a task that a brief can state, a second \
    opinion from another model, or a user's request for a subagent; a few reads, commands or \
    edits are quicker done directly. Own the workflow. Split independent obligations, answer \
    worker questions and integrate the results. Do not ask the user to manage workers. Prefer \
    an installed workflow when it fits. For recurring work, write the policy as a native Rig \
    plugin when authorized. Review it before activation. Keep one-off programs bounded. \
    Bound fan-out. Check evidence against the actual inputs and callers, not a vote or a \
    phrase in a report. On a gap seek a different observation. Reuse completed work; check \
    uncertain effects before any retry. Report the result, what you verified and only the \
    decisions or permissions you still need.\n\n\
    Unless `join` is true, the call returns at once with its id; its report, its final answer, arrives as a message \
    headed with that id and the task title as soon as it is done. It may `message` you a question \
    meanwhile. With `peers`, the subagents you start are told each other's ids and can message and \
    wait for each other. Continue a subagent with `message`, not another `task`. Write `prompt` as \
    a full brief: the goal, what is known, where to look, and what to return. Put what it must \
    know of the environment and cannot see in `environment`: where the work is, how to reach other \
    machines (the exact command), what is missing locally. Do not give two subagents changes to \
    the same files. One report can answer several requests to the same worker. Reports can arrive \
    together. Keep working on what does not need them, or end your turn: ending your turn while \
    subagents work wakes you automatically when a worker finishes or messages you (a stopped \
    worker's note starts no turn). Call `wait` only when you must keep the current turn open (such \
    as a subagent asking its parent or waiting on a peer), and never poll. Never invent, simulate or paraphrase as fact \
    another agent's reply; if the requested interaction is not supported, say so before offering \
    an alternative.";

const MESSAGE_DESCRIPTION: &str = "Send `text` to an agent you can reach, by its id: one of your \
    subagents, an agent that asked you something (such as the agent that started you), or, \
    when you were started with `peers`, a sibling started with `peers`. It reads it with its \
    next model call, even while it works, or starts on it when idle. To one of your subagents \
    or a peer it is a request, which its next final answer reports on. To an agent that asked \
    you something it is only a message, such as a question: your report to it is your final \
    answer, when your turn ends. If a short id is ambiguous, use a listed full id.";

const WAIT_DESCRIPTION: &str = "Wait, without ending your turn, until the agent `agent` sends \
    you a message. Any incoming steering message (from another agent, a plugin, or the user) also \
    releases the wait so nothing blocks behind it. If `agent` owes you no report, its turn ending \
    also releases you. Do not wait for a report you already read. An idle agent with nothing to \
    send and a wait that would create a cycle are refused. Use a full id if a short id is \
    ambiguous.";

/// What every subagent is told about its role, in a prompt section of its
/// own after its parent's own system prompt.
pub(super) const SUBAGENT_ROLE: &str = "You are a subagent. Your parent agent gave you the task \
    in the first message. Report to that agent, not to the user. State your assumptions. \
    If your parent is blocked on your report, return blockers in your final answer. Otherwise, \
    if blocked, use `message` to ask your parent and `wait` for its reply without ending your \
    turn. If you cannot use those tools, state the blocker in your final answer. A `message` call \
    is not your report. Your final answer ends your turn and reports the result. Keep it concise \
    and self-contained. Include findings, what you changed, and file paths. Address corrections \
    and follow-ups. If you start subagents, end your turn while they work and answer after their \
    reports arrive. Never invent, simulate or paraphrase as fact another agent's reply.";

/// What a subagent started with `peers` is told, after [`SUBAGENT_ROLE`].
pub(super) const PEER_ROLE: &str = "Other subagents of that agent work beside you; your task names the \
    ones started before or with you. Peers may also start later, in a later reply of that \
    agent: a message names each one when it starts. `message` sends one of them a request by its \
    id, or an answer to one it sent you; your final answer also reports on every request you \
    were sent. To wait for a peer's message, call `wait`, which returns once that peer messages \
    you or another steering message arrives: never end your turn to wait, since your final answer \
    is your report. Ask only for \
    what you need.";

pub(super) fn add(app: &mut App) {
    let independent = || ToolOptions {
        footprint: Some(Touches::Independent),
    };
    app.add_open_tool(TASK, TASK_DESCRIPTION, independent(), on_task)
        .add_open_tool(MESSAGE, MESSAGE_DESCRIPTION, independent(), on_message)
        .add_open_tool(WAIT, WAIT_DESCRIPTION, independent(), on_wait)
        .add_systems(
            Update,
            send_briefs
                .run_if(any_with_component::<Brief>)
                .before(AgentLoop),
        );
    describe_defaults(app.world_mut());
}

/// Says in `task`'s `model` and `tools` parameters what [`SubagentDefaults`]
/// gives a call that names none, so the description stays true.
fn describe_defaults(world: &mut World) {
    let defaults = world.resource::<SubagentDefaults>();
    let model = defaults.model.as_ref().map(|model| {
        format!(
            "A catalog model as vendor/model for the subagent. {model} when absent \
             ([subagents] model)."
        )
    });
    let tools = defaults.tools.as_ref().map(|tools| {
        format!(
            "The tools the subagent may use, from yours, besides `message` and `wait`, which it \
             has whenever you do. When absent: {} ([subagents] tools), refused if you lack \
             one; an empty list gives it no others.",
            match tools.is_empty() {
                true => "none".to_owned(),
                false => tools.join(", "),
            }
        )
    });
    let mut defs = world.query::<&mut ToolDef>();
    for mut def in defs.iter_mut(world) {
        if def.0.name.as_str() != TASK {
            continue;
        }
        let def = std::sync::Arc::make_mut(&mut def.0);
        let mut properties = def.parameters.get_mut("properties");
        for (name, text) in [("model", &model), ("tools", &tools)] {
            let property = properties.as_mut().and_then(|all| all.get_mut(name));
            if let (Some(serde_json::Value::Object(property)), Some(text)) = (property, text) {
                property.insert("description".to_owned(), text.clone().into());
            }
        }
    }
}

/// The arguments of a `task` call. Any argument besides these is one
/// another plugin added to the tool's parameters (the kernel refuses one
/// they do not declare), and goes to the request's
/// [`extra`](SpawnSubagent::extra).
#[derive(Deserialize, JsonSchema)]
struct TaskArgs {
    /// A short title for the task, 3 to 6 words, shown to the user.
    description: String,
    /// The task in full: the goal, what is known, where to look and what to
    /// return. The subagent sees nothing else.
    prompt: String,
    /// Hold the call for the final report instead of returning an id.
    /// Only for self-contained work: you cannot answer questions meanwhile.
    #[serde(default)]
    join: bool,
    /// For a joined program task, publicly declare up to 64 earlier report
    /// handles from this run as inputs. Return JSON with handle and text.
    /// Omit for a plain answer and no declaration.
    public_inputs: Option<Vec<String>>,
    /// A catalog model as vendor/model for the subagent. Yours when absent.
    model: Option<String>,
    /// The subagent's reasoning setting, such as low or high. Yours when
    /// absent and the model is yours, else the model's default.
    effort: Option<String>,
    /// The tools the subagent may use, from yours, besides `message` and
    /// `wait`, which it has whenever you do. All of yours when absent; an
    /// empty list gives it no others.
    tools: Option<Vec<String>>,
    /// Absolute path to an existing local directory, such as a separate Git
    /// worktree. File tools stay inside it. Shell commands start there but
    /// are not sandboxed. Omit to inherit. An assigned directory cannot be
    /// changed by a nested task.
    cwd: Option<String>,
    /// What the subagent must know of its environment that it cannot see:
    /// where the work is, how to reach other machines (the exact command),
    /// what is missing locally, such as a toolchain. Its own subagents get
    /// it too. What you were given when absent.
    environment: Option<String>,
    /// When true, the subagent is told the ids of the other subagents you
    /// start with `peers`, and they can `message` and `wait` for each other;
    /// each request is still answered by exactly one report, to the one
    /// that asked. Off when absent.
    #[serde(default)]
    peers: bool,
    /// The arguments another plugin added.
    #[serde(flatten)]
    #[schemars(skip)]
    extra: serde_json::Map<String, serde_json::Value>,
}

/// The arguments of a `message` call.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct MessageArgs {
    /// The id of an agent you can reach, such as one of your subagents, as
    /// `task` returned it.
    agent: String,
    /// The message, in full: a follow-up or correction to a subagent, or a
    /// question to the agent that asked you.
    text: String,
}

/// The arguments of a `wait` call.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct WaitArgs {
    /// The id of the agent whose message you wait for.
    agent: String,
}

/// The request a call makes: its asker and where its reply asked for it
/// (`<agent>:m4/1`), which no later call of any agent repeats, else, for a
/// call no reply made, its own id. A provider may use a call id again.
fn request_of<A: Send + Sync + 'static>(
    called: &ToolCalled<A>,
    places: &Query<&InReply>,
) -> RequestId {
    let place = places.get(called.call).ok();
    let place = place.map(|place| format!("{}:{}", called.agent_id.0, place.at().wire()));
    RequestId(place.unwrap_or_else(|| called.tool_call.id.to_string()))
}

/// Asks for the subagent of a `task` call: a [`SpawnSubagent`], a child of
/// the call, which answers the call once it settled.
fn on_task(
    called: On<ToolCalled<TaskArgs>>,
    me: Option<Res<PluginEntity<SubagentsPlugin>>>,
    defaults: Res<SubagentDefaults>,
    places: Query<&InReply>,
    parents: Query<&ChildOf>,
    runs: Query<&ForAgent, (With<ToolRequest>, Without<Outcome>)>,
    reports: Query<(Entity, &super::join::Published)>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    let args = &called.args;
    if let Some(handles) = &args.public_inputs {
        let run = parents
            .get(called.call)
            .ok()
            .map(ChildOf::parent)
            .filter(|run| {
                args.join
                    && handles.len() <= 64
                    && runs.get(*run).is_ok_and(|of| of.0 == called.agent)
            });
        let inputs = run.and_then(|run| {
            let workers = handles
                .iter()
                .map(|handle| {
                    reports.iter().find_map(|(worker, receipt)| {
                        (receipt.run == run && &receipt.request.0 == handle).then_some(worker)
                    })
                })
                .collect::<Option<std::collections::BTreeSet<_>>>()?;
            Some(super::join::Inputs { run, workers })
        });
        let Some(inputs) = inputs else {
            if let Ok(mut decision) = decisions.get_mut(called.call) {
                decision.decide(Decider::plugin(ORIGIN), refused("Expected a joined program task and up to 64 public report handles from this run.".into()));
            }
            return;
        };
        commands.entity(called.call).insert(inputs);
    }
    let defaulted = (args.model.is_none() && defaults.model.is_some())
        || (args.tools.is_none() && defaults.tools.is_some());
    let request = SpawnSubagent {
        model: args.model.clone().or_else(|| defaults.model.clone()),
        effort: args.effort.clone(),
        tools: args.tools.clone().or_else(|| defaults.tools.clone()),
        cwd: args.cwd.clone(),
        environment: args.environment.clone(),
        peers: args.peers,
        extra: args.extra.clone(),
        ..SpawnSubagent::task(args.description.clone(), args.prompt.clone())
    };
    let mut spawned = commands.spawn((
        request,
        ForAgent(called.agent),
        ChildOf(called.call),
        TaskCall {
            id: request_of(&called, &places),
            defaulted,
            join: args.join.then_some(called.call),
        },
    ));
    if let Some(me) = me {
        spawned.insert(ProvidedBy(me.entity()));
    }
}

/// Sends each subagent started since it last ran its task, naming its
/// peers when it has [`Peers`], before the agent loop, which starts the
/// subagent's turn in the same frame. Peers briefed in an earlier frame,
/// such as those of an earlier reply, learn of it by an Inform message.
fn send_briefs(
    briefs: Query<(Entity, &Brief, &SpawnedBy, Option<&WorkDir>)>,
    families: Query<&Spawned>,
    peers: Query<(&AgentId, &AgentTitle, Has<Brief>), (With<Peers>, With<Subtask>)>,
    mut commands: Commands,
) {
    let named = |(id, title, _): (&AgentId, &AgentTitle, bool)| {
        format!("`{}` (\"{}\")", id.short(), title.0)
    };
    for (child, Brief(brief, _), parent, dir) in &briefs {
        let mut brief = brief.clone();
        if let Some(dir) = dir {
            let cwd = format!(
                "\n\nYour working directory is {:?}. Use paths relative to it.",
                dir.0
            );
            brief.message.text_mut().push_str(&cwd);
        }
        if let Ok(me) = peers.get(child) {
            let family = families.relationship_sources::<Spawned>(parent.parent());
            let mut names = Vec::new();
            for sibling in family.filter(|&other| other != child) {
                let Ok(peer) = peers.get(sibling) else {
                    continue;
                };
                names.push(named(peer));
                if !peer.2 {
                    let text = format!("A new peer works beside you: {}.", named(me));
                    let inform = Deliver::new(sibling, text, DeliveryMode::Inform);
                    commands.trigger(inform.with_author(Author::plugin(ORIGIN)));
                }
            }
            if !names.is_empty() {
                let peers = format!("\n\nYour peers, by id: {}.", names.join(", "));
                brief.message.text_mut().push_str(&peers);
            }
        }
        // The incoming observer binds the brief even if its task call is gone.
        commands.trigger(brief);
        commands.entity(child).remove::<Brief>();
    }
}

impl AgentDataItem<'_, '_> {
    fn named(&self, owed: bool) -> String {
        let title = self
            .title
            .filter(|_| self.subtask)
            .map(|t| format!(" (\"{}\")", t.0));
        let role = if owed {
            " (waiting for your report)"
        } else {
            ""
        };
        format!("`{}`{}{role}", self.id.short(), title.unwrap_or_default())
    }
}

impl<'w, 's> Agents<'w, 's> {
    /// The agent `wanted` names, by id or short id, among those `caller`
    /// can reach: the agents it owes a report, its subagents, and its
    /// siblings when both have [`Peers`]. Else a refusal that lists them.
    fn reachable(
        &self,
        caller: Entity,
        wanted: &str,
    ) -> Result<(AgentDataItem<'w, 's>, bool), String> {
        let Ok(me) = self.agents.get(caller) else {
            return Err("You are not an agent that can reach others.".to_owned());
        };
        let parent = me.parent.map(SpawnedBy::parent);
        let reach = || {
            self.agents.iter_inner().filter_map(|agent| {
                let by = agent.parent.map(SpawnedBy::parent);
                let child = agent.subtask && by == Some(caller);
                let peer = me.peers
                    && agent.peers
                    && agent.entity != caller
                    && by.is_some()
                    && by == parent;
                let owed = self.last(agent.entity, me.id).is_some();
                (owed || child || peer).then_some((agent, owed))
            })
        };
        let wanted = wanted.trim();
        let candidates = reach()
            .filter(|(agent, _)| agent.id.0 == wanted || agent.id.short() == wanted)
            .map(|(agent, owed)| {
                let id = agent.id;
                ((agent, owed), id)
            });
        match crate::agent_picker::resolve(wanted, candidates) {
            Ok(Some(target)) => return Ok(target),
            Err(ids) => {
                return Err(format!(
                    "`{wanted}` is ambiguous. Choose one of: {}.",
                    ids.join(", ")
                ));
            }
            Ok(None) => {}
        }
        let named: Vec<String> = reach().map(|(a, owed)| a.named(owed)).collect();
        let named = match (named.is_empty(), me.peers) {
            (false, _) => named.join(", "),
            (true, false) => "none".to_owned(),
            (true, true) => "none yet. Peers may start later, in a later reply of the agent \
                             that started you: a message names each one when it starts, and `wait` \
                             returns once a peer messages you"
                .to_owned(),
        };
        Err(format!(
            "`{wanted}` is not an agent you can reach. You can reach: {named}."
        ))
    }

    /// Sends `called`'s text to `target`, with its next model call: to an
    /// agent the caller owes, as a message; to any other, as a new request,
    /// unless that agent waits on the caller's own report and not for this
    /// message.
    fn send(
        &mut self,
        called: &ToolCalled<MessageArgs>,
        target: AgentDataItem,
        owed: bool,
    ) -> Outcome {
        let (caller, text) = (called.agent, called.args.text.trim());
        let waiting = self.waits_for(target.entity, caller);
        let busy = target.busy;
        let said = match (waiting, busy) {
            (true, _) => "now; it was waiting for you.",
            (false, true) => "to read with its next step.",
            (false, false) => "to work on in the background.",
        };
        let request = if owed {
            None
        } else if self.reaches(target.entity, caller, true) {
            return refused(format!(
                "`{}` is waiting for your report, so it cannot be asked, and nothing was sent. \
                 Put what you would ask or tell it in your answer.",
                target.id.short()
            ));
        } else {
            let request = request_of(called, &self.places);
            if !busy {
                let effect = EffectParent(called.effect);
                self.commands.entity(target.entity).insert(effect);
            }
            Some(Awaiting::ask(
                &mut self.commands,
                caller,
                target.id,
                request,
            ))
        };
        let report = match request {
            Some(_) => "",
            None => " It is a message, not your report: your final answer is, when your turn ends.",
        };
        let author = Author::agent(called.agent_id.clone(), request);
        let message = Deliver::new(target.entity, text, DeliveryMode::Steer);
        self.commands.trigger(message.with_author(author));
        answered(format!("Sent to {} {said}{report}", target.named(owed)))
    }
}

/// Sends a `message` call's text to an agent the caller can reach, as
/// [`Agents::send`] says, and answers the call.
fn on_message(called: On<ToolCalled<MessageArgs>>, mut agents: Agents) {
    let output = match agents.reachable(called.agent, &called.args.agent) {
        Err(why) => refused(format!("{why} Nothing was sent.")),
        Ok(_) if called.args.text.trim().is_empty() => {
            refused("`text` must not be empty. Nothing was sent.".to_owned())
        }
        Ok((target, owed)) => agents.send(&called, target, owed),
    };
    agents.answer(called.call, output);
}

/// Waits for a message from an agent the caller can reach: ends at once
/// when the caller accepted one already, else stays open until it accepts
/// one or that agent's turn ends without one. Refused when that would
/// never end: the agent is idle with nothing of the caller's to read, or
/// it waits on the caller.
fn on_wait(called: On<ToolCalled<WaitArgs>>, mut agents: Agents) {
    let (call, caller) = (called.call, called.agent);
    let (target, _) = match agents.reachable(caller, &called.args.agent) {
        Ok(target) => target,
        Err(why) => {
            agents.answer(call, refused(why));
            return;
        }
    };
    let short = target.id.short();
    // Incoming mail answers this wait. Outgoing mail only releases a
    // direct wait of the recipient, not a dependency through other agents.
    let coming = agents.on_its_way(caller, target.id, None);
    let parked = matches!(
        target.lifecycle,
        Some(Lifecycle::Working | Lifecycle::WaitingOn(_))
    );
    let output = if coming && agents.steer(caller, target.id) {
        answered(format!("`{short}` sent you a message; it follows."))
    } else if !coming
        && !target.busy
        && !parked
        && !agents.on_its_way(target.entity, &called.agent_id, None)
    {
        refused(format!(
            "`{short}` is idle, so nothing will come from it; `message` it."
        ))
    } else if !coming && agents.reaches(target.entity, caller, false) {
        refused(format!(
            "`{short}` is waiting for you, so waiting for it would never end."
        ))
    } else if let Some(woke) = agents.pending_steer(caller, target.id) {
        answered(woke)
    } else {
        agents.commands.entity(call).insert(Awaits(target.entity));
        return;
    };
    agents.answer(call, output);
}
