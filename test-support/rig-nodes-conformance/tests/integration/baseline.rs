//! This checkout as an implementation: one machine, its agents in one app,
//! the kernel's session log, and the harness's questions and approvals. Its
//! window is read off the app's own state. What it has no counterpart for is
//! [`Outcome::Unsupported`].

use std::time::Duration;

use bevy_ecs::prelude::*;
use rig_basics::approval::{ALLOW, ApprovalPlugin, Approved, DENY, NeedsApproval};
use rig_core::catalog::Catalog;
use rig_core::completion::message::{Message as Chat, Origin, ToolResultContent};
use rig_core::completion::{CompletionRequest, CompletionResponse, Usage as Tokens};
use rig_core::effect::{EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::message::{ToolFunction, ToolName};
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::streaming::{Item, Relayed};
use rig_core::tool::ToolOutput;
use rig_ecs::effects::Handler;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_harness::ask::{Answer, Answerer, Ask, AskPlugin};
use rig_memory::MemoryStore;
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, CallStatus, CallView, Entry as Line, Finding, ModelReply,
    ModelRequest, NodePort, Outcome as Came, Pace, Question, Role, Said, Status, Surface, Ticket,
    World as Outside, Written, judge, play, stories,
};
use serde::Deserialize;

/// A short watch: the app is dropped, and with it all that could be late.
const PACE: Pace = Pace {
    wait: 20_000,
    quiet: 50,
    watch: 50,
};

/// The one tool of the one machine.
const DEPLOY: &str = "deploy";

#[derive(Deserialize, schemars::JsonSchema)]
struct Deploy {
    op: String,
    payload: String,
}

#[derive(Resource, Clone)]
struct Port(NodePort);

/// The write a call started.
#[derive(Component)]
struct Writing(Ticket);

/// The model of the agent `agent`, behind the machine's port.
struct Mind {
    agent: String,
    port: NodePort,
}

fn flat(message: &Chat) -> Vec<Said> {
    let said = |role, call, text: &str| Said {
        role,
        call,
        text: text.to_owned(),
        status: None,
    };
    match message {
        Chat::System { content } => vec![said(Role::System, None, content)],
        Chat::User { content } => content
            .iter()
            .filter_map(|part| match part {
                UserContent::Text(text) => Some(said(Role::User, None, &text.text)),
                UserContent::ToolResult(result) => {
                    let texts = result.content.iter().map(|part| match part {
                        ToolResultContent::Text(text) => text.text.clone(),
                        other => format!("{other:?}"),
                    });
                    let text = texts.collect::<Vec<_>>().join("\n");
                    let call = Some(result.call.wire().into_owned());
                    Some(Said {
                        status: Some(told(result.is_error, &text)),
                        ..said(Role::Tool, call, &text)
                    })
                }
                _ => None,
            })
            .collect(),
        Chat::Assistant(reply) => reply
            .content
            .iter()
            .filter_map(|part| match part {
                AssistantContent::Text(text) => Some(said(Role::Assistant, None, &text.text)),
                AssistantContent::ToolCall(call) => {
                    let arguments = serde_json::Value::from(call.function.arguments.clone());
                    let text = format!("Calls {} {arguments}", call.function.name.as_str());
                    Some(said(Role::Assistant, None, &text))
                }
                _ => None,
            })
            .collect(),
    }
}

/// What a result says of its call.
fn told(is_error: bool, text: &str) -> CallStatus {
    if text.contains("Not finished yet") {
        CallStatus::Running
    } else if !is_error {
        CallStatus::Done
    } else if text.contains("may have partly run") {
        CallStatus::Uncertain
    } else if text.contains("denied") || text.contains("Not run") {
        CallStatus::Refused
    } else {
        CallStatus::Failed
    }
}

/// How the call ended that `receipt` left in the background, by the message
/// that names the same effect. Rig puts a line above it that says whose words
/// they are.
fn later(said: &[Said], receipt: &str) -> CallStatus {
    let effect = receipt.split('`').nth(1).unwrap_or_default();
    let mut ends = said.iter().filter(|said| {
        said.text.contains("Background call") && said.text.contains(&format!("`{effect}`"))
    });
    match ends.next().map(|said| said.text.as_str()) {
        None => CallStatus::Running,
        Some(text) if text.contains(" finished:") => CallStatus::Done,
        Some(text) if text.contains("may have partly run") => CallStatus::Uncertain,
        Some(_) => CallStatus::Failed,
    }
}

/// What tells the call apart from one with the same id.
fn payload(call: &ToolCall) -> String {
    let payload = call.function.arguments.get("payload");
    let payload = payload.and_then(|payload| payload.as_str());
    payload.unwrap_or_default().to_owned()
}

impl Serve for Mind {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from(self.agent.as_str()),
            family: FamilyDescriptor::Custom {
                kind: "nodes:model".to_owned(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, kind: EffectKind, _: Dispatch) -> Reply {
        let EffectKind::Completion { request, .. } = &kind else {
            return Reply::Stream(Box::pin(futures::stream::empty()));
        };
        let request: &CompletionRequest = request;
        let asked = ModelRequest {
            raw: serde_json::to_string(request).unwrap_or_default(),
            agent: self.agent.clone(),
            messages: request.chat_history.iter().flat_map(|m| flat(m)).collect(),
            tools: request
                .tools
                .iter()
                .map(|tool| tool.name.as_str().to_owned())
                .collect(),
        };
        let part = match self.port.model(asked) {
            ModelReply::Calls(_) | ModelReply::Fails => AssistantContent::text("no such story"),
            ModelReply::Say { words } => AssistantContent::text(format!("{}.", words.join(" "))),
            ModelReply::Call {
                id,
                op,
                tool,
                payload,
            } => {
                let Ok(name) = ToolName::new(tool) else {
                    return Reply::Stream(Box::pin(futures::stream::empty()));
                };
                let arguments = serde_json::json!({ "op": op, "payload": payload });
                AssistantContent::ToolCall(ToolCall::from_wire(
                    id,
                    ToolFunction::new(name, arguments),
                ))
            }
        };
        let mut items: Vec<_> = StreamEvent::whole(Part::new(0), &part)
            .into_iter()
            .map(|event| Ok(Relayed::Item(Item::Event(event))))
            .collect();
        let whole = CompletionResponse::new(
            vec![part],
            Tokens::default(),
            Origin::new("nodes.api", "nodes", "model"),
            serde_json::Value::Null,
        );
        items.push(Ok(Relayed::Done(std::sync::Arc::new(whole))));
        Reply::Stream(Box::pin(futures::stream::iter(items)))
    }
}

/// Connects each agent, new or restored, to the model.
fn connect(
    added: On<Add<Agent>>,
    agents: Query<&AgentId>,
    port: Res<Port>,
    mut commands: Commands,
) {
    let Ok(AgentId(agent)) = agents.get(added.entity) else {
        return;
    };
    let Ok(spec) = Catalog::builtin().resolve("deepseek/deepseek-flash") else {
        return;
    };
    let mind = Mind {
        agent: agent.clone(),
        port: port.0.clone(),
    };
    commands.entity(added.entity).try_insert(Connection {
        spec: spec.shared(),
        handler: Handler(ErasedHandler::new(mind)),
    });
}

/// The machine the app is, for what its agents may run unasked.
#[derive(Resource)]
struct Machine(Outside, String);

/// Every call needs the person's approval, but for a tool its agent was
/// granted, which runs as tools do by default.
fn guard(
    calls: Query<(Entity, &ToolRequest, &ForAgent), (ReadyToStart, ToolCalls, Without<Approved>)>,
    agents: Query<&AgentId>,
    machine: Res<Machine>,
    mut commands: Commands,
) {
    let Machine(outside, node) = &*machine;
    for (call, request, agent) in &calls {
        let granted = agents.get(agent.0).is_ok_and(|AgentId(name)| {
            let granted = outside.granted(&AgentRef::new(node, name));
            granted
                .iter()
                .any(|tool| tool == request.call.function.name.as_str())
        });
        if !granted {
            commands
                .entity(call)
                .queue(NeedsApproval::add("nodes", "It changes the outside."));
        }
    }
}

fn deploy(called: On<ToolCalled<Deploy>>, port: Res<Port>, mut commands: Commands) {
    let Deploy { op, payload } = &called.args;
    let ticket = port.0.write(&called.agent_id.0, op, payload);
    commands.entity(called.call).insert(Writing(ticket));
}

fn written(mut calls: Query<(&Writing, &mut Decision), Without<Outcome>>, port: Res<Port>) {
    for (writing, mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let result = match port.0.poll(writing.0) {
            Ok(Written::Pending) => continue,
            Ok(Written::Done { result }) => ToolResult::success(ToolOutput::text(result)),
            Ok(Written::Lost | Written::Failed) | Err(_) => {
                ToolResult::failed(ToolExecutionError::other(
                    "The answer was lost. It may have partly run; check before running it again.",
                ))
            }
        };
        decision.decide(Decider::plugin("nodes"), result);
    }
}

/// This checkout.
struct Main {
    outside: Outside,
    store: MemoryStore,
    node: Option<String>,
    app: Option<App>,
    window: Option<Surface>,
}

impl Main {
    fn new(outside: &Outside) -> Self {
        Self {
            outside: outside.clone(),
            store: MemoryStore::default(),
            node: None,
            app: None,
            window: None,
        }
    }

    fn start(&mut self, node: &str) {
        let mut app = App::new();
        app.insert_resource(SessionStore::new(self.store.clone()))
            .insert_resource(Port(self.outside.node(node)))
            .insert_resource(Machine(self.outside.clone(), node.to_owned()))
            .add_plugins((AgentPlugin, SessionLogPlugin, AskPlugin, ApprovalPlugin))
            .add_observer(connect)
            .add_systems(AgentPass, guard.in_set(Stage::Gate))
            .add_systems(Update, written)
            .add_open_tool(DEPLOY, "Ships it.", ToolOptions::default(), deploy);
        app.world_mut().spawn(Answerer::default());
        app.finish();
        app.update();
        self.app = Some(app);
    }

    fn agent(&mut self, name: &str) -> Option<Entity> {
        let world = self.app.as_mut()?.world_mut();
        let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
        let mut agents = agents.iter(world);
        agents.find(|(_, id)| id.0 == name).map(|(agent, _)| agent)
    }

    /// The open questions: the question, the call and its agent.
    fn asks(&mut self) -> Vec<(Entity, String, Entity, String)> {
        let Some(app) = &mut self.app else {
            return Vec::new();
        };
        let world = app.world_mut();
        let mut asks = world
            .query_filtered::<(Entity, &Ask, &HoldOf, &ForAgent, &Decision), Without<Outcome>>();
        asks.iter(world)
            .filter(|(.., decision)| !decision.is_decided())
            .filter_map(|(entity, ask, hold, agent, _)| {
                let call = payload(&world.get::<ToolRequest>(hold.0)?.call);
                Some((entity, call, agent.0, ask.body.clone()))
            })
            .collect()
    }

    fn surface(&mut self, agent: &AgentRef) -> Option<Surface> {
        let entity = self.agent(&agent.name)?;
        let asks = self.asks();
        let world = self.app.as_mut()?.world_mut();
        let mut running = world.query_filtered::<(&ToolRequest, &ForAgent), With<Started>>();
        let running: Vec<String> = running
            .iter(world)
            .filter(|(_, of)| of.0 == entity)
            .map(|(request, _)| payload(&request.call))
            .collect();
        let messages = world.get::<Conversation>(entity)?.messages().to_vec();
        let said: Vec<Said> = messages.iter().flat_map(|m| flat(m)).collect();
        let mut calls = Vec::new();
        for (at, message) in messages.iter().enumerate() {
            let Chat::Assistant(reply) = &**message else {
                continue;
            };
            for part in &reply.content {
                let AssistantContent::ToolCall(call) = part else {
                    continue;
                };
                // The first result after it, as its id can come again.
                let results = messages
                    .iter()
                    .skip(at)
                    .filter_map(|message| match &**message {
                        Chat::User { content } => Some(content),
                        _ => None,
                    });
                let result = results.flatten().find_map(|part| match part {
                    UserContent::ToolResult(result) if result.call == call.id => Some(result),
                    _ => None,
                });
                let why = result.map(|result| format!("{:?}", result.content));
                let payload = payload(call);
                let op = call.function.arguments.get("op");
                let status = match (result, why) {
                    (Some(result), Some(why)) => match told(result.is_error, &why) {
                        CallStatus::Running => later(&said, &why),
                        status => status,
                    },
                    _ if running.contains(&payload) => CallStatus::Running,
                    _ => CallStatus::Waiting,
                };
                calls.push(CallView {
                    payload,
                    op: op.and_then(|op| op.as_str()).unwrap_or_default().to_owned(),
                    status,
                });
            }
        }
        let questions = asks.into_iter().filter(|(.., of, _)| *of == entity);
        let lines = calls
            .iter()
            .map(|call| format!("{} {} {:?}", call.op, call.payload, call.status));
        // The app's state again, as this adapter has no screen.
        let visible = said.iter().map(|said| said.text.clone()).chain(lines);
        let visible = visible.collect();
        Some(Surface {
            name: String::new(),
            showing: Some(agent.clone()),
            connected: true,
            entries: said
                .into_iter()
                .map(|Said { role, text, .. }| Line { role, text })
                .collect(),
            calls,
            questions: questions
                .map(|(.., payload)| Question {
                    agent: agent.clone(),
                    payload,
                    // Read off the app's state, not off its terminal.
                    drawn: false,
                })
                .collect(),
            revision: 0,
            rehearsed: Vec::new(),
            visible,
        })
    }

    fn shown(&self) -> Option<AgentRef> {
        self.window.as_ref()?.showing.clone()
    }
}

impl Adapter for Main {
    fn act(&mut self, action: &Action) -> Came {
        match action {
            Action::StartNode { node, .. } => {
                if self.node.is_some() {
                    return Came::Unsupported;
                }
                self.node = Some(node.clone());
                self.start(node);
            }
            Action::AddAgent { agent } => {
                let prompt = self.outside.context(agent);
                let Some(app) = &mut self.app else {
                    return Came::Refused;
                };
                let id = AgentId(agent.name.clone());
                spawn_root(app.world_mut(), (id, SystemPrompt(prompt)));
                app.update();
            }
            Action::OpenSurface { surface, .. } => {
                self.window = Some(Surface {
                    name: surface.clone(),
                    showing: None,
                    connected: true,
                    entries: Vec::new(),
                    calls: Vec::new(),
                    questions: Vec::new(),
                    revision: 0,
                    rehearsed: Vec::new(),
                    visible: Vec::new(),
                });
            }
            Action::Watch { agent, .. } => match &mut self.window {
                Some(window) => window.showing = Some(agent.clone()),
                None => return Came::Refused,
            },
            Action::Type { text, .. } => {
                let shown = self.shown().and_then(|agent| self.agent(&agent.name));
                let (Some(agent), Some(app)) = (shown, &mut self.app) else {
                    return Came::Refused;
                };
                let message = Deliver::new(agent, text.clone(), DeliveryMode::Steer);
                app.world_mut().trigger(message);
                app.update();
            }
            Action::Answer { call, allow, .. } => {
                let asks = self.asks();
                let Some((ask, ..)) = asks.iter().find(|(_, asked, ..)| asked == call) else {
                    return Came::Refused;
                };
                let answer = Answer::choice(if *allow { ALLOW } else { DENY });
                let world = self.app.as_mut().map(App::world_mut);
                let decided = world
                    .and_then(|world| world.get_mut::<Decision>(*ask))
                    .is_some_and(|mut ask| ask.decide(Decider::Person, answer.outcome()));
                if !decided {
                    return Came::Refused;
                }
            }
            Action::Crash { .. } => {
                // Nothing is told to exit, so nothing is tidied up.
                self.app = None;
                self.window = None;
            }
            Action::Restart { node } => self.start(node),
            Action::CloseSurface { .. }
            | Action::Companion { .. }
            | Action::Say { .. }
            | Action::Cut { .. }
            | Action::Heal { .. }
            | Action::Edit { .. }
            | Action::RevokeInput { .. }
            | Action::GrantInput { .. }
            | Action::Queue { .. }
            | Action::Stop { .. }
            | Action::Retry { .. }
            | Action::Report { .. }
            | Action::Compact { .. }
            | Action::Unpair { .. }
            | Action::Pair { .. }
            | Action::PowerCut { .. }
            | Action::Fork { .. }
            | Action::Rewind { .. }
            | Action::Takeout { .. }
            | Action::Apart { .. } => return Came::Unsupported,
        }
        Came::Done
    }

    fn step(&mut self) -> bool {
        let Some(app) = &mut self.app else {
            return false;
        };
        app.update();
        std::thread::sleep(Duration::from_millis(1));
        let world = app.world_mut();
        let mut turns = world.query_filtered::<(), (With<Turn>, With<TurnOf>)>();
        let works = turns.iter(world).next().is_some();
        let mut writes = world.query_filtered::<(), (With<Writing>, Without<Outcome>)>();
        let writes = writes.iter(world).next().is_some();
        works && !writes && self.asks().is_empty()
    }

    fn stop(&mut self) {
        // Its tasks are cancelled with its world.
        self.app = None;
        self.window = None;
    }

    fn screens(&mut self) -> Vec<Surface> {
        if let Some(agent) = self.shown()
            && let Some(now) = self.surface(&agent)
            && let Some(window) = &mut self.window
        {
            let name = std::mem::take(&mut window.name);
            *window = Surface { name, ..now };
        }
        self.window.iter().cloned().collect()
    }

    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        self.surface(agent)
    }
}

#[test]
fn one_machine_keeps_its_promises_below_the_screen() {
    for seed in 0..20 {
        let story = stories::one_machine();
        let outside = Outside::new(&story, seed);
        let evidence = play(&story, &outside, &mut Main::new(&outside), PACE);
        let judged = judge(&story, &outside, &evidence);
        // All holds but that its questions were seen on a screen, which this
        // adapter does not show.
        assert_eq!(judged.status, Status::Incomplete, "{judged:#?}");
        let unseen = |finding: &Finding| finding.what.contains("no screen drew");
        assert!(
            judged.findings.iter().all(unseen),
            "{:#?}\n{evidence:#?}",
            judged.findings
        );
    }
}

/// The path Rig takes by default. It shows what the kernel does with no
/// screen in between.
#[test]
fn an_unasked_write_is_not_repeated_by_itself_after_a_crash() {
    let stories = [
        stories::one_machine_unasked(),
        stories::one_machine_together(),
    ];
    for (story, seed) in stories
        .iter()
        .flat_map(|story| (0..5).map(move |seed| (story, seed)))
    {
        let outside = Outside::new(story, seed);
        let evidence = play(story, &outside, &mut Main::new(&outside), PACE);
        let judged = judge(story, &outside, &evidence);
        assert!(judged.passed(), "{judged:#?}\n{evidence:#?}");
        // The model called again once the person wrote again.
        assert_eq!(judged.repeats, 1);
    }
}

/// What is typed while a tool runs, on Rig's own kernel, as Enter in its
/// terminal sends it.
#[test]
fn a_typed_message_is_answered_while_a_call_runs() {
    for seed in 0..5 {
        let story = stories::one_machine_joined();
        let outside = Outside::new(&story, seed);
        let evidence = play(&story, &outside, &mut Main::new(&outside), PACE);
        let judged = judge(&story, &outside, &evidence);
        assert!(judged.passed(), "{judged:#?}\n{evidence:#?}");
    }
}

#[test]
fn a_second_machine_is_what_is_missing() {
    for story in stories::all() {
        let outside = Outside::new(&story, 1);
        let evidence = play(&story, &outside, &mut Main::new(&outside), PACE);
        let judged = judge(&story, &outside, &evidence);
        assert_eq!(judged.status, Status::Unsupported, "{judged:#?}");
        let lacks = judged.lacks;
        assert!(
            matches!(&lacks, Some(Action::StartNode { node, .. }) if node == "server"),
            "{lacks:?}"
        );
    }
}
