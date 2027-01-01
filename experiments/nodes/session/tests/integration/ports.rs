//! Bind one session's model and approved tools to its node's outside port.

use anyhow::ensure;
use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::catalog::Catalog;
use rig_harness::rig_core::completion::message::{Message as Chat, Origin, ToolResultContent};
use rig_harness::rig_core::completion::{CompletionRequest, CompletionResponse, Usage as Tokens};
use rig_harness::rig_core::effect::{EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_harness::rig_core::message::{ToolFunction, ToolName};
use rig_harness::rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_harness::rig_core::streaming::{Item, Relayed};
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_ecs::StartupSystems;
use rig_harness::rig_ecs::effects::Handler;
use rig_harness::rig_ecs::prelude::*;
use rig_harness::rig_ecs::session_log::SessionStore;
use rig_harness::secrets::Secrets;
use rig_memory::MemoryStore;
use rig_nodes_conformance::{
    AgentRef, ModelReply, ModelRequest, NodePort, Role, Said, Ticket, World as Outside, Written,
};
use serde::Deserialize;

#[derive(Deserialize, schemars::JsonSchema)]
struct WriteArgs {
    op: String,
    payload: String,
}

#[derive(Resource)]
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
                    Some(said(
                        Role::Tool,
                        Some(result.call.wire().into_owned()),
                        &text,
                    ))
                }
                _ => None,
            })
            .collect(),
        Chat::Assistant(reply) => reply
            .content
            .iter()
            .filter_map(|part| match part {
                AssistantContent::Text(text) => Some(said(Role::Assistant, None, &text.text)),
                _ => None,
            })
            .collect(),
    }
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
            agent: self.agent.clone(),
            messages: request.chat_history.iter().flat_map(|m| flat(m)).collect(),
            tools: request
                .tools
                .iter()
                .map(|tool| tool.name.as_str().to_owned())
                .collect(),
        };
        let part = match self.port.model(asked) {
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

/// Every call needs the person's approval.
fn guard(
    calls: Query<Entity, (ReadyToStart, ToolCalls, Without<Approved>)>,
    mut commands: Commands,
) {
    for call in &calls {
        commands
            .entity(call)
            .queue(NeedsApproval::add("nodes", "It changes the outside."));
    }
}

fn write(called: On<ToolCalled<WriteArgs>>, port: Res<Port>, mut commands: Commands) {
    let WriteArgs { op, payload } = &called.args;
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
            Ok(Written::Lost) | Err(_) => ToolResult::failed(ToolExecutionError::other(
                "The answer was lost. It may have partly run; check before running it again.",
            )),
        };
        decision.decide(Decider::plugin("nodes"), result);
    }
}

pub(super) fn app(
    outside: &Outside,
    node: &str,
    plugins: &[String],
    agent: &AgentRef,
) -> anyhow::Result<App> {
    ensure!(agent.node == node, "agent belongs to another node");
    let port = outside.node(node);
    let mind = Mind {
        agent: agent.name.clone(),
        port: port.clone(),
    };
    let connection = Connection {
        spec: Catalog::builtin()
            .resolve("deepseek/deepseek-flash")?
            .shared(),
        handler: Handler(ErasedHandler::new(mind)),
    };
    let id = AgentId(agent.name.clone());
    let prompt = SystemPrompt(outside.context(agent));
    // Spawn after the session log opens, before the kernel supplies a default agent.
    let root = move |world: &mut World| {
        spawn_root(world, (id.clone(), prompt.clone(), connection.clone()));
    };
    let mut app = App::new();
    app.insert_resource(SessionStore::new(MemoryStore::default()))
        .insert_resource(Secrets::from_iter([("node", outside.secret(node))]))
        .insert_resource(Port(port))
        .add_plugins((AgentPlugin, SessionLogPlugin, AskPlugin, ApprovalPlugin))
        .add_systems(Startup, root.before(StartupSystems::FirstAgent))
        .add_systems(AgentPass, guard.in_set(Stage::Gate))
        .add_systems(Update, written);
    for plugin in plugins {
        let name = ToolName::new(plugin.as_str())?;
        app.add_open_tool(
            name.as_str(),
            "Writes the payload.",
            ToolOptions::default(),
            write,
        );
    }
    app.finish();
    app.cleanup();
    app.update();
    Ok(app)
}
