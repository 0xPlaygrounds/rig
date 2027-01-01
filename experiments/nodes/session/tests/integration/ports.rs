//! Bind one session's model and approved tools to its node's outside port.

use anyhow::ensure;
use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::catalog::Catalog;
use rig_harness::rig_core::http_client::{
    Error as HttpError, HttpClientExt, Request, RequestBody, Response, ResponseBody, StatusCode,
};
use rig_harness::rig_core::message::ToolName;
use rig_harness::rig_core::operation::Completion;
use rig_harness::rig_core::providers::openai::{OpenAIConfig, wire::DEEPSEEK};
use rig_harness::rig_core::serve::{ErasedHandler, adapters::ModelAdapter};
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_core::wasm_compat::WasmCompatSend;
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
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Deserialize, schemars::JsonSchema)]
struct WriteArgs {
    op: String,
    payload: String,
}

#[derive(Resource)]
struct Port {
    node: NodePort,
    /// The writes that wait for the outside.
    writes: Arc<AtomicUsize>,
}

/// The write a call started.
#[derive(Component)]
struct Writing(Ticket);

/// The provider of `agent`, in place of the network under the real provider
/// adapter. It answers the bytes of each request from the machine's port.
#[derive(Clone)]
struct Provider {
    agent: String,
    port: NodePort,
}

/// The text of a message as it was sent, or its JSON when it holds more.
fn text(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(text)) if message.get("tool_calls").is_none() => text.clone(),
        _ => message.to_string(),
    }
}

fn read(agent: &str, raw: String) -> Option<ModelRequest> {
    let body: Value = serde_json::from_str(&raw).ok()?;
    let messages = body.get("messages")?.as_array()?.iter();
    let messages = messages.map(|message| {
        let role = match message.get("role")?.as_str()? {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => return None,
        };
        let call = message.get("tool_call_id").and_then(Value::as_str);
        Some(Said {
            role,
            call: call.map(str::to_owned),
            text: text(message),
        })
    });
    let tools = body.get("tools").and_then(Value::as_array);
    let tools = tools.into_iter().flatten().map(|tool| {
        let name = tool.get("function")?.get("name")?.as_str()?;
        Some(name.to_owned())
    });
    Some(ModelRequest {
        agent: agent.to_owned(),
        messages: messages.collect::<Option<_>>()?,
        tools: tools.collect::<Option<_>>()?,
        raw,
    })
}

fn stream(reply: ModelReply) -> String {
    let (delta, finish) = match reply {
        ModelReply::Say { words } => (
            json!({"role": "assistant", "content": format!("{}.", words.join(" "))}),
            "stop",
        ),
        ModelReply::Call {
            id,
            op,
            tool,
            payload,
        } => {
            let arguments = json!({"op": op, "payload": payload}).to_string();
            let call = json!({"index": 0, "id": id, "type": "function",
                "function": {"name": tool, "arguments": arguments}});
            (
                json!({"role": "assistant", "tool_calls": [call]}),
                "tool_calls",
            )
        }
    };
    let chunk = json!({"id": "c", "object": "chat.completion.chunk", "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

impl HttpClientExt for Provider {
    fn send(
        &self,
        request: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, HttpError>> + WasmCompatSend + 'static
    {
        let raw = match request.into_body() {
            RequestBody::Bytes(bytes) => String::from_utf8(bytes.to_vec()).ok(),
            RequestBody::Multipart(_) => None,
        };
        let asked = raw.and_then(|raw| read(&self.agent, raw));
        let (status, body) = match asked {
            Some(asked) => (StatusCode::OK, stream(self.port.model(asked))),
            None => (StatusCode::BAD_REQUEST, "unreadable request".to_owned()),
        };
        let response = Response::builder()
            .status(status)
            .header("content-type", "text/event-stream")
            .body(ResponseBody::Complete(body.into()))
            .map_err(HttpError::from);
        std::future::ready(response)
    }
}

/// The tools an agent runs without a question.
#[derive(Resource)]
struct Unasked(Vec<String>);

/// Every other call needs the person's approval.
fn guard(
    calls: Query<(Entity, &ToolRequest), (ReadyToStart, ToolCalls, Without<Approved>)>,
    unasked: Res<Unasked>,
    mut commands: Commands,
) {
    for (call, request) in &calls {
        let tool = request.call.function.name.as_str();
        if !unasked.0.iter().any(|name| name == tool) {
            commands
                .entity(call)
                .queue(NeedsApproval::add("nodes", "It changes the outside."));
        }
    }
}

fn write(called: On<ToolCalled<WriteArgs>>, port: Res<Port>, mut commands: Commands) {
    let WriteArgs { op, payload } = &called.args;
    let ticket = port.node.write(&called.agent_id.0, op, payload);
    commands.entity(called.call).insert(Writing(ticket));
    port.writes.fetch_add(1, Ordering::SeqCst);
}

fn written(mut calls: Query<(&Writing, &mut Decision), Without<Outcome>>, port: Res<Port>) {
    for (writing, mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let result = match port.node.poll(writing.0) {
            Ok(Written::Pending) => continue,
            Ok(Written::Done { result }) => ToolResult::success(ToolOutput::text(result)),
            Ok(Written::Lost) | Err(_) => rig_nodes_session::lost(),
        };
        decision.decide(Decider::plugin("nodes"), result);
        port.writes.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) fn app(
    outside: &Outside,
    node: &str,
    plugins: &[String],
    agent: &AgentRef,
    (unasked, store, writes): (Vec<String>, MemoryStore, Arc<AtomicUsize>),
) -> anyhow::Result<App> {
    ensure!(agent.node == node, "agent belongs to another node");
    let port = outside.node(node);
    let provider = Provider {
        agent: agent.name.clone(),
        port: port.clone(),
    };
    let spec = Catalog::builtin()
        .resolve("deepseek/deepseek-flash")?
        .shared();
    // The node's secret is its credential. It goes in a header, and the body
    // alone is the request the judge reads.
    let served = OpenAIConfig::with_key(&DEEPSEEK, outside.secret(node))
        .connect(provider)
        .completion("deepseek-flash");
    let handler = ModelAdapter::<Completion>::new(spec.reference(), served);
    let connection = Connection {
        spec,
        handler: Handler(ErasedHandler::new(handler)),
    };
    let id = AgentId(agent.name.clone());
    let prompt = SystemPrompt(outside.context(agent));
    // Spawn after the session log opens, before the kernel supplies a default
    // agent. A restored agent needs its model again, which is not saved.
    let root = move |world: &mut World| {
        let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
        let restored = agents.iter(world).find(|(_, agent)| **agent == id);
        if let Some((agent, _)) = restored {
            world.entity_mut(agent).insert(connection.clone());
            return;
        }
        spawn_root(world, (id.clone(), prompt.clone(), connection.clone()));
    };
    let mut app = App::new();
    app.insert_resource(SessionStore::new(store))
        .insert_resource(Secrets::from_iter([("node", outside.secret(node))]))
        .insert_resource(Port { node: port, writes })
        .insert_resource(Unasked(unasked))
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
