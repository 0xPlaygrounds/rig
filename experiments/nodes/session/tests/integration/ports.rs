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
    AgentRef, CallStatus, ModelReply, ModelRequest, NodePort, Role, Said, Ticket, World as Outside,
    Written,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[derive(Deserialize, schemars::JsonSchema)]
struct WriteArgs {
    op: String,
    payload: String,
}

#[derive(Resource)]
struct Port {
    node: NodePort,
    writes: Writes,
}

/// How many writes of each agent wait for the outside.
#[derive(Clone, Default)]
pub(super) struct Writes(Arc<Mutex<BTreeMap<String, usize>>>);

impl Writes {
    fn of(&self) -> MutexGuard<'_, BTreeMap<String, usize>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn wait(&self, agent: &str) -> bool {
        self.of().get(agent).is_some_and(|writes| *writes > 0)
    }
}

/// The write a call started.
#[derive(Component)]
struct Writing(Ticket, String);

/// The provider of `agent`, in place of the network under the real provider
/// adapter. It answers the bytes of each request from the machine's port.
#[derive(Clone)]
struct Provider {
    agent: String,
    port: NodePort,
    issued: Issued,
}

/// The payload and id of each call the models made, by agent, in order. The
/// provider knows them still when a node starts again.
#[derive(Clone, Default)]
pub(super) struct Issued(Arc<Mutex<BTreeMap<String, Vec<(String, String)>>>>);

impl Issued {
    fn of(&self) -> MutexGuard<'_, BTreeMap<String, Vec<(String, String)>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn note(&self, agent: &str, reply: &ModelReply) {
        if let ModelReply::Call { id, payload, .. } = reply {
            let call = (payload.clone(), id.clone());
            self.of().entry(agent.to_owned()).or_default().push(call);
        }
    }

    /// The id the model gave each call of a request, by the id it has there.
    /// Rig sends a repeated id under another one, for the call and its result
    /// alike. The calls of a request are in the order the model made them.
    fn own(&self, agent: &str, messages: &[Value]) -> BTreeMap<String, String> {
        let issued = self.of().get(agent).cloned().unwrap_or_default();
        let mut issued = issued.into_iter();
        let calls = messages
            .iter()
            .filter_map(|message| message.get("tool_calls"));
        let calls = calls.filter_map(Value::as_array).flatten();
        let own = calls.filter_map(|call| {
            let sent = call.get("id")?.as_str()?;
            let arguments = call.get("function")?.get("arguments")?.as_str()?;
            let (_, id) = issued.find(|(payload, _)| arguments.contains(payload))?;
            Some((sent.to_owned(), id))
        });
        own.collect()
    }
}

/// The text of a message as it was sent, or its JSON when it holds more.
fn text(message: &Value) -> String {
    let content = message.get("content");
    let parts = content.and_then(Value::as_array).map(Vec::as_slice);
    let text = match parts {
        Some([part]) => part.get("text"),
        _ => content,
    };
    match text {
        Some(Value::String(text)) if message.get("tool_calls").is_none() => text.clone(),
        _ => message.to_string(),
    }
}

/// What the text of a tool's result tells the model of the call, in words the
/// session or Rig has for it. `None` for any other text. The judge finds a
/// finished result by itself.
fn told(text: &str) -> Option<CallStatus> {
    if text.contains("uncertain") || text.contains("may have partly run") {
        Some(CallStatus::Uncertain)
    } else if text.starts_with("Not run") || text.contains("denied") {
        Some(CallStatus::Refused)
    } else {
        None
    }
}

#[test]
fn an_uncertain_result_is_told_as_uncertain() {
    let lost = rig_nodes_session::lost().output().render();
    let cut =
        "Stopped: the session restarted. It may have partly run; check before running it again.";
    assert_eq!(told(&lost), Some(CallStatus::Uncertain));
    assert_eq!(told(cut), Some(CallStatus::Uncertain));
}

#[test]
fn a_call_that_never_ran_is_told_as_refused() {
    for text in ["Not run: the session restarted.", "The user denied this."] {
        assert_eq!(told(text), Some(CallStatus::Refused), "{text}");
    }
}

#[test]
fn a_finished_result_is_left_to_the_judge() {
    let world = Outside::new(&rig_nodes_conformance::stories::blink(), 1);
    assert_eq!(told(&world.token("result ship")), None);
}

#[test]
fn an_unknown_text_says_nothing_of_the_call() {
    for text in ["disk full", "", "<0123456789abcdef>"] {
        assert_eq!(told(text), None, "{text}");
    }
}

fn read(agent: &str, issued: &Issued, raw: String) -> Option<ModelRequest> {
    let body: Value = serde_json::from_str(&raw).ok()?;
    let messages = body.get("messages")?.as_array()?;
    let own = issued.own(agent, messages);
    let messages = messages.iter().map(|message| {
        let role = match message.get("role")?.as_str()? {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => return None,
        };
        let call = message.get("tool_call_id").and_then(Value::as_str);
        let call = call.map(|sent| own.get(sent).map_or(sent, String::as_str));
        let text = text(message);
        Some(Said {
            role,
            call: call.map(str::to_owned),
            status: told(&text).filter(|_| role == Role::Tool),
            text,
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
        let asked = raw.and_then(|raw| read(&self.agent, &self.issued, raw));
        let (status, body) = match asked {
            Some(asked) => {
                let reply = self.port.model(asked);
                self.issued.note(&self.agent, &reply);
                (StatusCode::OK, stream(reply))
            }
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

/// Says which tools each agent of this node runs without a question.
#[derive(Resource)]
struct Grants(Outside, String);

/// Every other call needs the person's approval.
fn guard(
    calls: Query<(Entity, &ToolRequest, &ForAgent), (ReadyToStart, ToolCalls, Without<Approved>)>,
    agents: Query<&AgentId>,
    grants: Res<Grants>,
    mut commands: Commands,
) {
    for (call, request, agent) in &calls {
        let tool = request.call.function.name.as_str();
        let granted = agents.get(agent.0).is_ok_and(|id| {
            let tools = grants.0.granted(&AgentRef::new(&grants.1, &id.0));
            tools.iter().any(|name| name == tool)
        });
        if !granted {
            commands
                .entity(call)
                .queue(NeedsApproval::add("nodes", "It changes the outside."));
        }
    }
}

fn write(called: On<ToolCalled<WriteArgs>>, port: Res<Port>, mut commands: Commands) {
    let WriteArgs { op, payload } = &called.args;
    let ticket = port.node.write(&called.agent_id.0, op, payload);
    commands
        .entity(called.call)
        .insert(Writing(ticket, called.agent_id.0.clone()));
    let mut writes = port.writes.of();
    *writes.entry(called.agent_id.0.clone()).or_default() += 1;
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
        if let Some(writes) = port.writes.of().get_mut(&writing.1) {
            *writes -= 1;
        }
    }
}

/// What an agent is started with: its name, instructions and model.
pub(super) type Mind = (AgentId, SystemPrompt, Connection);

pub(super) fn mind(outside: &Outside, agent: &AgentRef, issued: &Issued) -> anyhow::Result<Mind> {
    let provider = Provider {
        agent: agent.name.clone(),
        port: outside.node(&agent.node),
        issued: issued.clone(),
    };
    let spec = Catalog::builtin()
        .resolve("deepseek/deepseek-flash")?
        .shared();
    // The node's secret is its credential. It goes in a header, and the body
    // alone is the request the judge reads.
    let served = OpenAIConfig::with_key(&DEEPSEEK, outside.secret(&agent.node))
        .connect(provider)
        .completion("deepseek-flash");
    let handler = ModelAdapter::<Completion>::new(spec.reference(), served);
    let connection = Connection {
        spec,
        handler: Handler(ErasedHandler::new(handler)),
    };
    let prompt = SystemPrompt(outside.context(agent));
    Ok((AgentId(agent.name.clone()), prompt, connection))
}

/// Starts an agent, or gives a restored one its model again, which is not
/// saved.
pub(super) fn enter(world: &mut World, (id, prompt, connection): Mind) {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let restored = agents.iter(world).find(|(_, agent)| **agent == id);
    if let Some((agent, _)) = restored {
        world.entity_mut(agent).insert(connection);
    } else {
        spawn_root(world, (id, prompt, connection));
    }
}

pub(super) fn app(
    outside: &Outside,
    node: &str,
    plugins: &[String],
    agents: &[AgentRef],
    (store, writes, issued): (MemoryStore, Writes, Issued),
) -> anyhow::Result<App> {
    ensure!(
        agents.iter().all(|agent| agent.node == node),
        "an agent belongs to another node"
    );
    let port = outside.node(node);
    let minds = agents.iter().map(|agent| mind(outside, agent, &issued));
    let minds = minds.collect::<anyhow::Result<Vec<_>>>()?;
    // After the session log opened, before the kernel supplies a default agent.
    let root = move |world: &mut World| {
        for mind in &minds {
            enter(world, mind.clone());
        }
    };
    let mut app = App::new();
    app.insert_resource(SessionStore::new(store))
        .insert_resource(Secrets::from_iter([("node", outside.secret(node))]))
        .insert_resource(Port { node: port, writes })
        .insert_resource(Grants(outside.clone(), node.to_owned()))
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
